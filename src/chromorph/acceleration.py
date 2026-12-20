"""Opt-in, exact GalSim template reuse for multi-band fits.

GalSim remains responsible for choosing the grid, applying the centroid
phase, Nyquist wrapping, the inverse FFT and cropping. The working set and
the process pool are local to the prepared scene.
"""
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import galsim

from chromorph.cache import ExactLRU
from chromorph.execution import PreparedEvaluator
from chromorph.rendering import GalSimRenderer
from chromorph.spatial import Sersic

# Scheduling hints only. Never reduce a requested FFT or truncate a profile.
MIN_GRID = 1024
MAX_GRID = 3072


def _worker_limit():
    main = getattr(sys.modules.get('__main__'), '__file__', None)
    if (not main or not os.path.isfile(main) or mp.parent_process() is not None
            or mp.current_process().daemon):
        return 1
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()
    return min(4, cpus or 1)


class _CachedConvolution(galsim.Convolution):
    """Cache only before GalSim applies the requested centroid/registration.

    Keep GalSim's grid selection, phases, Nyquist wrapping, inverse FFT and
    cropping. Its private _drawKImage hook is specific to the tested version.
    """
    def _drawKImage(self, image, jac=None):
        if jac is not None or image.array.nbytes > self.kernels.max_bytes:
            return super()._drawKImage(image, jac)
        source, psf = self.obj_list
        # GalSim object equality includes transformations and GSParams.
        grid = (psf, image.bounds, image.scale, image.dtype)
        key = (grid, source)
        saved = self.products.get(key)
        if saved is not None:
            image.array[:] = saved
            return
        kernel = self.kernels.get(grid)
        if kernel is None:
            psf._drawKImage(image)
            kernel = image.array.copy()
            kernel.setflags(write=False)
            self.kernels[grid] = kernel
        source._drawKImage(image)
        image.array[:] *= kernel
        # GalSim modifies the caller's buffer in place after this method.
        self.products[key] = image.array.copy()


class CachedRenderer(GalSimRenderer):
    def __init__(self, *, cache_mib=128, **options):
        super().__init__(**options)
        self.kernels = ExactLRU(cache_mib * 1024**2, max_entries=64)
        self.products = self.kernels.empty_like()

    def _convolve(self, profile, psf):
        if galsim.__version__ != '2.8.5' or not self.kernels.max_bytes:
            return super()._convolve(profile, psf)
        start = time.perf_counter()
        obj = _CachedConvolution([profile, psf], gsparams=self.gsparams)
        obj.kernels, obj.products = self.kernels, self.products
        self.metrics['convolution_builds'] += 1
        self.metrics['convolution_setup_seconds'] += time.perf_counter() - start
        return obj


def _init_worker(options, cache_mib):
    global _renderer, _source
    _renderer = CachedRenderer(cache_mib=cache_mib, **options)
    # Only the spatial type is needed by GalSimRenderer.render.
    _source = Sersic('unit', None)


def _draw(morphology, geometry, shift):
    k, p = _renderer.kernels, _renderer.products
    kernel_hits, product_hits = k.hits, p.hits
    image = _renderer.render(_source, morphology, geometry, shift)
    return image, k.hits - kernel_hits, p.hits - product_hits, k.nbytes + p.nbytes


class _BandEvaluator(PreparedEvaluator):
    def __init__(self, model, workers):
        super().__init__(model)
        self.limit = min(workers, len(self.observations))
        self.pools = {}
        self.metrics.update(band_processes=0, remote_draws=0, kernel_hits=0,
                            product_hits=0, peak_cache_bytes_per_worker=0)
        self.binding = self.renderer.cache_token()
        self._sizes = ExactLRU(256*1024, max_entries=256)

    def _large(self, m, obs):
        # Estimate padding from the intrinsic shape, independent of centroid.
        # This controls dispatch only. The child still uses GalSim's full PSF.
        key = (m['n'], m['re'], m['q'], m['pa'], tuple(obs.matrix.ravel()),
               obs.data.shape, obs.psf.cache_token())
        size = self._sizes.get(key)
        if size is None:
            r = self.renderer
            obj = r._convolve(r._intrinsic(m, obs), r._psf(obs))
            size = galsim.Image.good_fft_size(max(obj.getGoodImageSize(1.), *obs.data.shape))
            self._sizes[key] = size
        return MIN_GRID <= size <= MAX_GRID

    def _pool(self, index):
        slot = index % self.limit
        if slot not in self.pools:
            self.pools[slot] = ProcessPoolExecutor(
                1, mp_context=mp.get_context('spawn'), initializer=_init_worker,
                initargs=(self.renderer.configuration, 128))
            self.metrics['band_processes'] += 1
        return self.pools[slot]

    def unit_template(self, component, observation, values):
        local = super().unit_template
        if (self.limit <= 1 or type(component) is not Sersic
                or type(self.renderer) is not CachedRenderer
                or self.renderer.cache_token() != self.binding
                or self._basis_cache.max_bytes == 0):
            return local(component, observation, values)
        key = (observation.name, self.spatial_key(component, observation, values))
        if key in self._basis_cache:
            return local(component, observation, values)
        m = self.morphology(component, values)
        if not self._large(m, observation):
            return local(component, observation, values)

        missing = [(i, obs) for i, obs in enumerate(self.observations)
                   if (obs.name, self.spatial_key(component, obs, values)) not in self._basis_cache
                   and self._large(m, obs)]
        # Keep a registration-only update local until there is a real batch.
        if ((len(missing) < 2 and not self.pools)
                or sum(o.data.size*8 for _, o in missing) > self._basis_cache.max_bytes
                or not any(o is observation for _, o in missing)):
            return local(component, observation, values)
        pending = []
        for i, obs in missing:
            # Keep the large covariance, data, SED and QR states in the parent.
            geometry = SimpleNamespace(data=SimpleNamespace(shape=obs.data.shape),
                                       matrix=obs.matrix, offset=obs.offset,
                                       psf=obs.psf, pixel_scale=obs.pixel_scale)
            job = self._pool(i).submit(_draw, m, geometry, self.registration(obs, values))
            pending.append((obs, job))
        for obs, job in pending:
            image, kernels, products, size = job.result()
            self.store_template(component, obs, values, image)
            self.metrics['render_calls'] += 1
            self.metrics['remote_draws'] += 1
            self.metrics['kernel_hits'] += kernels
            self.metrics['product_hits'] += products
            self.metrics['peak_cache_bytes_per_worker'] = max(
                size, self.metrics['peak_cache_bytes_per_worker'])
            if obs is observation:
                result = image
        return result

    def clear_caches(self):
        for pool in self.pools.values():
            pool.shutdown()
        self.pools.clear()
        self._sizes.clear()
        if type(self.renderer) is CachedRenderer:
            self.renderer.kernels.clear()
            self.renderer.products.clear()
        super().clear_caches()


def accelerate(scene, mode='auto', *, workers=1):
    """Enable on a fresh GalSim scene. workers is the optimizer worker count."""
    if mode not in ('off', 'cache', 'auto'):
        raise ValueError('spatial_execution must be off, cache or auto')
    if mode == 'off' or workers != 1 or type(scene.renderer) is not GalSimRenderer:
        return
    if scene._evaluator is not None:
        raise ValueError('Enable spatial acceleration before preparing the scene')
    limit = _worker_limit() if mode == 'auto' else 1
    scene.renderer = CachedRenderer(cache_mib=512 if limit == 1 else 128,
                                    **scene.renderer.configuration)
    scene._evaluator = _BandEvaluator(scene, limit)
