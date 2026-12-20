"""Opt-in, exact GalSim template reuse for multi-band fits.

GalSim chooses the grid, centroid phases and Nyquist wrapping. Compatible
workers use its FFTW backend for the requested cutout. The working set and
process pool are local to the prepared scene.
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


def _cpu_count():
    if hasattr(os, 'sched_getaffinity'):
        return len(os.sched_getaffinity(0))
    return getattr(os, 'process_cpu_count', os.cpu_count)() or 1


def _worker_limit():
    main = getattr(sys.modules.get('__main__'), '__file__', None)
    if (not main or not os.path.isfile(main) or mp.parent_process() is not None
            or mp.current_process().daemon):
        return 1
    return min(4, _cpu_count())


class _CachedConvolution(galsim.Convolution):
    """Cache only before GalSim applies the requested centroid/registration.

    The private _drawKImage hook is specific to the tested version.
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
        if self.retain_product:
            self.products[key] = image.array.copy()


class CachedRenderer(GalSimRenderer):
    def __init__(self, *, cache_mib=128, **options):
        super().__init__(**options)
        self.kernels = ExactLRU(cache_mib * 1024**2, max_entries=64)
        self.products = self.kernels.empty_like()
        self.retain_product = True
        self.stamp_fft = None
        self._profiles = ExactLRU(64 * 1024, max_entries=32)

    def _convolved(self, morphology, observation):
        # A centroid or registration step leaves the unshifted profile intact.
        # Share the same object between the FFT sizing check and the draw.
        if not self.kernels.max_bytes:
            return super()._convolved(morphology, observation)
        m, o = morphology, observation
        key = (m['n'], m['re'], m['q'], m['pa'], tuple(o.matrix.ravel()),
               o.psf.cache_token(), o.pixel_scale, self.cache_token())
        obj = self._profiles.get(key)
        if obj is None:
            obj = super()._convolved(morphology, observation)
            self._profiles[key] = obj
        if type(obj) is _CachedConvolution:
            obj.retain_product = self.retain_product
        return obj

    def _draw(self, obj, observation, offset=(0., 0.)):
        reference = super()._draw
        fft = self.stamp_fft
        if (fft is None or fft.disabled or type(obj) is not _CachedConvolution
                or not observation.psf.pixel_integrated):
            return reference(obj, observation, offset)
        return fft.draw(obj, observation.data.shape, offset,
                        lambda: reference(obj, observation, offset))

    def _convolve(self, profile, psf):
        if galsim.__version__ != '2.8.5' or not self.kernels.max_bytes:
            return super()._convolve(profile, psf)
        start = time.perf_counter()
        obj = _CachedConvolution([profile, psf], gsparams=self.gsparams)
        obj.kernels, obj.products = self.kernels, self.products
        obj.retain_product = self.retain_product
        self.metrics['convolution_builds'] += 1
        self.metrics['convolution_setup_seconds'] += time.perf_counter() - start
        return obj


def _init_worker(options, cache_mib, parallel=False):
    global _renderer, _source
    from ._stamp_fft import worker_fft
    _renderer = CachedRenderer(cache_mib=cache_mib, **options)
    _renderer.stamp_fft = worker_fft(parallel)
    # Only the spatial type is needed by GalSimRenderer.render.
    _source = Sersic('unit', None)


def _draw_batch(geometry, requests):
    # The unperturbed model serves all position shifts. Avoid copying large
    # one-use shape perturbations into that same Fourier cache.
    _renderer.retain_product = len(requests) == 1
    return [_draw(m, geometry, shift) for m, shift in requests]


def _draw(morphology, geometry, shift):
    k, p = _renderer.kernels, _renderer.products
    kernel_hits, product_hits = k.hits, p.hits
    fft = _renderer.stamp_fft
    before = fft.draws if fft else 0
    image = _renderer.render(_source, morphology, geometry, shift)
    return (image, k.hits - kernel_hits, p.hits - product_hits, k.nbytes + p.nbytes,
            fft.draws - before if fft else 0, fft.peak_bytes if fft else 0)


class _BandEvaluator(PreparedEvaluator):
    def __init__(self, model, workers):
        super().__init__(model)
        self.limit = min(workers, len(self.observations))
        self._split_columns = self.limit > 1 and _cpu_count() >= 2 * self.limit
        self.pools = {}
        self.metrics.update(stamp_fft_draws=0, fft_threads_per_worker=0,
                            band_processes=0, remote_draws=0, kernel_hits=0,
                            product_hits=0, derivative_batches=0, prefetched_draws=0,
                            peak_cache_bytes_per_worker=0, peak_fft_workspace_bytes_per_worker=0)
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
            obj = r._convolved(m, obs)
            size = galsim.Image.good_fft_size(max(obj.getGoodImageSize(1.), *obs.data.shape))
            self._sizes[key] = size
        return MIN_GRID <= size <= MAX_GRID

    def _pool(self, index):
        slot = index % self.limit
        if slot not in self.pools:
            self.pools[slot] = ProcessPoolExecutor(
                1, mp_context=mp.get_context('spawn'), initializer=_init_worker,
                initargs=(self.renderer.configuration, 128, self._split_columns))
            self.metrics['band_processes'] += 1
        return self.pools[slot]

    def _can_dispatch(self):
        return (self.limit > 1 and type(self.renderer) is CachedRenderer
                and self.renderer.cache_token() == self.binding and self._basis_cache.max_bytes > 0)

    def _render_bands(self, batches):
        pending = []
        for i, requests in batches.items():
            obs = self.observations[i]
            # Send each band's PSF once, keeping data and QR states in the parent.
            geometry = SimpleNamespace(data=SimpleNamespace(shape=obs.data.shape),
                                       matrix=obs.matrix, offset=obs.offset,
                                       psf=obs.psf, pixel_scale=obs.pixel_scale)
            job = self._pool(i).submit(_draw_batch, geometry, list(requests.values()))
            pending.append((requests, job))
        for requests, job in pending:
            for key, result in zip(requests, job.result()):
                image, kernels, products, size, stamps, workspace = result
                image.setflags(write=False)
                self._basis_cache[key] = image
                self.metrics['render_calls'] += 1
                self.metrics['remote_draws'] += 1
                self.metrics['stamp_fft_draws'] += stamps
                if stamps:
                    self.metrics['fft_threads_per_worker'] = 2 if self._split_columns else 1
                self.metrics['kernel_hits'] += kernels
                self.metrics['product_hits'] += products
                self.metrics['peak_fft_workspace_bytes_per_worker'] = max(
                    workspace, self.metrics['peak_fft_workspace_bytes_per_worker'])
                self.metrics['peak_cache_bytes_per_worker'] = max(
                    size, self.metrics['peak_cache_bytes_per_worker'])

    def prefetch_derivatives(self, trials):
        """Group independent finite differences by band in existing workers."""
        if not self.pools or not self._can_dispatch():
            return
        # Restrict temporary results to a small fraction of the image cache.
        budget = min(16 * 1024**2, self._basis_cache.max_bytes // 4)
        batches = {}
        roots = self.registry.layout.roots
        self._plans()
        affected = {}
        for component in self.components:
            if type(component) is not Sersic:
                continue
            shape = {roots[n] for _, n in self._morphology_names[component.name]}
            for i, obs in enumerate(self.observations):
                if i % self.limit not in self.pools:
                    continue
                shifts = {roots[n] for n in self._observation_names[obs.name][:2]}
                for name in shape | shifts:
                    affected.setdefault(name, []).append((component, i))

        # Use the same exact keys and tie resolution as a demand-driven draw.
        for name, values in trials:
            for component, i in affected.get(name, ()):
                obs = self.observations[i]
                m = self.morphology(component, values)
                if not self._large(m, obs):
                    continue
                key = (obs.name, self.spatial_key(component, obs, values))
                if key in self._basis_cache or key in batches.get(i, {}):
                    continue
                budget -= obs.data.size * 8
                if budget < 0:
                    return
                batches.setdefault(i, {})[key] = (m, self.registration(obs, values))
        count = sum(map(len, batches.values()))
        if count > 1:
            self._render_bands(batches)
            self.metrics['derivative_batches'] += 1
            self.metrics['prefetched_draws'] += count

    def unit_template(self, component, observation, values):
        local = super().unit_template
        if type(component) is not Sersic or not self._can_dispatch():
            return local(component, observation, values)
        key = (observation.name, self.spatial_key(component, observation, values))
        if key in self._basis_cache:
            return self._basis_cache[key]
        m = self.morphology(component, values)
        if not self._large(m, observation):
            return local(component, observation, values)

        batches = {}
        required = 0
        for i, obs in enumerate(self.observations):
            other = (obs.name, self.spatial_key(component, obs, values))
            if other not in self._basis_cache and self._large(m, obs):
                batches[i] = {other: (m, self.registration(obs, values))}
                required += obs.data.size * 8
        # Keep a registration-only update local until there is a real batch.
        if ((len(batches) < 2 and not self.pools)
                or required > self._basis_cache.max_bytes
                or not any(self.observations[i] is observation for i in batches)):
            return local(component, observation, values)
        self._render_bands(batches)
        return self._basis_cache[key]

    def clear_caches(self):
        for pool in self.pools.values():
            pool.shutdown()
        self.pools.clear()
        self._sizes.clear()
        if type(self.renderer) is CachedRenderer:
            self.renderer._profiles.clear()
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
