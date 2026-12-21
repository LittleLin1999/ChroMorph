"""Opt-in, exact GalSim template reuse for multi-band fits.

GalSim chooses the grid, centroid phases and Nyquist wrapping. Compatible
workers use its FFTW backend for the requested cutout. The working set and
process pool are local to the prepared scene.
"""
import math
import multiprocessing as mp
import os
import sys
import threading
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import galsim
from galsim.errors import convert_cpp_errors

from chromorph.cache import ExactLRU
from chromorph.execution import PreparedEvaluator
from chromorph.rendering import GalSimRenderer
from chromorph.spatial import Sersic
from chromorph._sersic import ParallelTables, thread_budget

# Scheduling hints only. Never reduce a requested FFT or truncate a profile.
MIN_GRID = 1024
MAX_GRID = 3072


def _cpu_count():
    if hasattr(os, 'sched_getaffinity'):
        return len(os.sched_getaffinity(0))
    return getattr(os, 'process_cpu_count', os.cpu_count)() or 1


def _can_split_indices():
    # Two single-threaded helpers in addition to four dual-threaded band workers.
    if (_cpu_count() < 10 or galsim.__version__ != '2.8.5'
            or os.environ.get('CHROMORPH_INDEX_WORKERS') == '0'):
        return False
    try:
        import psutil
        return psutil.virtual_memory().available >= 4 * 1024**3
    except (ImportError, OSError, NotImplementedError):
        return False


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
    table_checked = False
    cache_keys = None

    def _drawKImage(self, image, jac=None):
        if jac is not None or image.array.nbytes > self.kernels.max_bytes:
            return super()._drawKImage(image, jac)
        source, psf = self.obj_list
        # Single-component profiles already have exact, immutable constructor
        # keys. Avoid repeatedly hashing GalSim transformations and GSParams.
        # Aggregate profiles still use GalSim equality.
        source_key, psf_key = self.cache_keys or (source, psf)
        grid = (psf_key, image.bounds, image.scale, image.dtype)
        key = (grid, source_key)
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
    def __init__(self, *, cache_mib=128, table_threads=0, **options):
        super().__init__(**options)
        self.kernels = ExactLRU(cache_mib * 1024**2, max_entries=64)
        self.products = self.kernels.empty_like()
        self.retain_product = True
        self.stamp_fft = None
        self._phase = None
        self._local_plans = ExactLRU(12 * 1024**2, max_entries=4)
        self._local_disabled = False
        self._fourier_workspace = deque(maxlen=1)
        self._inverse_workspace = deque(maxlen=1)
        self.tables = ParallelTables(table_threads)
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
            if type(obj) is _CachedConvolution:
                obj.cache_keys = key[:5], key[5:]
            self._profiles[key] = obj
        if type(obj) is _CachedConvolution:
            obj.retain_product = self.retain_product
        return obj

    def _draw_fft(self, obj, profile, image, pos):
        if self._phase is None or type(obj) is not _CachedConvolution or not (pos.x or pos.y):
            return super()._draw_fft(obj, profile, image, pos)
        from ._stamp_fft import _shift, _LOCAL_SIZES
        # The local renderer keeps GalSim's FFT planning and Nyquist wrapping.
        # Only the translation is separated from the unshifted convolution.
        # Unit scale, centred ImageD. GalSim 2.8.5 rounds the stamp and
        # profile together, then extends the grid for aliased frequencies.
        size = image.good_fft_size(max(profile.getGoodImageSize(1.), *image.array.shape))
        size = max(size, profile.gsparams.minimum_fft_size)
        half_grid = max(size // 2, math.ceil(profile.maxk / (2. * math.pi / size)))
        if (size % 2 or half_grid > 512 or 2 * half_grid > profile.gsparams.maximum_fft_size):
            kimage, size = profile.drawFFT_makeKImage(image)
            reusable = False
        else:
            try:
                previous, kimage = self._fourier_workspace.pop()
            except IndexError:
                previous = kimage = None
            if previous == size and kimage.xmax == half_grid:
                kimage.setZero()
                reusable = True
            else:
                kimage, actual = profile.drawFFT_makeKImage(image)
                reusable = actual == size and kimage.xmax == half_grid
                size = actual
        obj._drawKImage(kimage)
        _shift(self._phase, kimage, pos)
        # GalSim 2.8.5 drawFFT_finish, with one reusable padded real buffer.
        # Keep large grids on the stock path and never return a scratch view.
        if size > 1024 or size % 2:
            profile.drawFFT_finish(image, kimage, size, False)
            return
        height, width = image.array.shape
        key = size, height
        eligible = (size in _LOCAL_SIZES and height <= size // 2 and not self._local_disabled
                    and threading.current_thread() is threading.main_thread())
        plan = self._local_plans.get(key) if eligible else None
        if plan is not None:
            wrapped = kimage._wrap(plan.bounds, True, False)
            image.array[:] = plan.inverse(width, wrapped.array)
        else:
            self._full_inverse(kimage, image, size, eligible)
        if reusable:
            self._fourier_workspace.append((size, kimage))

    def _full_inverse(self, kimage, image, size, check_plan):
        # Lease the buffer exclusively while native code may release the GIL.
        try:
            workspace = self._inverse_workspace.pop()
        except IndexError:
            workspace = None
        half = size // 2
        if workspace is None or workspace[0] != size:
            bounds = galsim.BoundsI(0, half, -half, half - 1)
            real = galsim.ImageD(galsim.BoundsI(-half, half + 1, -half, half - 1))
            workspace = size, bounds, real
        else:
            _, bounds, real = workspace
        wrapped = kimage._wrap(bounds, True, False)
        with convert_cpp_errors():
            galsim._galsim.irfft(wrapped._image, real._image, True, True)
        # The renderer always uses zero-centred integer stamp bounds.
        y, x = image.ymin + half, image.xmin + half
        height, width = image.array.shape
        image.array[:] = real.array[y:y + height, x:x + width]
        self._inverse_workspace.append(workspace)
        if check_plan:
            self._check_local_plan((size, height), wrapped, image)

    def _check_local_plan(self, key, wrapped, image):
        # Check each layout against the first real draw before reusing it.
        # A different FFTW rounding order disables the shortcut.
        from ._stamp_fft import _Plan, _FFTW
        size, height = key
        try:
            grid = galsim.ImageCD(bounds=wrapped.bounds)
            plan = _Plan(_FFTW(), size, height, grid, None)
            probe = plan.inverse(image.array.shape[1], wrapped.array)
            if probe.tobytes() == image.array.tobytes():
                plan.nbytes = grid.array.nbytes + plan.scale.nbytes
                self._local_plans[key] = plan
                return
        except (AttributeError, OSError, RuntimeError, ValueError, MemoryError):
            pass
        self._local_disabled = True
        self._local_plans.clear()

    def _draw(self, obj, observation, offset=(0., 0.)):
        if self.tables.threads and type(obj) is _CachedConvolution and not obj.table_checked:
            self.tables.prepare(obj.obj_list[0])
            obj.table_checked = True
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


def _init_worker(options, cache_mib, parallel=False, index_worker=False):
    global _renderer, _source
    from ._stamp_fft import worker_fft
    threads = thread_budget(_cpu_count(), band_worker=True) if parallel or index_worker else 0
    if index_worker and threads:
        threads = 1  # Use the native integral without competing for band CPUs.
    _renderer = CachedRenderer(cache_mib=cache_mib, table_threads=threads, **options)
    _renderer.stamp_fft = worker_fft(parallel)
    # Only the spatial type is needed by GalSimRenderer.render.
    _source = Sersic('unit', None)


def _draw_batch(geometry, requests, retain=True):
    # The unperturbed model serves all position shifts. Avoid copying large
    # one-use shape perturbations into that same Fourier cache.
    _renderer.retain_product = retain and len(requests) == 1
    return [_draw(m, geometry, shift) for m, shift in requests]


def _draw(morphology, geometry, shift):
    k, p = _renderer.kernels, _renderer.products
    kernel_hits, product_hits = k.hits, p.hits
    fft = _renderer.stamp_fft
    before = fft.draws if fft else 0
    stats = _renderer.tables.metrics
    profiles, failures = stats['sersic_table_profiles'], stats['sersic_table_fallbacks']
    image = _renderer.render(_source, morphology, geometry, shift)
    return (image, k.hits - kernel_hits, p.hits - product_hits, k.nbytes + p.nbytes,
            fft.draws - before if fft else 0, fft.peak_bytes if fft else 0,
            stats['sersic_table_profiles'] - profiles, stats['sersic_table_fallbacks'] - failures)


class _BandEvaluator(PreparedEvaluator):
    def __init__(self, model, workers):
        super().__init__(model)
        self.limit = min(workers, len(self.observations))
        self._split_columns = self.limit > 1 and _cpu_count() >= 2 * self.limit
        self.pools = {}
        self._index_pools = []
        self._index_startup = []
        self._index_disabled = False
        self.metrics.update(stamp_fft_draws=0, fft_threads_per_worker=0,
                            band_processes=0, index_processes=0, index_draws=0,
                            remote_draws=0, kernel_hits=0,
                            product_hits=0, derivative_batches=0, prefetched_draws=0,
                            peak_cache_bytes_per_worker=0, peak_fft_workspace_bytes_per_worker=0)
        self.metrics.update(self.renderer.tables.metrics)
        self.renderer.tables.metrics = self.metrics
        self._stamps = None
        self._warm_slots = set()
        directory = os.environ.get('CHROMORPH_STAMP_CACHE')
        if directory and self.limit > 1:
            from ._stamp_cache import StampCache
            self._stamps = StampCache(directory, self.metrics)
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

    def _split_indices(self, batches, indices):
        """Overlap GalSim's expensive new-index tables with fixed-index draws."""
        if (self.limit != 4 or len(self.observations) != 4 or len(indices) != 4
                or any(len(batches[i]) - len(keys) < 4 for i, keys in indices.items())):
            return {}
        if self._index_disabled:
            return {}
        if not self._index_pools:
            if not _can_split_indices():
                return {}
            # Start helpers alongside the first qualifying batch. Keep using
            # the original four workers until both initializers have finished.
            try:
                for _ in range(2):
                    pool = ProcessPoolExecutor(
                        1, mp_context=mp.get_context('spawn'), initializer=_init_worker,
                        initargs=(self.renderer.configuration, 160, False, True))
                    self._index_pools.append(pool)
                    self._index_startup.append(pool.submit(os.getpid))
            except (OSError, RuntimeError):
                self._stop_index_workers()
                self._index_disabled = True
            return {}
        if self._index_startup:
            if not all(job.done() for job in self._index_startup):
                return {}
            if any(job.exception() is not None for job in self._index_startup):
                self._stop_index_workers()
                self._index_disabled = True
                return {}
            self._index_startup.clear()
            self.metrics['index_processes'] += len(self._index_pools)
        return {i: {k: batches[i].pop(k) for k in keys} for i, keys in indices.items()}

    def _restore_stamps(self, batches):
        """Remove hits before starting any worker or index helper."""
        missing = {}
        for i, requests in list(batches.items()):
            for key, (m, shift) in list(requests.items()):
                token, image = self._stamps.lookup(self.observations[i], m, shift, self.renderer)
                if image is not None:
                    self._warm_slots.add(i % self.limit)
                    self._basis_cache[key] = image
                    del requests[key]
                elif token is not None:
                    missing[key] = token
            if not requests:
                del batches[i]
        return missing

    def _render_bands(self, batches, indices=None):
        missing = {}
        if self._stamps is not None:
            missing = self._restore_stamps(batches)
            if not batches:
                return
            if indices:
                indices = {i: [k for k in keys if k in batches[i]]
                           for i, keys in indices.items() if i in batches}
                indices = {i: keys for i, keys in indices.items() if keys}
        if indices:
            indices = self._split_indices(batches, indices)
        pending = []
        ready = []
        for i, requests in batches.items():
            obs = self.observations[i]
            # Keep data and QR states in the parent.
            geometry = SimpleNamespace(data=SimpleNamespace(shape=obs.data.shape),
                                       matrix=obs.matrix, offset=obs.offset,
                                       psf=obs.psf, pixel_scale=obs.pixel_scale)
            if indices and i in indices:
                # Pair bands deterministically. Both use the same new index and can
                # share its GalSim table, but each still renders its own PSF and WCS.
                group = indices[i]
                pool = self._index_pools[i % len(self._index_pools)]
                job = pool.submit(_draw_batch, geometry, list(group.values()), False)
                pending.append((group, job))
                self.metrics['index_draws'] += len(group)
            job = self._pool(i).submit(_draw_batch, geometry, list(requests.values()))
            pending.append((requests, job))
        for requests, job in pending:
            for key, result in zip(requests, job.result()):
                image, kernels, products, size, stamps, workspace, profiles, failures = result
                self.metrics['sersic_table_profiles'] += profiles
                self.metrics['sersic_table_fallbacks'] += failures
                image.setflags(write=False)
                self._basis_cache[key] = image
                self.metrics['render_calls'] += 1
                if key in missing:
                    ready.append((missing[key], image))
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

        if ready:
            self._stamps.store(ready)

    def prefetch_derivatives(self, trials):
        """Group independent finite differences by band before the ordered solves."""
        if not (self.pools or self._warm_slots) or not self._can_dispatch():
            return
        # Restrict temporary results to a small fraction of the image cache.
        budget = min(16 * 1024**2, self._basis_cache.max_bytes // 4)
        batches = {}
        indices = {}
        roots = self.registry.layout.roots
        self._plans()
        affected = {}
        for component in self.components:
            if type(component) is not Sersic:
                continue
            shape = {roots[n] for _, n in self._morphology_names[component.name]}
            for i, obs in enumerate(self.observations):
                if i % self.limit not in self.pools and i % self.limit not in self._warm_slots:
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
                if m['n'] >= 5 and name == roots[component.name+'.morphology.n']:
                    indices.setdefault(i, []).append(key)
        count = sum(map(len, batches.values()))
        if count > 1:
            before = self.metrics['remote_draws']
            self._render_bands(batches, indices)
            self.metrics['derivative_batches'] += 1
            self.metrics['prefetched_draws'] += self.metrics['remote_draws'] - before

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
        if ((len(batches) < 2 and not (self.pools or self._warm_slots))
                or required > self._basis_cache.max_bytes
                or not any(self.observations[i] is observation for i in batches)):
            return local(component, observation, values)
        self._render_bands(batches)
        return self._basis_cache[key]

    def _stop_index_workers(self):
        for pool in self._index_pools:
            pool.shutdown()
        self._index_pools.clear()
        self._index_startup.clear()

    def clear_caches(self):
        for pool in self.pools.values():
            pool.shutdown()
        self.pools.clear()
        self._warm_slots.clear()
        if self._stamps is not None:
            self._stamps.close()
        self._stop_index_workers()
        self._sizes.clear()
        if type(self.renderer) is CachedRenderer:
            self.renderer._local_plans.clear()
            self.renderer._fourier_workspace.clear()
            self.renderer._inverse_workspace.clear()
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
    threads = 0
    if mode == 'auto' and mp.parent_process() is None and not mp.current_process().daemon:
        threads = thread_budget(_cpu_count())
    scene.renderer = CachedRenderer(cache_mib=512 if limit == 1 else 128,
                                    table_threads=threads, **scene.renderer.configuration)
    from ._stamp_fft import checked_phase
    scene.renderer._phase = checked_phase()
    scene._evaluator = _BandEvaluator(scene, limit)
