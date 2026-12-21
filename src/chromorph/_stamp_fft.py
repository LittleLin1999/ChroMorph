"""Exact central cutouts for GalSim 2.8.5 in local and worker renderers.

Use GalSim's linked double-precision FFTW. All frequencies participate in
the column transforms. The second (real) transforms are independent by row,
so only rows intersecting the observed stamp need to be transformed.
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import weakref

import galsim
import numpy as np


class _FFTW:
    def __init__(self):
        # Resolve the backend already loaded by GalSim, never a system substitute.
        lib = ct.CDLL(galsim._galsim.__file__)
        ptr, integer = ct.c_void_p, ct.c_int
        layout = [ptr, ptr, integer, integer]
        args = [integer, ct.POINTER(integer), integer] + layout * 2
        self.complex = lib.fftw_plan_many_dft
        self.complex.argtypes = args + [integer, ct.c_uint]
        self.complex.restype = ptr
        self.real = lib.fftw_plan_many_dft_c2r
        self.real.argtypes = args + [ct.c_uint]
        self.real.restype = ptr
        self.execute = lib.fftw_execute
        self.destroy = lib.fftw_destroy_plan
        for func in (self.execute, self.destroy):
            func.argtypes = [ptr]
            func.restype = None


_LOCAL_SIZES = (192, 256, 384, 512, 768, 1024)


class _Plan:
    """Transform a wrapped subimage in place, preserving its padded row stride."""
    def __init__(self, fftw, n, height, kimage, executor):
        if n not in _LOCAL_SIZES + (1536, 2048, 3072) or not 0 < height <= n // 2:
            raise ValueError('Unsupported stamp layout')
        self.fftw = fftw
        self.key = n, height
        self.kimage = kimage
        self.bounds = galsim.BoundsI(0, n // 2, -n // 2, n // 2 - 1)
        spectrum = kimage.subImage(self.bounds).array
        if (spectrum.dtype != np.complex128 or spectrum.shape != (n, n // 2 + 1)
                or spectrum.strides[1] != 16 or spectrum.strides[0] % 16
                or spectrum.strides[0] < (n + 2) * 8 or not spectrum.flags.writeable):
            raise RuntimeError('Unsupported FFTW storage')
        self.buffer = spectrum.view(np.float64)
        self.start = n // 2 - height // 2
        length = ct.c_int(n)
        width = n // 2 + 1
        stride = spectrum.strides[0] // 16
        region = self.buffer[self.start:].ctypes.data
        backward, estimate = 1, 64  # FFTW_BACKWARD, FFTW_ESTIMATE
        # Planning is serial. Each execution touches disjoint columns, even
        # when GalSim wrapped a wider Fourier image into this subimage.
        self.executor = executor
        self.columns = []
        mid = width // 2
        parts = ((0, width),) if executor is None else ((0, mid), (mid, width - mid))
        for first, count in parts:
            address = spectrum[:, first:].ctypes.data
            plan = fftw.complex(1, ct.byref(length), count,
                                address, None, stride, 1,
                                address, None, stride, 1, backward, estimate)
            if not plan:
                raise RuntimeError('FFTW column plan unavailable')
            self.columns.append(plan)
            weakref.finalize(self, fftw.destroy, plan)
        self.rows = fftw.real(1, ct.byref(length), height,
                              region, None, 1, stride,
                              region, None, 1, 2 * stride, estimate)
        if not self.rows:
            raise RuntimeError('FFTW row plan unavailable')
        weakref.finalize(self, fftw.destroy, self.rows)
        # GalSim centers both axes and applies normalization before the FFT.
        # Visit adjacent rows together instead of streaming over the whole
        # workspace twice with a stride of two rows. Preserve wrap padding.
        scale = np.full(n + 2, 1. / (n * n))
        scale[2::4] *= -1
        scale[3::4] *= -1
        self.scale = np.stack((scale, -scale))
        self.pairs = self.buffer.reshape(n // 2, 2, n + 2)
        if not np.shares_memory(self.pairs, self.buffer):
            raise RuntimeError('Expected an in-place FFT workspace')

    def inverse(self, width, source=None):
        n, height = self.key
        if self.executor is None:
            if source is None:
                self.pairs *= self.scale
            else:
                # Local plans own contiguous storage, independent of the
                # potentially wider grid used for Nyquist wrapping.
                np.multiply(source.view(np.float64).reshape(self.pairs.shape),
                            self.scale, out=self.pairs)
            self.fftw.execute(self.columns[0])
        else:
            # Both halves must be normalized before either column transform.
            lower = self.pairs[n // 4:]
            other = self.executor.submit(np.multiply, lower, self.scale, lower)
            try:
                self.pairs[:n // 4] *= self.scale
            finally:
                other.result()
            other = self.executor.submit(self.fftw.execute, self.columns[1])
            try:
                self.fftw.execute(self.columns[0])
            finally:
                other.result()
        self.fftw.execute(self.rows)
        x = n // 2 - width // 2
        y = self.start
        stamp = self.buffer[y:y+height, x:x+width].copy()
        stamp[1-y%2::2] *= -1
        return stamp


def _shift(phase, image, offset):
    # Generate both axes with GalSim itself to preserve phase conventions.
    # Keep the two short axis buffers with their private Fourier grid.
    # Always reset them before applying the current translation.
    b = image.bounds
    axes = getattr(image, '_chromorph_axes', None)
    if axes is None or axes[0] != b:
        x = galsim.ImageCD(bounds=galsim.BoundsI(b.xmin, b.xmax, 0, 0))
        y = galsim.ImageCD(bounds=galsim.BoundsI(0, 0, b.ymin, b.ymax))
        image._chromorph_axes = b, x, y
    else:
        _, x, y = axes
    for axis in (x, y):
        axis.array.fill(1.)
        galsim._galsim.ApplyKImagePhases(axis._image, image.scale, 0, offset.x, offset.y, 1.)
    phase.apply(image.array.view(float), x.array.view(float), y.array.view(float))


class StampFFT:
    """Private to one spawned worker. Keep at most one transform layout."""
    def __init__(self, fftw, phase, parallel=False):
        self.fftw = fftw
        self.phase = phase
        self.executor = ThreadPoolExecutor(max_workers=1) if parallel else None
        if self.executor is not None:
            weakref.finalize(self, self.executor.shutdown)
        self.layout = None
        self.plan = None
        self.disabled = False
        self.draws = 0
        self.peak_bytes = 0

    def draw(self, obj, shape, offset, reference):
        ny, nx = shape
        obj._prepareDraw()
        image = galsim.ImageD(nx, ny, scale=1.)
        pos = obj._adjust_offset(image.bounds, galsim.PositionD(*offset), None, True)
        image.setCenter(0, 0)
        profile = image.wcs.profileToImage(obj, offset=pos)
        # At unit scale and center (0, 0), GalSim 2.8.5 uses the rounded
        # size for the transform and maxk for any extra wrapping margins.
        # Cache only the layout. Contents are overwritten on every draw.
        size = image.good_fft_size(max(profile.getGoodImageSize(1.), nx, ny))
        size = max(size, profile.gsparams.minimum_fft_size)
        layout = (shape, size, profile.maxk, profile.gsparams)
        new_plan = self.plan is None or self.layout != layout
        if new_plan:
            self.plan = None
            kimage, n = profile.drawFFT_makeKImage(image)
            if (n != size or n not in (1024, 1536, 2048, 3072) or max(shape) > n // 4
                    or kimage.array.nbytes > 128 * 1024**2):
                del kimage
                return reference()
            try:
                self.plan = _Plan(self.fftw, n, ny, kimage, self.executor)
                self.layout = layout
                self.peak_bytes = max(self.peak_bytes, kimage.array.nbytes)
            except (RuntimeError, MemoryError):
                self.disabled = True
                del kimage
                return reference()
        else:
            kimage = self.plan.kimage
            kimage.setZero()
        obj._drawKImage(kimage)
        if pos.x or pos.y:
            _shift(self.phase, kimage, pos)
        # GalSim handles aliasing and Hermitian symmetry on the Nyquist edges.
        wrapped = kimage._wrap(self.plan.bounds, True, False)
        if wrapped.array.ctypes.data != self.plan.buffer.ctypes.data:
            # In-place plans are valid only for the buffer they were built on.
            self.disabled = True
            self.plan = None
            return reference()
        result = self.plan.inverse(nx)
        if new_plan:
            # Different FFTW builds can select different operation orders.
            expected = reference()
            if not np.array_equal(result, expected):
                self.disabled = True
                self.plan = None
                return expected
        self.draws += 1
        return result


def checked_phase():
    if galsim.__version__ != '2.8.5':
        return None
    try:
        from . import _phase
    except (ImportError, OSError, AttributeError):
        return None
    # Include a fractional phase even if the first science target is centered.
    probe = galsim.ImageCD(17, 33, xmin=0, ymin=-16, scale=0.013)
    probe.array[:] = np.random.default_rng(7).normal(size=(33, 34)).view(complex)
    expected = probe.copy()
    pos = galsim.PositionD(1.23, -2.74)
    galsim._galsim.ApplyKImagePhases(expected._image, probe.scale, 0, pos.x, pos.y, 1.)
    _shift(_phase, probe, pos)
    if not np.array_equal(probe.array, expected.array):
        return None
    return _phase


def worker_fft(parallel=False):
    phase = checked_phase()
    if phase is None:
        return None
    try:
        fftw = _FFTW()
    except (OSError, AttributeError):
        return None
    return StampFFT(fftw, phase, parallel)
