"""Exact central cutouts for GalSim 2.8.5 in single-threaded band workers.

Use GalSim's linked double-precision FFTW. All frequencies participate in
the column transforms. The second (real) transforms are independent by row,
so only rows intersecting the observed stamp need to be transformed.
"""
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


class _Plan:
    """A pair of in-place plans bound to one owned, padded real workspace."""
    def __init__(self, fftw, n, height):
        if n not in (1024, 1536, 2048, 3072) or not 0 < height <= n // 4:
            raise ValueError('Unsupported stamp layout')
        self.fftw = fftw
        self.buffer = np.empty((n, n + 2), dtype=np.float64)
        self.key = n, height
        self.start = n // 2 - height // 2
        length = ct.c_int(n)
        width = n // 2 + 1
        address = self.buffer.ctypes.data
        region = self.buffer[self.start:].ctypes.data
        backward, estimate = 1, 64  # FFTW_BACKWARD, FFTW_ESTIMATE
        self.columns = fftw.complex(1, ct.byref(length), width,
                                    address, None, width, 1,
                                    address, None, width, 1, backward, estimate)
        if not self.columns:
            raise RuntimeError('FFTW column plan unavailable')
        weakref.finalize(self, fftw.destroy, self.columns)
        self.rows = fftw.real(1, ct.byref(length), height,
                              region, None, 1, width,
                              region, None, 1, n + 2, estimate)
        if not self.rows:
            raise RuntimeError('FFTW row plan unavailable')
        weakref.finalize(self, fftw.destroy, self.rows)
        # GalSim centers both axes and applies normalization before the FFT.
        self.scale = np.full(n + 2, 1. / (n * n))
        self.scale[2::4] *= -1
        self.scale[3::4] *= -1

    def inverse(self, spectrum, width):
        n, height = self.key
        if spectrum.shape != (n, n // 2 + 1) or spectrum.dtype != np.complex128:
            raise ValueError('Unexpected wrapped spectrum')
        source = spectrum.view(np.float64)
        np.multiply(source[::2], self.scale, out=self.buffer[::2])
        np.multiply(source[1::2], -self.scale, out=self.buffer[1::2])
        self.fftw.execute(self.columns)
        self.fftw.execute(self.rows)
        x = n // 2 - width // 2
        y = self.start
        stamp = self.buffer[y:y+height, x:x+width].copy()
        stamp[1-y%2::2] *= -1
        return stamp


def _shift(phase, image, offset):
    # Generate both axes with GalSim itself to preserve phase conventions.
    b = image.bounds
    x = galsim.ImageCD(bounds=galsim.BoundsI(b.xmin, b.xmax, 0, 0), init_value=1.)
    y = galsim.ImageCD(bounds=galsim.BoundsI(0, 0, b.ymin, b.ymax), init_value=1.)
    for axis in (x, y):
        galsim._galsim.ApplyKImagePhases(axis._image, image.scale, 0, offset.x, offset.y, 1.)
    phase.apply(image.array.view(float), x.array.view(float), y.array.view(float))


class StampFFT:
    """Private to one spawned worker. Keep at most one transform layout."""
    def __init__(self, fftw, phase):
        self.fftw = fftw
        self.phase = phase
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
        kimage, n = profile.drawFFT_makeKImage(image)
        if n not in (1024, 1536, 2048, 3072) or max(shape) > n // 4:
            del kimage
            return reference()
        new_plan = self.plan is None or self.plan.key != (n, ny)
        if new_plan:
            self.plan = None
            try:
                self.plan = _Plan(self.fftw, n, ny)
                self.peak_bytes = max(self.peak_bytes, self.plan.buffer.nbytes)
            except (RuntimeError, MemoryError):
                self.disabled = True
                del kimage
                return reference()
        obj._drawKImage(kimage)
        if pos.x or pos.y:
            _shift(self.phase, kimage, pos)
        # GalSim handles aliasing and Hermitian symmetry on the Nyquist edges.
        bounds = galsim.BoundsI(0, n // 2, -n // 2, n // 2 - 1)
        wrapped = kimage._wrap(bounds, True, False)
        result = self.plan.inverse(wrapped.array, nx)
        if new_plan:
            del kimage, wrapped
            # Different FFTW builds can select different operation orders.
            expected = reference()
            if not np.array_equal(result, expected):
                self.disabled = True
                self.plan = None
                return expected
        self.draws += 1
        return result


def worker_fft():
    if galsim.__version__ != '2.8.5':
        return None
    try:
        from . import _phase
        fftw = _FFTW()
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
    return StampFFT(fftw, _phase)
