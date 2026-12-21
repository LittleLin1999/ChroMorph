"""Local Fourier derivatives on the current GalSim sampling grid."""
import numpy as np
import galsim
from ._sersic import _extension
from ._stamp_fft import _shift


def shape_columns(renderer, m, obs, shift):
    if (not obs.psf.pixel_integrated or renderer._phase is None or not renderer.kernels.max_bytes
            or renderer.gsparams.table_spacing != 1 or max(obs.data.shape) > 768):
        return None
    module = _extension()
    if not hasattr(module, 'shape'):
        return None
    obj = renderer._convolved(m, obs)
    obj._prepareDraw()
    ny, nx = obs.data.shape
    image = galsim.ImageD(nx, ny, xmin=-(nx//2), ymin=-(ny//2), scale=1.)
    offset = renderer._position(m, obs, shift)
    pos = obj._adjust_offset(image.bounds, galsim.PositionD(*offset), None, True)
    profile = image.wcs.profileToImage(obj, offset=pos)
    if max(profile.getGoodImageSize(1.), profile.gsparams.minimum_fft_size) > 768:
        return None
    kimage, size = profile.drawFFT_makeKImage(image)
    if kimage.array.nbytes > 8*1024**2:
        return None
    source, psf = obj.obj_list
    grid = (obj.cache_keys[1], kimage.bounds, kimage.scale, kimage.dtype)
    kernel = obj.kernels.get(grid)
    if kernel is None:
        psf._drawKImage(kimage)
    else:
        kimage.array[:] = kernel
    if pos.x or pos.y:
        _shift(renderer._phase, kimage, pos)
    s = getattr(source, 'original', source)
    if type(s) is not galsim.Sersic or s.trunc:
        return None
    try:
        batch = module.shape(m['n'], s.scale_radius, m['re'], m['q'], m['pa'],
                             s.gsparams._gsp, obs.matrix, kimage.scale, kimage.bounds.ymin, kimage.array)
    except (RuntimeError, ValueError, TypeError, ArithmeticError, MemoryError):
        return None
    result = {}
    for name, array in zip(('re','q','pa'), batch):
        kimage.array[:] = array
        profile.drawFFT_finish(image, kimage, size, False)
        result[name] = image.array.copy()
    return result if all(np.isfinite(a).all() for a in result.values()) else None


def eligible_columns(e, c, obs, values, columns):
    from .acceleration import CachedRenderer
    from .spatial import Sersic
    if type(c) is not Sersic or type(e.renderer) is not CachedRenderer:
        return {}
    names = {k: c.name+'.morphology.'+k for k in ('re', 'q', 'pa')}
    if any(n not in columns or len(e.registry.layout.groups[n]) != 1 for n in names.values()):
        return {}
    grads = shape_columns(e.renderer, e.morphology(c, values), obs, e.registration(obs, values))
    return {columns[n]: grads[k] for k, n in names.items()} if grads else {}
