"""Checked, process-local parallel quadrature for untruncated GalSim profiles."""
from functools import lru_cache
import hashlib
from importlib.util import find_spec
import os
from pathlib import Path
import platform
import sys

import galsim
import numpy as np


# The extension shares private C++ types with this specific upstream wheel.
# Check before loading it, even if another build reports the same version.
_GALSIM_SHA256 = "41bb2fc2edd6fd6958d0bcf04f25589685ae1dc577e0c59acb53b62f477a8841"


def thread_budget(cpus, *, band_worker=False):
    if cpus < 4:
        return 0
    limit = min(cpus, 2 if band_worker else 8)
    try:
        limit = min(limit, int(os.environ.get("CHROMORPH_SERSIC_THREADS", limit)))
    except ValueError:
        return 0
    return limit if limit >= 2 else 0


@lru_cache(maxsize=1)
def _extension():
    if (sys.platform != "darwin" or sys.version_info[:2] != (3, 11)
            or platform.machine() != "arm64" or galsim.__version__ != "2.8.5"
            or find_spec("chromorph._sersic_tables") is None):
        return None
    binary = Path(galsim._galsim.__file__)
    if hashlib.sha256(binary.read_bytes()).hexdigest() != _GALSIM_SHA256:
        return None
    from . import _sersic_tables
    return _sersic_tables


def _build(module, source, threads):
    return module.profile(source.n, source.scale_radius, source.flux,
                          source.gsparams._gsp, threads)


@lru_cache(maxsize=8)
def _checked(threads, params):
    module = _extension()
    if module is None:
        return None
    # Exercise both the stopping criterion and interpolation on this build.
    ref = galsim.Sersic(n=3.5, half_light_radius=1.3, gsparams=params)
    test = galsim.Sersic(n=3.5, half_light_radius=1.3, gsparams=params)
    test._sbp = _build(module, test, threads)
    if test.maxk != ref.maxk or test.stepk != ref.stepk:
        return None
    for scale in (.002, 1., ref.maxk):
        options = dict(nx=13, ny=17, scale=scale)
        a = ref.drawKImage(**options).array
        b = test.drawKImage(**options).array
        if not np.isfinite(a).all() or a.tobytes() != b.tobytes():
            return None
    return module


class ParallelTables:
    def __init__(self, threads):
        self.threads = threads
        self.metrics = dict(sersic_table_profiles=0, sersic_table_fallbacks=0)

    def prepare(self, source):
        # The renderer owns this unshifted profile. Delay the expensive table
        # until an actual draw, since the parent only sizes remote FFTs.
        profile = getattr(source, "original", source)
        if type(profile) is not galsim.Sersic or profile.n < 3.5 or profile.trunc:
            return
        try:
            module = _checked(self.threads, profile.gsparams)
            if module is not None:
                profile._sbp = _build(module, profile, self.threads)
                self.metrics["sersic_table_profiles"] += 1
                return
        except (ImportError, OSError, AttributeError, RuntimeError, ValueError, TypeError,
                ArithmeticError, MemoryError):
            # No profile is published until the complete table is available.
            pass
        self.threads = 0
        self.metrics["sersic_table_fallbacks"] += 1
