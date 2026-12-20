"""Optional, local reuse of the small real cutouts produced by band workers."""
from functools import lru_cache
import hashlib
from importlib.util import find_spec
import os
from pathlib import Path
import platform
import sqlite3
import sys

import galsim
import numpy as np


_MAX_STAMPS = 2048
_MAX_BYTES = 128 * 1024


@lru_cache(maxsize=1)
def _build_id():
    # Local cache only. Invalidate across renderer edits and native rebuilds,
    # including editable installations where version strings do not change.
    digest = hashlib.sha256(repr((sys.version, platform.system(), platform.release(),
                                  platform.machine(), np.__version__, galsim.__version__,
                                  sys.byteorder)).encode())
    for name in ('galsim._galsim', 'chromorph.rendering', 'chromorph.acceleration',
                 'chromorph._stamp_cache', 'chromorph.execution', 'chromorph.observations',
                 'chromorph._stamp_fft', 'chromorph._sersic', 'chromorph._phase',
                 'chromorph._sersic_tables'):
        spec = find_spec(name)
        digest.update(name.encode())
        if spec is not None:
            with open(spec.origin, 'rb') as stream:
                for block in iter(lambda: stream.read(1024**2), b''):
                    digest.update(block)
    return digest.digest()


def _key(obs, morphology, shift, renderer):
    psf = obs.psf
    # The process-local PSF identity is unsuitable here. Include the actual
    # samples, as well as the declared center and detector response.
    digest = hashlib.sha256(_build_id())
    fields = sorted(morphology)
    meta = (renderer.cache_token(), fields, obs.data.shape, psf.image.shape,
            psf.image.dtype.str, psf.pixel_integrated, os.getenv('CHROMORPH_SERSIC_THREADS'))
    digest.update(repr(meta).encode())
    # Do not depend on NumPy printing precision or round finite differences.
    for value in [*(morphology[k] for k in fields), shift, obs.matrix, obs.offset,
                  obs.pixel_scale, psf.center, psf.pixel_scale]:
        array = np.asarray(value)
        digest.update(repr((type(value).__name__, array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes())
    digest.update(psf.image.tobytes())
    return digest.digest()


class StampCache:
    """Bounded FIFO store. A failed read or write only disables reuse."""
    def __init__(self, directory, metrics):
        self.directory = directory
        self.metrics = metrics
        metrics.update(stamp_cache_hits=0, stamp_cache_misses=0, stamp_cache_errors=0)
        self.db = None
        self.disabled = False

    def _connect(self):
        root = Path(self.directory).expanduser()
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.db = sqlite3.connect(root / 'chromorph-stamps-v1.sqlite3', timeout=.1)
        self.db.execute('PRAGMA synchronous=NORMAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS stamps '
                        '(key BLOB PRIMARY KEY, checksum BLOB, pixels BLOB)')

    def lookup(self, obs, morphology, shift, renderer):
        size = obs.data.size * 8
        if self.disabled or size > _MAX_BYTES:
            return None, None
        try:
            if self.db is None:
                self._connect()
            key = _key(obs, morphology, shift, renderer)
            row = self.db.execute('SELECT checksum, pixels FROM stamps WHERE key=? '
                                  "AND typeof(pixels)='blob' AND length(pixels)=?", (key, size)).fetchone()
            if row is not None:
                checksum, pixels = row
                if hashlib.sha256(key + pixels).digest() == checksum:
                    image = np.frombuffer(pixels, dtype=np.float64).reshape(obs.data.shape)
                    self.metrics['stamp_cache_hits'] += 1
                    return key, image
                self.metrics['stamp_cache_errors'] += 1
            self.metrics['stamp_cache_misses'] += 1
            return key, None
        except (OSError, sqlite3.Error, ValueError, ImportError, RuntimeError):
            self._disable()
            return None, None

    def store(self, entries):
        if self.disabled or not entries:
            return
        try:
            with self.db:
                for key, image in entries:
                    pixels = image.tobytes()
                    checksum = hashlib.sha256(key + pixels).digest()
                    self.db.execute('INSERT OR REPLACE INTO stamps VALUES (?, ?, ?)',
                                    (key, checksum, pixels))
                self.db.execute('DELETE FROM stamps WHERE rowid <= (SELECT rowid FROM '
                                'stamps ORDER BY rowid DESC LIMIT 1 OFFSET ?)', (_MAX_STAMPS,))
        except sqlite3.Error:
            self._disable()

    def _disable(self):
        self.metrics['stamp_cache_errors'] += 1
        self.disabled = True
        self.close()

    def close(self):
        if self.db is not None:
            try:
                self.db.close()
            except sqlite3.Error:
                self.metrics['stamp_cache_errors'] += 1
            self.db = None
