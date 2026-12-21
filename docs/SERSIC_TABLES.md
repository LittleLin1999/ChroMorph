# Optional parallel Sérsic tables on macOS

For fits that repeatedly change the Sérsic index, ChroMorph can run
independent Hankel integrals concurrently. The extension preserves GalSim's
frequency sequence, integration tolerances, stopping rule, spline construction
and ordered sums. It also splits large sheared Fourier images across
two tasks when the default log-frequency spacing permits read-only spline
lookup. Each task retains the original order of coordinate additions.
The last integration batch can include unused samples.
The cache uses the original, continuous Sérsic index.

The native integrator calls the Sérsic radial function directly. Each
thread owns the adaptive integrator for Bessel order zero. At build time
the extension takes the natural spline solver and interpolation expression
from the pinned GalSim source. Its private table checks uniform spacing and
uses GalSim's endpoint checks, division and index rounding. Nonpositive
table spacing or k-value accuracy would prevent a valid frequency grid.
The accelerated renderer raises an error before entering either integration
loop for these settings.

## When it runs

Select `fitting.spatial_execution: auto` and `fitting.workers: 1`.
Untruncated GalSim profiles across the supported range 0.3 ≤ n ≤ 6.2
are eligible. For n < 0.75, short tables use the native serial integrator
to avoid the overhead of dispatching small batches. With four or
more CPUs, the local renderer uses up to eight parallel tasks. Band workers
with split FFTs use up to two. Each index helper uses the native integral and
spline on a single thread, without speculative samples or row splitting.
The renderer and optional local shape derivatives use the same process-local
table cache for identical indices and GSParams. Eviction or separate processes
can still cause a rebuild. Older extensions without low-index support retain
their original cutoff of 3.5 until rebuilt.

Nested fitting processes, `off` and `cache` retain standard GalSim tables.

Set `CHROMORPH_SERSIC_THREADS` before creating the scene to cap the number
of concurrent integrals per process. A value of 0 or 1 disables this
optimization. The setting leaves band scheduling and FFTs unchanged.
A single fit can finish faster while using more CPU time. For several
simultaneous targets, start with a lower cap and measure the whole batch.

Inspect `scene.metrics['sersic_table_profiles']` for the number of profiles
using the native path, including those reusing tables. This counts profiles,
not distinct indices. `sersic_table_fallbacks` counts failed probes or builds
that disabled the feature in a renderer. Both include band-worker activity.

## Building

The optional extension shares C++ types with the GalSim 2.8.5 macOS 14
arm64 CPython 3.11 wheel. It requires Apple's Clang and libdispatch.
The runtime checks the GalSim binary fingerprint before loading the module.
For each thread count, GSParams and index range it checks stepK, maxK and four Fourier
grids against GalSim. A missing extension, incompatible binary, failed
probe or native calculation error leaves the original GalSim profile in use.
The extension only acts on profiles owned by ChroMorph's cached renderer.

Ordinary builds need no additional downloads or compiler for this feature.
To enable it, start in a clean checkout with the matching Python environment,
GalSim wheel, setuptools, wheel and build installed. The following commands
use pinned distribution archives. The build checks their SHA-256 hashes
before extracting sources into the temporary build tree. It leaves the
installed GalSim and pybind11 packages unchanged.

```sh
export CHROMORPH_SERSIC_ARCHIVES="$(mktemp -d)"
curl -fsSL https://files.pythonhosted.org/packages/94/41/358f965c0512531be47c49afe7bdc1ad264b95cf5b9dacb306cad3da82b0/galsim-2.8.5.tar.gz -o "$CHROMORPH_SERSIC_ARCHIVES/galsim-2.8.5.tar.gz"
python -m pip download --only-binary=:all: --no-deps -d "$CHROMORPH_SERSIC_ARCHIVES" pybind11==3.0.1
python -m pip install --no-build-isolation --no-deps -e .
python -m pytest -q tests/test_sersic_tables.py
```

To build a wheel with the same inputs use
`python -m build --no-isolation --wheel`. In an offline build, point
`CHROMORPH_SERSIC_ARCHIVES` at an existing directory containing both
archives. Without this variable a fresh build omits the extension.
See `src/chromorph/SERSIC_LICENSES.txt` for the upstream notices.
