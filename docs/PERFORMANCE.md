# Likelihood paths and acceleration status

GalSim and direct FSPS photometry are the reference backends. The spatial,
spectral and amplitude layers have independent dependencies. Caches use exact
parameter states with explicit memory limits; parameter rounding is not used.
Each prepared physical component owns an isolated, lazily started FSPS process. Optional spectral
workers can request calculations from multiple independent processes together.

## Screening fits without plots

Use `chromorph fit model.yaml --output screening --no-plots` or
`result.write("screening", plots=False)` to skip the diagnostic and SED
figures. For scripts that call `write` without the keyword, set
`CHROMORPH_PLOTS=0` for that invocation. An explicit `plots=True` or
`plots=False` overrides the environment.

Fit settings, error estimation and checkpoints remain unchanged. The
output includes the numerical tables, both FITS files, JSON and a text
report with links to the data. The two PNGs, two PDFs, `sed_display.json`
and `sed_photometry.ecsv` are omitted. The main `photometry.ecsv` is
always produced. Use a fresh output directory because existing figures
are left untouched. To generate the full report from an in-memory fit,
call `result.write("report", configuration=config, plots=True)` while
the scene is open. This option controls individual fit reports only.

## Multi-band GalSim fits

To enable automatic scheduling, merge these keys into the existing fit settings.

```yaml
fitting:
  workers: 1
  spatial_execution: auto
```

The default `off` keeps the standard renderer. With `cache`, a single process
can reuse the Fourier PSF and unshifted convolution on GalSim 2.8.5. Other
GalSim versions use their standard convolution. With `auto`, small images
stay local and multiple eligible observations can share up to four persistent
band processes. Eligibility depends on the padded FFT grid (1024 to 3072 pixels),
so a small cutout with an extended light profile can still benefit. Launch
Python scripts under an `if __name__ == "__main__":` guard. Interactive
sessions without a main file fall back to local execution. Setting `workers`
above one selects optimizer-level parallelism and disables this acceleration.

Existing band workers can render several finite-difference templates in one
request per band. The parent still solves global amplitudes at each step in
the original order. Prefetching uses at most 16 MiB of image payload or a
quarter of the template cache, whichever is smaller. A fitting deadline
disables Jacobian prefetching. Inspect `scene.metrics` for `band_processes`,
`remote_draws`, `derivative_batches` and `prefetched_draws`.

A large four-observation fit can use two additional single-threaded helpers
for Sérsic index derivatives. GalSim can reuse the same expensive Fourier
table for a given index across a pair of bands. Each band still uses its own
PSF, coordinate transformation and grid. All finite-difference points and
linear solves are unchanged.

This path requires GalSim 2.8.5, at least 10 available CPUs and at least
4 GiB of available memory reported by the optional `psutil` package. Each
observation must have an index perturbation at n ≥ 5 and at least four
other eligible draws in the same batch. The first such batch runs on the
band processes while the helpers start. Missing resource information or
failed helper startup leaves the original schedule in place. Set
`CHROMORPH_INDEX_WORKERS=0` before fitting to keep the four-process limit.

Each helper can cache up to 160 MiB of PSF kernels, plus its FFT workspace
and process overhead. It skips caching one-use convolution products.
`scene.metrics['index_processes']` counts helpers activated for rendering.
`index_draws` counts their contribution to `remote_draws`. Both pools shut
down with the scene.

Keep the same `morphology.galsim.accuracy` for timing comparisons. The
default is `reference` for unversioned YAML and schemas 1 and 2, and
`balanced` for schema 3 and direct `GalSimRenderer()` construction.
The scheduler leaves the configured thresholds and the GalSim grid intact.
The saved `renderer_configuration` includes the effective thresholds.

### Parallel Sérsic tables

With the [optional macOS extension](SERSIC_TABLES.md), `auto` can compute
high-index Fourier tables in parallel. Set `CHROMORPH_SERSIC_THREADS=0` to
keep GalSim's serial tables and the existing FFT and band scheduling.

### Native rendering of small cutouts

With `auto`, compatible band workers accelerate pixel-integrated PSFs using
a C++ phase loop and the double-precision FFTW library already loaded by
GalSim 2.8.5. Running `python -m pip install -e .` with a C++ compiler builds
the optional extension. Reinstall after changing the C++ source. Without
the extension or the required FFTW symbols, workers use standard GalSim
draws with the existing template cache.

GalSim chooses the grid, generates the two phase vectors and wraps the
Nyquist edges. The inverse transform uses every frequency. After all
column transforms, only rows intersecting the stamp need a real transform.
Each worker transforms its GalSim Fourier buffer in place. The buffer is
cleared between draws. Changes to grid size, stamp shape, frequency limit
or GalSim settings trigger a new layout. This avoids a separate 72 MiB
FFTW buffer on a 3072-pixel grid. Only stamps whose longest side spans
at most a quarter of the grid qualify. The worker checks fractional
phases at startup and compares the first draw of each new plan with a
normal draw. Any numerical mismatch disables the native path in that worker.

Use `scene.metrics['stamp_fft_draws']` to count accepted native renders.
`peak_fft_workspace_bytes_per_worker` reports the largest shared transform
buffer including the extra margins for Nyquist wrapping. If the available
CPU count allows two threads per band worker, the worker splits the
independent column transforms between two threads. It waits for both
before transforming rows. `fft_threads_per_worker` reports 1 or 2 for
active native draws and 0 when the native path is idle.

The accelerated renderer also keeps up to 32 unshifted GalSim profiles.
Position and registration changes reuse the same profile. Shape, PSF,
pixel scale, coordinate matrix and renderer settings enter the cache key.
This cache also benefits small local fits. The first reference draw per
plan adds setup time. Compare timings with the same inputs, worker count,
cache state and accuracy settings.

### Repeating a fit with large FFTs

For repeated runs on the same machine, set `CHROMORPH_STAMP_CACHE` to a
private local directory and use `spatial_execution: auto` with one optimizer
worker. Leave it unset for the default in-memory behavior. The first run
pays for rendering and disk writes. Subsequent runs can avoid band processes
and FFTs for matching unit-flux cutouts. New starting points and changed
data can lead the optimizer to different shapes, reducing reuse. The solver,
residuals, noise model and uncertainty estimates still run on the current data.

Only cutouts eligible for band workers and at most 128 KiB each are stored.
Keys include the morphology, shifts, geometry, PSF pixels and metadata,
renderer settings and local software fingerprint. The parent checks each
stored image against its key and checksum. A mismatch causes a fresh draw.
Database errors disable reuse for the evaluator. Inspect `stamp_cache_hits`,
`stamp_cache_misses` and `stamp_cache_errors` in `scene.metrics` when enabled.
Only new worker draws count toward `remote_draws` and `prefetched_draws`.

The SQLite file `chromorph-stamps-v1.sqlite3` keeps the newest 2048 inserts
(up to 256 MiB of pixels plus database overhead and temporary journal space).
It contains rendered model templates. Use a trusted, local directory.
Closing the scene or calling `clear_caches()` releases the connection and
leaves the file available for later fits. To start fresh, choose a new
directory or remove the file after all users have closed their scenes.

## Full and compressed Gaussian likelihoods

`FullPixelLikelihood` renders the complete scene at each evaluation and reuses
only parameter-independent PSF/data preparation. It requires neither a spatial
template cache nor a Gram matrix. Any number of components can change at once.

`scene.loglikelihood(values, mode="auto")` uses the full pixel path when the
spatial state changes. Flux/SED-only changes reuse fixed residual anchors; QR statistics are used only when already available or explicitly amortized.
Explicit `full` and `compressed` modes remain available for numerical checks
and workload-specific benchmarking.

Compression is exact for fixed Gaussian covariance and preserves likelihood
normalization. QR factors evaluate the quadratic stably. Incremental updates
retain unchanged spatial columns and Gram entries when beneficial; proposals
changing many components rebuild the factorization. Model-dependent variance
requires a different likelihood. No large covariance inverse is formed.

SciPy variable projection solves eligible linear amplitudes with constrained
whitened least squares. TRF retains full pixel residuals for morphology steps;
L-BFGS-B uses the compressed scalar objective. Statistical priors can prevent
an amplitude from being eligible for projection. Full-parameter optimization
is retained. Bayesian evidence never uses this profiled objective.

## Stellar templates

`BandFluxLibrary` stores filter-integrated reference spectra, including dust
and configured nebular emission before filter integration. `SSPBandLibrary`
can obtain the native FSPS full-age grid and integrate its interpolation rule
in linear time to form a constant-SFR population per unit formed mass.

`PrecomputedFSPSSED` requires matching observational context and configuration.
Without a passed accuracy gate it falls back to direct reference calculations,
or raises when configured to do so. `experimental=True` is an explicit opt-in.
Photometric agreement alone does not enable production inference: validation
must also quantify image-level errors over the intended parameter domain.

## Experimental differentiable backends

`chromorph.backends.jax_spatial.JAXRenderer` implements batched FFT convolution
with precomputed empirical-PSF transforms and float64 arithmetic. It requires
explicit experimental opt-in. Compact, centrally concentrated high-index
profiles failed reference accuracy tests; this renderer is not approved for
general production inference. No GPU speed improvement is claimed.

`chromorph.backends.dsps.DSPSBackend` consumes the same FSPS SSP band library.
DSPS age weighting and a differentiable analytic SSP integral are separate
options, with separate accuracy requirements. Stored line luminosities are
not assumed to reproduce the full FSPS nebular model. General DSPS equivalence
has not been established across the required physical parameter domain.

`chromorph.backends.numpyro.NumPyroNUTSSampler` is an experimental adapter. It
refuses sampling until its likelihood/gradient gate passes against a reference
scene. End-to-end NUTS performance, recovery and posterior coverage have not
been validated for the general model. NUTS does not estimate evidence.
These modules import optional dependencies only when explicitly selected;
the minimal CPU/free-band installation does not require them.

## Reproducible CPU benchmarks

```sh
python -m chromorph.benchmarks --output /tmp/chromorph-benchmarks.json \
  --stamps 64 128 256 --filters 2 4 6 --clumps 1 2 4 --repeats 3
```

The primary workload changes every component's morphology simultaneously.
Additional cases isolate one-component geometry and band-amplitude changes.
Results include initialization, update timings, actual rendering counts,
likelihood equivalence, process peak memory and optional MAP recovery through
`--map-nfev`. Process peak memory is a high-water mark. Warm-cache likelihood
speedups are not end-to-end posterior-inference speedups. Sampler convergence,
effective samples per resource cost and model-mismatch validation require
separate experiments before selecting a production acceleration backend.


## CPU refactor measurements (Erebus, 2026-11-06)

Baseline d67018c; behavior-preserving structural checkpoint f2ee144. Process
CPU affinity exposes 48 CPUs; no NVIDIA device was detected. NumPy/BLAS/OpenMP
threads were fixed to one. `scripts/benchmark_cpu_execution.py` runs each
strategy in a fresh process, records versions, initialization, process wall
and CPU time, peak RSS, actual rendering calls and QR updates. Its mixed
trace deliberately includes revisits; warmed mixed timing is not a prediction
of a production sampler's total cost.

Initial bounded measurement, four calls changing every morphology parameter
(including fresh continuous n), four clumps, four filters, 64 square pixels:

| Strategy | Four global changes (s) | Complete scripted workload (s) | CPU-hours | Peak RSS (MiB) |
|---|---:|---:|---:|---:|
| Independent full reference | 0.285 | 2.213 | 0.000614 | 148.5 |
| Component policy | 0.290 | 1.435 | 0.000398 | 155.3 |
| Aggregate extended rendering | 0.354 | 2.314 | 0.000643 | 149.9 |
| Compressed / incremental | 0.299 | 1.445 | 0.000401 | 159.6 |

These short workloads include imports/preparation and are subject to timing
variation. Global shape changes still require real rendering; cache/compression
is not assumed to save it. The component and compressed scores differed from
the reference by at most 1.46e-11; aggregate rearrangement reached 0.00374 in
absolute log likelihood across the measured cases, below the adopted 0.01
pilot gate. This does not prove accuracy everywhere in a scientific prior.

For the 64-pixel, two-filter, one-clump three-step optimization, 1/2/4 workers
took 0.98/3.74/6.19 s including setup, with 0.000273/0.001169/0.002050 CPU-hours.
All three returned the same objective to numerical precision. Worker startup
outweighed derivative parallelism. These are bounded steps, not convergence.
Peak child memory is not a simultaneous whole-machine memory measurement.

Fixed-noise reuse reduced a repeated dense-covariance test from 20 Cholesky
factorizations to one (five residual / pixel-score / projection cycles).
The preparation test took 0.00872 s before and 0.00395 s after. Synthetic
reference arrays, fluxes and normalized likelihoods were unchanged bitwise.

Recommended measured defaults: GalSim component rendering, lazy compression,
one derivative worker, controlled inner threads. Keep aggregate and explicit
compression available for matched workload pilots. A compression threshold
must include extra column rendering, whitening and QR build cost:
`build_cost + N_fast * compressed_cost < N_fast * direct_cost`.
No one global threshold is selected from these tiny benchmarks.

Aggregate Sum/Convolve combines transformed extended profiles before drawing.
Native shifted empirical point responses are drawn separately: including them
in the combined FFT failed the initial subpixel comparison. Out-of-field
extended centers and unsupported FFT sizes fall back to component rendering.
No pixel response is applied twice, and no cropped profile is renormalized.
PSF, component, whitened-column and QR caches are bounded. GalSim C++ resource
sizes are only estimated by the cache; resident memory is reported separately.

The broad high-n nested-sampling pilot exceeded its initialization wall budget
and was stopped with its files preserved. Native sampler/derived-column smoke
checks use a separately declared compact synthetic prior. They do not change
real-target priors or establish posterior/evidence convergence. No overall
scientific-inference speedup or converged ESS/s is claimed from short pilots.
A radial Fourier approximation is deferred: the exact CPU path is retained,
and no approximation has passed the required likelihood/recovery gates.

Reproduce the bounded CPU workload with:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python scripts/benchmark_cpu_execution.py --output execution.json --repeats 4 --optimization
python scripts/validate_execution_sampling.py --output pilot --max-dead 40
```

The second command needs the public compiled PolyChord installation and should
be wrapped with scripts/run_with_env.py where that environment is configured.
JAX, DSPS and NUTS remain experimental and gated; this refactor adds no GPU
infrastructure and makes no CPU/GPU inference comparison claim.


The bounded native compact sampling check favored the independent full path
(7.71 s) over the component policy (9.44 s); aggregate with two MPI ranks took
10.09 s. ESS=1 prevents any useful posterior-efficiency comparison. Use full
pixel evaluation as an explicit candidate when global shapes dominate; use the
component policy for partial changes/revisits. The production sampling default
cannot be selected from these unconverged smoke checks alone. They demonstrate
why cache-hit throughput is insufficient for inference-backend selection.


## Experimental posterior-efficiency work

See [SAMPLING_EFFICIENCY.md](SAMPLING_EFFICIENCY.md) for the exact shared target,
transactional updates, blocked kernels, pocoMC comparison, reliability gates,
measured synthetic CPU gain and explicit J1042 limitations. No production
sampler or approximate Fourier likelihood is selected by this work.
