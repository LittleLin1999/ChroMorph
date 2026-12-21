# Optional projected Jacobian

Use `scene.fit(jacobian="projected")` or set `fitting.jacobian` to
`projected` for a TRF fit. The default remains `dependency`.
Compare both methods with the same starting points before using the
faster mode for inference. Derivatives can change iteration counts,
the selected local minimum and the reported uncertainties.

This option targets fits with one observation per band, fixed
calibration and independently projected FreeBandSED fluxes. A fixed or
projected background, tied centroids, masks, fixed Gaussian whitening
and varying registration are supported. The method keeps the existing
finite differences for spatial templates and prior residuals. It uses QR
to differentiate the linear least-squares solution at the current point,
including the residual-dependent term. It therefore avoids a full bounded
linear solve at every perturbed point. It still renders changed templates.
Covariance estimation uses the usual separate full-parameter differences.

When a flux or background is at a bound, the first Jacobian at each
start uses the original bounded solves. So does any change in the set of
active bounds. While that set stays fixed, only the interior amplitudes
enter the QR solve. A bound amplitude still contributes to the spatial
derivative at its fixed value. The method checks the sign of each active
constraint multiplier at the base point and at the predicted difference
steps. A weak multiplier or predicted bound crossing triggers a full
bounded Jacobian. These first-order checks cannot guarantee an unchanged
active set or convergence to the same minimum.

Parallel band rendering uses the existing derivative prefetch batches.
Each start with an active band pool or warm disk cache uses the original
first Jacobian. Explicit optimizer derivative workers, a wall-time budget,
unsupported layouts or a poorly conditioned free block still fall back.

See `result.performance["jacobian"]` for `projected_jacobians` and
`projection_fallbacks`. Missing counters mean zero. A fallback can incur
extra work and does not necessarily reproduce a full default run after
earlier projected steps. L-BFGS-B does not use this Jacobian.

## Experimental shape derivatives

Use `scene.fit(jacobian="shape")` with a scene configured for `cache` or
`auto` spatial execution. This extends `projected` for local Sérsic fits
on the [pinned native backend](SERSIC_TABLES.md). Rebuild the optional
extension after updating. Check `result.performance["jacobian"]` for
`shape_batches` (one triple per eligible component and observation).
A missing counter means that no native triples were computed.

The native kernel differentiates the radial Fourier profile on the current
GalSim grid and applies the chain rule for semimajor half-light radius,
axis ratio and position angle in degrees. It includes the shift and the
PSF before GalSim folds the spectrum and performs each inverse FFT. It does
not differentiate discrete changes of FFT size or the approximation
switches of the radial table. The index and centroids use the usual spatial
differences. The uncertainty calculation is unchanged.

All three shape parameters must vary independently. Tied or fixed triples,
nonintegrated PSFs, active band pools, large grids, nonstandard table
spacing, missing native support or old extension builds use the projected
path. The existing projection safeguards still apply. The native path
is most useful for repeated fits with a fixed index. Varying the index can
require an additional integral table and the optimizer may take more
steps. Compare fit times, solutions and uncertainties on your own data.
