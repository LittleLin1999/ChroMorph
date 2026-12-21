# Optional projected Jacobian

Use `scene.fit(jacobian="projected")` or set `fitting.jacobian` to
`projected` for a TRF fit. The default remains `dependency`.
Compare both methods with the same starting points before using the
faster mode for inference. Derivatives can change iteration counts,
the selected local minimum and the reported uncertainties.

This option targets local fits with one observation per band, fixed
calibration and independently projected FreeBandSED fluxes. A fixed or
projected background, tied centroids, masks, fixed Gaussian whitening
and varying registration are supported. The method keeps the existing
finite differences for spatial templates and prior residuals. It uses QR
to differentiate the linear least-squares solution at the current point,
including the residual-dependent term. It therefore avoids a full bounded
linear solve at every perturbed point. It still renders changed templates.
Covariance estimation uses the usual separate full-parameter differences.

The original Jacobian is used for unsupported layouts, active amplitude
bounds, predicted bound crossings, poorly conditioned designs, explicit
derivative workers, active band pools and wall-time budgets. A predicted
crossing is a first-order check, not a guarantee of a constant active set.
See `result.performance["jacobian"]` for `projected_jacobians` and
`projection_fallbacks`. Missing counters mean zero. A fallback can incur
extra work and does not necessarily reproduce a full default run after
earlier projected steps. L-BFGS-B does not use this Jacobian.
