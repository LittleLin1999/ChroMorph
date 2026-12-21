"""Differentiate the free block of a bounded, separable amplitude fit."""
import numpy as np
from .sed import FreeBandSED


def projected_jacobian(objective, vector):
    """Return None when a local, independent flux projection is unsafe."""
    e = objective.evaluator
    if (objective.workers is not None or objective.max_wall_seconds is not None
            or not objective.projection.names or len(e.bands) != len(e.observations)
            or any(type(c.sed) is not FreeBandSED for c in e.components)):
        return None
    e._plans()
    roots = objective.registry.layout.roots
    projected = set(objective.projection.names)
    fluxes = {f'{c.name}.flux.{b}' for c in e.components for b in e.bands}
    if not fluxes <= projected:
        return None
    moving = set(objective.names)
    for o in e.observations:
        _, _, cal, sky = e._observation_names[o.name]
        if roots[cal] in moving or roots[sky] in moving:
            return None

    base = objective.evaluate(vector, residual=True)
    if getattr(e, 'pools', None) or getattr(e, '_warm_slots', None):
        return None
    values = base.values
    # A bound can change the active block discontinuously. Leave all
    # one-sided decisions to the original bounded solver in that case.
    for name in projected:
        p = objective.registry.parameters[name]
        if not p.lower < values[name] < p.upper:
            return None
    points, steps = objective.difference_points(vector)
    trials = [objective.registry.unpack(point, objective.names) for point in points]
    columns = {n: i for i, n in enumerate(objective.names)}
    jac = np.zeros((len(base.residual), len(points)))
    row = 0
    for o in e.observations:
        fixed = e.gaussian_data(o)
        section = slice(row, row + len(fixed.included))
        row = section.stop
        residual = base.residual[section]
        raw = jac[section]
        dx, dy, cal, sky = e._observation_names[o.name]
        scale = np.exp(values[cal]) / o.ujy_per_rate
        design, rhs = [], []
        for c in e.components:
            name = f'{c.name}.flux.{o.band}'
            template = e.unit_template(c, o, values)
            column = e.whiten(o, template.ravel()[fixed.included])
            cross = np.zeros(len(points))
            affected = {roots[n] for _, n in e._morphology_names[c.name]}
            affected.update((roots[dx], roots[dy]))
            for j in sorted(columns[key] for key in affected & moving):
                trial = e.unit_template(c, o, trials[j])
                delta = (trial - template).ravel()[fixed.included]
                derivative = e.whiten(o, delta) / steps[j]
                raw[:, j] -= (scale * values[name]) * derivative
                cross[j] = derivative @ residual
            design.append(column)
            rhs.append(cross)
        if sky in projected:
            design.append(e.whiten(o, np.ones(len(residual))))
            rhs.append(np.zeros(len(points)))

        # For r = y - X a differentiate X.T r = 0. With X = Q R,
        # subtract Q (Q.T raw + R^-T dX.T r) from the fixed-amplitude
        # derivative. Flux columns use detector units, so the constant
        # calibration factor is absorbed into a, not into X.
        q, r = np.linalg.qr(np.column_stack(design), mode='reduced')
        if r.shape[0] != r.shape[1] or np.linalg.cond(r) > 1.e8:
            return None
        adjustment = q.T @ raw + np.linalg.solve(r.T, np.asarray(rhs))
        # Reject steps predicted to cross a bound even from the interior.
        change = np.linalg.solve(r, adjustment) * steps
        names = [f'{c.name}.flux.{o.band}' for c in e.components]
        if sky in projected:
            names.append(sky)
        for name, delta in zip(names, change):
            p = objective.registry.parameters[name]
            predicted = values[name] + delta / (1. if name == sky else scale)
            if np.any(predicted <= p.lower) or np.any(predicted >= p.upper):
                return None
        raw -= q @ adjustment
    if row < len(base.residual):
        for j, trial in enumerate(trials):
            jac[row:, j] = (objective.registry.prior_residuals(trial) - base.residual[row:]) / steps[j]
    return jac
