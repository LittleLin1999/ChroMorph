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
    values = base.values
    active = {}
    for name in projected:
        p = objective.registry.parameters[name]
        if values[name] <= p.lower or values[name] >= p.upper:
            active[name] = 1 if values[name] <= p.lower else -1
    previous = objective.previous_bounds
    objective.previous_bounds = active
    parallel = getattr(e, 'pools', None) or getattr(e, '_warm_slots', None)
    # Use a full bounded step to establish the active set and start any
    # parallel batch. Recheck after a constraint enters or leaves the set.
    if (previous is None and (parallel or active)) or (previous is not None and active != previous):
        return None
    points, steps = objective.difference_points(vector)
    trials = [objective.registry.unpack(point, objective.names) for point in points]
    prefetch = getattr(e, 'prefetch_derivatives', None)
    if prefetch is not None:
        prefetch(zip(objective.names, trials))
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
            analytic = {}
            if objective.shape_derivatives and not parallel:
                from ._shape import eligible_columns
                analytic = eligible_columns(e, c, o, values, columns)
                if analytic:
                    objective.metrics['shape_batches'] = objective.metrics.get('shape_batches', 0) + 1
            for j in sorted(columns[key] for key in affected & moving):
                if j in analytic:
                    derivative = e.whiten(o, analytic[j].ravel()[fixed.included])
                else:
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

        names = [f'{c.name}.flux.{o.band}' for c in e.components]
        if sky in projected:
            names.append(sky)
        free = [i for i, name in enumerate(names) if name not in active]
        if free:
            # Differentiate X.T r = 0 only on the interior columns.
            q, r = np.linalg.qr(np.column_stack([design[i] for i in free]), mode='reduced')
            if r.shape[0] != r.shape[1] or np.linalg.cond(r) > 1.e8:
                return None
            adjustment = q.T @ raw + np.linalg.solve(r.T, np.asarray(rhs)[free])
            change = np.linalg.solve(r, adjustment) * steps
            for i, delta in zip(free, change):
                name = names[i]
                p = objective.registry.parameters[name]
                predicted = values[name] + delta / (1. if name == sky else scale)
                if np.any(predicted <= p.lower) or np.any(predicted >= p.upper):
                    return None
            raw -= q @ adjustment
        for i, name in enumerate(names):
            if name not in active:
                continue
            # Lower bounds need X.T r < 0, upper bounds X.T r > 0.
            # Check the multiplier both here and at every predicted step.
            column = design[i]
            margin = 1.e-10 * np.linalg.norm(column) * max(1., np.linalg.norm(residual))
            dual = column @ residual
            predicted = dual + (rhs[i] + column @ raw) * steps
            if active[name]*dual >= -margin or np.any(active[name]*predicted >= -margin):
                return None
    if row < len(base.residual):
        for j, trial in enumerate(trials):
            jac[row:, j] = (objective.registry.prior_residuals(trial) - base.residual[row:]) / steps[j]
    return jac
