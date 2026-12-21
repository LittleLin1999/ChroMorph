"""Bounded variable projection using whitened QR factors, never G^-1."""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from scipy.optimize import lsq_linear
from .sed import FreeBandSED, FSPSStellarSED


@dataclass(frozen=True)
class LinearAmplitude:
    name: str
    kind: str
    component: str | None
    band: str | None
    reference_log_mass: float = 0.


class LinearProjection:
    def __init__(self, scene, *, stellar_mass=True, background=True, names=None, amplitudes=None):
        self.scene = scene
        registry = scene.registry
        linked = set(registry.ties) | set(registry.ties.values())
        self.amplitudes = []
        for component in scene.components:
            if isinstance(component.sed, FreeBandSED):
                for band in scene.bands:
                    name = f'{component.name}.flux.{band}'
                    p = registry.parameters[name]
                    if p.vary and p.prior is None and name not in linked:
                        self.amplitudes.append(LinearAmplitude(name, 'flux', component.name, band))
            elif stellar_mass and isinstance(component.sed, FSPSStellarSED):
                name = f'{component.name}.sed.log_mass'
                p = registry.parameters[name]
                if p.vary and p.prior is None and name not in linked and np.isfinite([p.lower, p.upper]).all():
                    self.amplitudes.append(LinearAmplitude(name, 'mass', component.name, None, p.value))
        if background:
            for o in scene.observations:
                name = f'observation.{o.name}.background'
                p = registry.parameters[name]
                if p.vary and p.prior is None and name not in linked:
                    self.amplitudes.append(LinearAmplitude(name, 'background', None, o.name))
        if amplitudes is not None:self.amplitudes=list(amplitudes)
        if names is not None:self.amplitudes=[a for a in self.amplitudes if a.name in set(names)]
        self.names = [a.name for a in self.amplitudes]
        self.metrics = dict(solves=0, seconds=0.)
        self._diagnostics = {}
        self._pending = None
        self._layout_key = None

    @property
    def last_diagnostics(self):
        # Most finite-difference solves are superseded before anyone needs
        # their diagnostics. Retain only the most recent small design matrix.
        if self._pending is not None:
            normalized, active, optimality = self._pending
            singular = np.linalg.svd(normalized, compute_uv=False)
            rank = int(np.count_nonzero(singular > max(singular[0]*1e-10, 1e-14)))
            count = normalized.shape[1]
            self._diagnostics = dict(rank=rank, n_amplitudes=count,
                condition_number=float(singular[0]/singular[-1]) if rank == count else None,
                active_bounds=active.tolist(), optimality=float(optimality))
            self._pending = None
        return self._diagnostics

    def _prepare_layout(self):
        scene = self.scene
        names = tuple(c.name for c in scene.components)
        observations = tuple((o.name, o.band) for o in scene.observations)
        key = (scene.registry.revision, tuple(self.amplitudes), names, observations)
        if self._layout_key == key:
            return
        components = {name: i for i, name in enumerate(names)}
        # Only the row/column correspondence and bounds are fixed. Compute
        # calibration and mass coefficients from the current point each time.
        columns = {}
        for name, band in observations:
            entries = []
            for j, a in enumerate(self.amplitudes):
                if a.kind == 'background' and a.band == name:
                    entries.append((-1, j, a))
                elif a.kind == 'mass' or (a.kind == 'flux' and a.band == band):
                    entries.append((components[a.component], j, a))
            columns[name] = entries
        lower, upper = [], []
        for a in self.amplitudes:
            p = scene.registry.parameters[a.name]
            if a.kind == 'mass':
                lower.append(10**(p.lower-a.reference_log_mass))
                upper.append(10**(p.upper-a.reference_log_mass))
            else:
                lower.append(p.lower)
                upper.append(p.upper)
        self._columns = columns
        self._lower, self._upper = np.array(lower), np.array(upper)
        self._layout_key = key

    def solve_residual(self, values):
        """Share templates within a single solve, even with a zero cache budget."""
        # Projected fluxes, masses and sky levels never change morphology
        # or registration. Keep no extra references beyond this evaluation.
        basis = {} if self.amplitudes else None
        fitted = self.solve(values, _basis_out=basis)
        return fitted, self.scene.prepare().residual(fitted, basis=basis)

    def solve(self, values, *, _basis_out=None):
        if not self.amplitudes:
            return dict(values)
        started=time.perf_counter()
        scene = self.scene
        engine = scene.compressed
        statistics = engine.statistics(values, _basis_out=_basis_out)
        coefficients = engine.coefficients(values)
        self._prepare_layout()
        matrices, targets = [], []
        for observation in scene.observations:
            name = observation.name
            s = statistics[name]
            base = coefficients[name].copy()
            mapping = np.zeros((len(base), len(self.amplitudes)))
            calibration = np.exp(values[f'observation.{name}.log_calibration'])/observation.ujy_per_rate
            for i, j, amplitude in self._columns[name]:
                if amplitude.kind == 'background':
                    mapping[i, j] = 1.
                elif amplitude.kind == 'flux':
                    mapping[i, j] = calibration
                else:
                    mapping[i, j] = coefficients[name][i]*10**(amplitude.reference_log_mass-values[amplitude.name])
                base[i] = 0.
            matrices.append(s.R@mapping)
            targets.append(s.z-s.R@base)
        design, target = np.vstack(matrices), np.concatenate(targets)
        # Normalize columns before the bounded QR/SVD solve. This is a change
        # of numerical units, not a stellar-population or flux-ratio constraint.
        scale = np.linalg.norm(design, axis=0)
        scale[scale == 0] = 1.
        normalized = design/scale
        fit = lsq_linear(normalized, target, bounds=(self._lower*scale, self._upper*scale),
                         method='bvls', tol=1e-12, max_iter=300)
        if not fit.success:
            raise RuntimeError('Bounded amplitude solve failed: '+fit.message)
        self._pending = normalized, fit.active_mask, fit.optimality
        result = dict(values)
        for amplitude, value in zip(self.amplitudes, fit.x/scale):
            result[amplitude.name] = (amplitude.reference_log_mass+np.log10(value)
                                      if amplitude.kind == 'mass' else float(value))
        self.metrics['solves']+=1
        self.metrics['seconds']+=time.perf_counter()-started
        return result
