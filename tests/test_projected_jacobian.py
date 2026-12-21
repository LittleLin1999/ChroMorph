"""Check the profiled derivative against independently re-solved pixels."""
import numpy as np
import pytest

from chromorph import Scene
from chromorph.noise import DenseCovariance
from chromorph.objectives import ProfiledObjective
from conftest import observations, clump


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("correlated", [False, True])
def test_projected_derivative(renderer, background, correlated):
    obs = observations(size=15)
    obs[0].ujy_per_rate = 2.3
    mask = obs[0].mask.copy()
    mask[0, :3] = False
    obs[0].update(mask=mask)
    if correlated:
        n = obs[0].data.size
        obs[0].covariance = DenseCovariance(4.e-6 * (np.eye(n) + .02))
    with Scene(obs, renderer=renderer, fit_registration=True,
               fit_background=background) as scene:
        scene.add_component(clump('a', x=6., y=7., moving=True))
        scene.add_component(clump('b', x=9., y=7., moving=True))
        scene.tie('b.morphology.y', 'a.morphology.y')
        truth = scene.registry.unpack()
        truth['a.morphology.x'] += .24
        models = scene.predict(truth)[0]
        rng = np.random.default_rng(15)
        for o in obs:
            o.update(data=models[o.name] + rng.normal(0., .001, o.data.shape))
        obj = ProfiledObjective(scene)
        x = scene.registry.initial(obj.names)
        jac = obj.projected_jacobian(x)
        assert obj.projection.metrics['solves'] == 1
        assert obj.metrics['projected_jacobians'] == 1
        for i, step in enumerate(np.eye(len(x)) * 1.e-5):
            ref = (obj.residual(x + step) - obj.residual(x - step)) / 2.e-5
            assert np.linalg.norm(jac[:, i] - ref) < .001 * np.linalg.norm(ref)
        fit = scene.fit(jacobian='projected', multistart=1, estimate_uncertainty=False)
        assert fit.success and fit.performance['jacobian']['projected_jacobians'] > 0


@pytest.mark.parametrize("reason", ["bound", "rank", "repeat", "calibration", "budget", "disabled"])
def test_projected_fallback(renderer, reason):
    obs = observations()
    if reason == 'repeat':
        obs[1].band = obs[0].band
    with Scene(obs, renderer=renderer, fit_calibration=reason == 'calibration') as scene:
        scene.add_component(clump('a', moving=True))
        if reason == 'rank':
            scene.add_component(clump('b', moving=True))
        models = scene.predict()[0]
        for o in obs:
            o.data[:] = -1. if reason == 'bound' else models[o.name]
        obj = ProfiledObjective(scene, projection=reason != 'disabled',
                                max_wall_seconds=60 if reason == 'budget' else None)
        x = scene.registry.initial(obj.names)
        actual = obj.projected_jacobian(x)
        assert obj.metrics['projection_fallbacks'] == 1
        np.testing.assert_array_equal(actual, obj.jacobian(x))


@pytest.mark.parametrize('truth_flux,bound', [(.2, .5), (1.4, 1.)])
def test_stable_active_flux_matches_resolved_difference(renderer, truth_flux, bound):
    from chromorph import FreeBandSED, Parameter

    obs = observations(('blue',), size=19)
    with Scene(obs, renderer=renderer, fit_background=True) as scene:
        sed = FreeBandSED(parameters={'blue': Parameter(.8, .5, 1.)})
        scene.add_component(clump('a', x=5., y=9., moving=True, sed=sed))
        scene.add_component(clump('b', x=12., y=9., moving=True))
        truth = scene.registry.unpack()
        truth['a.flux.blue'] = truth_flux
        obs[0].update(data=scene.predict(truth)[0]['blue'])
        obj = ProfiledObjective(scene)
        x = scene.registry.initial(obj.names)
        obj.projected_jacobian(x)
        assert obj.metrics['projection_fallbacks'] == 1
        x[0] += .01
        assert obj.evaluate(x, residual=True).values['a.flux.blue'] == pytest.approx(bound)
        solves = obj.projection.metrics['solves']
        jac = obj.projected_jacobian(x)
        assert obj.projection.metrics['solves'] == solves
        for i, step in enumerate(np.eye(len(x)) * 1.e-5):
            ref = (obj.residual(x + step) - obj.residual(x - step)) / 2.e-5
            assert np.linalg.norm(jac[:, i] - ref) < .001 * np.linalg.norm(ref)


def test_weak_or_releasing_bound_uses_bounded_solver(renderer):
    obs = observations(('blue',))
    with Scene(obs, renderer=renderer) as scene:
        c = clump('a', moving=True)
        scene.add_component(c)
        obj = ProfiledObjective(scene)
        x = scene.registry.initial(obj.names)
        # Zero data put the amplitude at its lower bound with zero multiplier.
        obj.projected_jacobian(x)
        obj.projected_jacobian(x)
        assert obj.metrics['projection_fallbacks'] == 2
        # A forward centroid step makes the previously negative correlation positive.
        step = obj.difference_points(x)[0][obj.names.index('a.morphology.x')]
        a, b = (scene.predict(scene.registry.unpack(v, obj.names))[0]['blue'] for v in (x, step))
        obs[0].update(data=b - a * (np.sum(a*b)/np.sum(a*a) + 1.e-9))
        assert obj.evaluate(x, residual=True).values['a.flux.blue'] == 0.
        jac = obj.projected_jacobian(x)
        assert obj.metrics['projection_fallbacks'] == 3
        assert np.linalg.norm(jac[:, obj.names.index('a.morphology.x')]) > 0.


def test_band_pool_prefetch_and_multistart_reset(monkeypatch):
    import chromorph.acceleration as acc

    monkeypatch.setattr(acc, 'MIN_GRID', 1)
    monkeypatch.setattr(acc, '_worker_limit', lambda: 2)
    obs = observations(size=21)
    with Scene(obs, renderer=acc.GalSimRenderer()) as scene:
        scene.add_component(clump('a', x=9., y=10., moving=True))
        acc.accelerate(scene)
        truth = scene.registry.unpack()
        truth['a.morphology.x'] += .3
        models = scene.predict(truth)[0]
        for o in obs:
            o.update(data=models[o.name])
        result = scene.fit(jacobian='projected', multistart=2, estimate_uncertainty=False)
        metrics = result.performance['jacobian']
        assert metrics['projection_fallbacks'] == 2
        assert metrics['projected_jacobians'] > 0
        assert scene.metrics['derivative_batches'] > 2
        assert result.chi2 < 1.e-8
