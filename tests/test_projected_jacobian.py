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
