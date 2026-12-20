"""Check exact rendering and resource choice independently of the optimizer."""
import pickle

import numpy as np
import pytest

from chromorph.config import build_scene
from chromorph.rendering import GalSimRenderer
from conftest import observations


def scene_for(mode):
    cfg = dict(schema_version=3, fitting=dict(spatial_execution=mode),
               components=[dict(name='s', spatial='sersic', sed=dict(model='free'))])
    return build_scene(cfg, observations(size=24))


def test_small_fft_local_and_shift_reuse():
    with scene_for('auto') as s, scene_for('off') as base:
        v = s.registry.unpack()
        for x in [9., 9.1, 10.]:
            v['s.morphology.x'] = x
            np.testing.assert_array_equal(s.residual(v), base.residual(v))
        assert s.metrics['band_processes'] == 0
        if s.renderer.gs.__version__ == '2.8.5':
            assert s.renderer.products.hits > 0
        s.clear_caches()
        assert s.renderer.products.nbytes == 0


def test_dispatch_and_invalidation(monkeypatch):
    import chromorph.acceleration as acc
    monkeypatch.setattr(acc, 'MIN_GRID', 1)
    monkeypatch.setattr(acc, '_worker_limit', lambda: 2)
    with scene_for('auto') as s, scene_for('off') as base:
        e = s.prepare()
        v = s.registry.unpack()
        for radius in [2., 2.1]:
            v['s.morphology.re'] = radius
            np.testing.assert_array_equal(s.residual(v), base.residual(v))
        assert s.metrics['remote_draws'] == 4
        for scene in (s, base):
            p = scene.observations[0].psf
            p.image = np.roll(p.image, 1, axis=1)
        np.testing.assert_array_equal(s.residual(v), base.residual(v))
        assert s.metrics['render_calls'] == 5
        restored = pickle.loads(pickle.dumps(s))
        assert restored._evaluator is None
        restored.close()
    assert e.closed and not e.pools


def test_options_and_custom_renderer(renderer):
    with pytest.raises(ValueError, match='spatial_execution'):
        scene_for('bad')
    with build_scene(dict(fitting=dict(spatial_execution='auto'), components=[]),
                     observations(), renderer=renderer) as s:
        assert s.renderer is renderer
    cfg = dict(fitting=dict(spatial_execution='auto', workers=2), components=[])
    with build_scene(cfg, observations()) as s:
        assert type(s.renderer) is GalSimRenderer


def test_stellar_plot_does_not_spawn_more_workers(tmp_path, monkeypatch):
    import chromorph.sed
    import chromorph.spectral
    from types import SimpleNamespace
    from chromorph.plotting import plot_component_sed
    from test_spectral_workers import build, Executor

    Executor.made = []
    for module in (chromorph.sed, chromorph.spectral):
        monkeypatch.setattr(module, 'ProcessPoolExecutor', Executor)
    with build('configuration') as scene:
        values = scene.registry.unpack()
        models, images, fluxes = scene.predict(values)
        result = SimpleNamespace(scene=scene, values=values, models=models,
                                 images=images, fluxes=fluxes)
        assert len(Executor.made) == 1
        fig = plot_component_sed(result, tmp_path)
        import matplotlib.pyplot as plt
        plt.close(fig)
        assert len(Executor.made) == 1
        assert len(Executor.made[0].requests) == 2


def test_batched_jacobian_preserves_registration_ties_and_limits(monkeypatch):
    import chromorph.acceleration as acc
    from chromorph.objectives import ProfiledObjective
    from chromorph.result import FitResult

    monkeypatch.setattr(acc, 'MIN_GRID', 1)
    monkeypatch.setattr(acc, '_worker_limit', lambda: 2)

    def make_scene(mode):
        cfg = dict(schema_version=3, fitting=dict(spatial_execution=mode, registration=True),
                   components=[dict(name='s', spatial='sersic', sed=dict(model='free'))],
                   ties={'s.morphology.y': 's.morphology.x'})
        obs = observations(size=24)
        for o in obs:
            o.data[4, 5] = .5
        return build_scene(cfg, obs)

    with make_scene('auto') as scene, make_scene('off') as reference:
        obj = ProfiledObjective(scene)
        direct = ProfiledObjective(reference)
        vector = scene.registry.initial(obj.names)
        expected = direct.jacobian(vector)
        np.testing.assert_array_equal(obj.jacobian(vector), expected)
        # Two base images, five independent shape/position steps per band
        # and two registration steps for the non-anchor band only.
        assert scene.metrics['render_calls'] == reference.metrics['render_calls'] == 14
        assert scene.metrics['prefetched_draws'] == 12
        assert scene.metrics['derivative_batches'] == 1
        assert obj.projection.metrics['solves'] == len(vector) + 1
        np.testing.assert_array_equal(obj.jacobian(vector), expected)
        assert scene.metrics['render_calls'] == 14

        # A deadline must still be checked before each individual evaluation.
        limited = ProfiledObjective(scene, max_wall_seconds=60)
        vector[0] += .01
        np.testing.assert_array_equal(limited.jacobian(vector), direct.jacobian(vector))
        assert scene.metrics['derivative_batches'] == 1

        # A small cache can hold a normal band pair but not the derivative batch.
        cache = scene.prepare()._basis_cache
        original = cache.max_bytes
        cache.max_bytes = 2 * 24 * 24 * 8
        vector[0] += .01
        np.testing.assert_array_equal(obj.jacobian(vector), direct.jacobian(vector))
        assert scene.metrics['derivative_batches'] == 1
        cache.max_bytes = original

        # Covariance uses both sides and may clip one of them at a bound.
        def covariance(model):
            fit = FitResult(model, model.registry.unpack(), [dict(success=True, objective=0.)], [])
            fit.estimate_uncertainty()
            return fit.covariance

        np.testing.assert_array_equal(covariance(scene), covariance(reference))
        assert scene.metrics['derivative_batches'] == 2


def test_profile_reuse_and_invalidation():
    with scene_for('cache') as scene:
        renderer = scene.renderer
        obs = scene.observations[0]
        values = scene.registry.unpack()
        m = scene.prepare().morphology(scene.components[0], values)
        profile = renderer._convolved(m, obs)
        assert renderer._convolved(dict(m, x=m['x']+.2, y=m['y']-.3), obs) is profile
        assert renderer._convolved(dict(m, n=m['n']+.001), obs) is not profile
        obs.matrix = obs.matrix.copy()
        obs.matrix[0, 1] += 1e-9
        rotated = renderer._convolved(m, obs)
        assert rotated is not profile
        obs.psf.image = np.roll(obs.psf.image, 1, axis=0)
        changed = renderer._convolved(m, obs)
        assert changed is not rotated
        token = renderer.cache_token()
        renderer.gsparams = renderer.gsparams.withParams(minimum_fft_size=256)
        assert renderer.cache_token() != token
        assert renderer.cache_token()[2] == repr(renderer.gsparams)
        assert renderer._convolved(m, obs) is not changed
        scene.clear_caches()
        assert not renderer._profiles


@pytest.mark.parametrize('cpus,split', [(3, False), (4, True)])
def test_fft_thread_budget(monkeypatch, cpus, split):
    import chromorph.acceleration as acc
    monkeypatch.setattr(acc, '_cpu_count', lambda: cpus)
    monkeypatch.setattr(acc, '_worker_limit', lambda: 2)
    with scene_for('auto') as scene:
        assert scene.prepare()._split_columns is split
        assert scene.metrics['fft_threads_per_worker'] == 0
