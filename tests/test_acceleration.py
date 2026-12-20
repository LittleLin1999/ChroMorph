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
