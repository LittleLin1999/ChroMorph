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


def test_index_worker_resource_gates(monkeypatch):
    import sys
    from types import SimpleNamespace
    import chromorph.acceleration as acc

    monkeypatch.delenv('CHROMORPH_INDEX_WORKERS', raising=False)
    monkeypatch.setattr(acc.galsim, '__version__', '2.8.5')
    ram = SimpleNamespace(available=4 * 1024**3)
    monkeypatch.setitem(sys.modules, 'psutil', SimpleNamespace(virtual_memory=lambda: ram))
    monkeypatch.setattr(acc, '_cpu_count', lambda: 9)
    assert not acc._can_split_indices()
    monkeypatch.setattr(acc, '_cpu_count', lambda: 10)
    assert acc._can_split_indices()
    monkeypatch.setenv('CHROMORPH_INDEX_WORKERS', '0')
    assert not acc._can_split_indices()
    monkeypatch.delenv('CHROMORPH_INDEX_WORKERS')
    ram.available -= 1
    assert not acc._can_split_indices()
    monkeypatch.setitem(sys.modules, 'psutil', None)
    assert not acc._can_split_indices()


@pytest.mark.parametrize('failed_start', [False, True])
def test_index_batch_is_optional_and_preserves_order(monkeypatch, failed_start):
    from concurrent.futures import Future
    import chromorph.acceleration as acc

    # Separate the scheduling test from the cost of spawning six processes.
    class Pool:
        def __init__(self, *args, **kwargs):
            self.ready = Future()
            self.closed = False

        def submit(self, fn):
            return self.ready

        def shutdown(self):
            self.closed = True

    monkeypatch.setattr(acc, 'ProcessPoolExecutor', Pool)
    monkeypatch.setattr(acc, '_worker_limit', lambda: 4)
    monkeypatch.setattr(acc, '_can_split_indices', lambda: True)
    with build_scene(dict(fitting=dict(spatial_execution='auto'), components=[]),
                     observations(('a', 'b', 'c', 'd'))) as scene:
        e = scene.prepare()
        batches = {i: dict(enumerate('abcde')) for i in range(4)}
        indices = {i: [2] for i in range(4)}
        assert not e._split_indices(batches, {0: [2]})
        assert not e._split_indices(batches, {i: [1, 2] for i in range(4)})
        assert not e._index_pools
        assert not e._split_indices(batches, indices)
        first, second = e._index_pools
        first.ready.set_result(1)
        assert not e._split_indices(batches, indices)
        assert all(list(batch.values()) == list('abcde') for batch in batches.values())
        if failed_start:
            second.ready.set_exception(RuntimeError('initializer failed'))
            assert not e._split_indices(batches, indices)
            assert not e._split_indices(batches, indices)
            assert not e._index_pools and scene.metrics['index_processes'] == 0
            assert all(list(batch.values()) == list('abcde') for batch in batches.values())
        else:
            second.ready.set_result(2)
            separate = e._split_indices(batches, indices)
            assert separate == {i: {2: 'c'} for i in range(4)}
            assert all(list(batch.values()) == list('abde') for batch in batches.values())
            assert scene.metrics['index_processes'] == 2
    assert first.closed and second.closed and not e._index_pools


def test_index_workers_preserve_full_jacobian(monkeypatch):
    import chromorph.acceleration as acc
    from chromorph.objectives import ProfiledObjective

    monkeypatch.setattr(acc, '_worker_limit', lambda: 4)
    monkeypatch.setattr(acc, '_can_split_indices', lambda: True)
    monkeypatch.setattr(acc, 'MIN_GRID', 1)

    def make_scene(mode):
        obs = observations(('a', 'b', 'c', 'd'), size=24)
        for i, o in enumerate(obs):
            o.data[5+i, 4] = 1.
            o.matrix[0, 1] = .001*i
            o.psf.image = np.roll(o.psf.image, i, axis=1)
        pars = dict(n=dict(value=5.1, min=.3, max=6.2), re=dict(value=.4, min=.1, max=1.))
        cfg = dict(schema_version=3, fitting=dict(spatial_execution=mode, registration=True),
                   components=[dict(name='s', spatial='sersic', sed=dict(model='free'), parameters=pars)])
        return build_scene(cfg, obs)

    with make_scene('auto') as scene, make_scene('off') as ref:
        obj, direct = ProfiledObjective(scene), ProfiledObjective(ref)
        x = scene.registry.initial(obj.names)
        np.testing.assert_array_equal(obj.jacobian(x), direct.jacobian(x))
        e = scene.prepare()
        assert len(e._index_startup) == 2 and scene.metrics['index_draws'] == 0
        for job in e._index_startup:
            job.result(timeout=60)
        x[obj.names.index('s.morphology.x')] += .125
        np.testing.assert_array_equal(obj.jacobian(x), direct.jacobian(x))
        assert scene.metrics['index_draws'] == 4
        assert scene.metrics['render_calls'] == ref.metrics['render_calls']
        assert obj.projection.metrics['solves'] == direct.projection.metrics['solves']
        np.testing.assert_array_equal(obj.jacobian(x), direct.jacobian(x))
        assert scene.metrics['index_draws'] == 4
    assert not e.pools and not e._index_pools


@pytest.mark.parametrize('shape', [(25, 24), (24, 25), (31, 31), (64, 64)])
def test_local_phases_and_exact_product_keys(shape, monkeypatch):
    from chromorph import _stamp_fft
    from chromorph.spatial import Sersic

    with scene_for('cache') as scene:
        renderer = scene.renderer
        if renderer._phase is None:
            pytest.skip('Compatible native phases unavailable')
        shifts = []
        original = _stamp_fft._shift

        def record(phase, image, pos):
            shifts.append((pos.x, pos.y))
            return original(phase, image, pos)

        monkeypatch.setattr(_stamp_fft, '_shift', record)
        direct = GalSimRenderer()
        component = Sersic('galaxy', None)
        m = dict(n=1.6, re=1.8, q=.73, pa=32., x=12.125, y=11.3)
        obs = scene.observations[0]
        obs.data = np.zeros(shape)

        def check(shift):
            args = component, m, obs, shift
            np.testing.assert_array_equal(renderer.render(*args), direct.render(*args))

        check((0., 0.))
        check((.125, -.87))
        assert renderer.products.hits == 1
        obs.matrix = np.array([[1., 1.e-9], [-2.e-9, 1.]])
        check((.125, -.87))
        obs.psf.image = np.roll(obs.psf.image, 1, axis=1)
        check((.125, -.87))
        m['re'] += 1.e-9
        check((.125, -.87))
        assert renderer.products.hits == 1 and len(shifts) == 5
        obs.psf.pixel_integrated = False
        check((0., 0.))
        assert len(shifts) == 5


def test_local_phase_probe_mismatch_falls_back(monkeypatch):
    phase = pytest.importorskip('chromorph._phase')
    monkeypatch.setattr(phase, 'apply', lambda *args: None)
    with scene_for('cache') as scene, scene_for('off') as reference:
        assert scene.renderer._phase is None
        values = scene.registry.unpack()
        values['s.morphology.x'] += .37
        np.testing.assert_array_equal(scene.residual(values), reference.residual(values))


def test_local_fft_workspace_reuse_resize_and_clear():
    from chromorph.spatial import Sersic

    with scene_for('cache') as scene:
        renderer = scene.renderer
        if renderer._phase is None:
            pytest.skip('Compatible native phases unavailable')
        obs = scene.observations[0]
        component = Sersic('galaxy', None)
        direct = GalSimRenderer()
        m = dict(n=.5, re=1.5, q=.8, pa=12., x=11.25, y=12.125)

        def draw(shape):
            obs.data = np.zeros(shape)
            args = component, m, obs
            result = renderer.render(*args)
            np.testing.assert_array_equal(result, direct.render(*args))
            return result

        first = draw((23, 24))
        saved = first.copy()
        size, _, real = renderer._inverse_workspace[0]
        _, grid = renderer._fourier_workspace[0]
        _, x, y = grid._chromorph_axes
        for buffer in (real, grid, x, y):
            buffer.array.fill(np.nan)
        m['x'] += .25
        draw((24, 23))
        assert renderer._inverse_workspace[0][2] is real
        assert renderer._fourier_workspace[0][1] is grid
        assert grid._chromorph_axes[1] is x and grid._chromorph_axes[2] is y
        np.testing.assert_array_equal(first, saved)

        # A broader source needs fewer frequencies at the same FFT size.
        m['re'] = 3.
        draw((24, 23))
        new_size, narrow = renderer._fourier_workspace[0]
        assert new_size == size and narrow.xmax < grid.xmax
        draw((size + 1, 27))
        assert renderer._fourier_workspace[0][0] > size
        assert renderer._inverse_workspace[0][0] > size
        scene.clear_caches()
        assert not renderer._inverse_workspace
        assert not renderer._fourier_workspace


@pytest.mark.parametrize('size', [192, 256, 384, 512, 768, 1024])
def test_local_cutout_plan_matches_full_grid(size):
    from chromorph.spatial import Sersic

    with scene_for('cache') as scene:
        fast, direct = scene.renderer, GalSimRenderer()
        if fast._phase is None:
            pytest.skip('Compatible native phases unavailable')
        for renderer in fast, direct:
            renderer.gsparams = renderer.gsparams.withParams(minimum_fft_size=size)
        component = Sersic('galaxy', None)
        obs = scene.observations[0]
        m = dict(n=.5, re=1.5, q=.8, pa=12., x=11.25, y=12.125)

        def draw(height, width, radius):
            obs.data = np.zeros((height, width))
            m['re'] = radius
            m['x'] += .25
            args = component, m, obs
            assert fast.render(*args).tobytes() == direct.render(*args).tobytes()

        draw(23, 24, 1.5)
        if fast._local_disabled:
            pytest.skip('Compatible FFTW plan unavailable')
        plan = fast._local_plans[size, 23]
        plan.buffer.fill(np.nan)
        draw(23, 25, 3.)
        assert fast._local_plans[size, 23] is plan
        draw(24, 23, 1.5)
        draw(24, 24, 1.6)
        assert fast._local_plans.nbytes <= fast._local_plans.max_bytes
        scene.clear_caches()
        assert not fast._local_plans


def test_local_cutout_mismatch_preserves_reference(monkeypatch):
    from chromorph import _stamp_fft
    from chromorph.spatial import Sersic

    with scene_for('cache') as scene:
        fast, direct = scene.renderer, GalSimRenderer()
        if fast._phase is None:
            pytest.skip('Compatible native phases unavailable')
        monkeypatch.setattr(_stamp_fft._Plan, 'inverse',
                            lambda plan, width, source: np.full((plan.key[1], width), np.nan))
        obs = scene.observations[0]
        obs.data = np.zeros((41, 166))
        m = dict(n=.5, re=1.5, q=.8, pa=12., x=83.25, y=20.125)
        for shift in ((0., 0.), (.12, -.4)):
            args = Sersic('galaxy', None), m, obs, shift
            np.testing.assert_array_equal(fast.render(*args), direct.render(*args))
            assert fast._local_disabled and not fast._local_plans
