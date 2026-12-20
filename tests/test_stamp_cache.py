"""Cross-fit stamp reuse must leave the likelihood and Jacobian live."""
import numpy as np
import pytest

import chromorph.acceleration as acc
from chromorph import _stamp_cache as cache
from chromorph.objectives import ProfiledObjective
from chromorph.rendering import GalSimRenderer
from conftest import observations
from test_acceleration import scene_for


def test_reuse_and_partial_invalidation(tmp_path, monkeypatch):
    monkeypatch.setenv('CHROMORPH_STAMP_CACHE', str(tmp_path))
    monkeypatch.setattr(acc, 'MIN_GRID', 1)
    monkeypatch.setattr(acc, '_worker_limit', lambda: 2)

    def evaluate(scene, changed=False):
        scene.observations[0].data[5, 4] = 1.
        if changed:
            psf = scene.observations[0].psf
            psf.image = np.roll(psf.image, 1, axis=0)
        obj = ProfiledObjective(scene)
        return obj.jacobian(scene.registry.initial(obj.names))

    with scene_for('auto') as first:
        jac = evaluate(first)
        assert first.metrics['stamp_cache_misses'] == first.metrics['remote_draws'] > 0
    with scene_for('auto') as second:
        np.testing.assert_array_equal(evaluate(second), jac)
        assert second.metrics['stamp_cache_hits'] > 0
        assert second.metrics['remote_draws'] == second.metrics['prefetched_draws'] == 0
        assert not second.prepare().pools
    with scene_for('auto') as mixed, scene_for('off') as reference:
        np.testing.assert_array_equal(evaluate(mixed, True), evaluate(reference, True))
        assert mixed.metrics['remote_draws'] == mixed.metrics['stamp_cache_misses'] > 0
        assert mixed.metrics['stamp_cache_hits'] > 0
        assert set(mixed.prepare().pools) == {0}


def test_stamp_keys_and_corruption(tmp_path, monkeypatch):
    metrics = {}
    db = cache.StampCache(tmp_path, metrics)
    obs = observations()[0]
    m = dict(x=1., y=2., n=5., re=6., q=.9, pa=0.)
    renderer = GalSimRenderer()
    shift = np.zeros(2)
    args = obs, m, shift, renderer
    key, image = db.lookup(*args)
    assert image is None
    data = np.ones(obs.data.shape)
    db.store([(key, data)])
    db.close()
    # The fitted pixels change the residual, not the unit-flux template.
    obs.data[0, 0] += 1
    saved = db.lookup(*args)[1]
    np.testing.assert_array_equal(saved, data)
    assert not saved.flags.writeable
    with np.printoptions(precision=1):
        assert cache._key(obs, dict(m, n=np.nextafter(m['n'], 6.).item()), shift, renderer) != key
    assert cache._key(obs, m, shift + .01, renderer) != key
    assert cache._key(obs, m, shift, GalSimRenderer(accuracy='reference')) != key
    other = observations()[0]
    other.matrix[0, 1] += 1.e-12
    assert cache._key(other, m, shift, renderer) != key
    other = observations()[0]
    other.psf.center = (6.5, 7.)
    assert cache._key(other, m, shift, renderer) != key
    with db.db:
        db.db.execute('UPDATE stamps SET pixels=zeroblob(length(pixels))')
    assert db.lookup(*args)[1] is None
    assert metrics['stamp_cache_errors'] == 1
    monkeypatch.setattr(cache, '_MAX_STAMPS', 1)
    changed, _ = db.lookup(obs, m, shift + 1., renderer)
    db.store([(key, data), (changed, data)])
    assert db.lookup(*args)[1] is None
    assert db.db.execute('SELECT count(*) FROM stamps').fetchone() == (1,)
    db.close()


def test_unusable_directory_and_size_limit(tmp_path, monkeypatch):
    path = tmp_path / 'regular_file'
    path.write_text('user data')
    metrics = {}
    db = cache.StampCache(path, metrics)
    obs = observations()[0]
    args = obs, dict(n=5.), np.zeros(2), GalSimRenderer()
    with monkeypatch.context() as patch:
        patch.setattr(cache, '_MAX_BYTES', 1)
        assert db.lookup(*args) == (None, None)
        assert not db.disabled
    assert db.lookup(*args) == (None, None)
    assert db.disabled and metrics['stamp_cache_errors'] == 1
    assert path.read_text() == 'user data'


@pytest.mark.parametrize('mode', ['cache', 'auto'])
def test_no_implicit_disk_use(monkeypatch, tmp_path, mode):
    monkeypatch.setattr(acc, '_worker_limit', lambda: 2)
    if mode == 'cache':
        monkeypatch.setenv('CHROMORPH_STAMP_CACHE', str(tmp_path))
    else:
        monkeypatch.delenv('CHROMORPH_STAMP_CACHE', raising=False)
    with scene_for(mode) as scene:
        assert scene.prepare()._stamps is None
    assert not list(tmp_path.iterdir())
