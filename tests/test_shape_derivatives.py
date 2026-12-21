"""Independent pixel checks for the optional fixed-grid Fourier slopes."""
import numpy as np
import pytest

from chromorph import Scene, Sersic, FreeBandSED
from chromorph import _shape
from chromorph.acceleration import CachedRenderer, accelerate
from chromorph.rendering import GalSimRenderer
from chromorph._stamp_fft import checked_phase
from conftest import observations


@pytest.mark.parametrize('index,q,angle,size', [
    (.5, .7, 0., 23), (1.8, .35, -35., 69), (3.6, .65, 63., 80), (4., .45, 37., 101)])
def test_shape_columns_match_centered_galsim(index, q, angle, size):
    obs = observations(('blue',), size=size)[0]
    obs.matrix = np.array([[1.002, .073], [-.033, .997]])
    renderer = CachedRenderer()
    renderer._phase = checked_phase()
    if renderer._phase is None or not hasattr(_shape._extension(), 'shape'):
        pytest.skip('Requires the pinned native shape backend')
    direct = GalSimRenderer()
    component = Sersic('source', None)
    m = dict(x=size/2-.33, y=size/2+.17, re=1.5, n=index, q=q, pa=angle)
    shift = (.08, -.2)
    grads = _shape.shape_columns(renderer, m, obs, shift)
    assert set(grads) == {'re', 'q', 'pa'}
    for key, column in grads.items():
        step = 1.e-5 * max(1., abs(m[key]))
        upper = direct.render(component, {**m, key:m[key]+step}, obs, shift)
        lower = direct.render(component, {**m, key:m[key]-step}, obs, shift)
        ref = (upper - lower)/(2*step)
        assert np.linalg.norm(ref-column) < 1.e-5*np.linalg.norm(ref)


def test_shape_missing_backend_and_tied_fallback(monkeypatch):
    obs = observations(('blue',))
    with Scene(obs, renderer=GalSimRenderer()) as scene:
        component = Sersic('a', FreeBandSED(), x=10., y=11., q=.7, pa=23.)
        scene.add_component(component)
        accelerate(scene, 'cache')
        values = scene.registry.unpack()
        values['a.morphology.x'] += .18
        obs[0].update(data=scene.predict(values)[0]['blue'])
        monkeypatch.setattr(_shape, '_extension', lambda: None)
        fit = scene.fit(jacobian='shape', multistart=1, estimate_uncertainty=False)
        assert fit.success and fit.performance['jacobian'].get('shape_batches', 0) == 0
        assert fit.performance['jacobian']['projected_jacobians'] > 0
    with Scene(observations(), renderer=GalSimRenderer()) as scene:
        scene.add_component(component)
        scene.add_component(Sersic('b', FreeBandSED()))
        scene.tie('b.morphology.q', 'a.morphology.q')
        accelerate(scene, 'cache')
        monkeypatch.setattr(_shape, 'shape_columns', lambda *args: pytest.fail('tied derivative'))
        columns = {n:i for i,n in enumerate(scene.registry.names())}
        assert not _shape.eligible_columns(scene.prepare(), component, scene.observations[0],
                                           scene.registry.unpack(), columns)
