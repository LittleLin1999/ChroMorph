"""Numerical parity, plan reuse and fail-closed behavior of native stamp FFTs."""
import numpy as np
import pytest

import galsim
from chromorph import _stamp_fft as stamp
from chromorph.acceleration import CachedRenderer
from chromorph.rendering import GalSimRenderer
from chromorph.spatial import Sersic
from conftest import observations


def test_unavailable_backend_falls_back(monkeypatch):
    monkeypatch.setattr(galsim, '__version__', 'unsupported')
    assert stamp.worker_fft() is None
    monkeypatch.setattr(galsim, '__version__', '2.8.5')
    monkeypatch.setattr(stamp.ct, 'CDLL', lambda path: object())
    assert stamp.worker_fft() is None


def test_phase_checks_buffers_and_rounding(monkeypatch):
    phase = pytest.importorskip('chromorph._phase')
    image = np.ones((5, 12))
    x, y = np.ones((1, 12)), np.ones((5, 2))
    with pytest.raises(ValueError):
        phase.apply(image, x[:, :-2], y)
    with pytest.raises(ValueError):
        phase.apply(image.astype(np.float32), x, y)
    with pytest.raises((BufferError, ValueError)):
        phase.apply(image[:, ::2], x, y)
    image.setflags(write=False)
    with pytest.raises((BufferError, ValueError)):
        phase.apply(image, x, y)
    monkeypatch.setattr(phase, 'apply', lambda *args: None)
    assert stamp.worker_fft() is None


@pytest.fixture(params=[False, True], ids=['serial', 'split'])
def renderers(request):
    fft = stamp.worker_fft(parallel=request.param)
    if fft is None:
        pytest.skip('Native phase or compatible GalSim FFTW unavailable')
    fast, direct = CachedRenderer(), GalSimRenderer()
    fast.stamp_fft = fft
    for r in (fast, direct):
        r.gsparams = r.gsparams.withParams(minimum_fft_size=1024)
    yield fast, direct
    if fft.executor is not None:
        fft.executor.shutdown()


def render_pair(renderers, shape, dx, radius, integrated=True):
    fast, direct = renderers
    obs = observations(bands=('blue',), size=shape[0])[0]
    obs.data = np.zeros(shape)
    obs.psf.pixel_integrated = integrated
    component = Sersic('galaxy', None)
    m = dict(n=1.5, re=radius, q=.72, pa=-17., x=shape[1]/2, y=shape[0]/2)
    args = component, m, obs, (dx, -.125)
    expected = direct.render(*args)
    actual = fast.render(*args)
    np.testing.assert_array_equal(actual, expected)
    return actual


def test_native_stamp_reuses_plans_across_offsets_and_odd_even_shapes(renderers):
    fft = renderers[0].stamp_fft
    first = render_pair(renderers, (25, 24), .137, 2.)
    saved = first.copy()
    if fft.disabled:
        pytest.skip('Local FFTW selected a different rounding order')
    assert fft.draws == 1
    plan = fft.plan
    assert len(plan.columns) == (1 if fft.executor is None else 2)
    assert np.shares_memory(plan.buffer, plan.kimage.array)
    plan.kimage.array.fill(np.nan)
    render_pair(renderers, (25, 24), -.45, 2.1)
    assert fft.plan is plan
    np.testing.assert_array_equal(first, saved)
    render_pair(renderers, (24, 27), -.23, 2.4)
    assert fft.plan is not plan
    assert fft.draws == 3
    render_pair(renderers, (24, 27), .2, 1.5, integrated=False)
    assert fft.draws == 3


def test_first_draw_mismatch_disables_native_path(renderers, monkeypatch):
    fft = renderers[0].stamp_fft
    monkeypatch.setattr(stamp._Plan, 'inverse', lambda plan, width:
                        np.full((plan.key[1], width), np.nan))
    render_pair(renderers, (31, 31), .3, 2.)
    assert fft.disabled and fft.plan is None and fft.draws == 0
    render_pair(renderers, (31, 31), .1, 1.9)
    assert fft.draws == 0


def test_fft_layout_change_invalidates_storage(renderers):
    fast, direct = renderers
    render_pair(renderers, (25, 25), .27, 2.)
    if fast.stamp_fft.disabled:
        pytest.skip('Local FFTW selected a different rounding order')
    old = fast.stamp_fft.plan
    for renderer in renderers:
        renderer.gsparams = renderer.gsparams.withParams(minimum_fft_size=1536)
    render_pair(renderers, (25, 25), -.31, 2.)
    plan = fast.stamp_fft.plan
    if plan is not None:
        assert plan is not old and plan.key == (1536, 25)
        assert fast.stamp_fft.peak_bytes == plan.kimage.array.nbytes
    else:
        assert fast.stamp_fft.disabled


@pytest.mark.parametrize("parallel", [False, True])
def test_normalization_matches_strided_passes_with_wrap_padding(parallel):
    fft = stamp.worker_fft(parallel)
    if fft is None:
        pytest.skip('Native phase or compatible GalSim FFTW unavailable')
    n, height, width = 1024, 31, 24
    # Allow extra rows and columns beyond both Nyquist edges.
    image = galsim.ImageCD(n//2 + 8, n + 15, xmin=0, ymin=-n//2 - 7, init_value=3.+4.j)
    try:
        plan = stamp._Plan(fft.fftw, n, height, image, fft.executor)
        assert np.shares_memory(plan.pairs, image.array)
        values = np.random.default_rng(27).normal(size=plan.buffer.shape)
        plan.buffer[:] = values
        # Reference order before the paired-row optimization.
        scale = np.full(n + 2, 1. / (n * n))
        scale[2::4] *= -1
        scale[3::4] *= -1
        plan.buffer[::2] *= scale
        plan.buffer[1::2] *= -scale
        for column in plan.columns:
            fft.fftw.execute(column)
        fft.fftw.execute(plan.rows)
        expected = plan.buffer.copy()
        plan.buffer[:] = values
        plan.inverse(width)
        np.testing.assert_array_equal(plan.buffer, expected)
        assert np.all(image.array[:, n//2 + 1:] == 3.+4.j)
        assert np.all(image.array[:7] == 3.+4.j)
        assert np.all(image.array[-8:] == 3.+4.j)
    finally:
        if fft.executor is not None:
            fft.executor.shutdown()
