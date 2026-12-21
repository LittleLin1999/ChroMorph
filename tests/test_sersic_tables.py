"""Opt-in GalSim integration and reference fallback, including builds without C++."""
from types import SimpleNamespace

import galsim
import numpy as np
import pytest

from chromorph import _sersic as tables
from chromorph.acceleration import CachedRenderer
from chromorph.config import build_scene
from chromorph.rendering import GalSimRenderer
from chromorph.spatial import Sersic
from conftest import observations


def test_thread_budget(monkeypatch):
    monkeypatch.delenv("CHROMORPH_SERSIC_THREADS", raising=False)
    assert tables.thread_budget(2) == 0
    assert tables.thread_budget(4) == 4
    assert tables.thread_budget(32) == 8
    assert tables.thread_budget(10, band_worker=True) == 2
    monkeypatch.setenv("CHROMORPH_SERSIC_THREADS", "3")
    assert tables.thread_budget(10) == 3
    for cap in ("0", "-1", "1", "unknown"):
        monkeypatch.setenv("CHROMORPH_SERSIC_THREADS", cap)
        assert tables.thread_budget(10) == 0


def test_only_auto_can_enable_tables(monkeypatch):
    from chromorph import acceleration

    monkeypatch.setattr(acceleration, "_cpu_count", lambda: 8)
    monkeypatch.setenv("CHROMORPH_SERSIC_THREADS", "4")
    for mode in ("auto", "cache", "off"):
        cfg = dict(schema_version=3, fitting=dict(spatial_execution=mode),
                   components=[dict(name="s", spatial="sersic", sed=dict(model="free"))])
        with build_scene(cfg, observations()) as scene:
            if mode == "off":
                assert type(scene.renderer) is GalSimRenderer
            else:
                assert scene.renderer.tables.threads == (4 if mode == "auto" else 0)


def test_skip_unqualified_sources(monkeypatch):
    def unexpected(*args):
        pytest.fail("No extension probe expected")
    monkeypatch.setattr(tables, "_extension", unexpected)
    engine = tables.ParallelTables(4)
    for profile in (galsim.Gaussian(sigma=1.), galsim.Sersic(.5, scale_radius=.2, trunc=5.),
                    galsim.Sersic(4., scale_radius=.001, trunc=5.)):
        engine.prepare(profile)
    assert engine.metrics == dict(sersic_table_profiles=0, sersic_table_fallbacks=0)


def test_reject_mismatched_binary(monkeypatch):
    monkeypatch.setattr(tables, "_GALSIM_SHA256", "wrong")
    assert tables._extension.__wrapped__() is None


def test_reject_wrong_numerics(monkeypatch):
    def wrong(n, radius, flux, params, threads):
        return galsim._galsim.SBSersic(n, radius * 2., flux, 0., params)
    monkeypatch.setattr(tables, "_extension", lambda: SimpleNamespace(profile=wrong))
    assert tables._checked.__wrapped__(2, galsim.GSParams()) is None


def draw(renderer, obs, index=4.2):
    m = dict(n=index, x=11.6, y=12.3, q=.74, pa=17., re=.48)
    return renderer.render(Sersic("s", None), m, obs, (.14, -.16))


@pytest.mark.parametrize("reason", ["missing", "import", "compute"])
def test_failed_backend_keeps_standard_draw(monkeypatch, reason):
    def fail(*args):
        raise RuntimeError("Integration failed")

    def probe(*args):
        if reason == "missing":
            return None
        if reason == "import":
            raise ImportError("Unavailable")
        return SimpleNamespace(profile=fail)

    monkeypatch.setattr(tables, "_checked", probe)
    obs = observations(size=25)[0]
    fast = CachedRenderer(table_threads=4)
    expected = draw(GalSimRenderer(), obs)
    np.testing.assert_array_equal(draw(fast, obs), expected)
    if galsim.__version__ == "2.8.5":
        assert fast.tables.metrics["sersic_table_fallbacks"] == 1
        assert fast.tables.threads == 0
    assert fast.tables.metrics["sersic_table_profiles"] == 0


@pytest.mark.parametrize("accuracy", ["fast", "balanced", "reference"])
def test_native_profiles_match_galsim(accuracy):
    if tables._extension() is None:
        pytest.skip("Matching optional native Sérsic extension unavailable")
    cls = galsim._galsim.SBSersic
    fast = CachedRenderer(accuracy=accuracy, table_threads=4)
    plain = GalSimRenderer(accuracy=accuracy)
    obs = observations(size=25)[0]
    obs.matrix[0, 1] = .003
    indices = (.3, .5, .749, .75, 1., 1.5, 2., 2.5, 3.49, 3.5, 4.867, 4.8670001, 6.2)
    for n in indices:
        np.testing.assert_array_equal(draw(fast, obs, n), draw(plain, obs, n))
    minimum = getattr(tables._extension(), 'minimum_profile_n', 3.5)
    assert fast.tables.metrics["sersic_table_profiles"] == sum(n >= minimum for n in indices)
    assert fast.tables.metrics["sersic_table_fallbacks"] == 0
    assert galsim._galsim.SBSersic is cls


@pytest.mark.parametrize("shape", [(1024, 512), (1025, 513)])
def test_large_sheared_grid_preserves_coordinates_and_padding(shape):
    if tables._extension() is None:
        pytest.skip("Matching optional native Sérsic extension unavailable")
    ref, test = [galsim.Sersic(n=5.21, half_light_radius=3.7) for _ in range(2)]
    engine = tables.ParallelTables(2)
    engine.prepare(test)
    assert engine.metrics["sersic_table_profiles"] == 1

    def draw_grid(profile):
        rows, cols = shape
        data = np.full((rows, cols + 5), 1. + 2.j)
        image = galsim.Image(data[:, :cols], xmin=0, ymin=-(rows//2), scale=.004)
        profile.shear(q=.38, beta=-32.*galsim.degrees)._drawKImage(image)
        assert np.all(data[:, cols:] == 1. + 2.j)
        return data

    assert draw_grid(test).tobytes() == draw_grid(ref).tobytes()


@pytest.mark.parametrize("index,spacing,threads", [(3.5, 2, 2), (4.8670001, 1, 2), (6.2, 1, 1)])
def test_spline_across_frequency_range(index, spacing, threads):
    if tables._extension() is None:
        pytest.skip("Matching optional native Sérsic extension unavailable")
    params = galsim.GSParams(table_spacing=spacing, maxk_threshold=1.e-4)
    options = dict(n=index, half_light_radius=1.7, gsparams=params)
    ref, test = galsim.Sersic(**options), galsim.Sersic(**options)
    engine = tables.ParallelTables(threads)
    engine.prepare(test)
    assert engine.metrics["sersic_table_profiles"] == 1
    assert test.maxk == ref.maxk and test.stepk == ref.stepk
    # Include DC, both analytic tails, and samples between spline knots.
    radii = np.r_[0., np.geomspace(1.e-8, 1.e6, 2048)]
    grid = [galsim.PositionD(.6 * r, .8 * r)._p for r in radii]

    def spectrum(obj):
        return np.array([obj._sbp.kValue(k) for k in grid])

    assert spectrum(test).tobytes() == spectrum(ref).tobytes()


@pytest.mark.parametrize("setting", ["table_spacing", "kvalue_accuracy"])
def test_no_zero_step_in_native_or_reference_loop(setting, monkeypatch):
    params = galsim.GSParams(**{setting: 0})
    source = galsim.Sersic(4., half_light_radius=1., gsparams=params)
    monkeypatch.setattr(tables, "_checked", lambda *args: pytest.fail("Started invalid grid"))
    with pytest.raises(ValueError, match="positive"):
        tables.ParallelTables(2).prepare(source)


def test_legacy_module_skips_low_index_without_disabling_high(monkeypatch):
    legacy = SimpleNamespace()
    monkeypatch.setattr(tables, '_extension', lambda: legacy)
    monkeypatch.setattr(tables, '_checked', lambda *args: pytest.fail("Unsupported request"))
    engine = tables.ParallelTables(4)
    engine.prepare(galsim.Sersic(2., half_light_radius=1.))
    assert engine.threads == 4 and engine.metrics['sersic_table_fallbacks'] == 0


def test_low_index_dispatch_preserves_exact_index_and_thread_cap(monkeypatch):
    calls = []

    def profile(n, radius, flux, params, threads):
        calls.append((n, threads))
        return galsim._galsim.SBSersic(n, radius, flux, 0., params)

    module = SimpleNamespace(profile=profile, minimum_profile_n=.3)
    monkeypatch.setattr(tables, '_extension', lambda: module)
    monkeypatch.setattr(tables, '_checked', lambda *args: module)
    engine = tables.ParallelTables(3)
    for n in (.5, .749999999, .75, 2.34999999, 2.35, 4.):
        engine.prepare(galsim.Sersic(n, half_light_radius=1.))
    assert calls == [(.5, 1), (.749999999, 1), (.75, 3), (2.34999999, 3), (2.35, 3), (4., 3)]
    assert engine.threads == 3


def test_disabled_tables_skip_even_short_integrals(monkeypatch):
    monkeypatch.setattr(tables, "_extension", lambda: pytest.fail("Unexpected native request"))
    tables.ParallelTables(0).prepare(galsim.Sersic(.5, scale_radius=.5))
