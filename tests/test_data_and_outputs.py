import json
import numpy as np
import pytest
from astropy.io import fits
from chromorph import Scene, EmpiricalPSF, Observation
from chromorph.config import load_config, build_scene
from chromorph.simulation import simulate
from conftest import observations, clump


def test_invalid_observation_rejected():
    o = observations()[0]
    with pytest.raises(ValueError, match='scales disagree'):
        Observation('bad', 'blue', o.data, o.sigma, o.psf, .08, 1.)
    with pytest.raises(ValueError, match='no usable'):
        Observation('bad', 'blue', o.data, np.zeros_like(o.sigma), o.psf, .04, 1.)
    qa = o.psf.qa()
    assert abs(qa['sum']-1) < 1e-10
    assert qa['encircled_energy_radii_arcsec']['0.9'] > qa['encircled_energy_radii_arcsec']['0.5']


def test_write_complete_outputs_and_flux_accounting(tmp_path, renderer):
    truth = Scene(observations(), renderer=renderer)
    truth.add_component(clump('one', {'blue': 2, 'red': 3}))
    scene = Scene(simulate(truth, seed=16), renderer=renderer)
    scene.add_component(clump('one'))
    result = scene.fit(multistart=1); result.write(tmp_path)
    for name in ['result.json', 'parameters.ecsv', 'photometry.ecsv', 'images.fits', 'uncertainty.fits', 'diagnostic.pdf', 'sed.pdf', 'index.html']:
        assert (tmp_path/name).exists()
    data = json.loads((tmp_path/'result.json').read_text())
    assert data['component_sed_classes']['one'] == 'FreeBandSED'
    with fits.open(tmp_path/'images.fits', checksum=True) as hd:
        for o in scene.observations:
            np.testing.assert_allclose(hd[o.name+'_MODEL'].data,
                                       hd[o.name+'_COMP_one'].data+result.values[f'observation.{o.name}.background'])
        assert all(h.verify_checksum() == 1 for h in hd)


def test_yaml_has_independent_models_and_explicit_defaults(tmp_path, renderer):
    path = tmp_path/'model.yaml'
    path.write_text('''components:
  - name: nucleus
    spatial: point
    parameters: {x: 12, y: 12}
    sed: {model: free}
  - name: young
    spatial: sersic
    sed: {model: fsps, sfh: young, nebular: true}
  - name: old
    spatial: sersic
    sed: {model: fsps, sfh: old, nebular: false}
''')
    config = load_config(path)
    with build_scene(config, observations(), renderer=renderer) as scene:
        assert scene.components[1].sed is not scene.components[2].sed
        assert scene.registry.parameters['young.sed.age'].value != scene.registry.parameters['old.sed.age'].value
        assert not scene.registry.ties
    path.write_text('components: []\nmisspelled_option: true\n')
    with pytest.raises(ValueError, match='Unknown'):
        load_config(path)


def test_same_band_repeated_exposures_share_filter_flux(renderer):
    from dataclasses import replace
    a = observations(('b',))[0]; b = replace(a, name='b_second')
    scene = Scene([a, b], renderer=renderer)
    scene.add_component(clump('a', {'b': 3}))
    assert len([n for n in scene.registry.names() if '.flux.' in n]) == 1
    np.testing.assert_array_equal(*scene.predict()[0].values())


def test_covariance_write_reuses_only_diagnostic(tmp_path, renderer, monkeypatch):
    from copy import copy

    with Scene(observations(), renderer=renderer) as truth:
        truth.add_component(clump('one', {'blue': 2, 'red': 3}))
        data = simulate(truth, seed=16)
    with Scene(data, renderer=renderer) as scene:
        scene.add_component(clump('one'))
        fit = scene.fit(multistart=1, estimate_uncertainty=False)
        # The HST stellar runner makes a fresh shallow plotting view per write.
        copy(fit).write(tmp_path)
        assert np.isnan(fits.getdata(tmp_path/'uncertainty.fits', 1)).all()
        fit.estimate_uncertainty()
        calls = []
        monkeypatch.setattr(fit, '_plot_diagnostic', lambda path: pytest.fail('duplicate draw'))
        monkeypatch.setattr(fit, 'plot_sed', calls.append)
        copy(fit).write(tmp_path)
        assert calls == [tmp_path]
        np.testing.assert_array_equal(fits.getdata(tmp_path/'uncertainty.fits', 1), fit.covariance)
        assert np.isfinite(fit.covariance).all()


def test_diagnostic_invalidation(tmp_path, renderer, monkeypatch):
    import matplotlib as mpl

    with Scene(observations(), renderer=renderer) as scene:
        scene.add_component(clump('one'))
        fit = scene.fit(multistart=1, estimate_uncertainty=False)
        draws = []

        def draw(path):
            draws.append(path)
            for ext in ('png', 'pdf'):
                (path/f'diagnostic.{ext}').write_bytes(b'figure')

        monkeypatch.setattr(fit, '_plot_diagnostic', draw)
        monkeypatch.setattr(fit, 'plot_sed', lambda path: None)

        def check_redraw(path=tmp_path):
            before = len(draws)
            fit._plots(path)
            fit._plots(path)
            assert draws[before:] == [path]

        check_redraw()
        (tmp_path/'diagnostic.png').unlink()
        check_redraw()
        (tmp_path/'diagnostic.pdf').write_bytes(b'broken')
        check_redraw()
        fit.models['blue'][0, 0] += 1.
        check_redraw()
        fit.values['observation.blue.background'] += .1
        check_redraw()
        obs = scene.observations[0]
        obs.data = obs.data + 1.
        check_redraw()
        obs.sigma = 2*obs.sigma
        check_redraw()
        obs.mask = obs.mask.copy()
        obs.mask[0, 0] = False
        check_redraw()
        with mpl.rc_context({'axes.titlesize': 21}):
            check_redraw()
        check_redraw()
        other = tmp_path/'other'
        other.mkdir()
        check_redraw(other)


def test_screening_outputs_and_explicit_override(tmp_path, renderer, monkeypatch):
    with Scene(observations(), renderer=renderer) as scene:
        scene.add_component(clump('one'))
        fit = scene.fit(multistart=1)
        plots = []
        monkeypatch.setattr(fit, '_plots', plots.append)
        monkeypatch.delenv('CHROMORPH_PLOTS', raising=False)
        fit.write(tmp_path/'explicit', plots=False)
        monkeypatch.setenv('CHROMORPH_PLOTS', '0')
        fit.write(tmp_path/'screen')
        fit.write(tmp_path/'report', plots=True)
        assert plots == [tmp_path/'report']
        for folder in (tmp_path/'explicit', tmp_path/'screen'):
            assert '<img' not in (folder/'index.html').read_text()
            for filename in ('images.fits', 'uncertainty.fits', 'parameters.ecsv',
                             'photometry.ecsv', 'result.json'):
                assert (folder/filename).is_file()
            np.testing.assert_array_equal(fits.getdata(folder/'uncertainty.fits', 1),
                                          fit.covariance)
            assert json.loads((folder/'result.json').read_text())['chi2'] == fit.chi2


def test_fit_cli_no_plots(monkeypatch, tmp_path):
    from chromorph import cli
    choices = []
    monkeypatch.setattr(cli, 'load_config', lambda path: {})
    monkeypatch.setattr(cli, 'run_fit', lambda cfg, out, *, plots: choices.append(plots))
    args = ['fit', 'config.yaml', '--output', str(tmp_path)]
    cli.main(args)
    cli.main(args + ['--no-plots'])
    assert choices == [None, False]


def test_image_reuse_checks_planes_metadata_and_file(tmp_path, renderer, monkeypatch):
    from copy import copy

    with Scene(observations(), renderer=renderer) as scene:
        scene.add_component(clump('one'))
        fit = scene.fit(multistart=1, estimate_uncertainty=False)
        obs = scene.observations[0]
        obs.header = fits.Header({'OBJECT': 'before'})
        path = tmp_path/'images.fits'
        writes = []
        original = fits.HDUList.writeto

        def record(self, target, *args, **kwargs):
            if target == path:
                writes.append(target)
            return original(self, target, *args, **kwargs)

        monkeypatch.setattr(fits.HDUList, 'writeto', record)
        copy(fit).write(tmp_path, plots=False)
        fit.estimate_uncertainty()
        copy(fit).write(tmp_path, plots=False)
        assert len(writes) == 1
        np.testing.assert_array_equal(fits.getdata(tmp_path/'uncertainty.fits', 1), fit.covariance)
        obs.header['OBJECT'] = 'after'
        fit.write(tmp_path, plots=False)
        assert fits.getheader(path, 1)['OBJECT'] == 'after'
        obs.data = obs.data + 1.
        fit.write(tmp_path, plots=False)
        np.testing.assert_array_equal(fits.getdata(path, 1), obs.data)
        path.write_bytes(bytes(path.stat().st_size))
        fit.write(tmp_path, plots=False)
        with fits.open(path) as hdus:
            assert all(hdu.verify_checksum() == 1 for hdu in hdus)
        path.unlink()
        fit.write(tmp_path, plots=False)
        assert path.exists() and len(writes) == 5
