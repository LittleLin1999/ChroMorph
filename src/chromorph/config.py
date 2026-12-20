"""YAML parsing with explicit component settings and rejection of unknown keys."""
from pathlib import Path
from dataclasses import replace
import yaml
from .parameters import Parameter
from .scene import Scene
from .sed import FreeBandSED, FSPSStellarSED, SEDContext
from .spatial import PointSource, Sersic


def _keys(mapping, allowed, where):
    unknown = set(mapping)-set(allowed)
    if unknown:
        raise ValueError(f"Unknown {where} options: {sorted(unknown)}")


def parameter(spec):
    if isinstance(spec, (int, float)):
        return Parameter(float(spec), vary=False)
    _keys(spec, ['value', 'min', 'max', 'vary', 'prior'], 'parameter')
    return Parameter(float(spec['value']), float(spec.get('min', '-inf')),
                     float(spec.get('max', 'inf')), bool(spec.get('vary', True)),
                     spec.get('prior'))


def validate_version(config):
    version=config.get('schema_version',1)
    if version not in {1,2,3}:raise ValueError('Unsupported configuration schema version '+str(version))
    if config.get('execution') and version<2:raise ValueError('Execution policy options require schema_version: 2')
    execution=config.get('execution',{})
    _keys(execution,['rendering','compression_after'],'execution')
    if execution.get('rendering','components') not in {'components','aggregate'}:raise ValueError('Unknown total rendering strategy')


def load_config(path):
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping")
    _keys(config, ['target', 'data_root', 'observations', 'metadata', 'morphology', 'psf', 'context',
                   'components', 'ties', 'centroid_groups', 'throughputs', 'fitting', 'initial_values', 'schema_version', 'execution'], 'top-level')
    validate_version(config)
    renderer_options(config)
    psf = config.get('psf', {})
    _keys(psf, ['source', 'already_drizzled'], 'PSF')
    if 'observations' in config:
        manifest = Path(config['observations'])
        config['observations'] = str(manifest if manifest.is_absolute() else Path(path).resolve().parent/manifest)
    elif 'data_root' in config:
        root = Path(config['data_root'])
        config['data_root'] = str(root if root.is_absolute() else Path(path).resolve().parent/root)
    for row in config.get('components',[]):
        sed=row.get('sed',{})
        if sed.get('model')=='precomputed_fsps':
            library=Path(sed['library'])
            sed['library']=str(library if library.is_absolute() else Path(path).resolve().parent/library)
    return config


def renderer_options(config):
    morphology = config.get('morphology', {})
    _keys(morphology, ['wavelength_mode', 'centroid_mode', 'renderer', 'galsim'], 'morphology')
    if morphology.get('wavelength_mode', 'constant') != 'constant' or morphology.get('renderer', 'galsim') != 'galsim':
        raise ValueError("ChroMorph requires constant morphology and the GalSim renderer")
    if morphology.get('centroid_mode', 'independent') not in ['independent', 'grouped', 'tied']:
        raise ValueError("Unknown centroid mode")
    options=dict(morphology.get('galsim',{}))
    _keys(options,['accuracy','interpolation_order','maximum_fft_size','folding_threshold','maxk_threshold'],'GalSim')
    from .rendering import ACCURACY_PROFILES
    if options.get('accuracy','reference') not in ACCURACY_PROFILES:
        raise ValueError('Unknown GalSim accuracy profile')
    # Schemas 1/2 retain historical strict numerics unless explicitly changed.
    options.setdefault('accuracy','reference' if config.get('schema_version',1)<3 else 'balanced')
    return options


def build_scene(config, observations, *, renderer=None, context=None):
    validate_version(config)
    options=renderer_options(config)
    if renderer is None and options:
        from .rendering import GalSimRenderer
        renderer=GalSimRenderer(**options)
    fit = config.get('fitting', {})
    _keys(fit, ['optimizer', 'multistart', 'seed', 'max_nfev', 'variable_projection',
                'background', 'registration', 'calibration', 'compare_sed_modes', 'workers',
                'method', 'likelihood', 'project_stellar_mass', 'estimate_uncertainty',
                'checkpoint_directory', 'tolerance', 'objective', 'allow_nuclear_flux_priors', 'sed_workers', 'sed_execution', 'spatial_execution', 'jacobian', 'max_wall_seconds'], 'fitting')
    if fit.get('optimizer', 'scipy') not in {'scipy', 'trf', 'L-BFGS-B'}:
        raise ValueError('Use scipy, trf or L-BFGS-B for deterministic fitting')
    if fit.get('compare_sed_modes', False):
        raise ValueError("Use the compare CLI with separate A/B/C files to specify each SED choice explicitly")
    scene = Scene(observations, context=context or SEDContext(**config.get('context', {})), renderer=renderer,
                  fit_background=fit.get('background', False), fit_registration=fit.get('registration', False),
                  fit_calibration=fit.get('calibration', False),
                  allow_nuclear_flux_priors=fit.get('allow_nuclear_flux_priors',False),sed_workers=fit.get('sed_workers',1),sed_execution=fit.get('sed_execution','independent'),execution_policy=config.get('execution'))
    try:
        for row in config['components']:
            _keys(row, ['name', 'spatial', 'nuclear', 'sed', 'parameters'], 'component')
            sedconfig = dict(row['sed']); model = sedconfig.pop('model')
            overrides = {k: parameter(v) for k, v in sedconfig.pop('parameters', {}).items()}
            if model == 'free':
                _keys(sedconfig, ['fluxes'], 'free SED')
                sed = FreeBandSED(parameters=overrides, **sedconfig)
            elif model == 'precomputed_fsps':
                from .templates import PrecomputedFSPSSED
                _keys(sedconfig,['library','experimental','fallback'],'precomputed SED')
                sed=PrecomputedFSPSSED(parameters=overrides,**sedconfig)
            elif model == 'fsps':
                _keys(sedconfig, ['sfh', 'nebular', 'dust', 'dust_type', 'cache_size', 'cache_bytes'], 'stellar SED')
                sed = FSPSStellarSED(parameters=overrides, **sedconfig)
            else:
                raise ValueError(f"Unknown SED model {model}")
            pars = {k: parameter(v) for k, v in row.get('parameters', {}).items()}
            if row['spatial'] == 'point':
                component = PointSource(row['name'], sed, nuclear=row.get('nuclear', row['name'] == 'nucleus'), parameters=pars)
            elif row['spatial'] == 'sersic':
                if row.get('nuclear'):
                    raise ValueError("Nucleus must be an unresolved point source")
                component = Sersic(row['name'], sed, parameters=pars)
            else:
                raise ValueError("Spatial model must be point or sersic")
            scene.add_component(component)
        for group in config.get('centroid_groups', []):
            scene.tie_centroids(group)
        for alias, target in config.get('ties', {}).items():
            scene.tie(alias, target)
        mode = config.get('morphology', {}).get('centroid_mode', 'independent')
        if mode == 'tied':
            scene.tie_centroids([c.name for c in scene.components])
        elif mode == 'grouped' and not config.get('centroid_groups'):
            raise ValueError("Grouped centroids require explicit centroid_groups")
        for name, value in config.get('initial_values', {}).items():
            if name not in scene.registry.parameters or name in scene.registry.ties:
                raise ValueError('Initial value requires a registered untied parameter: '+name)
            scene.registry.parameters[name] = replace(scene.registry.parameters[name], value=float(value))
        if fit.get('spatial_execution', 'off') != 'off':
            from .acceleration import accelerate
            accelerate(scene, fit['spatial_execution'], workers=fit.get('workers', 1))
        return scene
    except Exception:
        scene.close()
        raise
