"""Each component owns its own parameterized spectrum and normalization."""
from __future__ import annotations
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, asdict
from functools import lru_cache
import multiprocessing
import time
import os
import numpy as np
from astropy import units as u
from astropy.constants import L_sun
from astropy.cosmology import Planck18
from .parameters import Parameter
from .cache import ExactLRU

_SOLAR_LUMINOSITY = L_sun.cgs.value


@dataclass(frozen=True)
class SEDContext:
    redshift: float = 0.0
    distance_mpc: float | None = None
    foreground_av: float = 0.0
    foreground_rv: float = 3.1

    def __post_init__(self):
        if not np.isfinite([self.redshift, self.foreground_av, self.foreground_rv]).all() or self.redshift < 0 or self.foreground_av < 0 or self.foreground_rv <= 0:
            raise ValueError("Invalid shared observational SED context")
        if self.distance_mpc is not None and (not np.isfinite(self.distance_mpc) or self.distance_mpc <= 0):
            raise ValueError("Distance must be finite and positive")

    @lru_cache(maxsize=128)
    def distance_cm(self):
        if self.distance_mpc is not None:
            return (self.distance_mpc*u.Mpc).to_value(u.cm)
        if self.redshift == 0:
            raise ValueError("Stellar SED at z=0 requires an explicit positive luminosity distance")
        return Planck18.luminosity_distance(self.redshift).to_value(u.cm)

    @lru_cache(maxsize=128)
    def age_limit_gyr(self):
        return Planck18.age(self.redshift).to_value(u.Gyr)

    @lru_cache(maxsize=128)
    def luminosity_to_observed_flam(self):
        return _SOLAR_LUMINOSITY/(4*np.pi*self.distance_cm()**2*(1+self.redshift))


class FreeBandSED:
    """Independent nonnegative total microJy flux in every filter."""
    def __init__(self, fluxes=None, parameters=None):
        self.initial_fluxes = dict(fluxes or {})
        self.parameters = dict(parameters or {})

    def describe(self):
        return dict(model='free', initial_fluxes=self.initial_fluxes,
                    parameters={n: asdict(p) for n, p in self.parameters.items()})

    def register(self, registry, name, bands):
        unknown = (set(self.initial_fluxes) | set(self.parameters))-set(bands)
        if unknown:
            raise ValueError(f"Unknown FreeBandSED filters: {unknown}")
        for band in bands:
            p = self.parameters.get(band, Parameter(self.initial_fluxes.get(band, 1.), 0, np.inf))
            if p.lower < 0:
                raise ValueError("Free flux lower bound must be nonnegative")
            registry.add(f"{name}.flux.{band}", p)

    def fluxes(self, values, name, observations, context):
        return {o.band: values[f"{name}.flux.{o.band}"] for o in observations}


_FSPS = None
_FSPS_PROFILE = {}
_FSPS_INPUT_KEYS = None


def _initialize_fsps(configuration, initial_parameters=None, expected_parameters=None):
    """Exactly one FSPS state per isolated worker process."""
    global _FSPS, _FSPS_PROFILE, _FSPS_INPUT_KEYS
    started=time.perf_counter();cpu=time.process_time()
    import fsps
    imported=time.perf_counter();import_cpu=time.process_time()
    parameters=dict(configuration)
    parameters.update(initial_parameters or {})
    _FSPS_INPUT_KEYS=None if expected_parameters is None else frozenset(expected_parameters)
    _FSPS = fsps.StellarPopulation(compute_vega_mags=False, zcontinuous=1,
                                   **parameters)
    _FSPS_PROFILE=dict(pid=os.getpid(),requests=0,import_wall_seconds=imported-started,
        import_cpu_seconds=import_cpu-cpu,initialization_wall_seconds=time.perf_counter()-imported,
        initialization_cpu_seconds=time.process_time()-import_cpu)


def _evaluate_fsps(parameters):
    global _FSPS
    age = parameters.pop("tage")
    for key, value in parameters.items():
        _FSPS.params[key] = value
    wave, luminosity = _FSPS.get_spectrum(tage=age, peraa=True)
    return np.array(wave, copy=True), np.array(luminosity, copy=True), float(_FSPS.formed_mass)



def _evaluate_fsps_profiled(parameters):
    """Same reference synthesis, with child CPU separated from parent wait.

    FSPS can load SSP libraries lazily in get_spectrum; initialization timing
    alone is not its total cold cost. No SSP cache behavior is inferred here.
    """
    if _FSPS_INPUT_KEYS is not None and frozenset(parameters)!=_FSPS_INPUT_KEYS:
        raise ValueError('Shared FSPS worker requires a complete, fixed request schema')
    parameters=dict(parameters);age=parameters.pop('tage')
    changed=[k for k,v in parameters.items() if _FSPS.params[k]!=v]
    started=time.perf_counter();cpu=time.process_time()
    for key,value in parameters.items():_FSPS.params[key]=value
    setting_wall=time.perf_counter()-started;setting_cpu=time.process_time()-cpu
    started=time.perf_counter();cpu=time.process_time()
    wave,luminosity=_FSPS.get_spectrum(tage=age,peraa=True)
    synthesis_wall=time.perf_counter()-started;synthesis_cpu=time.process_time()-cpu
    started=time.perf_counter();cpu=time.process_time()
    answer=np.array(wave,copy=True),np.array(luminosity,copy=True),float(_FSPS.formed_mass)
    _FSPS_PROFILE['requests']+=1
    profile=dict(pid=os.getpid(),changed_parameters=changed,
        parameter_wall_seconds=setting_wall,parameter_cpu_seconds=setting_cpu,
        synthesis_wall_seconds=synthesis_wall,synthesis_cpu_seconds=synthesis_cpu,
        copy_wall_seconds=time.perf_counter()-started,copy_cpu_seconds=time.process_time()-cpu,
        response_array_bytes=answer[0].nbytes+answer[1].nbytes,
        initialization={k:v for k,v in _FSPS_PROFILE.items() if k not in {'requests'}} if _FSPS_PROFILE['requests']==1 else {})
    return (*answer,profile)


def _evaluate_native_age_grid(parameters):
    global _FSPS
    parameters=dict(parameters);parameters.pop('tage',None)
    for key,value in parameters.items():_FSPS.params[key]=value
    wave,spectra=_FSPS.get_spectrum(tage=0.,peraa=True)
    age=10**(np.asarray(_FSPS.log_age)-9)
    mass=np.asarray(_FSPS.formed_mass)
    if mass.ndim==0:mass=np.full(len(age),mass)
    return np.array(wave,copy=True),np.array(spectra,copy=True),np.array(age,copy=True),np.array(mass,copy=True)


class FSPSStellarSED:
    """Independent FSPS parameterization, mass = formed Msun.

    Prepared execution uses isolated native processes. A serialized calculator
    may be shared by matching configurations; component parameters and caches
    always remain independent.

    'young' and 'old' select starting ages only. They do not fix age or tie
    populations. SFH family and attenuation law are independent per instance.
    """
    def __init__(self, sfh="constant", nebular=False, dust=True, dust_type=2,
                 parameters=None, cache_size=8, cache_bytes=32*1024**2):
        families = {"ssp": 0, "young": 0, "old": 0, "constant": 1, "exponential": 1, "delayed": 4}
        if sfh not in families:
            raise ValueError(f"SFH must be one of {list(families)}")
        self.sfh = sfh
        self.nebular = bool(nebular)
        self.dust = bool(dust)
        self.configuration = dict(sfh=families[sfh], dust_type=int(dust_type),
                                  add_neb_emission=self.nebular, add_neb_continuum=self.nebular)
        if self.nebular:
            self.configuration['nebemlineinspec'] = True
        if sfh == 'constant':
            # const is the fraction of formed mass in continuous constant SFR.
            # No exponential or burst contribution, and no irrelevant free tau.
            self.configuration.update(const=1., fburst=0., sf_start=0., sf_trunc=0.)
        elif sfh in {'exponential', 'delayed'}:
            self.configuration.update(const=0., fburst=0., sf_start=0., sf_trunc=0.)
        age = .01 if sfh == "young" else 3. if sfh == "old" else 1.
        defaults = dict(log_mass=Parameter(8., 2, 13), age=Parameter(age, .001, 13.5),
                        metallicity=Parameter(-.3, -2., .3),
                        av=Parameter(.2 if dust else 0., 0., 5., vary=dust))
        if sfh in {'exponential', 'delayed'}:
            defaults["tau"] = Parameter(1., .01, 20.)
        if self.nebular:
            defaults["gas_logu"] = Parameter(-2., -4., -1., vary=False)
            # gas metallicity follows this component's stellar metallicity;
            # explicit override permits independent gas metallicity.
        self.parameters = defaults
        allowed = set(defaults) | ({"gas_metallicity"} if nebular else set())
        for key, value in (parameters or {}).items():
            if key not in allowed:
                raise ValueError(f"Unknown stellar parameter: {key}")
            if not isinstance(value, Parameter):
                raise TypeError("Stellar parameter overrides must be Parameter instances")
            self.parameters[key] = value
        if not dust and (self.parameters['av'].value != 0 or self.parameters['av'].vary):
            raise ValueError("dust=False requires fixed av=0")
        self._executor = None
        self._executor_configuration = None
        self._executor_provider=None
        self._owns_executor=True
        self._initialize_from_request=False
        self.cache_size = int(cache_size)
        if self.cache_size < 1:
            raise ValueError("cache_size must be positive")
        self.cache_bytes = int(cache_bytes)
        self._cache = ExactLRU(self.cache_bytes//3, self.cache_size)
        self._observed_cache = ExactLRU(self.cache_bytes//3, self.cache_size)
        self._flux_cache = ExactLRU(self.cache_bytes//3, self.cache_size)
        self.metrics = dict(fsps_calls=0, photometry_calls=0,executor_starts=0,executor_leases=0,
            spectrum_cache_hits=0,spectrum_cache_misses=0,unit_flux_cache_hits=0,unit_flux_cache_misses=0)
        self._reported_worker_pids=set()

    def prepared_copy(self):
        """Process-local execution state; immutable libraries may be shared."""
        from copy import copy
        other=copy(self)
        other.parameters=dict(self.parameters);other.configuration=dict(self.configuration)
        other._executor=None;other._executor_configuration=None
        other._executor_provider=None;other._owns_executor=True
        for name in ['_cache','_observed_cache','_flux_cache']:
            setattr(other,name,getattr(self,name).empty_like())
        other.metrics={key:0 for key in self.metrics}
        other._reported_worker_pids=set()
        return other

    def describe(self):
        return dict(model='fsps', sfh=self.sfh, nebular=self.nebular, dust=self.dust,
                    configuration=dict(self.configuration), mass_definition='formed_solar_mass',
                    age_interpretation=('duration_of_continuous_star_formation_gyr'
                                        if self.sfh == 'constant' else 'population_age_gyr'),
                    cache_size=self.cache_size, cache_bytes=self.cache_bytes,
                    parameters={n: asdict(p) for n, p in self.parameters.items()})

    def __getstate__(self):
        # A spawned optimizer worker must never inherit an executor or a live
        # mutable FSPS model. Immutable cached spectra/fluxes may be copied.
        state = dict(self.__dict__)
        state['_executor'] = None
        state['_executor_configuration'] = None
        state['_executor_provider']=None
        state['_owns_executor']=True
        return state

    def __setstate__(self,state):
        # Legacy trusted benchmark pickles predate explicit worker ownership.
        self.__dict__.update(state)
        self._executor=None;self._executor_configuration=None
        self._executor_provider=None;self._owns_executor=True
        self._initialize_from_request=getattr(self,'_initialize_from_request',False)
        self._reported_worker_pids=set()
        self.metrics=dict(getattr(self,'metrics',{}))
        for key in ['fsps_calls','photometry_calls','executor_starts','executor_leases','spectrum_cache_hits','spectrum_cache_misses','unit_flux_cache_hits','unit_flux_cache_misses']:
            self.metrics.setdefault(key,0)

    def register(self, registry, name, bands):
        for key, p in self.parameters.items():
            registry.add(f"{name}.sed.{key}", p)

    def _ensure_executor(self,initial_parameters=None):
        configuration_key = (tuple(sorted(self.configuration.items())),
            tuple(sorted(initial_parameters or {})) if self._executor_provider is not None else ())
        if self._executor is not None and self._executor_configuration != configuration_key:
            self.close()
        if self._executor is None:
            if self._executor_provider is not None:
                self._executor=self._executor_provider(self.configuration,initial_parameters)
                self._owns_executor=False
            else:
                args=(dict(self.configuration),dict(initial_parameters)) if self._initialize_from_request and initial_parameters is not None else (dict(self.configuration),)
                self._executor = ProcessPoolExecutor(
                    max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                    initializer=_initialize_fsps, initargs=args)
                self._owns_executor=True
            self._executor_configuration = configuration_key
            self._reported_worker_pids=set()
            self.metrics['executor_starts' if self._owns_executor else 'executor_leases']+=1

    def _spectrum(self, parameters):
        import time
        key = tuple(sorted(parameters.items())) + tuple(sorted(self.configuration.items()))
        cached = self._cache.get(key)
        if cached is None:
            self.metrics['spectrum_cache_misses']+=1
            self._ensure_executor(parameters)
            started=time.perf_counter();parent_cpu=time.process_time()
            response = self._executor.submit(_evaluate_fsps_profiled, dict(parameters)).result()
            waited=time.perf_counter()-started
            self.metrics['fsps_parent_wait_cpu_seconds']=self.metrics.get('fsps_parent_wait_cpu_seconds',0.)+time.process_time()-parent_cpu
            wave,spec,formed_mass=response[:3]
            if len(response)==4:self._record_worker_profile(response[3],waited)
            # Historical name retained: this is total wait, NOT pure IPC time.
            self.metrics['fsps_ipc_seconds']=self.metrics.get('fsps_ipc_seconds',0.)+waited
            self.metrics['fsps_calls'] += 1
            if formed_mass <= 0 or not np.isfinite(spec).all():
                raise ValueError("FSPS returned invalid spectrum/mass")
            cached = (wave, spec/formed_mass)
            for array in cached: array.setflags(write=False)
            self._cache[key] = cached
        else:self.metrics['spectrum_cache_hits']+=1
        return cached

    def _record_worker_profile(self,profile,waited):
        first=profile['pid'] not in self._reported_worker_pids
        init=profile['initialization'] if first else {}
        child_wall=0.
        for phase in ['parameter','synthesis','copy']:
            for clock in ['wall','cpu']:
                key=phase+'_'+clock+'_seconds'
                self.metrics['fsps_child_'+key]=self.metrics.get('fsps_child_'+key,0.)+profile[key]
            child_wall+=profile[phase+'_wall_seconds']
        for phase in ['import','initialization']:
            for clock in ['wall','cpu']:
                key=phase+'_'+clock+'_seconds'
                self.metrics['fsps_child_'+key]=self.metrics.get('fsps_child_'+key,0.)+init.get(key,0.)
            child_wall+=init.get(phase+'_wall_seconds',0.)
        self.metrics['spawn_ipc_unattributed_wall_seconds']=self.metrics.get('spawn_ipc_unattributed_wall_seconds',0.)+max(0.,waited-child_wall)
        self.metrics['worker_response_array_bytes']=self.metrics.get('worker_response_array_bytes',0)+profile['response_array_bytes']
        self._reported_worker_pids.add(profile['pid'])

    def _shape_key(self, values, name, context):
        return (tuple((k, values[f'{name}.sed.{k}']) for k in self.parameters if k != 'log_mass'),
                tuple(sorted(self.configuration.items())), self.dust, self.nebular, self.sfh, context)

    def _physical_parameters(self,values,name,context):
        p = {k: values[f"{name}.sed.{k}"] for k in self.parameters if k != 'log_mass'}
        if context.redshift > 0 and p['age'] > context.age_limit_gyr():
            raise ValueError("Stellar age exceeds the age of the Universe at source redshift")
        fsps_parameters = dict(tage=p['age'], logzsol=p['metallicity'],
                               dust2=p['av']/1.0857362047581296 if self.dust else 0.,
                               dust1=0., gas_logz=p.get('gas_metallicity', p['metallicity']),
                               gas_logu=p.get('gas_logu', -2.))
        if 'tau' in p:
            fsps_parameters['tau'] = p['tau']
        return fsps_parameters

    def _observed_spectrum(self,wave,luminosity_per_mass,context):
        observed_wave = wave*(1+context.redshift)
        flam = luminosity_per_mass*context.luminosity_to_observed_flam()
        if context.foreground_av:
            from dust_extinction.parameter_averages import CCM89
            law = CCM89(Rv=context.foreground_rv)
            inverse_um = 1e4/observed_wave
            covered = (inverse_um >= law.x_range[0]) & (inverse_um <= law.x_range[1])
            observed_wave, flam = observed_wave[covered], flam[...,covered]
            flam = flam * law.extinguish(observed_wave*u.AA, Av=context.foreground_av)
        return observed_wave,flam

    def spectrum_per_mass(self, values, name, context):
        key = self._shape_key(values, name, context)
        cached = self._observed_cache.get(key)
        if cached is not None:
            return cached
        fsps_parameters=self._physical_parameters(values,name,context)
        wave, luminosity_per_mass = self._spectrum(fsps_parameters)
        observed_wave,flam=self._observed_spectrum(wave,luminosity_per_mass,context)
        observed_wave.setflags(write=False);flam.setflags(write=False)
        cached = (observed_wave, flam)
        self._observed_cache[key] = cached
        return cached

    def native_ssp_grid(self,values,name,context):
        """Public FSPS full-age output, normalized to formed stellar mass."""
        if self.sfh not in {'ssp','young','old'}:raise ValueError('Native SSP grids require an SSP reference')
        parameters=self._physical_parameters(values,name,context);parameters['tage']=0.
        self._ensure_executor(parameters)
        wave,spectra,ages,mass=self._executor.submit(_evaluate_native_age_grid,parameters).result()
        self.metrics['fsps_calls']+=1
        if spectra.shape!=(len(ages),len(wave)) or np.any(mass<=0):raise ValueError('Invalid native FSPS age grid')
        observed,flam=self._observed_spectrum(wave,spectra/mass[:,None],context)
        return observed,flam,ages

    def spectrum(self, values, name, context):
        wave, flam = self.spectrum_per_mass(values, name, context)
        return wave, flam*10**values[f'{name}.sed.log_mass']

    def unit_fluxes(self, values, name, observations, context):
        key = (name, self._shape_key(values, name, context),
               tuple((o.band, getattr(o.throughput, 'fingerprint', None) or id(o.throughput))
                     for o in observations))
        cached = self._flux_cache.get(key)
        if cached is not None:
            self.metrics['unit_flux_cache_hits']+=1
            return dict(cached)
        self.metrics['unit_flux_cache_misses']+=1
        wave, flam = self.spectrum_per_mass(values, name, context)
        fluxes = {}
        for o in observations:
            if o.throughput is None:
                raise ValueError(f"Physical SED requires a throughput for {o.band}")
            started=time.perf_counter();cpu=time.process_time()
            flux = o.throughput.microjy(wave, flam)
            self.metrics['photometry_wall_seconds']=self.metrics.get('photometry_wall_seconds',0.)+time.perf_counter()-started
            self.metrics['photometry_cpu_seconds']=self.metrics.get('photometry_cpu_seconds',0.)+time.process_time()-cpu
            self.metrics['photometry_calls'] += 1
            if o.band in fluxes and not np.isclose(fluxes[o.band], flux, rtol=1e-6):
                raise ValueError("Repeated filter has inconsistent throughput; use distinct band identifiers")
            fluxes[o.band] = flux
        self._flux_cache[key] = dict(fluxes)
        return fluxes

    def fluxes(self, values, name, observations, context):
        mass = 10**values[f'{name}.sed.log_mass']
        return {b: mass*f for b, f in self.unit_fluxes(values, name, observations, context).items()}

    def close(self):
        if self._executor is not None:
            if self._owns_executor:self._executor.shutdown(wait=True)
            self._executor = None
            self._executor_configuration=None
            self._owns_executor=True
