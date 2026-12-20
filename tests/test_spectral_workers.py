"""Serialized worker reuse is resource sharing, never population tying."""
from concurrent.futures import Future
import pickle
import numpy as np
import pytest
from chromorph import Scene,SEDContext,FSPSStellarSED,Sersic,Parameter
from conftest import observations


class Executor:
    made=[]
    def __init__(self,**kwargs):self.args=kwargs['initargs'];self.closed=0;self.requests=[];Executor.made.append(self)
    def submit(self,function,parameters):
        self.requests.append(dict(parameters));p=parameters;future=Future()
        # Deterministic isolated backend double, not a physical SED surrogate.
        f=p['tage']*np.exp(-p['dust2'])*(3+p['logzsol'])*(1+int(self.args[0]['add_neb_emission']))
        future.set_result((np.array([4000.,5000.]),np.array([f,2*f]),2.));return future
    def shutdown(self,wait=True):self.closed+=1


def build(mode):
    class Throughput:
        fingerprint='test'
        def microjy(self,wave,flam):return float(flam.sum()*1e20)
    obs=observations()
    for o in obs:o.throughput=Throughput()
    s=Scene(obs,context=SEDContext(distance_mpc=10.),sed_execution=mode)
    for name,age in [('a',.01),('b',1.)]:
        s.add_component(Sersic(name,FSPSStellarSED(nebular=True,parameters={'age':Parameter(age,.001,6.)})))
    return s


@pytest.mark.parametrize('mode,count',[('independent',2),('initialized',2),('configuration',1)])
def test_worker_lifecycle_and_independence(monkeypatch,mode,count):
    import chromorph.sed as sed
    import chromorph.spectral as spectral
    Executor.made=[];monkeypatch.setattr(sed,'ProcessPoolExecutor',Executor);monkeypatch.setattr(spectral,'ProcessPoolExecutor',Executor)
    with build(mode) as scene:
        v=scene.registry.unpack();engine=scene.prepare();first=engine.component_fluxes(v)
        assert len(Executor.made)==count
        assert scene.components[0].sed is not scene.components[1].sed
        other=dict(v);other['a.sed.av']=1.;other['a.sed.age']=.02
        changed=engine.component_fluxes(other);assert changed['a']!=first['a'];assert changed['b']==first['b']
        again=dict(other);again['b.sed.metallicity']=-1.
        second=engine.component_fluxes(again);assert second['b']!=changed['b'];assert second['a']==changed['a']
        assert engine.component_fluxes(v)==first
        n=sum(len(e.requests) for e in Executor.made);mass=dict(v);mass['a.sed.log_mass']+=1
        flux=engine.component_fluxes(mass);np.testing.assert_allclose(list(flux['a'].values()),10*np.array(list(first['a'].values())))
        assert sum(len(e.requests) for e in Executor.made)==n
        assert engine._spectral_engine.metrics['physical_worker_starts']==count
        if mode=='configuration':
            backends=engine._spectral_engine.backends;assert backends['a']._executor is backends['b']._executor
            assert backends['a']._executor is not None
            state=backends['a'].__getstate__();assert state['_executor'] is None and state['_executor_provider'] is None
        for e in Executor.made:
            if mode!='independent':assert 'tage' in e.args[1]
            if mode=='configuration':assert all(set(q)==set(e.args[2]) for q in e.requests)
    assert all(e.closed==1 for e in Executor.made)


def test_different_physics_separates_workers_and_releases_old(monkeypatch):
    import chromorph.spectral as spectral
    Executor.made=[];monkeypatch.setattr(spectral,'ProcessPoolExecutor',Executor)
    with build('configuration') as s:
        e=s.prepare();v=s.registry.unpack();e.component_fluxes(v);old=Executor.made[0]
        s.components[0].sed.configuration['dust_type']=4
        e.component_fluxes(v);assert len(Executor.made)==2 and old.closed==0
        s.components[1].sed.configuration['dust_type']=4
        e.component_fluxes(v);assert len(Executor.made)==2 and old.closed==1
        s.sed_execution='independent'
        with pytest.raises(RuntimeError,match='fresh prepared'):e.component_fluxes(v)


def test_shared_worker_rejects_incomplete_request(monkeypatch):
    import chromorph.sed as sed
    monkeypatch.setattr(sed,'_FSPS_INPUT_KEYS',frozenset(['tage','logzsol','dust2']))
    with pytest.raises(ValueError,match='complete'):sed._evaluate_fsps_profiled({'tage':1.,'logzsol':-.3})


def test_legacy_stellar_pickle_ownership_migrates():
    sed=FSPSStellarSED();state=sed.__getstate__()
    for key in ['_executor_provider','_owns_executor','_initialize_from_request','_reported_worker_pids']:state.pop(key,None)
    state['metrics']={'fsps_calls':0,'photometry_calls':0}
    restored=FSPSStellarSED.__new__(FSPSStellarSED);restored.__setstate__(state)
    assert restored._owns_executor and restored._executor_provider is None
    assert restored.metrics['unit_flux_cache_misses']==0


def test_execution_configuration_is_explicit_and_does_not_change_parameter_layout():
    from chromorph.config import build_scene
    config=dict(schema_version=3,components=[dict(name='a',spatial='sersic',sed=dict(model='free'))])
    with build_scene(config,observations()) as legacy:
        assert legacy.sed_execution=='independent'
        order=legacy.registry.names()
    config['fitting']=dict(sed_execution='configuration')
    with build_scene(config,observations()) as pooled:
        assert pooled.sed_execution=='configuration' and pooled.registry.names()==order
    config['fitting']['sed_execution']='unsafe_shared_state'
    with pytest.raises(ValueError,match='spectral execution'):build_scene(config,observations())
