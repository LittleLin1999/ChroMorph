"""Independent spectral states; flux/mass-only proposals need no synthesis."""
import time
from concurrent.futures import ThreadPoolExecutor
from .sed import FSPSStellarSED,_initialize_fsps
from concurrent.futures import ProcessPoolExecutor
from threading import Lock
import multiprocessing


class SpectralEngine:
    def __init__(self,scene,*,workers=1):
        self.scene=scene;self.workers=int(workers);self._unit={};self.pool=None;self.backends={};self._sources={}
        self.mode=getattr(getattr(scene,'model',scene),'sed_execution','independent')
        if self.mode not in {'independent','initialized','configuration'}:raise ValueError('Unknown spectral execution mode')
        self._executors={};self._executor_lock=Lock()
        if self.workers<1:raise ValueError('Spectral workers must be positive')
        self.metrics=dict(physical_worker_starts=0,shape_evaluations=0,parallel_batches=0,unit_hits=0,unit_misses=0,flux_calls=0,wall_seconds=0.,parent_cpu_seconds=0.)

    def _borrow_executor(self,configuration,initial_parameters):
        if initial_parameters is None:raise ValueError('Shared worker requires the complete physical request')
        keys=tuple(sorted(initial_parameters));key=(tuple(sorted(configuration.items())),keys)
        with self._executor_lock:
            if key not in self._executors:
                self._executors[key]=ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context('spawn'),
                    initializer=_initialize_fsps,initargs=(dict(configuration),dict(initial_parameters),keys))
                self.metrics['physical_worker_starts']+=1
            return self._executors[key]

    def _prune_executors(self):
        active={id(b._executor) for b in self.backends.values() if b._executor is not None}
        for key,pool in list(self._executors.items()):
            if id(pool) not in active:pool.shutdown(wait=True);del self._executors[key]

    def fluxes(self,values):
        if getattr(getattr(self.scene,'model',self.scene),'sed_execution','independent')!=self.mode:
            raise RuntimeError('Changing spectral execution mode requires a fresh prepared evaluator')
        started=time.perf_counter();cpu=time.process_time();self.metrics['flux_calls']+=1
        try:return self._fluxes(values)
        finally:
            self.metrics['wall_seconds']+=time.perf_counter()-started
            self.metrics['parent_cpu_seconds']+=time.process_time()-cpu

    def _fluxes(self,values):
        scene=self.scene;pending=[];answers={}
        throughputs=tuple((o.band,getattr(o.throughput,'fingerprint',None) or id(o.throughput)) for o in scene.observations)
        for component in scene.components:
            sed=component.sed
            if isinstance(sed,FSPSStellarSED) and type(sed).fluxes is FSPSStellarSED.fluxes:
                token=(id(sed),tuple(sorted(sed.configuration.items())),sed.sfh,sed.dust,sed.nebular,id(getattr(sed,'library',None)),getattr(sed,'experimental',None),getattr(sed,'fallback',None))
                if self._sources.get(component.name)!=token:
                    old=self.backends.pop(component.name,None)
                    if old is not None:old.close()
                    self.backends[component.name]=sed.prepared_copy();self._sources[component.name]=token
                    self.backends[component.name]._initialize_from_request=self.mode!='independent'
                    if self.mode=='configuration':self.backends[component.name]._executor_provider=self._borrow_executor
                sed=self.backends[component.name]
                if hasattr(sed,'library'):
                    for o in scene.observations:o.ensure_frozen()
                    sed._domain_authorized=sed.library.authorizes(values,component.name,scene.observations)
                key=(id(sed),sed._shape_key(values,component.name,scene.context),throughputs,getattr(sed,'_domain_authorized',None))
                previous=self._unit.get(component.name)
                if previous is None or previous[0]!=key:
                    pending.append((component,key));self.metrics['unit_misses']+=1
                else:self.metrics['unit_hits']+=1
            else:answers[component.name]=sed.fluxes(values,component.name,scene.observations,scene.context)
        def evaluate(item):
            c,key=item
            return c.name,key,self.backends[c.name].unit_fluxes(values,c.name,scene.observations,scene.context)
        if len(pending)>1 and self.workers>1:
            if self.pool is None:self.pool=ThreadPoolExecutor(max_workers=self.workers)
            evaluated=self.pool.map(evaluate,pending);self.metrics['parallel_batches']+=1
        else:evaluated=map(evaluate,pending)
        for name,key,unit in evaluated:self._unit[name]=(key,dict(unit));self.metrics['shape_evaluations']+=1
        for c in scene.components:
            if isinstance(c.sed,FSPSStellarSED) and type(c.sed).fluxes is FSPSStellarSED.fluxes:answers[c.name]={b:10**values[c.name+'.sed.log_mass']*f for b,f in self._unit[c.name][1].items()}
        if self._executors:self._prune_executors()
        if self.mode!='configuration':self.metrics['physical_worker_starts']=sum(b.metrics.get('executor_starts',0) for b in self.backends.values())
        return answers

    def close(self):
        if self.pool is not None:self.pool.shutdown(wait=True);self.pool=None
        for backend in self.backends.values():
            backend.close();backend._executor_provider=None
        for pool in self._executors.values():pool.shutdown(wait=True)
        self._executors.clear()
        self.backends.clear();self._sources.clear();self._unit.clear()
