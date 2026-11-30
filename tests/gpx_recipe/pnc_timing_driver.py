"""Held test-only matched PNC driver. Import performs no native work.

This file has no science-running command-line entry. A future reviewed owned
wrapper must bind the raw qualification, sources and resource limits before
calling run_case. It does not modify application defaults or native functions.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import stat

import numpy as np

VARIANTS = ('native', 'records', 'raw')
WORKLOADS = ('repeated32', 'paired8', 'unique8')
VARIANT_ORDER = (('native','records','raw'), ('records','raw','native'),
    ('raw','native','records'), ('native','raw','records'), ('raw','records','native'))
WORKLOAD_ORDER = (('repeated32','paired8','unique8'), ('paired8','unique8','repeated32'),
    ('unique8','repeated32','paired8'), ('repeated32','unique8','paired8'),
    ('unique8','paired8','repeated32'))
MAXIMUM_PROFILES = 512
MAXIMUM_OUTPUT_BYTES = 32*1024**2
MAXIMUM_FILES = 512
ATOMIC_JSON_TEMPORARIES = frozenset(name+'.tmp' for name in
    ('PROGRESS.json','CASE.json','CHILD.json','RESULT.json','PREFLIGHT.json','PARITY.json','SUMMARY.json'))


def write_json(path, value):
    path = Path(path)
    pending = path.with_name(path.name+'.tmp')
    with pending.open('w') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    pending.replace(path)


def retention(root):
    root=Path(root)
    if not stat.S_ISDIR(root.lstat().st_mode):
        raise ValueError('Timing output root must be an ordinary directory')
    count=size=0
    for path in root.rglob('*'):
        try:
            observed=path.lstat()
        except FileNotFoundError:
            # write_json atomically replaces only these known private
            # temporaries. A concurrent rename may remove the directory
            # entry between scandir and lstat; stable outputs must not vanish.
            if path.name in ATOMIC_JSON_TEMPORARIES:continue
            raise
        if stat.S_ISLNK(observed.st_mode):
            raise ValueError('Timing output must not contain symbolic links')
        if stat.S_ISREG(observed.st_mode):
            count+=1;size+=observed.st_size
        elif not stat.S_ISDIR(observed.st_mode):
            raise ValueError('Timing output contains an unsupported file type')
    if count>MAXIMUM_FILES or size>MAXIMUM_OUTPUT_BYTES:
        raise ValueError('Timing output retention exceeded')
    return dict(files=count, bytes=size)


class Deadline:
    def __init__(self, seconds, clock=time.monotonic):
        if type(seconds) not in (int,float) or not np.isfinite(seconds) or not 0<seconds<=240:
            raise ValueError('At most240 seconds of native work may be granted')
        self.clock=clock; self.end=clock()+seconds

    def check(self):
        if self.clock()>=self.end:
            raise TimeoutError('PNC timing body deadline expired')


def points(workload, source):
    if source.mode_dimensions!=2 or source.cell_dimensions!=3 or len(source.radii)!=5:
        raise ValueError('Exact qualified public mode/cell layout required')
    if workload=='repeated32':
        rows=np.zeros((32,5),np.float64)
        rows[:,0]=np.arange(32,dtype=np.float64)*(np.float64(.03)/np.float64(31))
    elif workload=='paired8':
        rows=np.zeros((8,5),np.float64)
        rows[:,0]=[0,.03]*4
        rows[:,2]=[0,0,.0001,.0001,-.0001,-.0001,.0002,.0002]
    elif workload=='unique8':
        rows=np.zeros((8,5),np.float64);rows[:,0]=.01
        rows[:,2]=np.float64(-.0001)+np.arange(8,dtype=np.float64)*(np.float64(.0003)/np.float64(7))
    else:
        raise ValueError('Unknown fixed timing workload')
    for row in rows:
        source.check(row)
    rows.flags.writeable=False
    return rows


def expected(variant, workload):
    if variant not in VARIANTS or workload not in WORKLOADS:
        raise ValueError('Unknown timing case')
    n=32 if workload=='repeated32' else 8
    active=variant!='native' and workload!='unique8'
    captures=(1 if workload=='repeated32' else 4) if active else 0
    hits=(31 if workload=='repeated32' else 4) if active else 0
    fallback=n-captures-hits
    checks=2 if active else 0
    return dict(rows=n, setup_profiles=2, profiles=captures+fallback+checks,
        total_profiles=2+captures+fallback+checks, SF=2+n+checks,
        captures=captures,hits=hits,fallbacks=fallback,checks=checks,
        cache_entries=min(captures,2),evictions=max(captures-2,0),
        batch_calls=captures+hits if variant=='records' else 0,
        raw_sum_calls=captures+hits if variant=='raw' else 0)


def roster():
    return [dict(repeat=r+1, variant=v, workload=w, child=r*3+i,
                 id=f'r{r+1}-{v}-{w}', expected=expected(v,w))
            for r in range(5) for i,v in enumerate(VARIANT_ORDER[r])
            for w in WORKLOAD_ORDER[r]]


def prepare_fixture(root):
    """Original public fixture with identical setup-only lightweight counts."""
    from pnc_raw_window_qualification import fixture
    from gpx_recipe.preparation.profile_dispatch import FilteredProfile
    from GSASII import GSASIIstrMath as native
    names={native.getPowderProfile.__code__:'profile',native.StructureFactor2.__code__:'SF'}
    entered=dict(profile=0,SF=0);returned=entered.copy()
    def event(frame,kind,value):
        name=names[frame.f_code]
        if kind=='call':
            entered[name]+=1
            if entered[name]>2:raise RuntimeError('Fixture exceeded2 native setup calls')
        elif kind=='return':returned[name]+=1
    with FilteredProfile(event,tuple(names)):
        source,inputs=fixture(root)
    proof=dict(entered=entered,returned=returned)
    if entered!=dict(profile=2,SF=2) or returned!=entered:
        raise RuntimeError('Fixture setup call contract differs')
    return source,inputs,proof


class ForwardCalls:
    """Cheap source.native boundary counts; no native function wrapping."""
    def __init__(self,maximum):
        if type(maximum)is not int or not 1<=maximum<=MAXIMUM_PROFILES:
            raise ValueError('Bounded remaining native-profile allocation required')
        self.maximum=maximum;self.entered=0;self.completed=0
        self.last_result=None;self.last_label=None;self.forward_cpu_ns=0
        self.engine_depth=0;self.has_engine=False
        self.check_cpu_ns=0;self.factory_wall_ns=0
        self.last_engine_result=None;self.last_engine_point=None;self.last_native_point=None

    @contextmanager
    def own(self,source):
        present='native' in source.__dict__
        old_value=source.__dict__.get('native');original=source.native
        def counted(point):
            if self.entered>=self.maximum:
                raise RuntimeError('Native-profile allocation exhausted before entry')
            self.entered+=1;start=time.process_time_ns()
            try:
                value=original(point)
                self.completed+=1;self.last_result=value;self.last_native_point=np.array(point,copy=True)
                return value
            finally:
                if not self.engine_depth:
                    elapsed=time.process_time_ns()-start
                    if self.has_engine:self.check_cpu_ns+=elapsed
                    else:self.forward_cpu_ns+=elapsed
        source.native=counted
        try:
            yield self
        finally:
            if source.native is not counted:
                raise RuntimeError('Timing source-native delegate lost ownership')
            if present:source.native=old_value
            else:del source.native

    def factory(self,original):
        def create(source,rows):
            began=time.perf_counter_ns()
            try:engine=original(source,rows)
            finally:self.factory_wall_ns+=time.perf_counter_ns()-began
            if engine is None:return None
            self.has_engine=True
            calls=self
            class TimedEngine:
                def evaluate(self,point):
                    start=time.process_time_ns();calls.engine_depth+=1
                    try:
                        value=engine.evaluate(point);calls.last_result=value
                        calls.last_engine_result=value;calls.last_engine_point=np.array(point,copy=True)
                        return value
                    finally:
                        calls.engine_depth-=1
                        calls.forward_cpu_ns+=time.process_time_ns()-start
                def diagnostics(self):return engine.diagnostics()
            return TimedEngine()
        return create


class RowSink:
    """Flush returned rows outside forward timers, including partial cases."""
    def __init__(self,root,source,rows,calls,deadline):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=False)
        self.source=source;self.calls=calls;self.deadline=deadline
        x=source.fast.x;inst=source.fast.slow.hist.data['Instrument Parameters'][0]
        q=2*np.pi/np.asarray(source.fast.native.lattice.Pos2dsp(inst,x),np.float64)
        self.order=np.argsort(q);self.q=q[self.order]
        if not np.isfinite(self.q).all() or np.any(self.q<=0) or np.any(np.diff(self.q)<=0):
            raise ValueError('Exact positive ordered Q grid required')
        np.save(self.root/'points.npy',rows,allow_pickle=False)
        np.save(self.root/'q.npy',self.q,allow_pickle=False)
        self.curves=np.lib.format.open_memmap(self.root/'curves.npy',mode='w+',dtype=np.float64,shape=(len(rows),len(x)))
        self.labels=np.lib.format.open_memmap(self.root/'labels.npy',mode='w+',dtype=np.int32,shape=(len(rows),2))
        self.complete=np.lib.format.open_memmap(self.root/'complete.npy',mode='w+',dtype=np.bool_,shape=(len(rows),))
        self.curves[:]=np.nan;self.labels[:]=0;self.complete[:]=False
        self.completed=0;self.persistence_ns=0
        for a in (self.curves,self.labels,self.complete):a.flush()

    def progress(self,state,index):
        start=time.perf_counter_ns()
        if state!='rendering' or type(index)is not int or index!=self.completed+1:
            raise ValueError('Renderer row progress lost its original order')
        curve=np.asarray(self.calls.last_result)
        label=np.asarray(self.calls.last_label)
        if curve.shape!=(self.curves.shape[1],) or label.shape!=(2,):
            raise ValueError('Returned row contract differs')
        self.curves[index-1]=curve[self.order];self.labels[index-1]=label
        self.curves.flush();self.labels.flush()
        if index==1:
            n=self.source.fast.native
            bg=n.histo_phases[0][self.source.fast.slow.hist.name]['Data'][4]
            np.save(self.root/'background.npy',np.asarray(bg,np.float64)[self.order],allow_pickle=False)
        self.complete[index-1]=True;self.complete.flush();self.completed=index
        write_json(self.root/'PROGRESS.json',dict(rows=self.completed,
            native_entered=self.calls.entered,native_completed=self.calls.completed,
            persistence_ns=self.persistence_ns))
        self.persistence_ns+=time.perf_counter_ns()-start
        self.deadline.check()


def run_case(root,variant,workload,*,fixture,examples,factory,deadline,profile_allocation,scratch_parent=None):
    """One fresh context and native row set; called only by a future wrapper.

    fixture is the original pinned public fixture with its2 setup calls
    independently counted by the wrapper. Save-before-gates is intentional.
    """
    from pnc_timing_isolation import isolated_renderer
    spec=expected(variant,workload);case=Path(root)
    record=dict(schema='radar-PNC-timing-case/v1',variant=variant,workload=workload,
                state='incomplete',expected=spec)
    calls=ForwardCalls(profile_allocation);sink=None;value=None;primary_error=None
    scratch=tempfile.TemporaryDirectory(prefix='pnc-timing-fixture-',dir=scratch_parent)
    scratch_path=Path(scratch.name)/'fixture'
    started=time.perf_counter_ns();cpu=time.process_time_ns()
    try:
        deadline.check();begin=time.perf_counter_ns();cpu_begin=time.process_time_ns()
        source,inputs,setup=fixture(scratch_path)
        if setup!={'entered':{'profile':2,'SF':2},'returned':{'profile':2,'SF':2}}:
            raise ValueError('Fresh fixture did not prove exactly2 setup profiles/SF')
        record['setup_calls']=setup
        record['preparation_seconds']=(time.perf_counter_ns()-begin)/1e9
        record['preparation_cpu_seconds']=(time.process_time_ns()-cpu_begin)/1e9
        rows=points(workload,source);before_artifacts=time.perf_counter_ns()
        sink=RowSink(case,source,rows,calls,deadline)
        record['artifact_initialization_seconds']=(time.perf_counter_ns()-before_artifacts)/1e9
        render=isolated_renderer(examples,calls.factory(factory))
        original_labels=render.__globals__['geometry_labels']
        def label(s,p):
            result=original_labels(s,p);calls.last_label=result;return result
        render.__globals__['geometry_labels']=label
        record['input_hashes']=inputs
        check_indices={0,len(rows)-1} if spec['checks'] else set()
        if __import__('sys').getprofile() is not None:
            raise RuntimeError('Timing forward interval must have no external profiler')
        with calls.own(source):
            start=time.perf_counter_ns()
            value=render(source,rows,kind='PNC',check_indices=check_indices,progress=sink.progress)
            record['renderer_inclusive_seconds']=(time.perf_counter_ns()-start)/1e9
        # Save the authoritative returned arrays before any acceptance gate.
        with (case/'RETURN.npz').open('wb') as stream:
            np.savez(stream,points=rows,q=value['q'],curves=value['curves'],
                     labels=value['labels'],background=value['background'])
            stream.flush();os.fsync(stream.fileno())
        record['renderer']=value['renderer'];record['timing_seconds']=value['timing_seconds']
        record['native_checks']=value['native_checks'];record['regenerated']=value['regenerated']
        record['forward_cpu_seconds']=calls.forward_cpu_ns/1e9
        record['independent_check_cpu_seconds']=calls.check_cpu_ns/1e9
        record['factory_seconds']=calls.factory_wall_ns/1e9
        record['preparation_plus_renderer_seconds']=record['preparation_seconds']+record['renderer_inclusive_seconds']
        persistence=sink.persistence_ns/1e9
        estimate=record['renderer_inclusive_seconds']-persistence
        if estimate<0:raise ValueError('Persistence interval exceeds renderer interval')
        record['renderer_compute_estimate_seconds']=estimate
        record['app_compute_estimate_seconds']=record['preparation_seconds']+estimate
        record['timing_scope']='Instrumented totals retained; app compute estimate excludes measured diagnostic row persistence, not a production latency claim.'
        if calls.entered!=spec['profiles'] or calls.completed!=calls.entered:
            raise ValueError('Actual native-profile counts differ from the fixed case')
        if value['native_checks']!=spec['checks'] or value['original_only'] or value['regenerated']:
            raise ValueError('Unexpected independent-check fallback or regeneration')
        if spec['captures']:
            d=value['renderer']
            if d['captures']!=spec['captures'] or d['hits']!=spec['hits'] or d['disabled']:
                raise ValueError('Expected repeated-cell cache was not used')
            if d['full_native_calls']!=spec['captures']+spec['fallbacks']:
                raise ValueError('Adapter native count differs')
            if d['structure_factor_only_calls']!=spec['hits']:
                raise ValueError('Adapter direct-SF count differs')
            if variant=='raw' and (d['raw_window_sum_calls']!=spec['raw_sum_calls'] or d['cached_peak_fortran_calls']!=0):
                raise ValueError('Raw sum/Fortran distinction lost')
            if variant=='records' and d['batch_calls']!=spec['batch_calls']:
                raise ValueError('Records batch count differs')
            if d['cache_entries']!=spec['cache_entries'] or d['evictions']!=spec['evictions'] or d['numeric_cache_bytes']>64*1024**2:
                raise ValueError('Bounded cache inventory differs')
            expected_bypasses={} if not spec['fallbacks'] else {'cell not selected for repeated-cell reuse':spec['fallbacks']}
            if d['bypasses']!=expected_bypasses:
                raise ValueError('Unexpected accelerator bypass')
        elif value['renderer']!={'method':'original native profile'}:
            raise ValueError('Original-only case constructed an accelerator')
        for name in ('q','curves','background'):
            if value[name].dtype!=np.dtype('float64') or not np.isfinite(value[name]).all():
                raise ValueError('Nonfinite or changed dtype for returned '+name)
        if value['curves'].shape!=(spec['rows'],701) or sink.completed!=spec['rows']:
            raise ValueError('Incomplete fixed row/grid output')
        if value['labels'].shape!=(spec['rows'],2) or value['labels'].dtype!=np.dtype('int32'):
            raise ValueError('Original label contract differs')
        if not np.array_equal(value['curves'],sink.curves) or not np.array_equal(value['labels'],sink.labels):
            raise ValueError('Durable row evidence differs from renderer return')
        record['state']='returned_case_gates_passed';deadline.check()
        return record
    except BaseException as error:
        primary_error=error
        record['error']=dict(type=type(error).__name__,message=str(error))
        raise
    finally:
        record['native_entered']=calls.entered;record['native_completed']=calls.completed
        record['case_wall_seconds']=(time.perf_counter_ns()-started)/1e9
        record['case_cpu_seconds']=(time.process_time_ns()-cpu)/1e9
        record['rows_durable']=0 if sink is None else sink.completed
        record['persistence_seconds']=0 if sink is None else sink.persistence_ns/1e9
        record['regenerable_scratch_files']={str(p.relative_to(scratch_path)):dict(
            bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in scratch_path.rglob('*') if p.is_file() and not p.is_symlink()}
        record['scratch_policy']='Fresh public fixture GPXs/context only; temporary directory removed after hash inventory. All returned scientific arrays remain in output.'
        try:
            case.mkdir(parents=True,exist_ok=True)
            if primary_error is not None:
                partial={}
                for key,value in [('last_native',calls.last_result),('last_engine',calls.last_engine_result),
                                  ('last_native_point',calls.last_native_point),('last_engine_point',calls.last_engine_point)]:
                    if value is not None:partial[key]=np.asarray(value)
                if partial:
                    with (case/'LAST-RETURNS.npz').open('wb') as stream:
                        np.savez(stream,**partial);stream.flush();os.fsync(stream.fileno())
            write_json(case/'CASE.json',record)
            retention(case)
        except BaseException as error:
            if primary_error is None:raise
            # Reporting failure must never replace the original science or
            # deadline exception. The parent also retains child stderr.
            record['finalization_error']=dict(type=type(error).__name__,message=str(error))
            try:write_json(case/'CASE.json',record)
            except BaseException:pass
        finally:
            scratch.cleanup()


def compare_saved(first,second):
    """No native calls: compare all saved scientific outputs, byte for byte."""
    result={}
    with np.load(first,allow_pickle=False) as a,np.load(second,allow_pickle=False) as b:
        if set(a.files)!=set(b.files) or set(a.files)!={'points','q','curves','labels','background'}:
            raise ValueError('Saved comparison keys differ')
        for key in sorted(a.files):
            x,y=a[key],b[key]
            same=x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes() and np.isfinite(x).all() and np.isfinite(y).all()
            result[key]=dict(equal=same,shape=list(x.shape),dtype=x.dtype.str,
                first_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                second_sha256=hashlib.sha256(y.tobytes()).hexdigest())
    return result
