"""HELD two-new-point diagnostic with a fresh public fixture.

This file imports no GSAS-II module until run() is explicitly called. It
never replays the prior seven-row renderer or changes old artifacts.
"""
import hashlib
import inspect
import json
import math as mathlib
from pathlib import Path
from types import CodeType
import os

import numpy as np



def digest(raw): return hashlib.sha256(raw).hexdigest()


def array_summary(value):
    a=np.asarray(value)
    if a.dtype.hasobject: return dict(dtype=a.dtype.str, shape=list(a.shape), opaque=True)
    return dict(dtype=a.dtype.str, shape=list(a.shape), sha256=digest(a.tobytes()),
                mask_count=int(np.count_nonzero(np.ma.getmaskarray(value))))


def code_named(code, name):
    matches=[]
    def visit(c):
        if c.co_name==name: matches.append(c)
        for child in c.co_consts:
            if isinstance(child,CodeType): visit(child)
    visit(code)
    if len(matches)!=1: raise ValueError('Expected one exact nested observer code')
    return matches[0]



def new_points(source):
    points=np.zeros((2,len(source.radii)),np.float64);points[:,0]=[.02,.03]
    for point in points:source.check(point)
    if np.any(np.isin(points[:,0],[0.,.01])):
        raise ValueError('Diagnostic cannot use the original zero/0.01 amplitudes')
    return points


def run(output):
    from pnc_qualification_support import Calls, Evidence, save_rendered, write_json
    from GSASII import GSASIIstrMath as math
    from pnc_native_qualification import fixture
    from gpx_recipe.structural_live.optimization import native_pnc_forward as pnc
    from gpx_recipe.structural_live.optimization import native_profile_capture as capture
    from gpx_recipe.live import native_cw_peak_batch as cw
    from gpx_recipe.symmetry.runtime import native_stack
    from gpx_recipe.preparation.profile_dispatch import FilteredProfile
    from gpx_recipe.preparation import structural_examples as examples
    import time
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    evidence=Evidence(out/'arrays');events=[];errors=[];native_events=[];scope_events=[]
    runtime=native_stack()
    if runtime['native_stack_sha256']!='351a749258b3cb9921107b2ffc4c67ce33be73816876447050311bbf5bcb6b39':
        raise ValueError('Native stack differs from bound predecessor')
    if digest(inspect.getsource(math.G2pwd.getFCJVoigt3).encode())!='263ea0a0e0a337dd89c74de570f924a23d35648c05f9f90c3e8f334c9e698c82':
        raise ValueError('Native scalar wrapper differs from the one-bin proof')
    write_json(out/'RUNTIME.json',runtime)
    setup=dict(profile=2,structure_factor=2,scalar_peak=5000,batch=0,batch_kernel_rows=0,geometry_labels=0)
    calls=Calls(out,dict(profile=math.getPowderProfile,structure_factor=math.StructureFactor2,
        scalar_peak=math.G2pwd.getFCJVoigt3,batch=cw.NativeCWPeakBatch.render,
        geometry_labels=examples.geometry_labels),setup)
    with calls.stage('fresh_public_fixture_preparation'):
        source,originals=fixture(out/'fresh-fixture')
    setup_counts=calls.snapshot()
    points=new_points(source)
    evidence.arrays('points',points=points)
    calls.maxima=dict(profile=5,structure_factor=5,scalar_peak=10000,batch=2,batch_kernel_rows=5000,geometry_labels=2)
    original_native=source.native;original_capture=pnc.capture_rietveld_response;original_factory=pnc.for_source
    completed_profiles=0;aborted_profile_events=0;short_windows=0;completed_scalar_kernels=0;unknown_scalar_returns=0
    driver_code=math.getPowderProfile.__code__
    wrapper_code=math.G2pwd.getFCJVoigt3.__code__
    observer=code_named(capture._capture_response.__code__,'observed')
    def emit():
        write_json(out/'DIAGNOSTICS.json',dict(capture_errors=errors,observer_events=events,
            native_calls=native_events,completed_profile_returns=completed_profiles,
            aborted_or_none_profile_returns=aborted_profile_events,scope_events=scope_events,
            short_window_wrapper_returns=short_windows,completed_scalar_Fortran_returns=completed_scalar_kernels,
            unknown_scalar_returns=unknown_scalar_returns,
            counts=calls.snapshot()))
        write_json(out/'COUNTS.json',dict(calls.snapshot(),stages=calls.stages,maxima=calls.maxima,
            scalar_wrapper_returns=calls.scalar_returns,
            completion_counter_scope='two new points; setup counters recorded separately'))
    def tracked_native(p):
        event=dict(entered=True,returned=False,failed=False);native_events.append(event);emit()
        try:
            result=original_native(p)
            evidence.arrays('native_return_'+str(len(native_events)),point=p,curve=result)
            event['returned']=True;emit();return result
        except BaseException as error:
            event.update(failed=True,error=dict(type=type(error).__name__,message=str(error)));emit();raise
    def tracked_capture(*args,**kw):
        try:return original_capture(*args,**kw)
        except BaseException as error:
            errors.append(dict(type=type(error).__name__,message=str(error)));emit();raise
    def watch(frame,event,value):
        nonlocal completed_profiles,aborted_profile_events,short_windows,completed_scalar_kernels,unknown_scalar_returns
        if frame.f_code in calls.targets:
            calls.event(frame,event,value)
            if frame.f_code is driver_code and event=='return':
                if isinstance(value,tuple) and len(value)==2:completed_profiles+=1
                else:aborted_profile_events+=1
            if frame.f_code is wrapper_code and event=='return':
                if (len(frame.f_locals['xdata'])<=1 and type(value)is tuple and len(value)==2
                        and type(value[0])is float and value[0]==0. and not np.signbit(value[0])
                        and type(value[1])is float and value[1]==1.):short_windows+=1
                elif (len(frame.f_locals['xdata'])>1 and type(value)is tuple and len(value)==2
                        and np.asarray(value[0]).shape==(len(frame.f_locals['xdata']),)
                        and np.isfinite(value[0]).all()):completed_scalar_kernels+=1
                else:unknown_scalar_returns+=1
        if frame.f_code is observer and event=='return':
            parent=frame.f_back;local=parent.f_locals if parent is not None else {}
            item=dict(returned=value is not None,parent_is_driver=parent is not None and parent.f_code is driver_code)
            for key in ('phase','im','useMP','iref','iBeg','iFin'):
                val=local.get(key)
                if isinstance(val,np.generic):val=val.item()
                if type(val) is float and not mathlib.isfinite(val):val=repr(val)
                if val is None or type(val) in (bool,int,float,str):item[key]=val
            args=frame.f_locals.get('args')
            if args:item['argument_axis']=array_summary(args[-1])
            if 'result' in frame.f_locals:
                item['raw_profile']=array_summary(frame.f_locals['result'][0])
            if len(events)<16 or value is None:events.append(item)
    source.native=tracked_native;pnc.capture_rietveld_response=tracked_capture
    started=time.monotonic()
    before_pair=calls.snapshot()
    engines=[]
    def tracked_factory(s,rows):
        engine=original_factory(s,rows)
        if engine is None: raise ValueError('Two new same-cell points did not select the PNC adapter')
        engines.append(engine)
        original_scope=engine._scope
        def tracked_scope():
            try:
                value=original_scope();scope_events.append(dict(returned=True));return value
            except BaseException as error:
                scope_events.append(dict(returned=False,type=type(error).__name__,message=str(error)));emit();raise
        engine._scope=tracked_scope
        return engine
    pnc.for_source=tracked_factory
    summary=dict(schema='radar-one-new-PNC-capture-diagnostic/v1',status='failed',
        scientific_qualification=False,point_amplitudes=[.02,.03],
        fresh_public_fixture=True,originals=originals,setup_counts=setup_counts)
    try:
        with FilteredProfile(watch,(*calls.targets,observer)):
            value=examples.render_native(source,points,kind='PNC',check_indices=set(),progress=lambda *a:None)
        if len(engines)!=1:raise ValueError('Expected one adapter for the real renderer entrypoint')
        engine=engines[0]
        save_rendered(evidence,value,points,engine)
        emit()
        summary.update(status='completed_diagnostic',engine=engine.diagnostics())
    except BaseException as error:
        summary['error']=dict(type=type(error).__name__,message=str(error))
        raise
    finally:
        source.native=original_native;pnc.capture_rietveld_response=original_capture;pnc.for_source=original_factory
        calls.stages.append(dict(name='two_new_diagnostic_points',before=before_pair,
            after=calls.snapshot(),seconds=time.monotonic()-started))
        emit()
        summary.update(counts=calls.snapshot(),seconds=time.monotonic()-started,
                       native_calls=native_events,capture_errors=errors)
        write_json(out/'RESULT.json',summary)
        for path,expected in originals.items():
            if digest(Path(path).read_bytes())!=expected:
                raise ValueError('Fresh fixture source input changed')
        files=[p for p in out.rglob('*') if p.is_file()]
        if len(files)>64 or sum(p.stat().st_size for p in files)>8*1024**2:
            raise ValueError('Diagnostic output exceeded64files/8MiB bound')


def test_fresh_PNC_capture_diagnostic(tmp_path):
    """Explicit-only diagnostic test; completion never grants full qualification."""
    output=Path(os.environ.get('PNC_QUALIFICATION_OUTPUT',str(tmp_path/'diagnostic')))
    try:run(output)
    except BaseException as error:
        if output.is_dir():
            (output/'ERROR.json').write_text(json.dumps(dict(type=type(error).__name__,message=str(error)),indent=2)+'\n')
        raise
