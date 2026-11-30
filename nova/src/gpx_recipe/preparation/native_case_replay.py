"""Single saved two-state PXC replay with retained comparisons and timings.

No GSAS, native profile, atomic-state builder or learned model is imported.
Kernel-bank preparation/capture costs are explicitly outside these timings.
"""
from pathlib import Path
import json
import os
import time
import numpy as np
from .completed_native_case import CompletedCase, FIELD_KEYS
from . import p1_batched_structure_factors as sf
from . import native_window_store as store

SCHEMA='radar-saved-two-state-PXC-replay/v1'


def _save(path,values):
    with path.open('xb')as f:
        np.savez_compressed(f,**values);f.flush();os.fsync(f.fileno())


def _json(path,value):
    with path.open('x')as f:
        json.dump(value,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())


def relative_error(predicted,reference):
    if predicted.dtype!=np.float64 or reference.dtype!=np.float64 or predicted.shape!=reference.shape or not np.isfinite(predicted).all()or not np.isfinite(reference).all():raise ValueError('Same finite float64 arrays required')
    norm=float(np.linalg.norm(reference));peak=float(np.max(np.abs(reference),initial=0.))
    if norm==0 or peak==0:return dict(resolved=False,relative_L2=None,peak_scaled=None)
    d=predicted-reference
    return dict(resolved=True,relative_L2=float(np.linalg.norm(d))/norm,peak_scaled=float(np.max(np.abs(d),initial=0.))/peak)


def parity(predicted,reference,*,tolerance=1e-8,difference_floor=1e-12):
    if type(tolerance)is not float or not 0<tolerance<=1e-8 or type(difference_floor)is not float or not 0<difference_floor<=1e-12:raise ValueError('Explicit bounded numerical criteria required')
    if predicted.ndim!=2 or predicted.shape[0]!=2:raise ValueError('Zero/current pair required')
    values={name:relative_error(predicted[i],reference[i])for i,name in enumerate(('zero','current'))}
    delta=reference[1]-reference[0];scale=float(np.linalg.norm(reference[0]));resolved=float(np.linalg.norm(delta))>difference_floor*scale
    values['difference']=relative_error(predicted[1]-predicted[0],delta)if resolved else None
    values['difference_resolved']=resolved
    values['passed']=resolved and all(v['resolved']and v['relative_L2']<=tolerance and v['peak_scaled']<=tolerance for k,v in values.items()if k in ('zero','current','difference'))
    return values


def replay(case,output,*,tolerance=1e-8,difference_floor=1e-12):
    """Run once and save F2/profile arrays before their numerical gates.

    This is fixed-cell, fixed-scattering, fixed-profile replay, not a generator.
    Partial files are preserved on errors. A failed parity result is returned;
    callers decide any subsequent separately authorized action.
    """
    if type(case)is not CompletedCase:raise TypeError('Validated completed case required')
    case.check();a=case.arrays;m=json.loads(case.metadata);output=Path(output)
    output.mkdir(parents=True,exist_ok=False);timings={};start=time.perf_counter()
    fields={k:a[k]for k in FIELD_KEYS};fields.update(m['scalar']);fields.pop('species')
    t=time.perf_counter();context=sf.prepare(**fields);timings['fast_context_preparation_seconds']=time.perf_counter()-t
    t=time.perf_counter();fast=sf.evaluate(context,a['positions']);timings['fast_F2_seconds']=time.perf_counter()-t
    t=time.perf_counter();_save(output/'F2.npz',dict(predicted=fast['f2'],native=a['native_f2'],predicted_phase=fast['phase_degrees'],native_metric=a['reciprocal_metric']));timings['F2_persistence_seconds']=time.perf_counter()-t
    f2=parity(fast['f2'],a['native_f2'],tolerance=tolerance,difference_floor=difference_floor)
    t=time.perf_counter();bank=store.NativeWindowReader(m['bank']['directory'],expected_complete_sha256=m['bank']['complete_sha256'],binding=m['bank']['binding'],owner_check=case.check);timings['bank_open_integrity_seconds']=time.perf_counter()-t
    try:
        t=time.perf_counter();active=bank.signals(fast['f2'],a['hkl'],binding=m['bank']['binding']);timings['bank_assembly_and_integrity_seconds']=time.perf_counter()-t
    finally:bank.close()
    lo,hi=m['window']['indices'];predicted=np.zeros_like(a['native_profiles']);predicted[:,lo:hi]=active+a['background'][None,lo:hi]
    t=time.perf_counter();_save(output/'profiles.npz',dict(predicted=predicted,native=a['native_profiles'],x=a['x'],q=a['q'],valid=a['valid'],background=a['background'],predicted_difference=predicted[1]-predicted[0],native_difference=a['native_profiles'][1]-a['native_profiles'][0]));timings['profile_persistence_seconds']=time.perf_counter()-t
    profiles=parity(predicted,a['native_profiles'],tolerance=tolerance,difference_floor=difference_floor)
    signal=parity(active,(a['native_profiles']-a['background'][None,:])[:,lo:hi],tolerance=tolerance,difference_floor=difference_floor)
    case.check();timings['total_seconds']=time.perf_counter()-start
    result=dict(schema=SCHEMA,passed=bool(f2['passed']and profiles['passed']and signal['passed']),F2=f2,profile=profiles,active_signal=signal,timings=timings,native_calls=0,new_state_evaluations=0,fast_F2_calls=1,bank_assemblies=1,states=2,case_identity=case.identity,
                scope='Saved fixed-cell P1 nuclear PXC replay only; preparation/native capture excluded; no changing metric/ADP/profile support')
    _json(output/'comparison.json',result);return result
