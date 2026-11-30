"""Synthetic ABI/layout tests. No GSAS/Fortran peak routine is executed."""
from dataclasses import replace
from types import SimpleNamespace
import ctypes,hashlib,os
import numpy as np
import pytest
from gpx_recipe.live import native_cw_peak_batch as m


def fixture():
    x=np.linspace(20.,25.,101)
    p=np.array([[21.00000000001,4.,2.,.01],[21.00000000002,4.,2.,.01],[24.,8.,3.,.02]])
    heights=np.array([2.,0.,-1.]);bounds=np.array([[0,65],[0,65],[30,101]],np.int64)
    ids=np.array([[7,0],[7,1],[9,0]],np.int64)
    return x,p,heights,bounds,ids


def toy(offset,pos,sig,gam,shl):
    return np.asarray((offset+np.float32(pos)*np.float32(.001))*np.float32(sig)+np.float32(gam)-np.float32(shl),np.float32)


class Bridge:
    def __init__(self):self.calls=0;self.seen=[]
    def __call__(self,address,nr,nx,x,p,h,b,maxbins,offset,values,out,points):
        self.calls+=1;count=0
        for i in range(nr):
            lo,hi=b[i];o=np.asarray(x[lo:hi]-p[i,0],np.float32);v=toy(o,*map(np.float32,p[i,1:]))
            self.seen.append((o.copy(),tuple(map(np.float32,p[i,1:]))))
            for j in range(hi-lo):out[lo+j]=out[lo+j]+np.float64(h[i])*np.float64(v[j])
            count+=hi-lo
        points._obj.value=count;return 0


def make(monkeypatch,tmp_path):
    path=tmp_path/'binary';path.write_bytes(b'owned synthetic helper')
    wrapper=lambda:None;driver=lambda:None;kernel=object();compiled=SimpleNamespace(pypsvfcjo=kernel)
    powder=SimpleNamespace(pyd=compiled,getFCJVoigt3=wrapper);math=SimpleNamespace(G2pwd=powder,getPowderProfile=driver)
    bridge=Bridge();lib=SimpleNamespace(native_peak_sum=bridge)
    # This fixture substitutes a float64-only backend. Test the real active
    # scalar policy separately; do not confuse this ABI mock with GSAS parity.
    monkeypatch.setattr(m,'_check_scalar_promotion',lambda:None)
    monkeypatch.setattr(m,'floating_state',lambda:m.DEFAULT_FLOATING)
    monkeypatch.setattr(m,'_bind_native',lambda _: (powder,compiled,kernel,path,object(),123))
    monkeypatch.setattr(m,'_load',lambda:(lib,{'source_sha256':'a'*64},path))
    return m.NativeCWPeakBatch(math),bridge,math


def reference(x,p,h,b,initial):
    out=initial.copy()
    for args,height,(lo,hi) in zip(p,h,b):
        scalars=[ctypes.c_float(float(v)).value for v in args]
        for j in range(lo,hi):
            off=ctypes.c_float(float(x[j])-float(args[0])).value
            value=toy(np.array([off],np.float32),*scalars)[0]
            out[j]=float(out[j])+float(height)*float(value)
    return out


def test_packing_duplicates_position_without_rounding():
    x,p,h,b,ids=fixture();r=m.prepare_records(p,h,b,ids)
    np.testing.assert_array_equal(r.parameters[:,0].view(np.uint64),p[:,0].view(np.uint64))
    np.testing.assert_array_equal(r.parameters[:,1:].view(np.uint64),p.view(np.uint64))
    assert not r.parameters.flags.writeable
    p*=0;np.testing.assert_array_equal(r.row_ids,ids)
    assert r.parameters[0,0]!=0


def test_original_order_ka2_zero_height_and_accumulator(monkeypatch,tmp_path):
    x,p,h,b,ids=fixture();batch,bridge,_=make(monkeypatch,tmp_path);initial=np.linspace(-3,2,len(x))
    observed=batch.render(m.prepare_records(p,h,b,ids),x,scope=m.SCOPE,initial=initial)
    np.testing.assert_array_equal(observed,reference(x,p,h,b,initial))
    assert len(bridge.seen)==3 and batch.diagnostics()['logical_peaks']==3
    assert batch.diagnostics()['native_points']==sum(hi-lo for lo,hi in b)
    assert initial[0]==-3


def test_float64_subtraction_precedes_float32_conversion(monkeypatch,tmp_path):
    x,p,h,b,ids=fixture();batch,bridge,_=make(monkeypatch,tmp_path)
    batch.render(m.prepare_records(p,h,b,ids),x,scope=m.SCOPE)
    np.testing.assert_array_equal(bridge.seen[0][0],np.asarray(x[:65]-p[0,0],np.float32))
    assert bridge.seen[0][1][0]==np.float32(p[0,0])


@pytest.mark.parametrize('change',['dtype','mask','duplicate','order','short','nonfinite'])
def test_invalid_records_reject_before_native(change):
    x,p,h,b,ids=fixture()
    if change=='dtype':p=p.astype(np.float32)
    elif change=='mask':p=np.ma.array(p,mask=False)
    elif change=='duplicate':ids[1]=ids[0]
    elif change=='order':ids[[0,2]]=ids[[2,0]]
    elif change=='short':b[0,1]=b[0,0]+1
    else:p[0,1]=np.nan
    with pytest.raises(m.BatchUnavailable):m.prepare_records(p,h,b,ids)


@pytest.mark.parametrize('key',['observed_F2','derivatives','refinement','multiprocessing','phase_partials'])
def test_nonprofile_scope_never_calls_bridge(monkeypatch,tmp_path,key):
    x,p,h,b,ids=fixture();batch,bridge,_=make(monkeypatch,tmp_path);scope=dict(m.SCOPE);scope[key]=True
    with pytest.raises(m.BatchUnavailable):batch.render(m.prepare_records(p,h,b,ids),x,scope=scope)
    assert bridge.calls==0


def test_manual_malformed_records_cannot_reach_C(monkeypatch,tmp_path):
    x,p,h,b,ids=fixture();batch,bridge,_=make(monkeypatch,tmp_path);r=m.prepare_records(p,h,b,ids)
    bad=replace(r,parameters=r.parameters[:,:4])
    with pytest.raises(m.BatchUnavailable):batch.render(bad,x,scope=m.SCOPE)
    assert bridge.calls==0


def test_window_and_workspace_guard_before_call(monkeypatch,tmp_path):
    x,p,h,b,ids=fixture();batch,bridge,_=make(monkeypatch,tmp_path);r=m.prepare_records(p,h,b,ids)
    with pytest.raises(m.BatchUnavailable):batch.render(r,x[:40].copy(),scope=m.SCOPE)
    with pytest.raises(m.BatchUnavailable):batch.render(r,x,scope=m.SCOPE,maximum_bytes=1)
    assert bridge.calls==0


def test_source_identity_change_stops_call(monkeypatch,tmp_path):
    x,p,h,b,ids=fixture();batch,bridge,math=make(monkeypatch,tmp_path)
    math.G2pwd.getFCJVoigt3=lambda:None
    with pytest.raises(m.BatchUnavailable):batch.render(m.prepare_records(p,h,b,ids),x,scope=m.SCOPE)
    assert bridge.calls==0


def test_wrapper_pin_rejects_before_library_load(monkeypatch):
    math=SimpleNamespace(G2pwd=SimpleNamespace(pyd=SimpleNamespace(pypsvfcjo=object()),getFCJVoigt3=lambda:None),getPowderProfile=lambda:None)
    monkeypatch.setattr(m,'_hash_function',lambda _:'unreviewed')
    with pytest.raises(m.BatchUnavailable):m._bind_native(math)


def test_symbol_capsule_mismatch_rejected(monkeypatch,tmp_path):
    path=tmp_path/'native';path.write_bytes(b'synthetic ABI metadata')
    monkeypatch.setattr(m,'BINARY_SHA256',hashlib.sha256(path.read_bytes()).hexdigest())
    powderfn=lambda:None;driver=lambda:None
    monkeypatch.setattr(m,'_hash_function',lambda f:m.WRAPPER_SHA256 if f is powderfn else m.DRIVER_SHA256)
    new=ctypes.pythonapi.PyCapsule_New;new.argtypes=[ctypes.c_void_p,ctypes.c_char_p,ctypes.c_void_p];new.restype=ctypes.py_object
    kernel=type('fortran',(),{})();kernel._cpointer=new(123,None,None)
    compiled=SimpleNamespace(pypsvfcjo=kernel,__file__=str(path))
    math=SimpleNamespace(G2pwd=SimpleNamespace(getFCJVoigt3=powderfn,pyd=compiled),getPowderProfile=driver)
    monkeypatch.setattr(m.ctypes,'CDLL',lambda _:SimpleNamespace(pypsvfcjo_=ctypes.c_void_p(456)))
    with pytest.raises(m.BatchUnavailable,match='capsule'):m._bind_native(math)


def test_integer_scope_flags_are_not_permission(monkeypatch,tmp_path):
    x,p,h,b,ids=fixture();batch,bridge,_=make(monkeypatch,tmp_path);scope=dict(m.SCOPE);scope['calculated_profile']=1
    with pytest.raises(m.BatchUnavailable):batch.render(m.prepare_records(p,h,b,ids),x,scope=scope)
    assert bridge.calls==0


def test_forged_late_invalid_window_cannot_run_partial_native(monkeypatch,tmp_path):
    x,p,h,b,ids=fixture();batch,bridge,_=make(monkeypatch,tmp_path);r=m.prepare_records(p,h,b,ids)
    bounds=r.bounds.copy();bounds[-1]=[-2,30];bounds=np.frombuffer(bounds.tobytes(),np.int64).reshape(-1,2)
    forged=replace(r,bounds=bounds,identity=m._identity((r.parameters,r.heights,bounds,r.row_ids)))
    with pytest.raises(m.BatchUnavailable):batch.render(forged,x,scope=m.SCOPE)
    assert bridge.calls==0


def test_workspace_rejected_before_grid_or_accumulator_copy(monkeypatch,tmp_path):
    x,p,h,b,ids=fixture();batch,bridge,_=make(monkeypatch,tmp_path);r=m.prepare_records(p,h,b,ids)
    def forbidden(*args,**kwargs):raise AssertionError('grid/accumulator copy entered')
    monkeypatch.setattr(m,'_array',forbidden)
    with pytest.raises(m.BatchUnavailable):batch.render(r,x,scope=m.SCOPE,initial=x,maximum_bytes=x.nbytes)
    assert bridge.calls==0


@pytest.mark.parametrize('column,floor',[(1,.001),(2,.001),(3,.002)])
@pytest.mark.parametrize('value',[-1.,0.,.0001])
def test_original_driver_width_floors_reject_without_clamping(column,floor,value):
    x,p,h,b,ids=fixture();p[0,column]=value
    with pytest.raises(m.BatchUnavailable,match='floors'):m.prepare_records(p,h,b,ids)
    assert p[0,column]==value


def test_exact_driver_width_floors_supported():
    x,p,h,b,ids=fixture();p[:,1:]=[.001,.001,.002]
    r=m.prepare_records(p,h,b,ids)
    np.testing.assert_array_equal(r.parameters[:,2:],p[:,1:])


def test_forged_subfloor_records_rejected_before_native(monkeypatch,tmp_path):
    x,p,h,b,ids=fixture();batch,bridge,_=make(monkeypatch,tmp_path);r=m.prepare_records(p,h,b,ids)
    a=r.parameters.copy();a[0,2]=0.;a=np.frombuffer(a.tobytes(),np.float64).reshape(-1,5)
    forged=replace(r,parameters=a,identity=m._identity((a,r.heights,r.bounds,r.row_ids)))
    with pytest.raises(m.BatchUnavailable,match='floors'):batch.render(forged,x,scope=m.SCOPE)
    assert bridge.calls==0


def test_actual_numpy_scalar_policy_matches_only_exact_double_product():
    raw=np.array([.1,-2.,0.,.33333334],np.float32);height=np.float64(2.3)
    original=height*raw;double=np.multiply(height,raw,dtype=np.dtype('float64'))
    supported=original.dtype==np.dtype('float64')and original.tobytes()==double.tobytes()
    if supported:assert m._check_scalar_promotion()is None
    else:
        with pytest.raises(m.BatchUnavailable,match='scalar promotion'):m._check_scalar_promotion()


def test_double_dtype_alone_does_not_admit_wrong_products(monkeypatch):
    class Changed(np.float64):
        def __mul__(self,other):return np.asarray(super().__mul__(other),dtype='float64')+1
    monkeypatch.setattr(m.np,'float64',Changed)
    with pytest.raises(m.BatchUnavailable,match='double product'):m._check_scalar_promotion()


def test_policy_failure_precedes_constructor_binding_and_profile_falls_back(monkeypatch):
    def unavailable():raise m.BatchUnavailable('scalar promotion unsupported')
    monkeypatch.setattr(m,'_check_scalar_promotion',unavailable)
    monkeypatch.setattr(m,'floating_state',lambda:m.DEFAULT_FLOATING)
    monkeypatch.setattr(m,'_bind_native',lambda _:pytest.fail('Native binding must remain untouched'))
    with pytest.raises(m.BatchUnavailable,match='scalar promotion'):m.NativeCWPeakBatch(object())
    assert m.for_profile(object())is None


def test_policy_is_rechecked_before_render(monkeypatch,tmp_path):
    x,p,h,b,ids=fixture();batch,bridge,_=make(monkeypatch,tmp_path)
    def unavailable():raise m.BatchUnavailable('scalar promotion changed')
    monkeypatch.setattr(m,'_check_scalar_promotion',unavailable)
    with pytest.raises(m.BatchUnavailable,match='scalar promotion'):batch.render(m.prepare_records(p,h,b,ids),x,scope=m.SCOPE)
    assert bridge.calls==0


def test_late_policy_change_is_rejected_immediately_before_native_call(monkeypatch,tmp_path):
    x,p,h,b,ids=fixture();batch,bridge,_=make(monkeypatch,tmp_path);released=[]
    class Lock:
        def acquire(self,blocking):
            def unavailable():raise m.BatchUnavailable('scalar promotion changed')
            monkeypatch.setattr(m,'_check_scalar_promotion',unavailable);return True
        def release(self):released.append(True)
    batch._lock=Lock()
    with pytest.raises(m.BatchUnavailable,match='scalar promotion'):batch.render(m.prepare_records(p,h,b,ids),x,scope=m.SCOPE)
    assert bridge.calls==0 and released==[True]
