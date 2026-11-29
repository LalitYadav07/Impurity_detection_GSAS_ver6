"""Total native variance is a call-boundary condition, not instrument sign."""
from types import SimpleNamespace, ModuleType
import threading
import numpy as np
import pytest
from gpx_recipe.live.tof_variance import (
    InvalidTOFVariance, require_positive_total_variance, native_tof_variance_guard)

def native():
    calls=[]
    def width(pos,alp,bet,sig,gam):
        calls.append((pos,alp,bet,sig,gam))
        return np.sqrt(sig),alp+bet,gam
    module=ModuleType('owned_native_math');module.G2pwd=SimpleNamespace(getWidthsTOF=width)
    exec('def getPowderProfile(pos,alp,bet,sig,gam):\n return G2pwd.getWidthsTOF(pos,alp,bet,sig,gam)',module.__dict__)
    return module,calls

def test_positive_native_arguments_and_output_unchanged():
    n,calls=native();original=n.G2pwd.getWidthsTOF;sig=np.array([.01,1.,25.])
    expected=original(np.array([1.,2.,3.]),.1,.2,sig,.5);calls.clear()
    with native_tof_variance_guard(n,context='test') as report:
        actual=n.getPowderProfile(np.array([1.,2.,3.]),.1,.2,sig,.5)
    assert calls[0][3] is sig and np.array_equal(actual[0],expected[0])
    assert n.G2pwd.getWidthsTOF is original and report['evaluated_variances']==3

@pytest.mark.parametrize('value',[-1.,0.,float('nan'),float('inf'),-float('inf')])
def test_invalid_total_rejected_before_width_or_kernel(value):
    n,calls=native();original=n.G2pwd.getWidthsTOF
    with pytest.raises(InvalidTOFVariance,match='Invalid total TOF Gaussian variance'):
        with native_tof_variance_guard(n,context='one bank') as report:
            n.getPowderProfile(7000.,.1,.2,value,.5)
    assert not calls and report['rejected'] and report['diagnostic']['position']=='7000.0'
    assert n.G2pwd.getWidthsTOF is original

def test_negative_instrument_rescued_by_actual_sample_total():
    instrument=-.1
    # The native isotropic sample Gaussian term for a unit size contribution.
    sample=1./(8*np.log(2.))
    n,calls=native()
    with native_tof_variance_guard(n,context='sample broadened'):
        n.getPowderProfile(10000.,.1,.2,instrument+sample,.5)
    assert calls and calls[0][3]>0

def test_negative_instrument_rescued_by_table_total():
    require_positive_total_variance(-.1+.2,10000.,context='native table addition')

def test_only_evaluated_narrowed_domain_checked():
    n,calls=native();sigma=np.array([-5.,1.,2.]);positions=np.array([1000.,5000.,9000.])
    active=positions>=5000
    with native_tof_variance_guard(n,context='narrowed native input'):
        n.getPowderProfile(positions[active],.1,.2,sigma[active],.5)
    assert len(calls)==1 and calls[0][3].tolist()==[1.,2.]

def test_disabled_non_tof_scope_does_not_touch_function():
    n,calls=native();original=n.G2pwd.getWidthsTOF
    with native_tof_variance_guard(None,context='not TOF',enabled=False):
        assert n.G2pwd.getWidthsTOF is original

def test_original_exception_restores_width_function():
    n,_=native();original=n.G2pwd.getWidthsTOF
    with pytest.raises(RuntimeError,match='test exception'):
        with native_tof_variance_guard(n,context='test'):
            raise RuntimeError('test exception')
    assert n.G2pwd.getWidthsTOF is original

def test_nested_scope_does_not_replace_owned_function():
    n,_=native();original=n.G2pwd.getWidthsTOF
    with native_tof_variance_guard(n,context='outer'):
        current=n.G2pwd.getWidthsTOF
        with pytest.raises(RuntimeError,match='Another'):
            with native_tof_variance_guard(n,context='inner'):pass
        assert n.G2pwd.getWidthsTOF is current
    assert n.G2pwd.getWidthsTOF is original

def test_simultaneous_thread_cannot_call_owned_wrapper():
    n,calls=native();errors=[]
    with native_tof_variance_guard(n,context='one thread'):
        def run():
            try:n.getPowderProfile(1.,1.,1.,1.,1.)
            except RuntimeError as error:errors.append(str(error))
        t=threading.Thread(target=run);t.start();t.join()
    assert len(errors)==1 and not calls

def test_owner_failure_releases_lock_and_function():
    n,_=native();original=n.G2pwd.getWidthsTOF
    def fail():raise RuntimeError('owner changed')
    with pytest.raises(RuntimeError,match='owner changed'):
        with native_tof_variance_guard(n,context='owner',owner_check=fail):pass
    assert n.G2pwd.getWidthsTOF is original
    with native_tof_variance_guard(n,context='next'):pass

def test_full_owner_check_occurs_only_at_scope_boundaries():
    n,_=native();checks=[]
    with native_tof_variance_guard(n,context='owner',owner_check=lambda:checks.append(True)):
        for _ in range(50):n.getPowderProfile(1.,1.,1.,1.,1.)
    assert len(checks)==2

def test_exit_owner_error_does_not_hide_variance_diagnostic():
    n,_=native();calls=[]
    def owner():
        calls.append(True)
        if len(calls)==2:raise RuntimeError('owner changed on exit')
    with pytest.raises(InvalidTOFVariance,match='sig=-1.0') as error:
        with native_tof_variance_guard(n,context='owner',owner_check=owner):
            n.getPowderProfile(1.,1.,1.,-1.,1.)
    assert any('owner changed on exit' in note for note in getattr(error.value,'__notes__',[]))

def test_legacy_exception_preserves_primary_and_secondary_failures(monkeypatch):
    import gpx_recipe.live.tof_variance as variance
    class LegacyVariance(InvalidTOFVariance):
        add_note = None
    monkeypatch.setattr(variance, 'InvalidTOFVariance', LegacyVariance)
    n,_=native();original=n.G2pwd.getWidthsTOF;checks=[]
    def owner():
        checks.append(True)
        if len(checks)==2:raise RuntimeError('legacy owner changed on exit')
    with pytest.raises(LegacyVariance,match='sig=-1.0') as error:
        with native_tof_variance_guard(n,context='legacy',owner_check=owner):
            n.getPowderProfile(1.,1.,1.,-1.,1.)
    assert error.value.diagnostic['variance']=='-1.0'
    assert error.value.__notes__==['Native owner check on exit: legacy owner changed on exit']
    assert n.G2pwd.getWidthsTOF is original
    with native_tof_variance_guard(n,context='after legacy failure'):
        n.getPowderProfile(1.,1.,1.,1.,1.)

def test_real_collector_spares_only_unvisited_invalid_tail():
    from gpx_recipe.structural_live.optimization.native_tof_scalars import NativeTOFScalars
    def collector(sigmas):
        rows=np.zeros((3,18));rows[:,:3]=np.eye(3);rows[:,4]=[1.,2.,3.];rows[:,5]=[.5,2.,3.]
        phase={'General':{'SGData':{}}};hist={'Reflection Lists':{'p':{'RefList':rows}}}
        powder=SimpleNamespace(getWidthsTOF=lambda pos,a,b,s,g:(None,.1*np.sqrt(s),.1*np.sqrt(s)))
        math=SimpleNamespace(GetDij=lambda *a:np.zeros(6),GetReflPos=lambda r,*a:r[5],GetHStrainShift=lambda *a:0.,G2pwd=powder)
        native=SimpleNamespace(_check=lambda:None,_prepare_values=lambda v:None,math=math,
            lattice=SimpleNamespace(A2Gmat=lambda a:(np.eye(3),np.eye(3)),Gmat2AB=lambda g:(np.eye(3),np.eye(3))),
            histo_phases=[{'h':hist},{'p':phase}],parms={f'0::A{i}':0. for i in range(6)},controls={},histdict={})
        fast=SimpleNamespace(nm=1,slow=SimpleNamespace(hist=SimpleNamespace(name='h'),phase=SimpleNamespace(name='p')),
            _peak_geometry_values=lambda p:(None,p),x=np.array([0.,.5,1.,1.5]),slice=slice(None))
        source=SimpleNamespace(check_domain=lambda p:p,lift=np.eye(1),fast=fast)
        obj=NativeTOFScalars.__new__(NativeTOFScalars);obj.source=source;obj.native=native;obj.dependencies=[]
        obj.pfx='0::';obj.phfx='0:0:';obj.hfx=':0:';obj.widths=lambda *a:(np.array(sigmas),np.zeros(3));obj.exponentials=lambda *a:(np.ones(3),np.ones(3))
        obj.maximum_workspace_bytes=obj.last_workspace_bytes=obj.calls=obj.geometry_calls=0
        return obj
    # The second row legitimately stops the original native loop. Its suffix
    # has negative variance, but is never visited and must not reject this call.
    result=collector([1.,1.,-1.]).collect_kernel_geometry(np.zeros(1),maximum_bytes=65536)
    assert list(result)==[(1,0,0)]
    # Invalid variance at the stop itself is visited: it must not masquerade
    # as the ordinary above-range stop caused by searchsorted(NaN).
    with pytest.raises(InvalidTOFVariance):
        collector([1.,-1.,1.]).collect_kernel_geometry(np.zeros(1),maximum_bytes=65536)

def test_d_spacing_diagnostic_not_mislabeled_as_tof():
    with pytest.raises(InvalidTOFVariance,match=r'd \(angstrom\)=1.0'):
        require_positive_total_variance(-1.,1.,context='shape',position_kind='d (angstrom)')

def test_unrelated_width_calls_are_not_misclassified_as_active_profiles():
    n,calls=native()
    with native_tof_variance_guard(n,context='one profile') as report:
        with np.errstate(invalid='ignore'):
            n.G2pwd.getWidthsTOF(1.,1.,1.,-1.,1.)
    assert len(calls)==1 and report['calls']==0 and not report['rejected']

def test_owned_capture_wrapper_retains_original_profile_frame():
    n,calls=native();original=n.getPowderProfile
    def capture(*args):return original(*args)
    n.getPowderProfile=capture
    with native_tof_variance_guard(n,context='owned capture',driver=original):
        n.getPowderProfile(100.,1.,1.,1.,1.)
        with pytest.raises(InvalidTOFVariance):n.getPowderProfile(100.,1.,1.,-1.,1.)
    assert len(calls)==1

@pytest.mark.parametrize('kind',[float,np.float64])
@pytest.mark.parametrize('value',[-1.,-0.,float('nan'),float('inf')])
def test_scalar_fastpath_diagnostic_matches_array_path(kind,value):
    with pytest.raises(InvalidTOFVariance) as scalar:
        require_positive_total_variance(kind(value),kind(100.),context='parity')
    with pytest.raises(InvalidTOFVariance) as vector:
        require_positive_total_variance(np.array([value]),np.array([100.]),context='parity')
    assert scalar.value.diagnostic==vector.value.diagnostic

def test_scalar_fastpath_does_not_allocate_arrays(monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('scalar allocated an array')
    monkeypatch.setattr(np,'asarray',forbidden)
    require_positive_total_variance(np.float64(1.),np.float64(100.),context='native scalar')
    require_positive_total_variance(1.,100.,context='Python scalar')
