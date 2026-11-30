"""Pure reproduction of the pinned PNC short-window branch, without Fortran."""
import hashlib
import inspect
from types import SimpleNamespace as NS

import numpy as np
import pytest

from gpx_recipe.structural_live.optimization import native_profile_capture as c
import pnc_wrapper_fixture as pinned

G2pwd=None
G2mp=NS(InitMP=lambda:(False,1))


def getPowderProfile(parms,histdict,x,vary,Histogram,Phases,controls,lookup,histogram=None):
    phase=next(iter(Phases));im=0;useMP=False;yc=np.zeros(len(x));yb=np.ones(len(x))*.1
    for iref,refl in enumerate(Histogram['Reflection Lists'][phase]['RefList']):
        iBeg,iFin=((0,1),(0,3),(3,4))[iref]
        fp=G2pwd.getFCJVoigt3(1.,1.,1.,.002,x[iBeg:iFin])[0]
        yc[iBeg:iFin]+=refl[11]*refl[9]*fp
    return yc,yb


@pytest.fixture
def fixture(monkeypatch):
    calls=[]
    def kernel(n,*args):calls.append(n);return np.array([.1,.2,.3],np.float32)[:n]
    monkeypatch.setattr(pinned,'pyd',NS(pypsvfcjo=kernel),raising=False)
    powder=NS(getFCJVoigt3=pinned.getFCJVoigt3)
    monkeypatch.setattr(__import__(__name__), 'G2pwd',powder)
    monkeypatch.setattr(c,'RIETVELD_DRIVERS',{hashlib.sha256(inspect.getsource(getPowderProfile).encode()).hexdigest()})
    x=np.arange(4.,dtype=np.float64);refs=np.zeros((3,12));refs[:,0]=[1,2,3];refs[:,9]=[1,2,3];refs[:,11]=[2,3,4]
    hist={'hId':0,'Data':[x,np.zeros(4),np.ones(4)],'Reflection Lists':{'phase':{'RefList':refs}}}
    phases={'phase':{'pId':0,'General':{'Type':'nuclear','doPawley':False}}}
    params={'0::isMag':False,'0:0:Extinction':0.};control={':0:histType':'PNC'}
    def run():
        def evaluate():
            a,b=getPowderProfile(params,{},x,[],hist,phases,control,{})
            return a+b
        return c.capture_rietveld_response(getPowderProfile,powder,params,{},x,hist,phases,control,{},
            histogram_name='bank',phase_name='phase',evaluate=evaluate,maximum_bytes=1024*1024)
    return calls,powder,run,refs,control


def test_exact_pinned_wrapper_noops_one_bin_without_fortran(fixture):
    calls,_,_,_,_=fixture
    assert hashlib.sha256(inspect.getsource(pinned.getFCJVoigt3).encode()).hexdigest()==c.PNC_SINGLE_BIN_ZERO_WRAPPER
    assert pinned.getFCJVoigt3(1.,1.,1.,.002,np.array([1.]))==(0.,1.)
    assert calls==[]


def test_capture_preserves_zero_columns_and_counts_actual_kernel_branch(fixture):
    calls,powder,run,refs,_=fixture
    original=powder.getFCJVoigt3
    matrix,bg,proof,native=run()
    assert calls==[3] and proof['native_peak_calls']==1
    assert proof['native_peak_wrapper_calls']==3 and proof['pnc_single_bin_noop_calls']==2
    np.testing.assert_array_equal(matrix.toarray()[:,[0,2]],np.zeros((4,2)))
    np.testing.assert_array_equal(matrix@refs[:,9]+bg,native)
    assert powder.getFCJVoigt3 is original and globals()['getPowderProfile'].__name__=='getPowderProfile'


@pytest.mark.parametrize('replacement',[(1.,1.),(-0.,1.),(0.,2.),(False,1.),(0.,True)])
def test_unknown_or_nonliteral_short_returns_remain_rejected(fixture,monkeypatch,replacement):
    _,powder,run,_,_=fixture
    original=powder.getFCJVoigt3
    def changed(*args):return replacement if len(args[-1])==1 else original(*args)
    powder.getFCJVoigt3=changed
    # Even a claimed wrapper-hash alias cannot admit an unproved scalar.
    saved=inspect.getsource
    driver_source=saved(getPowderProfile);wrapper_source=saved(original)
    monkeypatch.setattr(c.inspect,'getsource',lambda fn:driver_source if fn is getPowderProfile else wrapper_source if fn is changed else saved(fn))
    with pytest.raises(c.CaptureUnavailable):run()
    assert powder.getFCJVoigt3 is changed


def test_unknown_wrapper_literal_zero_is_not_admitted(fixture):
    _,powder,run,_,_=fixture
    def unknown(*args):return 0.,1.
    powder.getFCJVoigt3=unknown
    with pytest.raises(c.CaptureUnavailable):run()


def pnt_driver(parms,histdict,x,vary,Histogram,Phases,controls,lookup,histogram=None):
    phase=next(iter(Phases));im=0;useMP=False;yc=np.zeros(len(x));yb=np.ones(len(x))*.1
    for iref,refl in enumerate(Histogram['Reflection Lists'][phase]['RefList']):
        iBeg,iFin=((0,1),(0,3),(3,4))[iref]
        fp=G2pwd.getEpsVoigt(1.,1.,1.,1.,1.,x[iBeg:iFin])[0]
        yc[iBeg:iFin]+=refl[11]*refl[9]*fp
    return yc,yb


def test_pnt_does_not_receive_pnc_scalar_noop_rule(fixture,monkeypatch):
    _,powder,run,_,control=fixture;control[':0:histType']='PNT'
    powder.getEpsVoigt=lambda *args:(0.,1.)
    original=powder.getEpsVoigt
    monkeypatch.setattr(__import__(__name__),'getPowderProfile',pnt_driver)
    monkeypatch.setattr(c,'RIETVELD_DRIVERS',{hashlib.sha256(inspect.getsource(pnt_driver).encode()).hexdigest()})
    with pytest.raises(c.CaptureUnavailable,match='unexpected native peak response'):run()
    assert powder.getEpsVoigt is original


def test_existing_pnt_vector_capture_keeps_its_behavior(fixture,monkeypatch):
    _,powder,run,refs,control=fixture;control[':0:histType']='PNT'
    powder.getEpsVoigt=lambda *args:(np.zeros(len(args[-1])),1.)
    monkeypatch.setattr(__import__(__name__),'getPowderProfile',pnt_driver)
    monkeypatch.setattr(c,'RIETVELD_DRIVERS',{hashlib.sha256(inspect.getsource(pnt_driver).encode()).hexdigest()})
    matrix,bg,proof,native=run()
    np.testing.assert_array_equal(matrix@refs[:,9]+bg,native)
    assert proof['native_peak_wrapper_calls']==3 and proof['pnc_single_bin_noop_calls']==0
