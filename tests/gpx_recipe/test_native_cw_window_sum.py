"""Pure mocks: no GSAS-II, Fortran, C helper, or scientific data execution."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpx_recipe.live.native_peak_batch import BatchUnavailable
from gpx_recipe.structural_live.optimization import native_cw_window_sum as m


class Sum:
    def __init__(self):
        self.calls=0

    def __call__(self,nr,ng,nx,heights,bounds,mapping,pointers,total,raw,signal):
        self.calls+=1
        for row in range(nr):
            low,high=bounds[row];group=mapping[row];start=pointers[group]
            for j in range(high-low):
                contribution=np.float64(heights[row])*np.float64(raw[start+j])
                signal[low+j]=signal[low+j]+contribution
        return 0


def batch():
    return SimpleNamespace(_check=lambda:None,wrapper=object(),library=SimpleNamespace(native_peak_group_sum=Sum()))


def windows(owner=None,*,heights=None):
    owner=owner or batch();axis=np.arange(5.,dtype=np.float64)
    capture=m.CWRawCapture(owner,axis)
    raw=np.array([.1,.4,.3],np.float32)
    for ordinal,low in [(0,0),(2,2)]:
        capture.append(ordinal,np.array([1.,1.,1.,.01]),raw,low,low+3,100000,owner.wrapper)
    return owner,capture,raw,axis


def test_owned_original_float32_values_and_row_order():
    owner,capture,raw,axis=windows();result=capture.seal()
    raw[:]=99;axis[:]=100
    assert result.ordinals.tolist()==[0,2] and result._raw.dtype==np.float32
    actual=result.render(np.array([2.,3.],np.float64))
    expected=np.zeros(5)
    original=np.array([.1,.4,.3],np.float32)
    expected[:3]+=np.float64(2.)*original
    expected[2:]+=np.float64(3.)*original
    np.testing.assert_array_equal(actual,expected)
    assert owner.library.native_peak_group_sum.calls==1
    assert result.products==1 and all(not a.flags.writeable for a in result._arrays)


def test_height_preproduct_and_overlap_addition_are_not_reassociated():
    owner=batch();capture=m.CWRawCapture(owner,np.arange(3.,dtype=np.float64))
    raw=np.full(3,.33333334,np.float32)
    capture.append(0,np.array([1.,1.,1.,.01]),raw,0,3,100000,owner.wrapper)
    result=capture.seal();a=np.float64(1.1);b=np.float64(2.5)
    expected=(a*b)*np.float64(raw[0]);wrong=(a*np.float64(raw[0]))*b
    assert expected!=wrong
    assert result.render(np.array([a*b],np.float64))[0]==expected
    owner=batch();capture=m.CWRawCapture(owner,np.arange(3.,dtype=np.float64))
    for i in range(3):capture.append(i,np.array([1.,1.,1.,.01]),np.ones(3,np.float32),0,3,100000,owner.wrapper)
    result=capture.seal()
    np.testing.assert_array_equal(result.render(np.array([1e16,1.,-1e16])),np.zeros(3))


@pytest.mark.parametrize('change',['dtype','shape','order','function','nonfinite','budget'])
def test_invalid_capture_is_rejected_before_any_sum(change):
    owner,capture,raw,_=windows()
    ordinal=3;params=np.array([1.,1.,1.,.01]);fn=owner.wrapper;remaining=100000
    if change=='dtype':raw=raw.astype(np.float64)
    elif change=='shape':raw=raw[:2]
    elif change=='order':ordinal=2
    elif change=='function':fn=object()
    elif change=='nonfinite':raw[0]=np.nan
    else:remaining=1
    with pytest.raises(BatchUnavailable):capture.append(ordinal,params,raw,1,4,remaining,fn)
    assert owner.library.native_peak_group_sum.calls==0


@pytest.mark.parametrize('change',['replace','shape','helper','owner','height_type','height_nan','budget'])
def test_hit_guards_fail_before_sum(change):
    owner,capture,_,_=windows();result=capture.seal();heights=np.array([2.,3.])
    if change=='replace':result._raw=result._raw.copy()
    elif change=='shape':result._bounds.shape=(4,)
    elif change=='helper':owner.library.native_peak_group_sum=Sum()
    elif change=='owner':owner._check=lambda:(_ for _ in ()).throw(BatchUnavailable('changed owner'))
    elif change=='height_type':heights=heights.astype(np.float32)
    elif change=='height_nan':heights[0]=np.nan
    else:result.maximum_bytes=1
    with pytest.raises(BatchUnavailable):result.render(heights)
    assert owner.library.native_peak_group_sum.calls==0


def test_capture_cannot_be_forged_or_reused_after_seal():
    owner,capture,raw,_=windows();capture.seal()
    with pytest.raises(TypeError):m.CWRawWindowSum(capture)
    with pytest.raises(BatchUnavailable):capture.seal()
    with pytest.raises(BatchUnavailable):capture.append(3,np.ones(4),raw,1,4,100000,owner.wrapper)


def test_readonly_buffer_cannot_be_enabled_for_writes():
    _,capture,_,_=windows();result=capture.seal()
    for a in result._arrays:
        with pytest.raises(ValueError):a.flags.writeable=True


def test_simultaneous_use_is_rejected():
    _,capture,_,_=windows();result=capture.seal();result._lock.acquire()
    try:
        with pytest.raises(BatchUnavailable,match='Another'):result.render(np.ones(2))
    finally:result._lock.release()
