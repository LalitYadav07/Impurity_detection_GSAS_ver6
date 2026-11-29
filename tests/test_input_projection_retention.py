from fractions import Fraction
import numpy as np
import pytest
from benchmarks.structural_campaign import input_projection_retention as m

def inside(r,x):assert r['lower']<=float(x)<=r['upper']

def test_same_area_within_bin_shift_alias():
    q=np.arange(9)/8;a=np.array([0,1,0,0,0,0,0,0,0.]);b=np.array([0,0,0,0,0,1,0,0,0.]);v=np.ones(9,bool)
    assert np.array_equal(m.project(q,a,[0,1],v).means,m.project(q,b,[0,1],v).means)
    p=m.project(q,a-b,[0,1],v);assert m.energy(p)['lower']>0 and m.energy(p,'projected')['value']==0
    assert not np.array_equal(m.project(q,a,q,v).means,m.project(q,b,q,v).means)

def test_rational_linear_norm():
    p=m.project([0,1],[0,1],[0,.5,1],[True,True]);assert np.array_equal(p.means,[.25,.75])
    inside(m.energy(p),Fraction(1,3));inside(m.energy(p,'projected'),Fraction(5,16));inside(m.energy(p,'residual'),Fraction(1,48))

def test_mask_never_bridges():
    p=m.project([0,1,2,3,4],[1,1,1e200,1,1],[0,4],[True,True,False,True,True])
    assert p.valid_length[0]==2 and p.coverage[0]==.5 and p.means[0]==1;inside(m.energy(p),2)

def test_partial_support_and_window():
    p=m.project([0,1,2],[2,2,2],[0,1,2],[True]*3,support=[[.25,.5],[1.5,2]])
    assert np.array_equal(p.valid_length,[.25,.5]) and np.array_equal(p.means,[2,2])
    inside(m.energy(p),3);inside(m.energy(p,window=[0,1]),1)

def test_zero_unresolved():
    p=m.project([0,1],[0,0],[0,1],[True,True]);assert m.ratio(m.energy(p,'projected'),m.energy(p))['status']=='unresolved_denominator'

def test_tiny_cancellation_unresolved():
    y,e=m.contrast([1,1],[0,0],[1-1e-15,1-1e-15],[0,0],1);p=m.project([0,1],y,[0,1],[True,True],errors=e)
    assert np.all(e>abs(y)) and m.ratio(m.energy(p,'projected'),m.energy(p))['status']=='unresolved_denominator'

def test_subnormal_bound():
    r=m.energy(m.project([0,1],[1e-170]*2,[0,1],[True,True]));assert r['value']==0 and r['error']>0

def test_unequal_bin_physical_measure():inside(m.energy(m.project([0,1],[2,2],[0,.1,1],[True,True]),'projected'),4)

def test_immutable():
    q=np.array([0.,1.]);y=np.array([0.,1.]);p=m.project(q,y,[0,1],[True,True]);y[:]=10;assert np.array_equal(p.values,q)
    with pytest.raises(ValueError):p.means[0]=3

def test_background_scale():
    y,e=m.contrast([4,6],[1,1],[2,3],[1,1],2);assert np.array_equal(y,[1,1.5])and np.all(e>0)

@pytest.mark.parametrize('q,e,v',[([1,0],[0,1],[True,True]),([0,1],[1,0],[True,True]),([0,1],[0,1],[1,1])])
def test_invalid_geometry(q,e,v):
    with pytest.raises(ValueError):m.project(q,[1,1],e,v)

def test_overlapping_support_rejected():
    with pytest.raises(ValueError):m.project([0,1],[1,1],[0,1],[True,True],support=[[0,.7],[.5,1]])

def test_nested_pythagoras():
    q=np.linspace(0,1,17);y=np.sin(q*7)+q;a=m.project(q,y,[0,1],[True]*17);b=m.project(q,y,[0,.5,1],[True]*17)
    n=m.energy(a);ea=m.energy(a,'projected');eb=m.energy(b,'projected');r=m.energy(a,'residual')
    assert ea['value']<=eb['value']<=n['value'];assert abs(n['value']-ea['value']-r['value'])<=n['error']+ea['error']+r['error']

def test_local_error_may_exceed_local_norm():
    p=m.project([0,.5,1],[0,0,2],[0,1],[True]*3)
    assert m.energy(p,'residual',window=[0,.5])['value']>m.energy(p,window=[0,.5])['value']


def test_underflow_allowance_scales_with_Q_measure():
    r=m.energy(m.project([0,1e200],[1e-170]*2,[0,1e200],[True,True]))
    inside(r,Fraction.from_float(1e200)*Fraction.from_float(1e-170)**2)

def test_tiny_normalization_does_not_lose_underflow_allowance():
    y,e=m.contrast([1e-170]*2,[0,0],[0,0],[0,0],1e-150)
    p=m.project([0,1],y,[0,1],[True,True],errors=e)
    inside(m.energy(p),Fraction.from_float(1e-170)**2/Fraction.from_float(1e-150)**2)

def test_exact_predeclared_three_grids():
    e=np.linspace(.5,12,4097);g=m.fixed_grids(e)
    assert list(g)==['linear4096','linear8192','log4096']
    assert np.array_equal(g['linear8192'][::2],e)
    assert np.all(np.diff(g['log4096'])>0)and g['log4096'][0]==.5 and g['log4096'][-1]==12
    with pytest.raises(ValueError):g['log4096'][0]=1

def test_grid_warp_rejected():
    e=np.linspace(.5,12,4097);e[1]+=1e-12
    with pytest.raises(ValueError):m.fixed_grids(e)

@pytest.mark.parametrize('kind',['native','projected','residual'])
def test_batched_windows_match_scalar_intervals(kind):
    q=np.linspace(0,1,81);v=np.ones(81,bool);v[20:25]=False
    p=m.project(q,np.sin(q*23),np.linspace(0,1,23),v,support=[[.02,.41],[.45,.97]])
    w=np.array([[0,.1],[.08,.3],[.3,.7],[.69,.9],[.9,1],[1,2],[-1,.001]])
    batch=m.window_energies(p,w,kind)
    for i,window in enumerate(w):
        old=m.energy(p,kind,window)
        assert abs(batch['values'][i]-old['value'])<=batch['errors'][i]+old['error']
        assert batch['lower'][i]<=old['upper']and batch['upper'][i]>=old['lower']

def test_window_work_bound_and_immutability():
    q=np.linspace(0,1,101);p=m.project(q,q,q,[True]*101)
    with pytest.raises(ValueError,match='overlap'):m.window_energies(p,[[0,1]]*100)
    out=m.window_energies(p,[[0,.5],[.5,1]])
    with pytest.raises(ValueError):out['values'][0]=3

def test_small_local_signal_does_not_subtract_large_prefix():
    q=np.array([0.,1.,2.,3.,4.]);y=np.array([1e10,0,0,1e-10,0]);p=m.project(q,y,q,[True]*5)
    out=m.window_energies(p,[[2,4]])
    inside({'lower':out['lower'][0],'upper':out['upper'][0]},Fraction.from_float(1e-10)**2*Fraction(2,3))
    assert out['values'][0]>0

def test_exact_triangle_signed_and_absolute_shapes():
    p=m.project([0,.5,1],[-1,0,1],[0,1],[True]*3)
    s=m.window_shapes(p,[[0,1],[0,.5],[.5,1]])
    assert np.array_equal(s['signed_area'],[0,-.25,.25])
    assert np.array_equal(s['absolute_area'],[.5,.25,.25])
    assert s['residual_peak'][0]==1

def test_shape_windows_do_not_count_masked_gap():
    p=m.project([0,1,2,3,4],[1,1,100,1,1],[0,4],[True,True,False,True,True])
    s=m.window_shapes(p,[[0,4]])
    assert s['valid_length'][0]==2 and s['absolute_area'][0]==2

def test_combined_fixed_geometry_equals_signed_contrast():
    q=[0,.5,1];a=m.project(q,[0,1,0],[0,1],[True]*3);b=m.project(q,[0,0,1],[0,1],[True]*3)
    p=m.linear_combination(a,b);c=m.project(q,[0,1,-1],[0,1],[True]*3)
    assert np.array_equal(p.means,c.means)
    inside(m.energy(p),Fraction(1,3))

def test_combination_support_mismatch_rejected():
    a=m.project([0,1],[0,1],[0,1],[True,True]);b=m.project([0,1],[0,1],[0,.5,1],[True,True])
    with pytest.raises(ValueError,match='Identical'):m.linear_combination(a,b)
