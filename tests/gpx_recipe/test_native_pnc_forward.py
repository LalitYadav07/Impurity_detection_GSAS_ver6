"""Mock native call graphs; no installed GSAS functions or data are executed."""
import copy
from types import SimpleNamespace as NS
import numpy as np
import pytest

from gpx_recipe.structural_live.optimization import native_pnc_forward as p


@pytest.fixture
def source(monkeypatch):
    kernels=[np.array([.2,.5,.1],np.float32),np.array([.1,.4,.3],np.float32)]
    bg=np.full(5,.25)
    refs=np.zeros((2,12));refs[:,:3]=[[1,0,0],[2,0,0]]
    arrays=[np.arange(1.,6.),np.zeros(5),np.ones(5),np.zeros(5),bg.copy(),np.zeros(5)]
    phase={'pId':0,'General':{'Type':'nuclear','SGData':{}},'Histograms':{'bank':{}},'Atoms':[]}
    hist={'hId':0,'Data':arrays,'Reflection Lists':{'phase':{'RefList':refs}},
        'Instrument Parameters':[{'Type':['PNC']}],'Sample Parameters':{},'Background':[[],{}]}
    math=NS(G2mp=NS(InitMP=lambda:(False,1)),G2pwd=NS(),getPowderProfile=lambda *a:None)
    n=NS(math=math,controls={':0:histType':'PNC'},parms={'0::isMag':False,'0:0:Extinction':0.},
        parts=[('bank',slice(0,5))],factor=np.ones(5),histo_phases=[{'bank':hist},{'phase':phase}],
        histdict={},pawley={},vary=['0::dAx:0','0::A0'],static_stamp=0)
    s=NS(radii=np.ones(2),mode_dimensions=1,cell_dimensions=1,chemistry=object(),full_calls=0)
    def prepare(values):
        n.point=np.array(values);n.parms['0::dAx:0']=values[0]
        refs[:,4]=[1+values[1],2+values[1]]
        for i,value in enumerate([1+values[1],1,1,0,0,0]):n.parms[f'0::A{i}']=value
    n._prepare_values=prepare;n._check=lambda:None
    n.lattice=NS(A2Gmat=lambda a:(np.eye(3)*a[0],np.eye(3)),Pos2dsp=lambda inst,x:np.asarray(x))
    def factors(ref,g,hfx,pfx,sg,controls,parms):
        x=parms['0::dAx:0'];ref['RefList'][:,9]=[1+x,2-x]
    math.StructureFactor2=factors;math.GetDij=lambda *a:np.zeros(6)
    for name in ('GetIntensityCorr','GetReflPos','GetSampleSigGam','GetAbsorb','GetPwdrExt'):
        setattr(math,name,lambda *a:None)
    def native(point):
        s.full_calls+=1;prepare(point);factors(hist['Reflection Lists']['phase'],None,None,None,None,None,n.parms)
        refs[:,11]=[2.5*(1+point[1]),.4]
        out=np.zeros_like(bg)
        for i,(a,b)in enumerate([(0,3),(2,5)]):out[a:b]+=refs[i,11]*refs[i,9]*kernels[i]
        return out+bg
    s.native=native;s.check=lambda point:np.asarray(point,np.float64)
    s.theta=lambda point:point
    original_hist=NS(name='bank',data={'data':[{'Dummy':True},arrays], 'Instrument Parameters':[{}]})
    s.fast=NS(native=n,x=arrays[0],slice=slice(0,5),slow=NS(hist=original_hist,phase=NS(name='phase')),
        _values=lambda theta,**kw:(theta,np.asarray(theta)))
    class Batch:
        bad=False
        wrapper=object()
        def __init__(self):
            class Sum:
                calls=0
                def __call__(inner,nr,ng,nx,heights,bounds,mapping,pointers,total,raw,signal):
                    inner.calls+=1
                    for row in range(nr):
                        low,high=bounds[row];start=pointers[mapping[row]]
                        signal[low:high]+=heights[row]*raw[start:start+high-low]
                    if self.bad:signal+=1.
                    return 0
            self.library=NS(native_peak_group_sum=Sum())
        def _check(self):pass
        def render(self,records,axis,**kw):
            pytest.fail('The raw-window candidate must not recalculate a Fortran peak batch')
    batch=Batch();monkeypatch.setattr(p.CW,'for_profile',lambda math:batch)
    def capture(*args,**kw):
        curve=kw['evaluate']()
        for i,(a,b)in enumerate([(0,3),(2,5)]):
            kw['observe_peak'](tuple(refs[i,:3]),np.array([i+1.,1.,1.,.01]),kernels[i],a,b,1_000_000,batch.wrapper)
        return None,bg.copy(),{'native_driver_calls':1},curve
    monkeypatch.setattr(p,'capture_rietveld_response',capture)
    prepare([0.,0.])
    return s,batch


def engine(source,points=None):
    s,_=source
    # These small algorithm fixtures exercise the unchanged captured-window
    # engine directly. Production automatic-dispatch threshold tests are
    # separate and never lower its minimum32 policy.
    rows=np.asarray(points if points is not None else [[0.,0.],[.2,0.],[.4,0.]],float)
    from collections import Counter
    counts=Counter(p._cell(row,s.mode_dimensions) for row in rows)
    repeated={key for key,count in counts.items() if count>1}
    if not repeated:return None
    try:return p.NativePNCForward(s,repeated)
    except (p.PNCUnavailable,p.CW.BatchUnavailable,AttributeError,KeyError,TypeError):return None


def test_one_native_capture_then_native_factors_and_original_batch(source):
    s,_=source;e=engine(source)
    first=e.evaluate([0.,0.]);assert s.full_calls==1
    expected=s.native([.2,0.]);before=s.full_calls
    actual=e.evaluate([.2,0.]);assert s.full_calls==before
    np.testing.assert_array_equal(actual,expected)
    assert e.hits==1 and e.captures==1 and e.factor_calls==1 and e.batch_calls==2
    assert e.bytes<=e.maximum_bytes and len(e.cache)==1
    assert not next(iter(e.cache.values()))['factors'].flags.writeable
    assert np.isfinite(first).all()


def test_raw_window_hits_use_only_the_sum_helper_after_one_capture(source):
    s,b=source;e=engine(source)
    for point in ([0.,0.],[.2,0.],[.4,0.]):e.evaluate(point)
    assert s.full_calls==1 and e.captures==1 and e.factor_calls==2
    assert b.library.native_peak_group_sum.calls==3  # anchor plus two hits
    report=e.diagnostics()
    assert report['cached_peak_fortran_calls']==0 and report['raw_window_sum_calls']==3
    assert report['raw_window_cached_bytes']>0 and e.bytes<=e.maximum_bytes


@pytest.mark.parametrize('index_type',[np.int64,np.intp])
def test_original_numpy_searchsorted_bounds_reach_owned_raw_sum(source,monkeypatch,index_type):
    original=p.capture_rietveld_response
    def capture(*args,**kw):
        observe=kw['observe_peak']
        def converted(hkl,parameters,profile,begin,end,remaining,function):
            native_bounds=np.searchsorted(np.arange(6.,dtype=np.float64),[begin,end])
            assert isinstance(native_bounds[0],np.integer)
            return observe(hkl,parameters,profile,index_type(native_bounds[0]),index_type(native_bounds[1]),remaining,function)
        kw['observe_peak']=converted
        return original(*args,**kw)
    monkeypatch.setattr(p,'capture_rietveld_response',capture)
    s,_=source;e=engine(source)
    e.evaluate([0.,0.]);actual=e.evaluate([.2,0.])
    assert s.full_calls==1 and e.captures==1 and e.hits==1
    np.testing.assert_array_equal(actual,s.native([.2,0.]))


@pytest.mark.parametrize('begin,end',[(0.,3),(0,3.),(False,3),(0,True),(np.bool_(False),3)])
def test_noninteger_native_bounds_preserve_completed_curve_without_reuse(source,monkeypatch,begin,end):
    original=p.capture_rietveld_response
    def capture(*args,**kw):
        observe=kw['observe_peak']
        def invalid(hkl,parameters,profile,low,high,remaining,function):
            return observe(hkl,parameters,profile,begin,end,remaining,function)
        kw['observe_peak']=invalid
        return original(*args,**kw)
    monkeypatch.setattr(p,'capture_rietveld_response',capture)
    s,_=source;e=engine(source);first=e.evaluate([0.,0.])
    assert s.full_calls==1 and not e.cache
    assert e.bypasses['Integral native CW window bounds required']==1
    np.testing.assert_array_equal(first,s.native([0.,0.]))


def test_unique_cells_use_original_renderer_without_constructing_adapter(source,monkeypatch):
    monkeypatch.setattr(p.CW,'for_profile',lambda *_:pytest.fail('No batch needed'))
    assert engine(source,[[0.,0.],[.2,.1],[.4,.2]])is None


def test_mixed_cells_do_not_capture_singleton_cells(source):
    s,_=source;e=engine(source,[[0.,0.],[.2,0.],[.4,.2]])
    expected=s.native([.4,.2]);before=s.full_calls
    np.testing.assert_array_equal(e.evaluate([.4,.2]),expected)
    assert s.full_calls==before+1 and not e.cache and e.captures==0


@pytest.mark.parametrize('change',['type','extinction','lam1','mask','observed','weights','dummy','magnetic','partials','multiprocess'])
def test_unqualified_native_context_falls_back_before_capture(source,change):
    s,_=source;n=s.fast.native;hist=n.histo_phases[0]['bank']
    if change=='type':n.controls[':0:histType']='PNT'
    elif change=='extinction':n.parms['0:0:Extinction']=.1
    elif change=='lam1':n.parms[':0:Lam1']=1.
    elif change=='mask':hist['Data'][0]=np.ma.array(hist['Data'][0],mask=[1,0,0,0,0])
    elif change=='observed':hist['Data'][1][0]=1.
    elif change=='weights':hist['Data'][2][0]=2.
    elif change=='dummy':s.fast.slow.hist.data['data'][0]['Dummy']=False
    elif change=='magnetic':n.parms['0::isMag']=True
    elif change=='partials':n.controls['PhasePartials']='file'
    else:n.math.G2mp=NS(InitMP=lambda:(True,4))
    assert engine(source)is None and s.full_calls==0


def test_changed_profile_disables_reuse_and_returns_full_native(source):
    s,_=source;e=engine(source);e.evaluate([0.,0.]);s.fast.native.parms['0:0:Size;i']=2.
    before=s.full_calls;result=e.evaluate([.2,0.]);assert s.full_calls==before+1 and e.disabled
    np.testing.assert_array_equal(result,s.native([.2,0.]))


def test_bad_batch_anchor_is_rejected_without_repeating_completed_native(source):
    s,b=source;b.bad=True;e=engine(source)
    expected=s.native([0.,0.]);before=s.full_calls
    np.testing.assert_array_equal(e.evaluate([0.,0.]),expected)
    assert s.full_calls==before+1 and not e.cache and e.rejected
    e.evaluate([.2,0.]);assert s.full_calls==before+2 and e.captures==1


def test_corruption_of_actual_raw_sum_rejects_anchor_without_duplicate_native(source,monkeypatch):
    from gpx_recipe.structural_live.optimization.native_cw_window_sum import CWRawWindowSum
    original=CWRawWindowSum.render
    def corrupt(self,heights):
        result=original(self,heights)
        result[0]+=1.
        return result
    monkeypatch.setattr(CWRawWindowSum,'render',corrupt)
    s,_=source;e=engine(source)
    first=e.evaluate([0.,0.])
    assert s.full_calls==1 and not e.cache
    assert e.bypasses['raw-window anchor is not array-identical']==1
    second=e.evaluate([.2,0.])
    assert s.full_calls==2 and e.captures==1
    np.testing.assert_array_equal(first,s.native([0.,0.]))
    np.testing.assert_array_equal(second,s.native([.2,0.]))


def test_completed_native_return_survives_capture_metadata_failure(source,monkeypatch):
    s,_=source
    def fail(*args,**kw):kw['evaluate']();raise p.CaptureUnavailable('capture not admissible')
    monkeypatch.setattr(p,'capture_rietveld_response',fail);e=engine(source)
    e.evaluate([0.,0.]);assert s.full_calls==1 and not e.cache


def test_distinct_exact_cells_and_input_identity(source):
    s,_=source;points=np.array([[0.,0.],[.1,0.],[.2,.2],[.3,.2]])
    before=points.copy();e=engine(source,points)
    for point in points:e.evaluate(point)
    assert e.captures==2 and e.hits==2 and len(e.cache)==2
    np.testing.assert_array_equal(points,before)


def test_support_function_change_disables_reuse(source):
    s,_=source;e=engine(source);e.evaluate([0.,0.])
    s.fast.native.math.GetIntensityCorr=lambda *a:None
    before=s.full_calls;e.evaluate([.2,0.])
    assert e.disabled and s.full_calls==before+1 and e.hits==0


@pytest.mark.parametrize('maximum',[0,True,64*1024**2+1])
def test_numeric_budget_is_explicit_and_bounded(source,maximum):
    with pytest.raises(ValueError):p.NativePNCForward(source[0],{p._cell(np.zeros(2),1)},maximum_bytes=maximum)


def test_renderer_calls_pnc_adapter_and_preserves_existing_anchor_checks(source,monkeypatch):
    from gpx_recipe.preparation import structural_examples as examples
    s,_=source;points=np.zeros((32,2));points[:,0]=np.linspace(0.,.4,32)
    monkeypatch.setattr(examples,'geometry_labels',lambda *a:[1,1])
    value=examples.render_native(s,points,kind='PNC',check_indices={0,31},progress=lambda *a:None)
    assert value['renderer']['hits']==31 and value['native_checks']==2 and not value['original_only']
    assert s.full_calls==3
    for point,curve in zip(points,value['curves']):np.testing.assert_array_equal(curve,s.native(point)[::-1])


def test_numeric_cache_counts_nested_arrays_backing_storage_and_bank_hkls(source):
    s,_=source
    refs=s.fast.native.histo_phases[0]['bank']['Reflection Lists']['phase']
    refs['nested']={'table':np.arange(24.,dtype=np.float64)}
    e=engine(source);e.evaluate([0.,0.])
    entry=next(iter(e.cache.values()))
    expected=p._numeric_bytes({k:v for k,v in entry.items() if k not in ('bank','sg')},
                              entry['bank'].hkls,entry['bank'].background,entry['bank'].cache,entry['raw_windows']._arrays)
    assert e.bytes==expected and expected>=refs['nested']['table'].nbytes+entry['bank'].hkls.nbytes
    original=np.arange(100.,dtype=np.float64)
    assert p._numeric_bytes(original[:2],{'again':original[50:]})==original.nbytes


def test_nested_cache_over_64MiB_is_not_retained_or_recomputed(source):
    s,_=source
    refs=s.fast.native.histo_phases[0]['bank']['Reflection Lists']['phase']
    # A full-size backing buffer, even through a tiny view, exceeds the
    # per-entry half of the strict 64MiB persistent cache allocation.
    owner=np.zeros(p.MAXIMUM_BYTES//8,dtype=np.float64)
    refs['nested']={'table':owner[:1]}
    e=engine(source)
    # deepcopy of a view owns its visible values. Use the full array in the
    # actual retained payload to test the entry rejection rather than source.
    refs['nested']['table']=owner
    e.evaluate([0.,0.])
    assert s.full_calls==1 and not e.cache and e.bytes==0
    assert e.bypasses['complete cache entry exceeds budget']==1
    e.evaluate([.1,0.])
    assert s.full_calls==2 and e.captures==1


def test_object_array_cache_falls_back_without_repeating_completed_native(source):
    s,_=source
    s.fast.native.histo_phases[0]['bank']['Reflection Lists']['phase']['opaque']=np.array([{}],object)
    e=engine(source);e.evaluate([0.,0.])
    assert s.full_calls==1 and not e.cache and e.rejected


def test_one_bin_noop_is_omitted_without_renumbering_remaining_reflections(source,monkeypatch):
    s,_=source;original=s.native
    def native(point):
        original(point)  # retain fixture parameter/F2 updates and call count
        out=np.full(5,.25)
        out[2:5]+=(np.float64(.4)*np.float64(2-point[0]))*np.array([.1,.4,.3],np.float32)
        return out
    s.native=native
    refs=s.fast.native.histo_phases[0]['bank']['Reflection Lists']['phase']['RefList']
    def capture(*args,**kw):
        value=kw['evaluate']()
        kw['observe_peak'](tuple(refs[0,:3]),np.array([1.,1.,1.,.01]),np.asarray(0.),0,1,100000,source[1].wrapper)
        kw['observe_peak'](tuple(refs[1,:3]),np.array([2.,1.,1.,.01]),np.array([.1,.4,.3],np.float32),2,5,100000,source[1].wrapper)
        return None,np.full(5,.25),{'pnc_single_bin_noop_calls':1},value
    monkeypatch.setattr(p,'capture_rietveld_response',capture)
    e=engine(source);e.evaluate([0.,0.])
    entry=next(iter(e.cache.values()))
    assert entry['ids'].tolist()==[[1,0]] and len(entry['ref']['RefList'])==2
    assert e.single_bin_noop_windows==1
    np.testing.assert_array_equal(e.evaluate([.2,0.]),native([.2,0.]))
    assert e.hits==1


def test_one_bin_vector_is_not_assumed_to_be_native_scalar_noop(source,monkeypatch):
    s,_=source
    def capture(*args,**kw):
        value=kw['evaluate']()
        kw['observe_peak']((1.,0.,0.),np.array([1.,1.,1.,.01]),np.zeros(1),0,1,100000,source[1].wrapper)
        return None,np.full(5,.25),{},value
    monkeypatch.setattr(p,'capture_rietveld_response',capture)
    e=engine(source);e.evaluate([0.,0.])
    assert s.full_calls==1 and not e.cache and e.bypasses['Unproved one-bin PNC return']==1


def native_summaries():
    return dict(sumwYo=np.float64(701.),Nobs=np.int64(701),Nrej=0,Next=0,
        RestraintSum=0.,RestraintTerms=0,Restraints={'SH-Pref.Ori.':0.,'PWLref':0.},
        nRestraints={'SH-Pref.Ori.':0,'PWLref':0})


def test_native_post_profile_summaries_are_not_additional_banks(source):
    s,_=source;original=s.native
    def native(point):
        value=original(point);s.fast.native.histo_phases[0].update(native_summaries());return value
    s.native=native;e=engine(source);first=e.evaluate([0.,0.])
    assert s.full_calls==1 and len(e.cache)==1 and not e.disabled
    actual=e.evaluate([.2,0.]);assert s.full_calls==1 and e.hits==1
    np.testing.assert_array_equal(actual,native([.2,0.]))
    assert np.isfinite(first).all()


@pytest.mark.parametrize('change',['extra_bank','extra_phase','unknown','bool_count','nan_sum','nested_map','bad_map_count'])
def test_bad_post_capture_ownership_preserves_completed_curve_without_recompute(source,change):
    s,_=source;original=s.native;completed=[]
    def native(point):
        value=original(point);completed.append(value.copy());histograms=s.fast.native.histo_phases[0]
        histograms.update(native_summaries())
        if change=='extra_bank':histograms['PWDR second bank']={'hId':1}
        elif change=='extra_phase':s.fast.native.histo_phases[1]['second phase']={'pId':1}
        elif change=='unknown':histograms['unrecognised_summary']=0.
        elif change=='bool_count':histograms['Nobs']=True
        elif change=='nan_sum':histograms['sumwYo']=float('nan')
        elif change=='nested_map':histograms['Restraints']={'bank':{'hId':1}}
        else:histograms['nRestraints']={'PWLref':.5}
        return value
    s.native=native;e=engine(source);value=e.evaluate([0.,0.])
    assert s.full_calls==1 and e.disabled and not e.cache and np.isfinite(value).all()
    np.testing.assert_array_equal(value,completed[0])
    assert e.native_calls==1 and e.bypasses['One owned PNC phase and bank required']==1


@pytest.mark.parametrize('name,value',[('Nobs',True),('sumwYo',float('inf')),
    ('Restraints',{'fake_bank':{'Data':[]}}),('arbitrary',0),('Nrej',-1),('nRestraints',{'PWLref':False})])
def test_invalid_initial_summary_rejects_before_any_native_call(source,name,value):
    s,_=source;s.fast.native.histo_phases[0][name]=value
    assert engine(source)is None and s.full_calls==0


@pytest.mark.parametrize('post_style',['large','one_ulp'])
def test_hit_sf_receives_live_pre_profile_d_not_cached_post_profile_d(source,post_style):
    s,_=source;n=s.fast.native;original=s.native;seen=[]
    def factors(ref,g,hfx,pfx,sg,controls,parms):
        d=ref['RefList'][:,4].copy();seen.append(d)
        x=parms['0::dAx:0'];ref['RefList'][:,9]=[d[0]+x,d[1]-x]
    n.math.StructureFactor2=factors
    def native(point):
        result=original(point)
        # The original peak-position routine overwrites d after SF; make
        # this distinction large so the regression is not a tolerance test.
        column=n.histo_phases[0]['bank']['Reflection Lists']['phase']['RefList'][:,4]
        column[:]=column+10. if post_style=='large' else np.nextafter(column,np.inf)
        return result
    s.native=native;e=engine(source);e.evaluate([0.,0.])
    entry=next(iter(e.cache.values()));before=entry['ref']['RefList'].copy()
    assert not np.array_equal(before[:,4],[1.,2.])
    actual=e.evaluate([.2,0.]);np.testing.assert_array_equal(seen[-1],[1.,2.])
    np.testing.assert_array_equal(entry['ref']['RefList'],before)
    np.testing.assert_array_equal(n.histo_phases[0]['bank']['Reflection Lists']['phase']['RefList'][:,4],[1.,2.])
    expected=native([.2,0.]);np.testing.assert_array_equal(actual,expected)
    assert e.hits==1


@pytest.mark.parametrize('change',['hkl','shape','nan_d','zero_d'])
def test_live_reflection_mismatch_rejects_hit_before_sf(source,change):
    s,_=source;e=engine(source);e.evaluate([0.,0.]);n=s.fast.native;original=n._prepare_values
    def prepare(values):
        original(values)
        refs=n.histo_phases[0]['bank']['Reflection Lists']['phase']['RefList']
        if change=='hkl':refs[0,0]+=1
        elif change=='shape':n.histo_phases[0]['bank']['Reflection Lists']['phase']['RefList']=refs[:1]
        elif change=='nan_d':refs[0,4]=np.nan
        else:refs[0,4]=0.
    n._prepare_values=prepare
    # A sentinel fallback avoids asking the mock native producer to handle
    # the deliberately corrupted table; it proves no direct-SF hit occurred.
    s.native=lambda point:np.full(5,17.)
    result=e.evaluate([.2,0.]);np.testing.assert_array_equal(result,np.full(5,17.))
    assert e.disabled and e.factor_calls==0 and e.hits==0
