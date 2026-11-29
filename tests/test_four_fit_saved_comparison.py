from copy import deepcopy
from types import SimpleNamespace
from collections import Counter
import numpy as np
import pytest
from benchmarks.structural_campaign import four_fit_saved_comparison as F
from benchmarks.structural_campaign import saved_rank_outcomes as rank,saved_validation_comparison as paired


def summarize(o,groups,inputs,truth):
    table={}
    for k in(1,5,10):
        hit=o.hits(k);freq=Counter(inputs);w=np.array([1/freq[x]for x in inputs])
        table[str(k)]=dict(raw_row=float(hit.mean()),source_family_macro=float(np.mean([hit[np.array(groups)==g].mean()for g in sorted(set(groups))])),
            exact_input_weighted=float(np.sum(hit*w)/w.sum()),space_group_macro=float(np.mean([hit[[sg in t for t in truth]].mean()for sg in sorted({x for t in truth for x in t})])))
    return dict(topk=table,rows=len(groups))


def fixture():
    # One alias crosses validation populations/families. The connected component
    # must be built before selecting any one population or stratum.
    rows=[]
    for fold,pop,group,truth in [(0,'crossed_support','train',[1]),(1,'original','a',[1]),(1,'original','b',[2]),
        (1,'legacy_support','b',[2]),(1,'legacy_support','b',[3]),(1,'crossed_support','c',[3]),(1,'crossed_support','d',[1])]:
        rows.append(dict(original_fold=fold,population=pop,source_model_sha256=group,raw_compatible_type_cell_indices=[(x,1,1)for x in truth]))
    meta=SimpleNamespace(rows=rows,training=np.array([0],np.int64),validation=np.array([1,2,5,6],dtype=np.int64),testing=[],
        vocabulary=SimpleNamespace(space_groups=(1,2,3)),split=dict(input_ids=['t','x','z','z','x','y','w'],compatible_type_cell_indices=[r['raw_compatible_type_cell_indices']for r in rows]))
    meta.split['compatible_type_cell_indices'][1]=[(1,1,1),(2,1,1)]
    def expand(ids,v,wanted,inputs):
        lookup={inputs[int(i)]:v[j]for j,i in enumerate(ids)}
        return np.array([lookup[inputs[int(i)]]for i in wanted])
    p=np.array([[.6,.3,.1],[.1,.8,.1],[.1,.2,.7],[.8,.1,.1]],np.float32)
    preds={n:dict(TRAIN_rows=meta.training,TRAIN_SG=np.array([[.8,.1,.1]],np.float32),VALIDATION_rows=meta.validation,VALIDATION_SG=p.copy())for n in F.NAMES}
    preds['B']['VALIDATION_SG'][0]=[.1,.8,.1]
    core=SimpleNamespace(expand=expand,candidate_summary=lambda p,labels,truth,groups,**kw:dict(rows=len(p),fixed_k=True))
    report=SimpleNamespace(rank=rank,paired=paired,summarize=summarize,global_clusters=lambda rs,ii:paired.comparison_clusters([r['source_model_sha256']for r in rs],ii))
    masks=lambda ids:dict(all=np.ones(len(ids),bool),first=np.arange(len(ids))==0,empty=np.zeros(len(ids),bool))
    return meta,preds,dict(core=core,report=report,masks=masks,mass_sets=object())


def test_saved_four_way_metrics_and_family_ci_match_existing_math():
    m,p,e=fixture();before=deepcopy(p)
    result,ranks=F.compare(m,p,e,draws=100)
    x=result['SG_paired_differences']['VAL/original']['B_minus_A']['raw']['all']
    assert x['point_difference']['1']['raw_row']==-.5
    ci=x['paired_rank_comparison']['1'];assert ci['source_family_macro_paired_comparison']['accuracy_difference']==-.5
    assert result['SG_paired_differences']['VAL/crossed_support']['B_minus_A']['raw']['all']['paired_rank_comparison']['1']['input_weighted_paired_comparison']['percentile_95_interval'] is not None
    assert 'space_group_macro'not in result['SG_reports']['A']['TRAIN']['raw']['all']['topk']['1']
    assert not result['individual_SG_label_recall_emitted']
    for n in F.NAMES:
        for key in p[n]:assert np.array_equal(p[n][key],before[n][key])
    assert len(ranks)==4*4*2


def test_alias_union_is_distinct_and_clusters_fixed_before_population():
    m,p,e=fixture();result,_=F.compare(m,p,e,draws=100)
    r=result['SG_reports']['B']['VAL/original']
    assert r['raw']['all']['topk']['1']['raw_row']<r['alias_union']['all']['topk']['1']['raw_row']
    ci=result['SG_paired_differences']['VAL/original']['B_minus_A']['raw']['all']['paired_rank_comparison']['1']
    assert ci['resampling_clusters']==1 # a and b are connected through cross-population x alias
    assert ci['input_weighted_paired_comparison']['percentile_95_interval']is None


@pytest.mark.parametrize('mutation',[lambda m,p,e:setattr(m,'testing',[8]),lambda m,p,e:m.rows[0].update(original_fold=2),lambda m,p,e:p.pop('A')])
def test_external_test_or_missing_lane_refused(mutation):
    m,p,e=fixture();mutation(m,p,e)
    with pytest.raises(ValueError):F.compare(m,p,e,draws=100)


def test_bad_masks_and_unbounded_resampling_rejected():
    m,p,e=fixture();e['masks']=lambda ids:dict(all=np.ones(len(ids),np.int64))
    with pytest.raises(ValueError,match='masks'):F.compare(m,p,e,draws=100)
    with pytest.raises(ValueError,match='bounded'):F.compare(m,p,e,draws=1)


def test_mode_orchestration_preserves_unknown_negative_and_train_only_statistics():
    m,p,e=fixture();calls=[]
    for n in('aux','periodic'):
        p[n]['TRAIN_mode_asinh']=np.array([[-2.,3.]],np.float32)
        p[n]['VALIDATION_mode_asinh']=np.tile([-1.,2.],(4,1)).astype(np.float32)
    point=np.tile([2.,3.],(7,1));original=np.ones((7,2),bool);original[1,0]=False
    known=original.copy();period=np.zeros((7,2),bool);period[3,0]=True;known|=period
    point[1,0]=np.nan;point[3,0]=0.;original[3,0]=False
    view=dict(point=point,original_known=original,periodic_zero=period,known=known,
        lower=point.copy(),upper=point.copy(),energy=np.nan_to_num(point),bound=np.zeros((7,2)),
        resolved_positive=original&(point>0),dictionary=['m1','m2'])
    raw=dict(exact_zero_certificate=np.zeros((7,3),bool));m.split['weights']=[1.]*7
    def constants(pt,kn,tr,w):
        calls.append(('constant',tr.copy(),pt.copy(),kn.copy()))
        assert tr.tolist()==[0]
        return pt[0].copy(),np.ones(2,int),np.ones(2)
    def cutpoints(en,bd,kn,tr):
        calls.append(('cutpoints',tr.copy()));assert tr.tolist()==[0]
        return np.array([1.,2.,3.,4.])
    e['core'].train_constants=constants;e['core'].train_energy_cutpoints=cutpoints
    def section(stats,pred,pt,lo,up,old,z,oc,cc,gr,ii,**kwargs):
        if pred.shape[1]==2:assert np.all(pred[:,0]<0) # never clip signed outputs
        assert not (old&z).any()
        return dict(columns=pred.shape[1],unknown=int((~(old|z)).sum()))
    e['evaluate']=SimpleNamespace(mode_sections=section,negative_summary=lambda pred,mask:dict(negative=int((pred[mask]<0).sum())))
    e['statistics']=SimpleNamespace(mode_summary=lambda *args,**kw:dict(selected=int(kw['selected'].sum())))
    out=F.compare_modes(m,p,view,raw,e)
    assert out['no_mode_head']==['A','B']and not out['negative_predictions_clipped']
    assert out['mode_reports']['aux']['VAL/original']['row_strata']['all']['unknown']==1
    assert out['mode_reports']['aux']['VAL/original']['per_mode']['m1']['columns']==1
    assert len(calls)==3 and np.isnan(calls[0][2][1,0])
    assert np.isnan(view['point'][1,0])


def test_family_weighted_interval_point_is_not_raw_row_weighting():
    m,p,e=fixture();m.rows.append(deepcopy(m.rows[1]));m.split['input_ids'].append('distinct-extra-a')
    m.split['compatible_type_cell_indices'].append([(1,1,1)])
    m.validation=np.append(m.validation,np.int64(7))
    for n in F.NAMES:
        p[n]['VALIDATION_rows']=m.validation.copy()
        p[n]['VALIDATION_SG']=np.vstack([p[n]['VALIDATION_SG'],np.array([[.8,.1,.1]],np.float32)])
    result,_=F.compare(m,p,e,draws=100)
    value=result['SG_paired_differences']['VAL/original']['B_minus_A']['raw']['all']
    assert value['point_difference']['1']['raw_row']==pytest.approx(-1/3)
    assert value['point_difference']['1']['source_family_macro']==-.25
    assert value['paired_rank_comparison']['1']['source_family_macro_paired_comparison']['accuracy_difference']==-.25
