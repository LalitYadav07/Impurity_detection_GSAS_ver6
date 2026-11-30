import copy
import pytest
from benchmarks.structural_campaign import class_balanced_schedule as S


def rows():
    return [dict(parent_id=p,source_id=p+str(s),raw_row_index=i,original_fold=fold,effective_fold=fold,
        original_weight=w,alias_union=groups,literal_null=groups==[[221,1,1]])
        for p in ('a','b','c')for i,s,fold,w,groups in [
            (0,0,0,1.,[[221,1,1]]),(1,1,0,1.,[[47,1,1]]),
            (2,1,0,3.,[[47,1,1],[65,1,1]]),(3,2,0,1.,[[65,1,1]]),
            (4,3,1,1.,[[123,1,1]])]]


def test_deterministic_parent_local_balance_complete_weak_targets_and_no_mutation():
    r=rows();before=copy.deepcopy(r);a,g=S.build(r,updates=30,batch_size=6,seed=317)
    assert (a,g)==S.build(r,updates=30,batch_size=6,seed=317)and r==before
    assert (a,g)!=S.build(r,updates=30,batch_size=6,seed=318)
    e=S.exposure(r,a,g)
    assert set(e)=={'a','b','c'}
    for p,x in e.items():
        assert x['draws']==60 and [v['anchor_draws']for v in x['classes']]==[20]*3
        assert {v['group'][0]for v in x['classes']}=={47,65,221}
    assert all(r[i]['original_fold']==0 for batch in a for i in batch)
    assert any(len(r[i]['alias_union'])==2 for batch in a for i in batch)


def test_class_sources_are_cycled_before_repeating():
    r=rows();a,g=S.build(r,updates=30,batch_size=6,seed=317)
    for p in ('a','b','c'):
        seq=[r[i]['source_id']for batch,anchor in zip(a,g)for i,c in zip(batch,anchor)
             if r[i]['parent_id']==p and c==(65,1,1)]
        assert all(len(set(seq[k:k+2]))==2 for k in range(0,len(seq),2))


@pytest.mark.parametrize('field,value',[('original_fold',True),('effective_fold',True),('original_weight',True),
    ('original_weight',float('nan')),('original_weight',-1.),('raw_row_index',True),('alias_union',[]),
    ('alias_union',[[True,1,1]]),('alias_union',[[47,1,1],[47,1,1]])])
def test_invalid_metadata_fails_closed(field,value):
    r=rows();r[0][field]=value
    with pytest.raises(ValueError):S.build(r,updates=3,batch_size=6,seed=317)


def test_original_source_cannot_cross_folds():
    r=rows();r[4]['source_id']=r[0]['source_id']
    with pytest.raises(ValueError,match='fold'):S.build(r,updates=3,batch_size=6,seed=317)


def test_duplicate_identity_rejected():
    r=rows();r.append(r[0].copy())
    with pytest.raises(ValueError,match='Duplicate'):S.build(r,updates=3,batch_size=6,seed=317)


@pytest.mark.parametrize('updates,batch,seed',[(2,4,317),(True,4,317),(3,33,317),(3,4,True)])
def test_scope_is_bounded(updates,batch,seed):
    with pytest.raises(ValueError):S.build(rows(),updates=updates,batch_size=batch,seed=seed)


def test_exposure_rejects_val_or_wrong_parent_or_wrong_weak_anchor():
    r=rows();a,g=S.build(r,updates=3,batch_size=3,seed=317)
    for i in (4,5):
        bad=[list(x)for x in a];bad[0][0]=i
        with pytest.raises(ValueError):S.exposure(r,bad,g)
    bad=[list(x)for x in g];bad[0][0]=(123,1,1)
    with pytest.raises(ValueError):S.exposure(r,a,bad)
