import copy
import numpy as np
import pytest
from benchmarks.structural_campaign import seen_class_evaluation as E

G=((1,1,1),(1,2,1),(2,1,1))

def row(i,fold,target,source=None,**kw):
    return dict(parent_id='parent',source_id=source or str(i),sample_id=str(i),raw_row_index=i,
        original_fold=fold,effective_fold=fold,original_weight=1.,alias_union=target,**kw)


def test_mixed_weak_sets_separate_any_unseen_from_no_seen():
    train=[row(0,0,[G[0]])];val=[row(1,1,[G[0],G[2]],'shared'),row(2,1,[G[2]],'shared'),row(3,1,[G[0]])]
    seen=E.build_seen_classes(train+val,{'parent':G})['parent'];p=E.partition(val,G,seen)
    joint=p['metadata']['joint']['subsets']
    assert joint['any_target_unseen']==dict(rows=2,unique_source_records=1)
    assert joint['no_target_seen']==dict(rows=1,unique_source_records=1)
    assert joint['mixed_seen_and_unseen']['rows']==1
    assert joint['all_targets_seen']['rows']==1


def test_joint_unseen_can_be_seen_space_group():
    records=[row(0,0,[G[0]]),row(1,1,[G[1]])]
    seen=E.build_seen_classes(records,{'parent':G})['parent'];p=E.partition(records[1:],G,seen)
    assert p['metadata']['joint']['subsets']['no_target_seen']['rows']==1
    assert p['metadata']['space_group']['subsets']['no_target_seen']['rows']==0


def test_VAL_labels_are_not_read_to_build_seen_classes():
    train=row(0,0,[G[0]]);val=row(1,1,None)
    del val['alias_union']
    seen=E.build_seen_classes([train,val],{'parent':G})
    assert seen['parent']['joint']==frozenset([G[0]])


def test_ineligible_TRAIN_does_not_make_a_class_seen():
    held=row(2,0,[G[2]]);held['effective_fold']=-1
    zero=row(3,0,[G[1]]);zero['original_weight']=0
    seen=E.build_seen_classes([row(0,0,[G[0]]),held,zero],{'parent':G})['parent']
    assert seen['joint']==frozenset([G[0]])and seen['TRAIN_source_records']==1


@pytest.mark.parametrize('field,value',[('original_fold',False),('effective_fold',True),('original_weight',True),('original_weight',float('nan'))])
def test_invalid_disposition_rejected(field,value):
    r=row(0,0,[G[0]]);r[field]=value
    with pytest.raises(ValueError):E.build_seen_classes([r],{'parent':G})


def test_completely_unseen_parent_is_not_relabelled_class_novelty():
    with pytest.raises(ValueError,match='unseen parents'):
        E.build_seen_classes([row(0,1,[G[0]])],{'parent':G})


def test_summary_uses_own_level_masks_and_reports_empty_subset():
    train=[row(0,0,[G[0]])];val=[row(1,1,[G[1]])]
    seen=E.build_seen_classes(train+val,{'parent':G})['parent']
    result=E.summarize(np.array([[.1,.8,.1]]),G,val,seen,other_strata={'all':np.ones(1,bool)})
    joint=result['seen_unseen']['levels']['joint'];sg=result['seen_unseen']['levels']['space_group']
    assert joint['no_target_seen']['ranking']['top_k']['1']['accuracy']==1.
    assert joint['all_targets_seen']['ranking']['top_k']['1']['accuracy']is None
    assert sg['all_targets_seen']['rows']==1 and sg['all_targets_seen']['ranking']['top_k']['1']['accuracy']==1.
    assert result['other_adaptive']['all']['rows']==1
    assert joint['no_target_seen']['adaptive']['mass_sets']['0.9']['empirical_any_coverage']==1.


def test_source_ids_are_counted_not_treated_as_physical_families():
    records=[row(0,0,[G[0]],'same'),row(1,0,[G[0]],'same'),row(2,1,[G[0]],'same')]
    seen=E.build_seen_classes(records,{'parent':G})['parent'];p=E.partition(records[2:],G,seen)
    assert seen['TRAIN_source_records']==1 and p['unique_source_records']==1
    assert 'not independently certified' in p['source_count_units']


def test_unknown_group_and_reserved_mask_fail_closed():
    seen=E.build_seen_classes([row(0,0,[G[0]])],{'parent':G})['parent']
    with pytest.raises(ValueError):E.partition([row(1,1,[(3,1,1)])],G,seen)
    with pytest.raises(ValueError):E.summarize(np.array([[1.,0.,0.]]),G,[row(1,1,[G[0]])],seen,
        other_strata={'class_support/custom':np.ones(1,bool)})


def test_seen_sets_do_not_cross_parent_namespaces():
    seen=E.build_seen_classes([row(0,0,[G[0]])],{'parent':G})['parent']
    other=row(1,1,[G[0]]);other['parent_id']='other'
    with pytest.raises(ValueError,match='Parent-bound'):
        E.partition([other],G,seen)


def test_support_census_matches_masks_and_distinct_source_counts():
    records=[row(0,0,[G[0]],'train'),row(1,1,[G[0],G[2]],'val'),row(2,1,[G[2]],'val')]
    out=E.support_census(records,{'parent':G})['parent']
    assert out['TRAIN_source_records']==1 and out['VAL_source_records']==1
    assert out['joint']['VAL_classes_unseen_in_TRAIN']==[G[2]]
    assert out['joint']['VAL_rows_no_TRAIN_seen_class']==1
    assert out['joint']['VAL_rows_any_TRAIN_unseen_class']==2
    assert out['joint']['VAL_any_unseen_source_records']==1
