import copy
import pytest
from gpx_recipe.preparation import structural_validation_readiness as R

def summary(pred=(0,0,0),targets=((1,0),(0,1),(0,1)),expected=3):
    a=R.Accumulator([1,2],expected);a.add(list(pred),[[bool(v)for v in row]for row in targets]);return a.finish()

def model():
    return dict(classes=[1,2],weights_sha256='a'*64,input_sha256='b'*64,selected_epoch=1,
        candidates=[dict(id='a'),dict(id='b')],candidate_groups={'a':1,'b':2},class_candidate_ids={'1':['a'],'2':['b']},
        history=[dict(epoch=1,validation={R.SUMMARY:summary()}),dict(epoch=2,validation={R.SUMMARY:summary((0,1,1))})])

def test_constant_wrong_class_documents_limitation_without_authority():
    x=R.classify(summary());assert x['status']=='constant_top1_limitation' and x['incompatible_top1_rows']==2
    assert x['full_native_candidates_retained'] is True

@pytest.mark.parametrize('targets',[((1,0),(1,0),(1,0)),((1,1),(1,1),(1,0))])
def test_single_supported_or_shared_weak_labels_are_not_collapse(targets):
    assert R.classify(summary(targets=targets))['status']=='insufficient'

def test_multiple_predictions_are_not_quality_certificate():
    x=R.classify(summary((0,1,1)));assert x['status']=='no_constant_top1_limitation' and 'not a quality' in x['reason']

def test_incomplete_and_empty_are_distinct_from_collapse():
    assert R.classify(summary(expected=4))['status']=='unknown'
    assert R.classify(R.Accumulator([1,2],0).finish())['status']=='insufficient'

def test_invalid_batch_has_no_partial_mutation():
    a=R.Accumulator([1,2],2)
    with pytest.raises(ValueError):a.add([0,1],[[True,False],[False,False]])
    assert a.finish()['rows']==0

@pytest.mark.parametrize('change',[{'rows':True},{'expected_rows':False},{'predicted_top1_counts':[2,0]},
    {'target_memberships':[0,0]},{'incompatible_top1_rows':0},{'classes':[2,1]}])
def test_inconsistent_summary_fails_closed(change):
    x=summary();x.update(change)
    with pytest.raises(ValueError):R.classify(x)

def test_selected_epoch_not_last_survives_history_transport():
    from gpx_recipe.preparation.structural_history import pack,restore
    m=model();m['validation_readiness']=R.record_from_model(m)
    assert R.describe(m)['status']=='constant_top1_limitation'
    m['history'][1]['padding']='x'*300000;m['history']=pack(m['history'])
    assert isinstance(m['history'],dict)and R.describe(restore(m))['status']=='constant_top1_limitation'

@pytest.mark.parametrize('field,value',[('weights_sha256','c'*64),('input_sha256','d'*64),('selected_epoch',2),
    ('candidate_groups',{'a':2,'b':1}),('class_candidate_ids',{'1':['b'],'2':['a']})])
def test_selected_identity_mismatch_rejected(field,value):
    m=model();m['validation_readiness']=R.record_from_model(m);m[field]=value
    with pytest.raises(ValueError,match='differs'):R.describe(m)

def test_selected_summary_mismatch_rejected():
    m=model();m['validation_readiness']=R.record_from_model(m);m['history'][0]['validation'][R.SUMMARY]=summary((0,1,1))
    with pytest.raises(ValueError,match='differs'):R.describe(m)

def test_missing_legacy_record_stays_unknown_and_no_mutation():
    assert R.describe({})['status']=='unknown'
    m=model();old=copy.deepcopy(m);R.record_from_model(m);assert m==old
    m['history'][0]['validation'].clear();assert R.record_from_model(m)is None


def test_coherently_altered_summary_cannot_change_catalogue_classes():
    m=model();m['validation_readiness']=R.record_from_model(m)
    m['validation_readiness']['validation']['classes']=[3,4]
    with pytest.raises(ValueError,match='differs'):R.describe(m)


def test_all_null_single_class_is_insufficient_not_collapsed():
    a=R.Accumulator([221],2);a.add([0,0],[[True],[True]])
    assert R.classify(a.finish())['status']=='insufficient'


def test_summary_does_not_change_existing_checkpoint_selection_key():
    from gpx_recipe.preparation.structural_compatible_objective import checkpoint_key,OBJECTIVE
    for metric in [dict(macro_top5=.7,top5=.8,loss=1.2),dict(loss_method=OBJECTIVE,macro_compatible_nll=1.1,loss=1.2)]:
        assert checkpoint_key(metric)==checkpoint_key(dict(metric,classification_summary=summary()))


def test_record_is_an_independent_snapshot_of_selected_summary():
    m=model();before=copy.deepcopy(m);record=R.record_from_model(m)
    record['validation']['predicted_top1_counts'][0]=0
    assert m==before


def test_constant_outside_shared_aliases_reports_real_incompatibility():
    a=R.Accumulator([1,2,3],2);a.add([2,2],[[True,True,False],[True,True,False]])
    x=R.classify(a.finish())
    assert x['status']=='constant_top1_limitation'and x['incompatible_top1_rows']==2
    assert '2 of 2' in x['reason']


def test_single_supported_group_still_reports_wrong_predictions():
    a=R.Accumulator([1,2],2);a.add([1,1],[[True,False],[True,False]])
    x=R.classify(a.finish())
    assert x['status']=='insufficient' and '2 of 2' in x['reason']


@pytest.mark.parametrize('inputs',[['b'*64],['b'*64,'c'*64],['b'*64,'b'*64],['b'*64]*5000])
def test_ordered_cohort_hashes_preserve_exact_identity_and_snapshot(inputs):
    import json
    m=model();m['input_sha256']=inputs
    record=R.record_from_model(m)
    assert record['binding']['input_sha256']==inputs and record['binding']['input_sha256']is not inputs
    m['validation_readiness']=json.loads(json.dumps(record))
    assert R.describe(m)['status']=='constant_top1_limitation'


@pytest.mark.parametrize('change',['reorder','replace','drop','append','scalar'])
def test_changed_ordered_cohort_input_binding_is_rejected(change):
    m=model();m['input_sha256']=['b'*64,'c'*64];m['validation_readiness']=R.record_from_model(m)
    if change=='reorder':m['input_sha256'].reverse()
    elif change=='replace':m['input_sha256'][0]='d'*64
    elif change=='drop':m['input_sha256'].pop()
    elif change=='append':m['input_sha256'].append('d'*64)
    else:m['input_sha256']='b'*64
    with pytest.raises(ValueError,match='differs'):R.describe(m)


def test_mutating_saved_input_list_cannot_mutate_the_model_identity():
    m=model();m['input_sha256']=['b'*64,'c'*64];m['validation_readiness']=R.record_from_model(m)
    m['validation_readiness']['binding']['input_sha256'][0]='d'*64
    assert m['input_sha256']==['b'*64,'c'*64]
    with pytest.raises(ValueError,match='differs'):R.describe(m)


@pytest.mark.parametrize('inputs',[None,True,{},(),[],['b'*64,None],['B'*64],['short'],[['b'*64]],['b'*64]*5001])
def test_invalid_cohort_hashes_fail_closed(inputs):
    m=model();m['input_sha256']=inputs
    with pytest.raises(ValueError,match='identities required'):R.record_from_model(m)


@pytest.mark.parametrize('weights',[None,True,['a'*64],'A'*64,'short'])
def test_ordered_inputs_do_not_relax_selected_weight_hash(weights):
    m=model();m['input_sha256']=['b'*64];m['weights_sha256']=weights
    with pytest.raises(ValueError,match='identities required'):R.record_from_model(m)
