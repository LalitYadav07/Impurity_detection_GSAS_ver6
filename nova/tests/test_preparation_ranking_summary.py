"""Small target support must not be confused with the model's ranked width."""
from copy import deepcopy
import json
import pytest

from radar_pd_nova.preparation_ranking_summary import counts,metadata
from radar_pd_nova.preparation_training_record import describe
from radar_pd_nova.preparation_labels import training_validation
from gpx_recipe.preparation.structural_training_counts import describe as training_counts
from test_preparation_training_record import fixture,metadata as model_metadata
from test_preparation_labels import validation_entry


def dataset():
    return training_counts(['a','b','c','d'],[0,0,1,2],[True]*4,
        generated_pairs=4,simulated_observations=0,classes=[1,2,3,4],
        compatible_labels=[[True,False,False,False],[False,True,False,False],
                           [False,False,True,False],[False,False,False,True]])


@pytest.mark.parametrize('width',[1,4,5])
def test_top5_warning_only_when_it_includes_every_ranked_class(width):
    result=counts(ranked=width,represented=width,trained=width)
    assert result['top5_includes_all']is True
    assert f'all {width} ranked classes'in result['note']


def test_large_catalogue_four_targets_is_narrow_but_not_vacuous():
    result=counts(ranked=328,represented=4,trained=4,seen=4,unseen=0)
    assert result['top5_includes_all']is False
    assert 'Ranked classes: 328'in result['text']and 'Classes seen in training: 4'in result['text']
    assert 'does not establish broad coverage'in result['note']and 'includes all'not in result['note']
    assert metadata({'represented_classes':4},ranked_count=328)['top5_includes_all']is False


def test_per_class_table_alone_does_not_invent_ranked_width():
    result=metadata({'per_class':{'1':{'rows':3},'2':{'rows':2}}})
    assert result['ranked']is None and result['represented']==2
    assert result['top5_includes_all']is False and 'Ranked classes: not recorded'in result['text']


def test_seen_unseen_counts_use_actual_typed_train_membership():
    value={'rows':3,'per_class':{str(c):{'rows':int(c>1)}for c in range(1,5)}}
    original=deepcopy(value);result=metadata(value,classes=[1,2,3,4],dataset=dataset())
    assert (result['ranked'],result['represented'],result['trained'],result['seen'],result['unseen'])==(4,3,2,1,2)
    assert 'no recorded training examples'in result['note']and value==original


def test_missing_legacy_metadata_is_unknown_not_zero_support():
    result=metadata({'top1':.2,'top5':1.},dataset={'partitions':{'train':{'clean_pairs':20}}})
    assert result['ranked']is result['trained']is result['represented']is None
    assert result['note']=='' and result['text']=='Class support was not recorded for this result'


@pytest.mark.parametrize('rows',[True,-1,None,float('nan'),float('inf'),1048577])
def test_explicit_metric_rows_require_bounded_nonnegative_integer(rows):
    with pytest.raises(ValueError):metadata({'rows':rows},classes=[1,2])


@pytest.mark.parametrize('counts_',[[0,0],[1,0]])
def test_complete_inventory_cannot_omit_positive_metric_rows(counts_):
    value={'rows':2,'per_class':{str(i+1):{'rows':n}for i,n in enumerate(counts_)}}
    with pytest.raises(ValueError):metadata(value,classes=[1,2])


def test_complete_inventory_allows_overlapping_target_membership_and_missing_rows():
    value={'rows':2,'per_class':{'1':{'rows':2},'2':{'rows':2}}}
    assert metadata(value,classes=[1,2])['represented']==2
    value.pop('rows')
    assert metadata(value,classes=[1,2])['represented']==2


def test_zero_metric_rows_cannot_reuse_nonempty_retention():
    import numpy as np
    from gpx_recipe.preparation.structural_label_retention import LabelRetention
    meter=LabelRetention([1,2],5);meter.add(np.array([[True,False]]),np.array([[0,1]]))
    with pytest.raises(ValueError):metadata({'rows':0,'label_retention':{'top5':meter.finish()}})


@pytest.mark.parametrize('schema',['legacy-counts/v0','future-optional/v10',None,{}])
def test_unknown_optional_dataset_schema_leaves_training_support_unrecorded(schema):
    result=metadata({'top1':.2,'top5':1.},classes=[1,2],dataset={'schema':schema,'malformed_unused_field':True})
    assert result['ranked']==2 and result['trained']is None


def test_known_dataset_schema_still_rejects_malformed_counts():
    value=dataset();value['unique_rows']=True
    with pytest.raises(ValueError):metadata({},classes=[1,2,3,4],dataset=value)


@pytest.mark.parametrize('change',[{'ranked':True},{'represented':True},{'trained':-1},
    {'ranked':4,'represented':5},{'represented':3,'seen':1,'unseen':1},{'ranked':0},
    {'ranked':6,'represented':3,'trained':1,'seen':2,'unseen':1}])
def test_malformed_counts_do_not_reach_ui(change):
    with pytest.raises(ValueError):counts(**change)


@pytest.mark.parametrize('value',[{'represented_classes':True},
    {'per_class':{'01':{'rows':3}}},{'per_class':{'1':{'rows':True}}},
    {'represented_classes':2,'per_class':{'1':{'rows':3}}}])
def test_malformed_stored_denominators_rejected(value):
    with pytest.raises(ValueError):metadata(value)


def test_explicit_ranked_width_cannot_alias_boolean_or_conflict_with_inventory():
    with pytest.raises(ValueError):metadata({},classes=[1],ranked_count=True)
    with pytest.raises(ValueError):metadata({},classes=[1,2],ranked_count=328)


def test_conflicting_retention_and_per_class_counts_are_rejected():
    import numpy as np
    from gpx_recipe.preparation.structural_label_retention import LabelRetention
    meter=LabelRetention([1,2],5)
    meter.add(np.array([[True,False]]),np.array([[0,1]]))
    value={'label_retention':{'top5':meter.finish()},'per_class':{'1':{'rows':2},'2':{'rows':0}}}
    with pytest.raises(ValueError):metadata(value)


def test_training_record_displays_saved_denominators_without_reading_weights(tmp_path):
    value=model_metadata(classes=[1,2,3,4],dataset=dataset(),test=dict(top1=.25,top5=1.,
        rows=3,per_class={str(c):{'rows':int(c>1)}for c in range(1,5)}))
    library,entry,seen,_=fixture(tmp_path,value);record=describe(library,entry)
    rows={r['label']:r['value']for r in record['rows']}
    assert rows['Synthetic test · top-1 / top-5']=='25.0% / 100.0% (4 classes)'
    assert 'Seen/unseen test target classes: 1/2'in rows['Ranking and target support']
    assert 'cannot distinguish'in record['note']
    assert seen==['entry/entry.json','entry/model.json']


def test_library_validation_shows_top1_and_narrow_support_without_new_scores(tmp_path):
    library,entry,_=validation_entry(tmp_path,dict(clean_native=dict(rows=12,top1=.25,top5=1.,represented_classes=4)))
    row=training_validation(library,entry)[0]
    assert row['value']=='Top-1 25.0% · Top-5 100.0%'
    assert 'Ranked classes: not recorded'in row['detail']
    assert 'Represented test target classes: 4'in row['detail']
    assert 'cannot distinguish'not in row['detail']


def test_library_validation_rejects_invalid_optional_top1(tmp_path):
    library,entry,_=validation_entry(tmp_path,dict(clean_native=dict(rows=12,top1=True,top5=1.)))
    with pytest.raises(ValueError):training_validation(library,entry)
