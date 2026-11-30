"""Recorded device/epoch evidence is inspectable without loading neural weights."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from radar_pd_nova.preparation_training_record import describe


def fixture(tmp_path,metadata):
    model=dict(kind='structural-training',settings=dict(epochs=3),grid=dict(bank=1))
    root=tmp_path/'entry';root.mkdir()
    manifest=root/'entry.json';manifest.write_text(json.dumps(dict(
        schema='radar-experiment-preparation-entry/v1',kind=model['kind'],
        settings=model['settings'],grid=model['grid'],detail={})))
    path=root/'model.json';path.write_text(json.dumps(metadata))
    paths={p.name:str(p.relative_to(tmp_path)) for p in (manifest,path)}
    assets=[dict(path=name,sha256=hashlib.sha256((tmp_path/name).read_bytes()).hexdigest()) for name in paths.values()]
    seen=[]
    def verify(names):
        seen.extend(names)
        for name in names:
            checksum=next(a['sha256'] for a in assets if a['path']==name)
            if hashlib.sha256((tmp_path/name).read_bytes()).hexdigest()!=checksum:raise ValueError('Changed artifact')
        return {name:tmp_path/name for name in names}
    return SimpleNamespace(root=tmp_path,verify_assets=verify),dict(
        state='prepared',model=model,files=assets),seen,path


def metadata(**values):
    result=dict(schema='radar-three-curve-structural-ranking-model/v1',
        epochs=3,history=[dict(epoch=i) for i in range(1,4)],selected_epoch=2,seconds=77.5)
    result.update(values);return result


def test_bound_selected_validation_readiness_keeps_native_scope(tmp_path):
    from gpx_recipe.preparation import structural_validation_readiness as R
    a=R.Accumulator([1,2],3);a.add([0,0,0],[[True,False],[False,True],[False,True]])
    value=metadata(classes=[1,2],weights_sha256='a'*64,input_sha256='b'*64,
        candidates=[dict(id='a'),dict(id='b')],candidate_groups={'a':1,'b':2},class_candidate_ids={'1':['a'],'2':['b']})
    value['history'][1]['validation']={R.SUMMARY:a.finish()};value['validation_readiness']=R.record_from_model(value)
    library,entry,seen,_=fixture(tmp_path,value);result=describe(library,entry)
    assert 'predicted one class' in next(r['value']for r in result['rows']if r['label']=='Validation readiness')
    assert 'native candidates remain available' in result['note']and result['status']=='complete'
    assert seen==['entry/entry.json','entry/model.json']


def test_legacy_validation_readiness_explicitly_unknown(tmp_path):
    library,entry,_,_=fixture(tmp_path,metadata());result=describe(library,entry)
    assert next(r['value']for r in result['rows']if r['label']=='Validation readiness')=='Validation readiness was not recorded for this model.'


def test_forged_readiness_binding_does_not_break_training_panel(tmp_path):
    from gpx_recipe.preparation import structural_validation_readiness as R
    a=R.Accumulator([1,2],2);a.add([0,0],[[True,False],[False,True]])
    value=metadata(classes=[1,2],weights_sha256='a'*64,input_sha256='b'*64,
        candidates=[dict(id='a'),dict(id='b')],candidate_groups={'a':1,'b':2},class_candidate_ids={'1':['a'],'2':['b']})
    value['history'][1]['validation']={R.SUMMARY:a.finish()};value['validation_readiness']=R.record_from_model(value)
    value['validation_readiness']['binding']['weights_sha256']='c'*64
    with pytest.raises(ValueError):R.describe(value)
    library,entry,seen,_=fixture(tmp_path,value);result=describe(library,entry)
    rows={r['label']:r['value']for r in result['rows']}
    assert rows['Validation readiness']=='Validation readiness unavailable: saved report does not match this model'
    assert rows['Completed epochs']=='3 of 3'and rows['Selected checkpoint']=='Epoch 2'
    assert result['status']=='complete'and seen==['entry/entry.json','entry/model.json']


@pytest.mark.parametrize('device,label',[('cuda','CUDA GPU'),('mps','Apple GPU (MPS)'),('cpu','CPU')])
def test_recorded_device_and_completed_history_are_distinct_from_selected_checkpoint(tmp_path,device,label):
    library,entry,seen,_=fixture(tmp_path,metadata(training_device_transport=dict(
        device=device,portable_inference_device='cpu',representatives=4,maximum_logit_absolute_error=1e-7)))
    record=describe(library,entry);rows={r['label']:r['value'] for r in record['rows']}
    assert record['status']=='complete' and rows['Recorded training device']==label
    assert rows['Completed epochs']=='3 of 3' and rows['Selected checkpoint']=='Epoch 2'
    assert rows['Trainer time']=='1 min 18 s'
    assert rows['Portable inference'].startswith('CPU') and 'excludes Galaxy queue' in record['note']
    assert seen==['entry/entry.json','entry/model.json']  # No weights or large training arrays are read.


def test_old_cpu_metadata_does_not_invent_a_recorded_gpu_or_cpu_device(tmp_path):
    library,entry,_,_=fixture(tmp_path,metadata())
    rows={r['label']:r['value'] for r in describe(library,entry)['rows']}
    assert rows['Recorded training device']==rows['Portable inference']=='Not recorded'


def test_training_record_shows_synthetic_quality_and_prior_without_claiming_experimental_accuracy(tmp_path):
    value=metadata(classes=[5,12,148,155,160,166],test=dict(top1=.203,top5=.861),
        prior_only_test=dict(top1=.366,top5=.949),
        calibration_partition=dict(available=False,reason='Fewer than 5001 distinct clean fitting pairs'),
        dataset=dict(partitions=dict(train=dict(clean_pairs=1922))))
    library,entry,seen,_=fixture(tmp_path,value)
    record=describe(library,entry);rows={r['label']:r['value'] for r in record['rows']}
    assert rows['Synthetic test · top-1 / top-5']=='20.3% / 86.1% (6 classes)'
    assert rows['Prior-only reference · top-1 / top-5']=='36.6% / 94.9%'
    assert rows['Distinct clean training pairs']=='1,922'
    assert rows['Independent calibration'].startswith('Unavailable: Fewer than 5001')
    assert 'not experimental identification' in record['note']
    assert 'discard candidates' in record['note']
    assert seen==['entry/entry.json','entry/model.json']


@pytest.mark.parametrize('score',[True,-.1,1.1,float('nan'),'0.9'])
def test_invalid_recorded_accuracy_is_not_presented_as_a_percentage(tmp_path,score):
    library,entry,_,_=fixture(tmp_path,metadata(test=dict(top1=score,top5=.9)))
    with pytest.raises(ValueError):describe(library,entry)


def test_completed_training_shows_unresolved_strain_supervision(tmp_path):
    library,entry,seen,_=fixture(tmp_path,metadata(mode_family_supervision=dict(
        native_points=9224,unresolved_native_strain_rows=528,strain_labels_from_out_of_basis_projection=False)))
    result=describe(library,entry);rows={r['label']:r['value'] for r in result['rows']}
    assert result['status']=='complete'
    assert rows['Native strain labels']=='528 of 9224 native curves unresolved'
    assert 'not zero strain or evidence of absence' in result['note']
    assert seen==['entry/entry.json','entry/model.json']


@pytest.mark.parametrize('change',[dict(unresolved_native_strain_rows=-1),
    dict(unresolved_native_strain_rows=11),dict(unresolved_native_strain_rows=True),
    dict(strain_labels_from_out_of_basis_projection=True)])
def test_invalid_unresolved_strain_count_is_rejected(tmp_path,change):
    supervision=dict(native_points=10,unresolved_native_strain_rows=2,
                     strain_labels_from_out_of_basis_projection=False)
    supervision.update(change)
    library,entry,_,_=fixture(tmp_path,metadata(mode_family_supervision=supervision))
    with pytest.raises(ValueError,match='unresolved strain targets'):describe(library,entry)


def test_partial_history_cannot_be_presented_as_completed_training(tmp_path):
    value=metadata();value.update(history=[dict(epoch=1)],selected_epoch=1)
    library,entry,_,_=fixture(tmp_path,value);record=describe(library,entry)
    assert record['status']=='partial' and 'does not establish completed training' in record['note']
    assert next(r['value'] for r in record['rows'] if r['label']=='Completed epochs')=='1 of 3'


def test_lossless_packed_history_keeps_all_completed_epochs(tmp_path):
    from gpx_recipe.preparation.structural_history import pack
    value=metadata();value['history']=pack([dict(epoch=i,padding='x'*100000) for i in range(1,4)])
    assert isinstance(value['history'],dict)
    library,entry,_,_=fixture(tmp_path,value)
    assert describe(library,entry)['status']=='complete'


@pytest.mark.parametrize('change',[
    dict(schema='unknown-model/v1'),dict(schema=None),dict(schema=[]),dict(schema={}),
    dict(epochs=True),dict(epochs=2),dict(selected_epoch=4),dict(selected_epoch=True),
    dict(history=[dict(epoch=1),dict(epoch=3)]),dict(history=[dict(epoch=True)]),
    dict(seconds=-1),dict(seconds=float('nan')),
    dict(training_device_transport=dict(device=['cuda'])),
    dict(training_device_transport=dict(device='gpu',portable_inference_device='cpu')),
    dict(training_device_transport=dict(device='cuda',portable_inference_device='cuda',representatives=1,maximum_logit_absolute_error=0)),
])
def test_malformed_or_conflicting_training_records_are_not_displayed_as_evidence(tmp_path,change):
    value=metadata();value.update(change)
    library,entry,_,_=fixture(tmp_path,value)
    with pytest.raises(ValueError):describe(library,entry)


def test_changed_artifact_is_rejected_and_incomplete_entries_are_not_read(tmp_path):
    library,entry,seen,path=fixture(tmp_path,metadata())
    assert describe(library,dict(entry,state='preparing')) is None and not seen
    path.write_text(json.dumps(metadata(seconds=100)))
    with pytest.raises(ValueError,match='Changed artifact'):describe(library,entry)


def test_legacy_library_without_metadata_explains_missing_training_details(tmp_path):
    library,entry,_,_=fixture(tmp_path,metadata());entry['files']=entry['files'][:1]
    record=describe(library,entry)
    assert record['status']=='unrecorded' and record['rows']==[] and 'No device' in record['note']


def test_oversized_training_metadata_is_rejected_before_its_checksum_is_read(tmp_path):
    library,entry,seen,path=fixture(tmp_path,metadata());path.write_bytes(b' '*(2*1024**2+1))
    with pytest.raises(ValueError,match='metadata bound'):describe(library,entry)
    assert seen==['entry/entry.json']
