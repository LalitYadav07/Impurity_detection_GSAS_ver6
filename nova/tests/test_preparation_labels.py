"""Structural children of the same irrep remain distinguishable and searchable."""
import json
from types import SimpleNamespace

import pytest

from radar_pd_nova.preparation_labels import entry_label,scope_labels,native_dimensions,training_description,training_validation


@pytest.mark.parametrize('phase,handle,expected',[
    ('awaiting_submission',None,dict(accepted=0,reconciling=0,waiting=1)),
    ('awaiting_submission',dict(submission_started=False,job=None),dict(accepted=0,reconciling=0,waiting=1)),
    ('needs_recovery',dict(submission_started=True,job=None),dict(accepted=0,reconciling=1,waiting=0)),
    ('submitted',dict(submission_started=True,job=dict(status='queued')),dict(accepted=1,reconciling=0,waiting=0)),
    ('submitted',dict(submission_started=True,job=dict(status='running')),dict(accepted=1,reconciling=0,waiting=0)),
    ('submitted',dict(submission_started=True,job=dict(status='ok')),dict(accepted=1,reconciling=0,waiting=0)),
    ('collected',dict(submission_started=True,job=dict(status='ok')),dict(accepted=0,reconciling=0,waiting=0)),
])
def test_queue_status_does_not_claim_an_unsubmitted_intent_is_a_galaxy_job(phase,handle,expected):
    from radar_pd_nova.preparation_labels import queue_activity
    assert queue_activity(dict(jobs=[dict(phase=phase,handle=handle)]))==expected


def test_queue_status_label_keeps_submission_uncertainty_and_completed_receipts_distinct():
    from radar_pd_nova.preparation_labels import queue_activity_label
    state=dict(jobs=[dict(phase='submitted',handle=dict(job=dict(status='ok'))),
        dict(phase='needs_recovery',handle=dict(submission_started=True,job=None)),
        dict(phase='awaiting_submission',handle=None),
        dict(phase='collected',handle=dict(job=dict(status='ok')))])
    assert queue_activity_label(state)==(
        '1 accepted Galaxy job awaiting results · 1 submission being checked · 1 batch waiting to submit.')
    assert queue_activity_label(None)=='No Galaxy jobs awaiting results.'


def test_pending_admission_does_not_look_idle_while_its_recovery_state_is_saved():
    from radar_pd_nova.preparation_labels import queue_activity_label
    state=dict(paused=False,jobs=[])
    assert queue_activity_label(state,pending=1)==(
        'Preparing the next batch and saving its recovery information; no Galaxy job has been submitted yet.')
    assert queue_activity_label(dict(paused=True,jobs=[]),pending=1)=='No Galaxy jobs awaiting results.'
    assert queue_activity_label(state,pending=0)=='No Galaxy jobs awaiting results.'


@pytest.mark.parametrize('phase,started,status,reason,expected',[
    ('awaiting_submission',False,None,'','no training job has been acknowledged'),
    ('needs_recovery',True,None,'','Recovering the existing training submission'),
    ('submitted',True,'queued','','queued in Galaxy'),
    ('submitted',True,'running','','running in Galaxy'),
    ('submitted',True,'ok','','collecting and verifying'),
    ('awaiting_submission',False,None,'Waiting for the current GPU training job to finish.','current GPU training job'),
    ('awaiting_submission',False,None,'This older training plan cannot run on the GPU trainer.','older training plan'),
])
def test_training_status_distinguishes_local_preparation_queue_and_running_work(phase,started,status,reason,expected):
    from radar_pd_nova.preparation_labels import training_progress
    library=SimpleNamespace(row=lambda key:dict(model=dict(kind='structural-training' if key=='train' else 'structural-examples')))
    job=dict(phase=phase,reason=reason,members=[dict(entry='train'),dict(entry='examples')],outcomes={},
        handle=dict(submission_started=started,job=None if status is None else dict(status=status)))
    result=training_progress(library,dict(jobs=[job]))
    assert list(result)==['train'] and expected in result['train']
    assert 'trained on GPU' not in result['train']


def test_latest_active_training_segment_preserves_the_verified_checkpoint_progress():
    from radar_pd_nova.preparation_labels import training_progress
    library=SimpleNamespace(row=lambda _:dict(model=dict(kind='structural-training')))
    old=dict(phase='collected',reason='20 epochs checkpointed',members=[dict(entry='train')],
        outcomes=dict(train=dict(reason='training_checkpoint_available')))
    active=dict(phase='submitted',reason='',members=[dict(entry='train')],outcomes={},
        handle=dict(submission_started=True,job=dict(status='running')))
    message=training_progress(library,dict(jobs=[old,active]))['train']
    assert message.startswith('20 epochs checkpointed Current segment: ')
    assert 'running in Galaxy' in message


@pytest.mark.parametrize('started,status,expected',[
    (False,None,'no training job has been acknowledged'),
    (True,None,'Recovering the existing training submission'),
    (True,'queued','queued in Galaxy'),
    (True,'ok','collecting and verifying'),
])
def test_saved_training_progress_stays_visible_during_continuation_handoffs(started,status,expected):
    from radar_pd_nova.preparation_labels import training_progress
    library=SimpleNamespace(row=lambda _:dict(model=dict(kind='structural-training')))
    old=dict(phase='collected',reason='Verified 36 / 60 epochs.',members=[dict(entry='train',attempt=1)],
        outcomes=dict(train=dict(reason='training_checkpoint_available')))
    active=dict(phase='submitted',reason='',members=[dict(entry='train',attempt=1)],outcomes={},
        handle=dict(submission_started=started,job=None if status is None else dict(status=status)))
    message=training_progress(library,dict(jobs=[old,active]))['train']
    assert message.startswith('Verified 36 / 60 epochs. Current segment: ')
    assert expected in message


def test_explicit_training_retry_does_not_claim_a_previous_attempts_epochs():
    from radar_pd_nova.preparation_labels import training_progress
    library=SimpleNamespace(row=lambda _:dict(model=dict(kind='structural-training')))
    old=dict(phase='collected',reason='Verified 36 / 60 epochs.',members=[dict(entry='train',attempt=1)],
        outcomes=dict(train=dict(reason='training_checkpoint_available')))
    active=dict(phase='submitted',reason='',members=[dict(entry='train',attempt=2)],outcomes={},
        handle=dict(submission_started=True,job=dict(status='running')))
    message=training_progress(library,dict(jobs=[old,active]))['train']
    assert 'running in Galaxy' in message
    assert '36 / 60' not in message and 'Current segment' not in message


def test_training_progress_keeps_entries_and_later_checkpoints_separate():
    from radar_pd_nova.preparation_labels import training_progress
    library=SimpleNamespace(row=lambda _:dict(model=dict(kind='structural-training')))
    def saved(key,epochs):
        return dict(phase='collected',reason=f'Verified {epochs} / 60 epochs.',
            members=[dict(entry=key,attempt=1)],outcomes={key:dict(reason='training_checkpoint_available')})
    def active(key):
        return dict(phase='submitted',reason='',members=[dict(entry=key,attempt=1)],outcomes={},
            handle=dict(submission_started=True,job=dict(status='running')))
    result=training_progress(library,dict(jobs=[saved('one',20),saved('two',8),saved('one',36),active('one'),active('two')]))
    assert result['one'].startswith('Verified 36 / 60 epochs.')
    assert result['two'].startswith('Verified 8 / 60 epochs.')


def test_children_of_one_irrep_show_their_declared_subgroup_and_k():
    one=dict(kind='structural',settings=dict(candidate=dict(id='one',irrep='GM3+',modes=['a']*16)))
    two=dict(kind='structural',settings=dict(candidate=dict(id='two',irrep='GM3+',modes=['a']*27)))
    labels={('structural','one'):[dict(k=['0','0','0'],label='P1 (a,0) 12 C2/m, basis={(1,2,0),(-1,0,0),(-1/3,-2/3,1/3)}')],
            ('structural','two'):[dict(k=['0','0','0'],label='C1 (a,b) 2 P-1, basis={(1,0,0),(1,1,0),(2/3,1/3,1/3)}')]}
    left=entry_label(one,labels);right=entry_label(two,labels)
    assert left['model']=='C2/m · GM3+' and right['model']=='P-1 · GM3+'
    assert left['k']==right['k']=='0, 0, 0'
    assert left['coordinates']=='16 displacement modes in discovery; native count pending'
    assert right['coordinates']=='27 displacement modes in discovery; native count pending'
    assert left['candidate']!=right['candidate']


def test_training_pattern_shards_keep_the_model_scope_visible():
    model=dict(kind='structural-examples',settings=dict(candidate=dict(id='one',irrep='GM3+',modes=['a']),
        trajectory_slice=[8,16],trajectories=64))
    labels={('structural','one'):[dict(k=['0','0','0'],label='P1 (a,0) 12 C2/m, basis={(1,2,0),(-1,0,0),(-1/3,-2/3,1/3)}')]}
    result=entry_label(model,labels)
    assert result['model']=='C2/m · GM3+ · training patterns'
    assert result['k']=='0, 0, 0'
    assert result['coordinates'].startswith('Trajectories 9–16 of 64')


def test_legacy_and_ambiguous_scope_never_invent_a_propagation_vector():
    model=dict(kind='structural',settings=dict(candidate=dict(id='one',irrep='GM3+',modes=[])))
    assert entry_label(model,{})['k']==''
    labels={('structural','one'):[dict(k=['0','0','0'],label='one'),dict(k=['0','0','1/2'],label='two')]}
    assert entry_label(model,labels)['k']==''


def test_magnetic_scope_uses_its_explicit_vector_and_preserves_bns_label():
    model=dict(kind='magnetic',settings=dict(k=['0','0','1/2'],candidate=dict(id='same',magnetic_space_group='P_S1')))
    labels={('magnetic','same'):[dict(k=['0','0','0'],label='other'),dict(k=['0','0','1/2'],label='chosen')]}
    assert entry_label(model,labels)['model']=='P_S1'
    assert entry_label(model,labels)['k']=='0, 0, 1/2'


@pytest.mark.parametrize('modes',[None,[], 'unavailable'])
def test_missing_discovery_count_never_claims_zero_native_coordinates(modes):
    model=dict(kind='structural',settings=dict(candidate=dict(id='one',modes=modes)))
    assert entry_label(model,{})['coordinates']=='Native coordinate count unavailable'
    assert entry_label(model,{},dimensions=(2,3))['coordinates']==(
        '2 native displacement coordinates · 3 lattice coordinates')


def test_completed_dimensions_use_only_checked_matching_entry_metadata(tmp_path):
    model=dict(kind='structural',settings=dict(candidate=dict(id='one',modes=[])),grid={'bank':1})
    name='entries/one/attempt-1/entry.json';path=tmp_path/name;path.parent.mkdir(parents=True)
    document=dict(schema='radar-experiment-preparation-entry/v1',kind='structural',
        settings=model['settings'],grid=model['grid'],detail=dict(mode_dimensions=2,cell_dimensions=3))
    path.write_text(json.dumps(document));seen=[]
    def verify(names):seen.extend(names);return {name:path}
    library=SimpleNamespace(root=tmp_path,verify_assets=verify)
    entry=dict(state='prepared',model=model,files=[dict(path=name)])
    assert native_dimensions(library,entry)==(2,3)
    assert seen==[name]
    assert native_dimensions(library,dict(entry,state='pending')) is None
    document['settings']={};path.write_text(json.dumps(document))
    with pytest.raises(ValueError,match='differs from this model'):native_dimensions(library,entry)


@pytest.mark.parametrize('counts',[(True,3),(-1,3),(2,None),(2,'3')])
def test_untyped_completed_counts_are_unavailable(tmp_path,counts):
    model=dict(kind='structural',settings={},grid={});name='entries/one/entry.json'
    path=tmp_path/name;path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(schema='radar-experiment-preparation-entry/v1',kind='structural',
        settings={},grid={},detail=dict(mode_dimensions=counts[0],cell_dimensions=counts[1]))))
    library=SimpleNamespace(root=tmp_path,verify_assets=lambda names:{name:path})
    assert native_dimensions(library,dict(state='prepared',model=model,files=[dict(path=name)])) is None


def test_completed_training_shows_clean_splits_without_calling_simulated_rows_independent_pairs(tmp_path):
    from gpx_recipe.preparation.structural_training_counts import describe
    dataset=describe(['a','a','b','c'],[0,0,1,2],[True,False,True,True],generated_pairs=5,simulated_observations=2)
    model=dict(kind='structural-training',settings={},grid={});name='entries/train/entry.json'
    path=tmp_path/name;path.parent.mkdir(parents=True)
    document=dict(schema='radar-experiment-preparation-entry/v1',kind='structural-training',
        settings={},grid={},detail=dict(dataset=dataset))
    path.write_text(json.dumps(document));seen=[]
    def verify(names):seen.extend(names);return {name:path}
    library=SimpleNamespace(root=tmp_path,verify_assets=verify)
    entry=dict(state='prepared',model=model,files=[dict(path=name)])
    result=training_description(library,entry)
    assert '3 unique clean pairs' in result and 'train / validation / test: 1 / 1 / 1' in result
    assert '1 additional simulated rows' in result and '3 separate trajectory groups' in result
    assert seen==[name]
    assert training_description(library,dict(entry,state='pending')) is None
    document['detail']={};path.write_text(json.dumps(document))
    assert training_description(library,entry) is None
    document['detail']={'dataset':dict(dataset,unique_clean_pairs=30)};path.write_text(json.dumps(document))
    with pytest.raises(ValueError):training_description(library,entry)


def test_completed_training_exposes_thin_family_coverage_alongside_total_pairs(tmp_path):
    from gpx_recipe.preparation.structural_training_counts import describe
    dataset=describe(['a','a','a','b','c'],[0,0,0,1,2],[True,True,False,True,True],
        generated_pairs=4,simulated_observations=1,classes=[6,8],
        compatible_labels=[[True,True],[True,False],[False,True],[True,True],[True,True]])
    name='entries/train/entry.json';path=tmp_path/name;path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(schema='radar-experiment-preparation-entry/v1',
        kind='structural-training',settings={},grid={},detail=dict(dataset=dataset))))
    library=SimpleNamespace(root=tmp_path,verify_assets=lambda names:{name:path})
    entry=dict(state='prepared',model=dict(kind='structural-training',settings={},grid={}),files=[dict(path=name)])
    text=training_description(library,entry)
    assert '4 unique clean pairs' in text
    assert '2 symmetry families; least-covered SG 8: 1 clean training pair across 1 trajectory' in text
    assert 'independent experiments' not in text


def validation_entry(tmp_path, partitions):
    name='entries/train/entry.json';path=tmp_path/name;path.parent.mkdir(parents=True)
    document=dict(schema='radar-experiment-preparation-entry/v1',kind='structural-training',
        settings={},grid={},detail=dict(test=dict(observation_metrics=dict(partitions=partitions))))
    path.write_text(json.dumps(document))
    seen=[]
    def verify(names):seen.extend(names);return {name:path}
    library=SimpleNamespace(root=tmp_path,verify_assets=verify)
    entry=dict(state='prepared',model=dict(kind='structural-training',settings={},grid={}),files=[dict(path=name)])
    return library,entry,seen


def test_validation_keeps_high_clean_recall_separate_from_poor_perturbed_recall(tmp_path):
    library,entry,seen=validation_entry(tmp_path,dict(
        clean_native=dict(rows=100,top5=.97),simulated_observation=dict(rows=900,top5=.35)))
    rows=training_validation(library,entry)
    assert [(r['value'],r['count']) for r in rows]==[
        ('Top-5 97.0%','100 held-out patterns'),('Top-5 35.0%','900 held-out patterns')]
    assert [r['title'] for r in rows]==['Clean native simulations','Simulated observation variants']
    assert seen==['entries/train/entry.json']
    assert training_validation(library,dict(entry,state='preparing'))==[]


def test_zero_observation_partition_is_not_reported_as_zero_accuracy(tmp_path):
    library,entry,_=validation_entry(tmp_path,dict(
        clean_native=dict(rows=20,top5=.9),simulated_observation=dict(rows=0,top5=None)))
    assert len(training_validation(library,entry))==1


def test_common_classes_cannot_hide_weak_class_recovery_in_validation(tmp_path):
    library,entry,_=validation_entry(tmp_path,dict(clean_native=dict(
        rows=1000,top5=.98,macro_top5=.51,worst_class_top5=.02)))
    row=training_validation(library,entry)[0]
    assert row['value']=='Top-5 98.0%'
    assert row['detail'].startswith('Class-balanced compatible hit: 51.0% · Lowest class compatible hit: 2.0%')


def test_ambiguous_pattern_hit_cannot_hide_loss_of_a_compatible_label(tmp_path):
    import numpy as np
    from gpx_recipe.preparation.structural_label_retention import LabelRetention
    meter=LabelRetention([1,2,3,4,5,6],5)
    meter.add(np.array([[True,False,False,False,False,True]]),np.array([[0,1,2,3,4,5]]))
    library,entry,_=validation_entry(tmp_path,dict(clean_native=dict(
        rows=1,top5=1.,macro_top5=1.,worst_class_top5=1.,
        label_retention=dict(top5=meter.finish()))))
    row=training_validation(library,entry)[0]
    assert row['value']=='Top-5 100.0%'
    assert row['detail'].startswith('Each compatible label: 50.0% average · Lowest label: 0.0% · All labels retained: 0.0% of patterns')
    path=tmp_path/'entries/train/entry.json'
    document=json.loads(path.read_text())
    document['detail']['test']['observation_metrics']['partitions']['clean_native']['top5']=.5
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError,match='same top-five counts'):
        training_validation(library,entry)


@pytest.mark.parametrize('bad',[True,float('nan'),-.1,1.1])
def test_invalid_class_balanced_diagnostics_cannot_be_shown_as_accuracy(tmp_path,bad):
    library,entry,_=validation_entry(tmp_path,dict(clean_native=dict(rows=20,top5=.9,macro_top5=bad)))
    with pytest.raises(ValueError,match='Per-class'):training_validation(library,entry)


@pytest.mark.parametrize('row',[dict(rows=True,top5=.9),dict(rows=-1,top5=.9),
    dict(rows=2,top5=True),dict(rows=2,top5=1.1),dict(rows=2,top5=float('nan')),
    dict(rows=2,top5=None)])
def test_invalid_validation_values_cannot_be_displayed_as_accuracy(tmp_path,row):
    library,entry,_=validation_entry(tmp_path,dict(clean_native=row))
    with pytest.raises(ValueError):training_validation(library,entry)


def test_scope_labels_verify_the_captured_metadata_and_only_include_selected_models(tmp_path):
    path=tmp_path/'scope.json';document=dict(schema='radar-preparation-declared-scope/v1',searches=[
        dict(kind='structural',k=['0','0','0'],selected_candidates=['chosen'],coverage=dict(candidates=[
            dict(id='chosen',label='A'),dict(id='deferred',label='B')]))])
    path.write_text(json.dumps(document));seen=[]
    def verified(names):seen.extend(names);return {'scope.json':path}
    library=SimpleNamespace(root=tmp_path,document=dict(specification=dict(scope='scope.json')),verify_assets=verified)
    assert scope_labels(library)=={('structural','chosen'):[dict(k=['0','0','0'],label='A')]}
    assert seen==['scope.json']
    path.write_bytes(b' '* (4*1024*1024+1))
    with pytest.raises(ValueError,match='metadata budget'):scope_labels(library)


@pytest.mark.parametrize('searches',[None,17,[None],[dict(kind='structural',k='000')],
    [dict(kind='structural',k=['0','0','0'],selected_candidates=[{}],coverage={})]])
def test_malformed_optional_display_metadata_cannot_invent_model_labels(tmp_path,searches):
    path=tmp_path/'scope.json';path.write_text(json.dumps(dict(schema='radar-preparation-declared-scope/v1',searches=searches)))
    library=SimpleNamespace(root=tmp_path,document=dict(specification=dict(scope='scope.json')),
        verify_assets=lambda names:{'scope.json':path})
    assert scope_labels(library)=={}


def rendering_entry(tmp_path,status):
    from gpx_recipe.preparation.structural_rendering_status import summarize
    name='entries/patterns/entry.json';path=tmp_path/name;path.parent.mkdir(parents=True)
    detail={} if status is None else dict(rendering_status=status)
    path.write_text(json.dumps(dict(schema='radar-experiment-preparation-entry/v1',
        kind='structural-examples',settings={},grid={},detail=detail)))
    seen=[]
    def verify(names):seen.extend(names);return {name:path}
    library=SimpleNamespace(root=tmp_path,verify_assets=verify)
    entry=dict(state='prepared',model=dict(kind='structural-examples',settings={},grid={}),files=[dict(path=name)])
    return library,entry,seen


def test_pnc_raw_rendering_receipt_reaches_saved_entry_ui(tmp_path):
    from gpx_recipe.preparation.structural_rendering_status import summarize
    from radar_pd_nova.preparation_labels import rendering_description
    status=summarize(dict(examples=32,independent_native_checks=2,regenerated_examples=0,
        renderer=dict(method='native PNC factors plus original float32 CW window sums',
            requests=32,captures=1,hits=31,full_native_calls=1,structure_factor_only_calls=31,
            raw_window_sum_calls=32,cached_peak_fortran_calls=0,cache_entries=1,evictions=0,
            single_bin_noop_wrapper_calls=0,minimum_cell_repeats=32,bypasses={})))
    library,entry,seen=rendering_entry(tmp_path,status);value=rendering_description(library,entry)
    assert value['summary']=='PNC native window reuse · 32 patterns'
    assert 'Original native profiles, including anchors: 1' in value['details']
    assert 'Peak-kernel calls during saved-window sums: 0' in value['details']
    assert not any(line.startswith('Native fallbacks:') for line in value['details'])
    assert any('at least 32 patterns' in line for line in value['details'])
    assert seen==['entries/patterns/entry.json']


def test_rendering_details_keep_anchor_fallback_and_checks_separate(tmp_path):
    from gpx_recipe.preparation.structural_rendering_status import summarize
    from radar_pd_nova.preparation_labels import rendering_description
    status=summarize(dict(examples=8,independent_native_checks=2,regenerated_examples=3,
        original_profile_fallback=True,renderer=dict(method='batched native scalars and original native TOF kernels',
        requests=4,rendered=3,native_anchor_checks=1,native_fallback_calls=1,kernel_hits=50,kernel_misses=5,
        bypasses={'Kernel context changed':1})))
    library,entry,seen=rendering_entry(tmp_path,status);result=rendering_description(library,entry)
    assert result['summary']=='Native kernel batching · native fallback used · 8 patterns'
    assert 'Native anchor checks: 1' in result['details']
    assert 'Native fallbacks: 1' in result['details']
    assert 'Independent native checks: 2' in result['details']
    assert 'Regenerated patterns: 3' in result['details']
    assert not any('total native' in v.lower() and ': ' in v for v in result['details'])
    assert seen==['entries/patterns/entry.json']


def test_missing_or_malformed_legacy_rendering_has_no_invented_counts(tmp_path):
    from radar_pd_nova.preparation_labels import rendering_description
    library,entry,_=rendering_entry(tmp_path,None)
    result=rendering_description(library,entry)
    assert result['summary']=='Rendering details unavailable'
    assert all('0' not in line for line in result['details'])
    assert rendering_description(library,dict(entry,state='pending')) is None
    path=tmp_path/'entries/patterns/entry.json';doc=json.loads(path.read_text());doc['detail']['rendering_status']={'patterns':True};path.write_text(json.dumps(doc))
    assert rendering_description(library,entry)['summary']=='Rendering details unavailable'


def test_original_native_rendering_does_not_claim_cache_hits(tmp_path):
    from gpx_recipe.preparation.structural_rendering_status import summarize
    from radar_pd_nova.preparation_labels import rendering_description
    status=summarize(dict(examples=4,renderer={'method':'original native profile'},
        independent_native_anchor_checks=0,regenerated_examples=0,original_profile_fallback=False))
    library,entry,_=rendering_entry(tmp_path,status);result=rendering_description(library,entry)
    assert result['summary']=='Original native rendering · 4 patterns'
    assert not any('kernel' in line.lower() for line in result['details'])


def test_engine_internal_fallback_is_visible_without_outer_regeneration(tmp_path):
    from gpx_recipe.preparation.structural_rendering_status import summarize
    from radar_pd_nova.preparation_labels import rendering_description
    status=summarize(dict(examples=8,independent_native_checks=2,regenerated_examples=0,
        original_profile_fallback=False,renderer=dict(method='batched native scalars and original native TOF kernels',
        requests=8,rendered=7,native_anchor_checks=1,native_fallback_calls=1)))
    library,entry,_=rendering_entry(tmp_path,status)
    assert 'native fallback used' in rendering_description(library,entry)['summary']


def test_rejected_first_anchor_is_visible_before_any_later_fallback(tmp_path):
    from gpx_recipe.preparation.structural_rendering_status import summarize
    from radar_pd_nova.preparation_labels import rendering_description
    status=summarize(dict(examples=1,original_profile_fallback=False,
        renderer=dict(method='batched native scalars and original native TOF kernels',
            requests=1,rendered=1,native_anchor_checks=1,native_fallback_calls=0,
            anchor_comparison={'array_identical':False})))
    library,entry,_=rendering_entry(tmp_path,status);display=rendering_description(library,entry)
    assert 'native fallback used' in display['summary']
    assert 'Native anchor agreement: did not match' in display['details']
    assert 'Native fallbacks: 0' in display['details']


@pytest.mark.parametrize('renderer_kind',['tof','pnc'])
def test_actual_examples_receipt_reaches_rendering_ui(monkeypatch,tmp_path,renderer_kind):
    from gpx_recipe.preparation import structural_jobs as jobs,structural_examples
    from gpx_recipe.preparation.structural_rendering_status import summarize
    from gpx_recipe.symmetry.compiler import file_sha
    from radar_pd_nova.preparation_labels import rendering_description
    paths={}
    for name in ('source','instrument','child'):
        p=tmp_path/(name+'.txt');p.write_text('unit fixture');paths[name]=str(p)
    out=tmp_path/'block'
    settings=dict(candidate={'id':'sample'},mode_radius=.1,cell_radius=.1,seed=1,
                  trajectories=1,steps=4,trajectory_slice=[0,1])
    request=dict(paths,destination=str(out),settings=settings,grid={})
    detail=dict(examples=4,candidate={'id':'sample'},trajectory_slice=[0,1],mode_dimensions=2,
        cell_dimensions=1,seconds=.5,examples_sha256='a'*64,independent_native_anchor_checks=1,
        regenerated_examples=0,original_profile_fallback=False,
        renderer=dict(method='batched native scalars and original native TOF kernels',
                      requests=4,rendered=4,native_anchor_checks=1,native_fallback_calls=0))
    if renderer_kind=='pnc':
        detail.update(examples=32,renderer=dict(method='native PNC factors plus original float32 CW window sums',
            requests=32,captures=1,hits=31,full_native_calls=1,structure_factor_only_calls=31,
            raw_window_sum_calls=32,cached_peak_fortran_calls=0,cache_entries=1,evictions=0,
            single_bin_noop_wrapper_calls=0,minimum_cell_repeats=32,bypasses={}))
    def generate(*args,**kwargs):
        out.mkdir();(out/'examples.json').write_text(json.dumps(detail));(out/'examples.npz').write_bytes(b'fixture')
        detail['examples_sha256']=file_sha(out/'examples.npz');return detail
    monkeypatch.setattr(jobs,'validate_examples',lambda r:r)
    monkeypatch.setattr(structural_examples,'generate',generate)
    result=jobs.execute_examples(request)
    document=json.loads((out/'entry.json').read_text())
    assert document['detail']['rendering_status']==summarize(detail)
    name='block/entry.json';digest=file_sha(out/'entry.json');seen=[]
    def verify(names):
        seen.extend(names);assert file_sha(out/'entry.json')==digest;return {name:out/'entry.json'}
    library=SimpleNamespace(root=tmp_path,verify_assets=verify)
    entry=dict(state='prepared',model=dict(kind='structural-examples',settings=settings,grid={}),files=[dict(path=name)])
    display=rendering_description(library,entry)
    if renderer_kind=='tof':
        assert display['summary']=='Native kernel batching · 4 patterns'
        assert 'Native anchor checks: 1' in display['details']
    else:
        assert display['summary']=='PNC native window reuse · 32 patterns'
        assert 'Native window captures: 1' in display['details']
        assert 'Raw window sums: 32' in display['details']
    assert result['entry_sha256']==digest and seen==[name]


def test_shared_native_details_verify_once_and_preserve_public_outputs(tmp_path):
    from radar_pd_nova.preparation_labels import native_entry_details,rendering_description
    from gpx_recipe.preparation.structural_rendering_status import summarize
    status=summarize(dict(examples=4,renderer=dict(method='original native profile')))
    library,entry,seen=rendering_entry(tmp_path,status)
    path=tmp_path/'entries/patterns/entry.json';document=json.loads(path.read_text())
    document['detail'].update(mode_dimensions=2,cell_dimensions=3);path.write_text(json.dumps(document))
    expected=dict(dimensions=native_dimensions(library,entry),rendering=rendering_description(library,entry))
    seen.clear()
    assert native_entry_details(library,entry)==expected
    assert seen==['entries/patterns/entry.json']


def test_shared_native_details_reverify_each_call_and_reject_tamper(tmp_path):
    import hashlib
    from radar_pd_nova.preparation_labels import native_entry_details
    library,entry,_=rendering_entry(tmp_path,None);path=tmp_path/'entries/patterns/entry.json'
    expected=hashlib.sha256(path.read_bytes()).hexdigest();calls=[]
    def verify(names):
        calls.append(list(names))
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('Entry checksum changed')
        return {names[0]:path}
    library.verify_assets=verify
    assert native_entry_details(library,entry)['rendering']['summary']=='Rendering details unavailable'
    document=json.loads(path.read_text());document['detail']['mode_dimensions']=99;path.write_text(json.dumps(document))
    with pytest.raises(ValueError,match='checksum changed'):native_entry_details(library,entry)
    assert calls==[['entries/patterns/entry.json'],['entries/patterns/entry.json']]


def test_shared_native_details_do_not_read_unprepared_or_other_kinds(tmp_path):
    from radar_pd_nova.preparation_labels import native_entry_details
    def no_read(names):pytest.fail('No native entry should be verified')
    library=SimpleNamespace(root=tmp_path,verify_assets=no_read)
    for state,kind in [('pending','structural-examples'),('prepared','magnetic'),('prepared','structural-training')]:
        entry=dict(state=state,model=dict(kind=kind),files=[])
        assert native_entry_details(library,entry)==dict(dimensions=None,rendering=None)
