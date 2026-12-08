"""User interaction and stale-setup controls, with an in-memory Galaxy service."""
import asyncio
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from radar_pd_nova.preparation_controller import PreparationMixin
from radar_pd_nova import preparation_controller as module
from test_model_runtime import remote
from test_preparation_workspace import workspace,finish_inspection,catalog,PARENT


class State(SimpleNamespace):
    def change(self,*names):return lambda callback:callback
    def flush(self):pass


@pytest.fixture
def app(workspace):
    store,key,service=workspace
    app=PreparationMixin();app.server=SimpleNamespace(state=State(workspace_view='experiment',
        setup_collapsed=False,live_assistant_open=True));app.service=service;app._init_preparation()
    app._preparation_workspace=store;app._prep_start_driver=lambda:None
    return app,store,key,service


def load_context(app,store,key,service,tmp_path):
    finish_inspection(store,key,service,tmp_path)
    app.server.state.prep_reference=key
    asyncio.run(app._prep_load_reference(key))


def test_open_and_close_preserve_live_workspace_and_do_not_start_jobs(app):
    app,store,key,service=app;s=app.server.state
    app.open_preparation_workspace()
    assert s.workspace_view=='preparation' and s.setup_collapsed and not s.live_assistant_open
    assert s.prep_reference_options and not service.submissions
    assert s.prep_library==store.registry.selected_key()==key
    assert s.prep_entries and s.prep_table_count==2
    app.close_preparation_workspace()
    assert s.workspace_view=='experiment' and not s.setup_collapsed


def test_training_record_inspection_does_not_submit_jobs_or_load_weights(app,monkeypatch):
    from radar_pd_nova import preparation_training_record
    application,store,key,service=app;s=application.server.state
    application.open_preparation_workspace();before=len(service.submissions)
    record=dict(summary='CUDA GPU · 60 of 60 completed epochs',rows=[],status='complete',note='Recorded values')
    monkeypatch.setattr(preparation_training_record,'describe',lambda library,entry:record)
    async def read():
        assert application.show_preparation_training_record(store.registry.get(key).document['entries'][0]['id']) is None
        await asyncio.gather(*tuple(application._prep_tasks))
    asyncio.run(read())
    assert s.prep_training_record_open and s.prep_training_record==record
    assert not s.prep_busy and len(service.submissions)==before
    application.close_preparation_workspace()
    assert not s.prep_training_record_open


@pytest.mark.parametrize('leave',['library','workspace'])
def test_training_record_arriving_after_navigation_cannot_reopen_a_stale_dialog(app,monkeypatch,leave):
    application,store,key,service=app;s=application.server.state;application.open_preparation_workspace()
    async def changed_selection(*_args,**_kwargs):
        if leave=='library':s.prep_library='different-library'
        else:s.workspace_view='monitor'
        return dict(summary='Stale training record',rows=[],note='',status='complete')
    monkeypatch.setattr(module.asyncio,'to_thread',changed_selection)
    async def read():
        assert application.show_preparation_training_record(store.registry.get(key).document['entries'][0]['id']) is None
        await asyncio.gather(*tuple(application._prep_tasks))
    asyncio.run(read())
    assert not s.prep_training_record_open and s.prep_training_record is None
    assert not service.submissions


def test_new_preparation_defaults_match_the_shared_structural_refinement_domain(app):
    from gpx_recipe.structural_live.service import SearchSettings
    application,_,_,_=app;s=application.server.state;settings=SearchSettings()
    assert float(s.prep_cell_radius)==settings.cell_radius
    assert float(s.prep_mode_radius)==settings.mode_radius
    assert s.prep_opd_policy=='all'


def test_selected_preparation_concurrency_can_reach_every_offered_job_slot(app,tmp_path,monkeypatch):
    application,_,_,service=app
    application._preparation_workspace=None
    monkeypatch.setenv('RADAR_PD_PREPARATION_ROOT',str(tmp_path/'bounded-workspace'))
    store=application._preparation_store()
    assert application.server.state.prep_parallel_jobs==8
    assert store.runtime.max_active_jobs==8
    assert not service.submissions


@pytest.mark.parametrize('supports_full_units',[False,True])
def test_structural_training_is_visible_and_separately_filterable(app,tmp_path,supports_full_units):
    from gpx_recipe.preparation.batch import EXAMPLES_CAPABILITY
    from gpx_recipe.symmetry.compiler import file_sha
    application,store,key,service=app;s=application.server.state
    load_context(application,store,key,service,tmp_path)
    directory=store.root/'structural-control';child=directory/'children/child.cif'
    child.parent.mkdir(parents=True);child.write_text('data_public_scope_control\n')
    record=catalog(PARENT,['0','0','0'],structural=True)
    record['candidates'][0]['child']['sha256']=file_sha(child)
    s.sx_kind='magnetic'
    selected=store.create_models(key,name='Structural control',kind='structural',
        catalogs=[dict(catalog=record,directory=str(directory))],bank_labels=['bank 1'])
    s.prep_library=selected;application._preparation_table_changed()
    assert s.sx_kind=='structural'
    stages={row['kind']:row['total'] for row in s.prep_stage_rows}
    assert stages=={'structural':1,'structural-examples':8,'structural-training':1}
    # Later progress/table refreshes must preserve a deliberate mode change.
    s.sx_kind='magnetic'
    s.prep_stage_filter='structural-training';application._preparation_table_changed()
    assert s.sx_kind=='magnetic'
    assert s.prep_table_count==1
    assert s.prep_entries[0]['model']=='Structural family ranking model'
    assert '0 / 8 blocks prepared' in s.prep_entries[0]['reason']
    s.prep_stage_filter='structural';application._preparation_table_changed()
    assert s.prep_table_count==1 and 'training patterns' not in s.prep_entries[0]['model']
    service.tool_has_input=lambda tool,name:supports_full_units and name==EXAMPLES_CAPABILITY
    queue=store.queue(selected);queue.resume(maximum_jobs=2)
    first=queue.tick();jobs=first['queue']['jobs']
    trainer=next(row['id'] for row in store.registry.get(selected).document['entries']
        if row['model']['kind']=='structural-training')
    assert first['effective_job_limit']==1  # The fixture grants one Galaxy job.
    assert len(jobs)==1
    for job in jobs:
        assert job['mode']==('examples-batch' if supports_full_units else 'single')
        assert len(job['members'])==(4 if supports_full_units else 1)
        assert all(store.registry.get(selected).row(member['entry'])['model']['kind']=='structural-examples'
                   for member in job['members'])
    assert trainer not in {member['entry'] for job in jobs for member in job['members']}
    captured=[(job['id'],job['handle']['key']) for job in jobs]
    assert [(job['id'],job['handle']['key']) for job in queue.tick()['queue']['jobs']]==captured


def test_compiled_model_import_is_selected_without_starting_native_or_training_jobs(app,tmp_path):
    from gpx_recipe.preparation.compiled_ranker import create
    from test_compiled_ranker_native import prepared
    application,store,_,service=app;s=application.server.state
    model,parent,profile,kwargs,_=prepared(tmp_path/'compiled-inputs')
    library=create(model,parent,profile,tmp_path/'compiled-library',**kwargs)
    archive=tmp_path/'compiled-model.zip';library.export(archive)
    before=len(service.submissions)
    s.prep_library=store.import_archive(archive)['library'];application._prep_refresh()
    assert s.prep_library_kind=='Imported trained structural model'
    assert s.prep_stage_rows==[dict(kind='structural-ranking-model',title='Imported ranking models',total=1,prepared=1)]
    assert s.prep_entries[0]['model']=='Imported structural family ranking model'
    assert not s.prep_can_resume and not s.prep_can_pause
    assert len(service.submissions)==before
    assert 'no prepared native starting curves' in application._prepared_selection_caption()


def test_failed_example_dependencies_explain_why_resume_cannot_start_training(app,tmp_path):
    from test_structural_preparation_dependencies import library_inputs
    application,store,_,_=app;s=application.server.state
    library,_=library_inputs(tmp_path/'failure-control')
    for row in library.document['entries']:
        if row['model']['kind']=='structural-examples':
            attempt=library.start(row['id']);library.finish(row['id'],attempt,state='failed',reason='Synthetic failure')
    archive=tmp_path/'failure.zip';library.export(archive)
    s.prep_library=store.import_archive(archive)['library'];s.prep_stage_filter='structural-training'
    application._prep_refresh()
    assert not s.prep_can_resume and not s.prep_can_pause
    assert '2 blocks need attention' in s.prep_entries[0]['reason']
    assert '0 / 2 blocks prepared' in s.prep_entries[0]['reason']


def test_compiled_import_explains_archived_training_without_losing_source_notices(app,tmp_path):
    from test_preparation_structural_ranking_hints import prepared
    application,store,_,service=app;s=application.server.state
    library,_=prepared(tmp_path/'compiled-control')
    for row in library.document['entries']:
        if row['model']['kind']=='structural-examples':row['reason']='Retained native notice.'
    library._save()
    archive=tmp_path/'compiled.zip';library.export(archive)
    submitted=len(service.submissions)
    s.prep_library=store.import_archive(archive)['library'];application._prep_refresh()
    assert not s.prep_can_resume and not s.prep_can_pause
    assert s.prep_library_kind=='Compiled model library'
    assert 'training arrays remain in the original preparation History' in s.prep_coverage
    # Use entry identities rather than relying on candidate display formatting.
    keys={r['id'] for r in library.document['entries'] if r['model']['kind']=='structural-examples'}
    examples=[r for r in s.prep_entries if r['id'] in keys]
    assert len(examples)==2
    assert all('Retained native notice.' in r['reason'] and 'Training arrays archived' in r['reason'] for r in examples)
    assert len(service.submissions)==submitted


def test_read_only_selection_caption_does_not_initialize_any_preparation_service():
    class ReadOnlyHistory:
        def __getattr__(self,name):raise AssertionError('A caption must not access the service: '+name)
    app=PreparationMixin();app.server=SimpleNamespace(state=State());app.service=ReadOnlyHistory()
    app._init_preparation()
    assert 'choose or review' in app._prepared_selection_caption()
    assert app._preparation_workspace is None


def test_table_checks_only_visible_metadata_and_clears_unreadable_or_deselected_rows(app,monkeypatch):
    application,store,_,_=app;s=application.server.state
    from radar_pd_nova import preparation_labels
    entries=[dict(id=str(i),state='prepared',reason='',files=[],model=dict(kind='structural',
        bank='bank',settings=dict(candidate=dict(id='model-'+str(i),modes=[])))) for i in range(100)]
    counts=dict(prepared=100,preparing=0,pending=0,failed=0,cancelled=0,unsupported=0)
    library=SimpleNamespace(document=dict(entries=entries,specification={}),coverage=lambda:dict(counts=counts,total=100))
    monkeypatch.setattr(store.registry,'get',lambda key:library)
    checked=[]
    def details(library,entry):checked.append(entry['id']);return dict(dimensions=(2,3),rendering=None)
    monkeypatch.setattr(preparation_labels,'native_entry_details',details)
    def separate_read(*args):pytest.fail('Visible native metadata must use its shared snapshot')
    monkeypatch.setattr(preparation_labels,'native_dimensions',separate_read)
    monkeypatch.setattr(preparation_labels,'rendering_description',separate_read)
    s.prep_library='library';application._preparation_table_changed()
    assert checked==list(map(str,range(25))) and s.prep_table_count==100
    assert all(r['coordinates']=='2 native displacement coordinates · 3 lattice coordinates' for r in s.prep_entries)
    checked.clear();s.prep_page=2;application._preparation_table_changed()
    assert checked==list(map(str,range(25,50)))
    def missing(*args):raise FileNotFoundError('Prepared metadata is unavailable')
    monkeypatch.setattr(preparation_labels,'native_entry_details',missing)
    application._preparation_table_changed()
    assert not s.prep_entries and s.prep_table_count==0 and 'unavailable' in s.prep_error
    s.prep_library='';s.prep_entries=[dict(id='stale')];application._preparation_table_changed()
    assert not s.prep_entries and not s.prep_coverage


def test_unregistered_parent_path_is_rejected_before_any_server_file_read(app,tmp_path,monkeypatch):
    app,_,_,service=app;path=tmp_path/'private.cif';path.write_text('must not be read')
    app._prep_parent_upload=SimpleNamespace(current_path=None);app.server.state.prep_parent_path=str(path)
    monkeypatch.setattr(Path,'read_bytes',lambda *a:pytest.fail('Do not read unregistered server inputs'))
    with pytest.raises(ValueError,match='Choose a completed'):asyncio.run(app._inspect_preparation_inputs())
    assert not service.submissions


def test_profile_type_and_grid_are_checked_and_bank_capture_is_immutable(app,tmp_path):
    app,_,_,_=app;s=app.server.state;path=tmp_path/'cw.instprm';path.write_text('Type:PNC;Lam:1.5\n')
    app._prep_profile_upload=SimpleNamespace(current_path=path);s.prep_profile_path=str(path)
    app._preparation_profile_changed()
    assert s.prep_grid_kind=='PNC' and s.prep_upper=='160'
    s.prep_bank_label='Detector A';app.add_preparation_bank()
    captured=app._prep_banks['Detector A']['instrument'];assert captured.read_bytes()==path.read_bytes()
    assert s.prep_bank_rows[0]['profile']=='cw.instprm'
    path.write_text('changed upload');assert captured.read_text()=='Type:PNC;Lam:1.5\n'
    assert not s.prep_context_ready
    s.prep_bank_label='Invalid';s.prep_bins='2.5';app.add_preparation_bank()
    assert s.prep_error and list(app._prep_banks)==['Detector A']


def test_changed_inputs_after_capture_do_not_launch_an_old_inspection(app,tmp_path,monkeypatch):
    app,store,_,service=app;s=app.server.state
    parent=tmp_path/'parent.cif';parent.write_text('contract parent')
    profile=tmp_path/'bank.instprm';profile.write_text('contract profile')
    app._prep_parent_upload=SimpleNamespace(current_path=parent);s.prep_parent_path=str(parent)
    app._prep_banks={'bank':dict(instrument=profile,grid=dict(kind='PNT',lower=3000.,upper=40000.,bins=701,bank=1))}
    monkeypatch.setattr(module,'inspect_cif_upload',lambda *a:None)
    original=store.inspect
    def changed(**kwargs):
        result=original(**kwargs);app._preparation_inputs_changed();return result
    monkeypatch.setattr(store,'inspect',changed)
    asyncio.run(app._inspect_preparation_inputs())
    assert not service.submissions and 'without starting jobs' in s.prep_message


def test_inspected_parent_populates_exact_k_sites_and_explicit_ion_assumptions(app,tmp_path):
    app,store,key,service=app;load_context(app,store,key,service,tmp_path);s=app.server.state
    assert s.prep_context_ready and s.prep_parent_title=='Parent · P 1'
    assert s.prep_selected_k==['0,0,0'] and s.prep_selected_banks==['bank 1','bank 2']
    s.prep_sites=['Fe1'];app._preparation_site_selection_changed()
    assert s.prep_site_rows==[dict(label='Fe1',element='Fe',form_factor='',lande_g='2')]
    app.set_preparation_ion('Fe1','Fe+3');app.set_preparation_g('Fe1','2.1')
    assert s.prep_site_rows[0]['form_factor']=='Fe+3' and s.prep_site_rows[0]['lande_g']=='2.1'
    s.prep_custom_k='0,0,2/6';app.add_preparation_k()
    assert '0,0,1/3' in s.prep_selected_k


def test_failed_family_remains_visible_and_cannot_become_a_silent_shortlist(app,tmp_path,monkeypatch):
    app,store,key,service=app;load_context(app,store,key,service,tmp_path);s=app.server.state
    s.prep_custom_k='0,0,1/2';app.add_preparation_k()
    class Discovery:
        def __init__(self,store):pass
        def discover(self,reference,kind,k,**kwargs):
            if k[-1]=='1/2':raise ValueError('Family service unavailable')
            return dict(catalog=catalog(PARENT,k),directory='',cached=False)
    monkeypatch.setattr(module,'PreparationDiscovery',Discovery)
    asyncio.run(app._discover_preparation_models())
    assert len(s.prep_discovery_rows)==2 and not s.prep_discovery_ready
    assert s.prep_discovery_rows[1]['state']=='Family service unavailable'
    with pytest.raises(ValueError,match='currently selected'):asyncio.run(app._start_preparation_models())
    assert len(service.submissions)==1


def test_enumeration_success_does_not_hide_failed_structural_children(app,tmp_path,monkeypatch):
    app,store,key,service=app;load_context(app,store,key,service,tmp_path);s=app.server.state
    s.prep_kind='structural';s.prep_opd_policy='all'
    class Discovery:
        def __init__(self,store):pass
        def discover(self,reference,kind,k,**kwargs):
            c=catalog(PARENT,k,structural=True)
            c['coverage']['discovered_count']=2
            c['coverage']['candidates'].append(dict(id='structural:missing',state='construction_failed'))
            return dict(catalog=c,directory='',cached=False)
    monkeypatch.setattr(module,'PreparationDiscovery',Discovery)
    asyncio.run(app._discover_preparation_models())
    assert not s.prep_discovery_ready and not app._prep_catalogs
    assert 'construction is incomplete' in s.prep_discovery_rows[0]['state']
    with pytest.raises(ValueError,match='currently selected'):asyncio.run(app._start_preparation_models())
    assert len(service.submissions)==1


def test_late_discovery_cannot_replace_a_changed_parent_or_k_scope(app,tmp_path,monkeypatch):
    app,store,key,service=app;load_context(app,store,key,service,tmp_path);s=app.server.state
    class Discovery:
        def __init__(self,store):pass
        def discover(self,reference,kind,k,**kwargs):
            s.prep_selected_k=[];app._preparation_scope_changed()
            return dict(catalog=catalog(PARENT,k),directory='',cached=False)
    monkeypatch.setattr(module,'PreparationDiscovery',Discovery)
    asyncio.run(app._discover_preparation_models())
    assert not s.prep_discovery_ready and not s.prep_discovery_rows and not app._prep_catalogs


def test_changed_site_assumptions_after_plan_capture_do_not_start_old_models(app,tmp_path,monkeypatch):
    app,store,key,service=app;load_context(app,store,key,service,tmp_path);s=app.server.state
    s.prep_sites=['Fe1'];app.set_preparation_ion('Fe1','Fe+3')
    app._prep_catalogs=[dict(catalog=catalog(PARENT,['0','0','0']))]
    app._prep_discovered_identity=app._scope_identity();s.prep_discovery_ready=True
    original=store.create_models
    def changed(*args,**kwargs):
        result=original(*args,**kwargs);app.set_preparation_g('Fe1','2.5');return result
    monkeypatch.setattr(store,'create_models',changed)
    asyncio.run(app._start_preparation_models())
    assert len(service.submissions)==1 and 'without starting jobs' in s.prep_message


def test_repeated_clicks_have_one_action_owner_before_the_first_await(app):
    app,_,_,_=app;calls=[]
    async def operation():calls.append('once');await asyncio.sleep(0)
    async def run():
        first=app._prep_action(operation(),'One action')
        assert first is None and app.server.state.prep_busy
        second=app._prep_action(operation(),'Second action')
        assert second is None
        await asyncio.gather(*tuple(app._prep_tasks))
    asyncio.run(run())
    assert calls==['once'] and not app.server.state.prep_busy


def test_unknown_unlisted_preparation_error_after_acceptance_does_not_resubmit_or_leak_details(app,caplog):
    application,_,_,service=app;s=application.server.state
    title='Unlisted future preparation action'
    private_detail='/private/input.cif?token=do-not-display'
    async def accepted_then_fail():
        service.submissions.append('accepted-job-1')
        raise RuntimeError(private_detail)
    with caplog.at_level('WARNING',logger=module.__name__):
        asyncio.run(application._prep_perform(accepted_then_fail(),title))
    assert not s.prep_busy and s.prep_tab=='new'
    assert 'RuntimeError' in s.prep_error
    assert 'Submission status: unknown' in s.prep_error
    assert 'This error handler did not retry the operation' in s.prep_error
    assert 'Libraries and recovery' in s.prep_error
    assert private_detail not in s.prep_error and private_detail not in caplog.text
    assert service.submissions==['accepted-job-1']
    reference=s.prep_error.split('Reference ',1)[1].split('.',1)[0]
    assert application._prep_error_diagnostics[reference]==dict(
        operation='unrecognized preparation action',exception_type='RuntimeError',submission_status='unknown')
    assert f'reference={reference}' in caplog.text
    assert 'operation=unrecognized preparation action' in caplog.text
    assert 'exception_class=RuntimeError' in caplog.text


@pytest.mark.parametrize(('exception_type','guidance'),[
    (TimeoutError,'The operation timed out; its outcome may be unknown.'),
    (PermissionError,'Access was denied. Check access to the required input or preparation workspace.'),
    (FileNotFoundError,'A required file was not found. Recheck the selected input, workspace, or History item.'),
])
def test_preparation_exception_categories_give_safe_guidance_without_changing_unknown_status(
        app,caplog,exception_type,guidance):
    application,_,_,service=app;s=application.server.state
    sensitive='/private/input.cif?token=do-not-display'
    async def fail():raise exception_type(sensitive)
    with caplog.at_level('WARNING',logger=module.__name__):
        asyncio.run(application._prep_perform(fail(),'Unlisted future preparation action'))
    assert guidance in s.prep_error
    assert 'Submission status: unknown' in s.prep_error
    assert 'This error handler did not retry the operation' in s.prep_error
    assert sensitive not in s.prep_error and sensitive not in caplog.text
    assert f'exception_class={exception_type.__name__}' in caplog.text
    assert not service.submissions


def test_read_only_preparation_error_keeps_current_tab_and_reports_no_job_submission(app,caplog):
    application,_,_,service=app;s=application.server.state;s.prep_tab='new'
    private_detail='/private/input.cif?token=do-not-display'
    async def fail():raise RuntimeError(private_detail)
    with caplog.at_level('WARNING',logger=module.__name__):
        asyncio.run(application._prep_perform(fail(),'Finding saved preparation in this History'))
    assert not s.prep_busy and s.prep_tab=='new'
    assert 'Submission status: not submitted by this read-only action' in s.prep_error
    assert 'This error handler did not retry the operation' in s.prep_error
    assert 'Finding saved preparation in this History' in caplog.text
    assert private_detail not in s.prep_error and private_detail not in caplog.text
    assert not service.submissions


@pytest.mark.parametrize('count',[0,1,2])
def test_saved_preparation_search_finishes_with_count_and_next_action(app,monkeypatch,count):
    application,store,_,service=app;s=application.server.state
    rows=[dict(name=f'Saved preparation {i}',dataset_id=f'checkpoint{i}') for i in range(count)]
    monkeypatch.setattr(store,'saved',lambda:rows)
    monkeypatch.setattr(service,'search_history_datasets',lambda **_:[])
    async def search():
        application.refresh_preparation_saved()
        assert s.prep_busy and s.prep_message=='Finding saved preparation in this History'
        await asyncio.gather(*tuple(application._prep_tasks))
    asyncio.run(search())
    assert not s.prep_busy and not s.prep_error and not service.submissions
    assert len(s.prep_saved_options)==count
    if count:
        assert s.prep_message.startswith(f'Found {count} saved preparation checkpoint')
        assert 'Select a checkpoint' in s.prep_message
    else:
        assert s.prep_message=='No saved preparation checkpoints were found in this History.'


@pytest.mark.parametrize('same_queue',[True,False])
def test_refresh_saved_preparation_replaces_or_clears_an_obsolete_selection(app,monkeypatch,same_queue):
    application,store,_,_=app;s=application.server.state
    current=[dict(name='Original',dataset_id='old-checkpoint',queue_id='same-queue')]
    monkeypatch.setattr(store,'saved',lambda:list(current))
    async def refresh():
        application.refresh_preparation_saved()
        await asyncio.gather(*tuple(application._prep_tasks))
    asyncio.run(refresh());s.prep_saved='old-checkpoint'
    current[:]=[dict(name='Latest',dataset_id='new-checkpoint',queue_id='same-queue' if same_queue else 'different-queue')]
    asyncio.run(refresh())
    assert s.prep_saved==('new-checkpoint' if same_queue else '')
    assert all(row['value']!='old-checkpoint' for row in s.prep_saved_options)


def test_recovery_explains_receipt_checks_before_starting_collection(app,monkeypatch):
    application,store,key,service=app;s=application.server.state
    s.prep_saved='checkpoint1';driver_messages=[]
    monkeypatch.setattr(store,'recover',lambda dataset:key)
    monkeypatch.setattr(application,'_prep_start_driver',lambda:driver_messages.append(s.prep_message))
    async def recover():
        application.recover_preparation()
        await asyncio.gather(*tuple(application._prep_tasks))
    asyncio.run(recover())
    assert not s.prep_busy and not s.prep_error and not service.submissions
    assert s.prep_library==key and s.prep_tab=='libraries'
    assert driver_messages==[s.prep_message]
    assert 'Checking its original jobs and artifacts' in s.prep_message
    assert 'until you resume pending work' in s.prep_message


def test_completed_recovery_of_paused_work_replaces_checking_message_and_stops_idle_polling(app,monkeypatch):
    application,store,key,_=app;s=application.server.state
    s.prep_library=key;s.prep_message='Checking its original jobs and artifacts'
    application._prep_recovering.add(key);calls=[]
    queue_state=dict(paused=True,jobs=[dict(phase='awaiting_submission',handle=None)])
    def tick(**_):
        calls.append(True)
        return dict(active=1,queue=queue_state,coverage=dict(complete=False,all_prepared=False,counts=dict(prepared=24)))
    store._queues={key:SimpleNamespace(tick=tick)}
    monkeypatch.setattr(application,'_preparation_table_changed',lambda:None)
    monkeypatch.setattr(application,'_prep_refresh',lambda:None)
    async def no_idle_poll(*_):raise AssertionError('A paused undispatched intent is not an active Galaxy job')
    monkeypatch.setattr(module.asyncio,'sleep',no_idle_poll)
    asyncio.run(application._prep_drive())
    assert calls==[True] and not application._prep_recovering
    assert s.prep_message=='Recovered 24 prepared entries from the original jobs. Preparation remains paused. Resume pending work when ready.'


def test_paused_acknowledged_job_is_still_collected(app,monkeypatch):
    application,store,key,_=app;s=application.server.state;s.prep_library=key
    calls=[];sleeps=[]
    def tick(**_):
        calls.append(True)
        phase='submitted' if len(calls)==1 else 'collected'
        return dict(active=int(phase=='submitted'),queue=dict(paused=True,jobs=[dict(phase=phase,
            handle=dict(job=dict(status='running' if phase=='submitted' else 'ok')))]),
            coverage=dict(complete=False,all_prepared=False,counts=dict(prepared=1)))
    store._queues={key:SimpleNamespace(tick=tick)}
    monkeypatch.setattr(application,'_preparation_table_changed',lambda:None)
    monkeypatch.setattr(application,'_prep_refresh',lambda:None)
    async def next_observation(*_):sleeps.append(True)
    monkeypatch.setattr(module.asyncio,'sleep',next_observation)
    asyncio.run(application._prep_drive())
    assert len(calls)==2 and sleeps==[True]


def test_resuming_preparation_confirms_completion_instead_of_leaving_action_title(app,monkeypatch):
    application,store,key,service=app;s=application.server.state;s.prep_library=key
    monkeypatch.setattr(store,'start',lambda *_,**__:None)
    async def resume():
        application.resume_preparation()
        await asyncio.gather(*tuple(application._prep_tasks))
    asyncio.run(resume())
    assert not s.prep_busy and not service.submissions
    assert s.prep_message=='Preparation resumed. Completed results are retained; unfinished entries will continue.'


def test_pause_and_resume_refresh_controls_without_reselecting_the_library(app):
    application,store,key,_=app;s=application.server.state;s.prep_library=key
    store.start(key,maximum_jobs=1);application._prep_refresh()
    assert s.prep_can_pause and not s.prep_can_resume
    async def pause():
        application.pause_preparation()
        await asyncio.gather(*tuple(application._prep_tasks))
    asyncio.run(pause())
    assert s.prep_can_resume and not s.prep_can_pause
    async def resume():
        application.resume_preparation()
        await asyncio.gather(*tuple(application._prep_tasks))
    asyncio.run(resume())
    assert s.prep_can_pause and not s.prep_can_resume


@pytest.mark.parametrize('action',['inspect','resume'])
def test_pending_initial_checkpoint_keeps_its_existing_queue_monitored(app,monkeypatch,action):
    from radar_pd_nova.checkpoint_uploads import CheckpointUploadPending
    application,store,key,_=app;s=application.server.state;s.prep_library=key
    calls=[];drivers=[]
    def start(current,**_):
        calls.append(current)
        store._queues[current]=SimpleNamespace(snapshot=lambda:dict(paused=False,jobs=[]))
        raise CheckpointUploadPending('existing-upload','queued')
    monkeypatch.setattr(store,'start',start)
    monkeypatch.setattr(application,'_prep_start_driver',lambda:drivers.append(True))
    monkeypatch.setattr(application,'_prep_refresh',lambda:None)
    async def pending():
        if action=='inspect':await application._prep_start_inspection(key)
        else:
            application.resume_preparation()
            await asyncio.gather(*tuple(application._prep_tasks))
    asyncio.run(pending())
    assert calls==[key] and drivers==[True]
    assert 'same checkpoint' in s.prep_message and 'No replacement' in s.prep_message


def test_checkpoint_wait_without_an_owned_queue_does_not_start_a_driver(app,monkeypatch):
    from radar_pd_nova.checkpoint_uploads import CheckpointUploadPending
    application,store,key,_=app
    def start(*_,**__):raise CheckpointUploadPending('existing-upload','queued')
    monkeypatch.setattr(store,'start',start)
    monkeypatch.setattr(application,'_prep_start_driver',lambda:pytest.fail('No queue exists to monitor'))
    with pytest.raises(CheckpointUploadPending):asyncio.run(application._prep_resume_queue(key))


def test_outdated_reference_replaces_old_completion_message_with_revalidation_action(app,tmp_path):
    application,store,key,service=app;s=application.server.state
    finish_inspection(store,key,service,tmp_path,old_implementation=True)
    before=len(service.submissions)
    s.prep_reference=key;s.prep_message='Input inspection complete. Review the model scope.'
    asyncio.run(application._prep_load_reference(key))
    assert not s.prep_context_ready and not s.prep_message
    assert 'Inspect captured inputs' in s.prep_error
    assert 'current native implementation' in s.prep_error
    assert len(service.submissions)==before


def test_transient_queue_observation_is_repolled_without_a_new_dispatch(app,monkeypatch):
    app,store,_,_=app;calls=[];s=app.server.state;s.prep_library=''
    def tick(**kwargs):
        assert kwargs=={'maximum_submissions':1,'maximum_replays':1}
        calls.append('same job')
        if len(calls)==1:raise TimeoutError('temporary observation failure')
        return dict(active=0,queue={'paused':True},coverage={'complete':True,'all_prepared':True})
    store._queues={'same':SimpleNamespace(tick=tick)}
    async def immediate(*args):pass
    monkeypatch.setattr(module.asyncio,'sleep',immediate)
    asyncio.run(app._prep_drive())
    assert calls==['same job','same job']
    assert not s.prep_error


def test_slow_queue_operation_refreshes_progress_without_repeating_the_operation(app,monkeypatch):
    import threading
    application,_,key,_=app;s=application.server.state;s.prep_library=key
    released=threading.Event();started=threading.Event();calls=[];updates=[]
    def tick(**kwargs):
        calls.append(kwargs);started.set()
        assert released.wait(2), 'Progress never reached the interface'
        return {'complete':True}
    def refresh():
        assert started.is_set()
        updates.append('visible');released.set()
    monkeypatch.setattr(module,'PREPARATION_PROGRESS_SECONDS',0.01)
    monkeypatch.setattr(application,'_prep_refresh',refresh)
    result=asyncio.run(application._prep_queue_tick(key,SimpleNamespace(tick=tick)))
    assert result=={'complete':True}
    assert calls==[dict(maximum_submissions=1,maximum_replays=1)]
    assert updates and all(task.done() for task in application._prep_tasks)


def test_queue_progress_never_changes_the_selected_library(app,monkeypatch):
    application,_,_,_=app
    application.server.state.prep_library='another-library'
    monkeypatch.setattr(application,'_prep_refresh',lambda:pytest.fail('Unselected library refreshed'))
    result=asyncio.run(application._prep_queue_tick('old-library',SimpleNamespace(tick=lambda **_:42)))
    assert result==42 and application.server.state.prep_library=='another-library'


def test_progress_display_failure_does_not_orphan_the_running_operation(app,monkeypatch):
    import threading
    application,_,key,_=app;application.server.state.prep_library=key
    release=threading.Event();calls=[]
    def tick(**_):
        calls.append(True)
        assert release.wait(2)
        return 42
    def broken_display():
        release.set()
        raise RuntimeError('display fixture failure')
    monkeypatch.setattr(module,'PREPARATION_PROGRESS_SECONDS',0.01)
    monkeypatch.setattr(application,'_prep_refresh',broken_display)
    result=asyncio.run(application._prep_queue_tick(key,SimpleNamespace(tick=tick)))
    assert result==42 and calls==[True]
    assert 'existing operation is still being monitored' in application.server.state.prep_error


def test_cancelling_progress_wait_keeps_the_owned_dispatch_until_it_settles(app):
    import threading
    application,_,key,_=app;application.server.state.prep_library='another-library'
    started=threading.Event();release=threading.Event();finished=[]
    def tick(**_):
        started.set()
        assert release.wait(2)
        finished.append(True)
        return 42
    async def cancel_after_start():
        task=asyncio.create_task(application._prep_queue_tick(key,SimpleNamespace(tick=tick)))
        assert await asyncio.to_thread(started.wait,2)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done() and not finished
        release.set()
        with pytest.raises(asyncio.CancelledError):await task
        assert finished==[True]
    asyncio.run(cancel_after_start())


def test_paused_recovery_refreshes_each_verified_receipt_until_the_chain_is_complete(app,monkeypatch):
    application,store,key,_=app;s=application.server.state
    s.prep_library=key;application._prep_recovering.add(key)
    calls=[];messages=[];delays=[]
    def tick(**kwargs):
        assert kwargs==dict(maximum_submissions=1,maximum_replays=1)
        calls.append(True);n=len(calls)
        return dict(active=0,queue=dict(paused=True,jobs=[]),
            recovery=dict(total=3,verified=n,remaining=3-n),
            coverage=dict(complete=False,all_prepared=False,counts=dict(prepared=n)))
    store._queues={key:SimpleNamespace(tick=tick)}
    monkeypatch.setattr(application,'_preparation_table_changed',lambda:messages.append(s.prep_message))
    monkeypatch.setattr(application,'_prep_refresh',lambda:None)
    async def immediate(delay):delays.append(delay)
    monkeypatch.setattr(module.asyncio,'sleep',immediate)
    asyncio.run(application._prep_drive())
    assert len(calls)==3 and not application._prep_recovering
    assert '1 / 3 checked' in messages[0] and '2 / 3 checked' in messages[1]
    assert 'Recovered 3 prepared entries' in messages[2]
    assert 'no new calculations' in messages[0]
    assert delays==[0,0]


def test_resume_control_stays_disabled_until_saved_result_checks_finish(app):
    application,store,key,_=app;s=application.server.state;s.prep_library=key
    progress=dict(total=2,verified=1,remaining=1)
    store._queues={key:SimpleNamespace(
        snapshot=lambda:dict(paused=True,jobs=[]),
        recovery_progress=lambda state:progress)}
    application._prep_refresh()
    assert not s.prep_can_resume
    assert '1 / 2 checked' in s.prep_job_status
    progress.update(verified=2,remaining=0)
    application._prep_refresh()
    assert s.prep_can_resume
    assert s.prep_job_status=='No Galaxy jobs awaiting results.'


@pytest.mark.parametrize('base',['https://person:secret@galaxy.invalid','file:///private',
    'https://galaxy.invalid?token=secret','https://galaxy.invalid#fragment'])
def test_download_link_cannot_include_embedded_credentials_or_other_url_schemes(base):
    with pytest.raises(ValueError):module.download_url(base,'dataset1')


def test_download_link_retains_galaxy_proxy_prefix():
    assert module.download_url('https://galaxy.invalid/prototype/','dataset1')==(
        'https://galaxy.invalid/prototype/api/datasets/dataset1/display?to_ext=zip')


def test_library_table_is_bounded_without_hiding_total_scope(app,tmp_path):
    app,store,key,service=app;load_context(app,store,key,service,tmp_path)
    c=catalog(PARENT,['0','0','0']);template=c['candidates'][0]
    c['candidates']=[dict(copy.deepcopy(template),id='magnetic:'+str(i)) for i in range(40)]
    key=store.create_models(key,name='Large display',kind='magnetic',catalogs=[{'catalog':c}],
        sites=[dict(label='Fe1',form_factor='Fe+3',lande_g=2.)])
    s=app.server.state;s.prep_library=key;app._preparation_library_changed()
    assert s.prep_table_count==80 and len(s.prep_entries)==25 and s.prep_pages==4
    s.prep_page=4;app._preparation_table_changed()
    assert len(s.prep_entries)==5 and '80 total' in s.prep_coverage
    assert s.prep_can_resume and not s.prep_can_pause


def test_completed_library_has_no_pending_work_controls(app,tmp_path):
    app,store,key,service=app;load_context(app,store,key,service,tmp_path)
    s=app.server.state;s.prep_library=key;app._preparation_library_changed()
    assert not s.prep_can_resume and not s.prep_can_pause


@pytest.mark.parametrize('kind,optimizer,enabled',[
    ('structural','prepared_nonlinear',True),('structural',None,False),
    ('magnetic','profiled_quadratic',True),('magnetic',None,False)])
def test_model_preparation_capture_uses_only_supported_consumer_contract(kind,optimizer,enabled,tmp_path,monkeypatch):
    app=PreparationMixin();seen=[]
    monkeypatch.setattr(app,'_capture_prepared_inputs',lambda p,r:seen.append((p,r)) or {'captured':True})
    key='structural_optimizer' if kind=='structural' else 'magnetic_optimizer'
    protocol=dict(kind=kind,policy={} if optimizer is None else {key:optimizer})
    result=app._capture_prepared_model_inputs(protocol,tmp_path)
    assert bool(seen)==enabled
    assert result==({'captured':True} if enabled else None)


def test_structural_selection_caption_states_qualification_without_claiming_live_gui_support():
    app=PreparationMixin()
    registry=SimpleNamespace(selected_key=lambda:'selected',summaries=lambda:[dict(id='selected',
        available=True,name='Structural theory',kinds=['structural'],prepared=3,total=5)])
    app._preparation_workspace=SimpleNamespace(registry=registry)
    caption=app._prepared_selection_caption()
    assert '3 / 5' in caption and 'current geometry' in caption and 'rebuild automatically' in caption
    assert 'Live' not in caption


@pytest.mark.parametrize('ranking_kind',['structural-training','structural-ranking-model'])
@pytest.mark.parametrize('with_curves',[False,True])
def test_ranking_caption_reports_native_curve_contents(ranking_kind,with_curves):
    app=PreparationMixin()
    kinds=[ranking_kind]+(['structural'] if with_curves else [])
    app._preparation_workspace=SimpleNamespace(registry=SimpleNamespace(
        selected_key=lambda:'selected',summaries=lambda:[dict(id='selected',available=True,
            name='Retained finite library',kinds=kinds,prepared=7,total=7)],
        get=lambda _:SimpleNamespace(document={'entries':[dict(model={'kind':ranking_kind},state='prepared')]})))
    caption=app._prepared_selection_caption()
    assert 'complete stored candidate scope' in caption
    if with_curves:
        assert 'also contains native starting-curve entries' in caption
        assert 'no prepared native starting curves' not in caption
    else:assert 'no prepared native starting curves' in caption


@pytest.mark.parametrize('states,ready',[(['pending'],0),(['failed'],0),(['prepared','pending'],1)])
def test_unfinished_structural_library_is_not_presented_as_a_trained_model(states,ready):
    application=PreparationMixin()
    entries=[dict(model={'kind':'structural-training'},state=state) for state in states]
    registry=SimpleNamespace(selected_key=lambda:'selected',
        summaries=lambda:[dict(id='selected',available=True,name='Running preparation',
            kinds=['structural','structural-training'],prepared=ready,total=len(states)+6)],
        get=lambda _:SimpleNamespace(document={'entries':entries}))
    application._preparation_workspace=SimpleNamespace(registry=registry)
    caption=application._prepared_selection_caption()
    assert f'{ready} / {len(states)} ranking models ready' in caption
    assert 'Trained structural model:' not in caption
    assert 'Experiment preparation' in caption


def test_progress_refresh_updates_model_and_live_readiness_without_reselection(monkeypatch):
    application=PreparationMixin();entries=[dict(model={'kind':'structural-training'},state='pending')]
    row=dict(id='selected',available=True,name='Running preparation',
        kinds=['structural','structural-training'],prepared=0,total=7)
    registry=SimpleNamespace(selected_key=lambda:'selected',summaries=lambda:[row],
        get=lambda _:SimpleNamespace(document={'entries':entries}))
    application._preparation_workspace=SimpleNamespace(registry=registry)
    application.server=SimpleNamespace(state=State(prep_library='selected',sx_preparation_notice='',webmon_preparation_notice=''))
    monkeypatch.setattr(application,'_preparation_table_changed',lambda:None)
    application._prep_refresh()
    assert '0 / 1 ranking models ready' in application.server.state.sx_preparation_notice
    assert application.server.state.sx_preparation_notice==application.server.state.webmon_preparation_notice
    entries[0]['state']='prepared';row['prepared']=1
    application._prep_refresh()
    assert application.server.state.sx_preparation_notice.startswith('Trained structural model:')
    assert application.server.state.sx_preparation_notice==application.server.state.webmon_preparation_notice


@pytest.mark.parametrize('original',['highest-symmetry-per-irrep','all'])
def test_stored_scope_selection_preserves_the_previous_ordinary_search(original):
    app=PreparationMixin();state=State(sx_opd_policy=original,sx_stored_candidate_scope=False)
    app.server=SimpleNamespace(state=state)
    app._model_active_campaigns={'already-running':object()}
    active=app._model_active_campaigns.copy()
    app._sync_prepared_structural_scope({'structural','structural-training'})
    assert state.sx_opd_policy=='all' and state.sx_stored_candidate_scope
    # Table progress refreshes and changing between trained libraries do not
    # replace the saved ordinary search preference with the forced value.
    app._sync_prepared_structural_scope({'structural-ranking-model'})
    app._sync_prepared_structural_scope({'structural'})
    assert state.sx_opd_policy==original and not state.sx_stored_candidate_scope
    assert app._model_active_campaigns==active


def test_clearing_stored_scope_does_not_replace_a_new_explicit_search_preference():
    app=PreparationMixin();state=State(sx_opd_policy='highest-symmetry-per-irrep',sx_stored_candidate_scope=False)
    app.server=SimpleNamespace(state=state)
    app._sync_prepared_structural_scope({'structural-training'})
    state.sx_opd_policy='highest-symmetry-per-irrep'
    app._sync_prepared_structural_scope(set())
    assert state.sx_opd_policy=='highest-symmetry-per-irrep'
    assert not state.sx_stored_candidate_scope


def test_stop_using_library_retires_reuse_without_deleting_or_resubmitting(app):
    application,store,key,service=app;state=application.server.state
    state.prep_library=key;application._preparation_library_changed()
    library=store.registry.get(key);before=len(service.submissions)
    active=object();application._model_active_campaigns={'existing':active}
    application.stop_using_preparation()
    assert not state.prep_library and not store.registry.selected_key()
    assert store.registry.get(key) is library and library.root.exists()
    assert len(service.submissions)==before
    assert application._model_active_campaigns=={'existing':active}
    assert 'Saved calculations and existing jobs remain available' in state.prep_message
    application._prep_refresh()
    assert not state.prep_library and not store.registry.selected_key()


def test_empty_library_picker_clears_durable_reuse_selection(app):
    application,store,key,_=app;state=application.server.state
    state.prep_library=key;application._preparation_library_changed()
    state.prep_library='';application._preparation_library_changed()
    assert not store.registry.selected_key()
    assert store.registry.get(key).root.exists()


@pytest.mark.parametrize('kinds,original,expected',[
    ({'structural'},'magnetic','structural'),
    ({'structural','structural-examples','structural-training'},'magnetic','structural'),
    ({'structural-ranking-model'},'magnetic','structural'),
    ({'reference','structural'},'magnetic','structural'),
    ({'magnetic'},'structural','magnetic'),
    ({'reference'},'magnetic','magnetic'),
    ({'magnetic','structural'},'magnetic','magnetic'),
    ({'unknown','structural'},'magnetic','magnetic'),
])
def test_new_single_purpose_library_selects_matching_search(kinds,original,expected):
    app=PreparationMixin();state=State(prep_library='selected',sx_kind=original)
    app.server=SimpleNamespace(state=state)
    app._model_active_campaigns={'running':object()};active=app._model_active_campaigns.copy()
    app._sync_prepared_search_kind(kinds)
    assert state.sx_kind==expected and app._model_active_campaigns==active


def test_library_progress_and_deselection_preserve_explicit_search_changes():
    app=PreparationMixin();state=State(prep_library='first',sx_kind='magnetic')
    app.server=SimpleNamespace(state=state)
    app._sync_prepared_search_kind({'structural-training'})
    assert state.sx_kind=='structural'
    state.sx_kind='magnetic'
    app._sync_prepared_search_kind({'structural-training'})
    assert state.sx_kind=='magnetic'
    state.prep_library='';app._sync_prepared_search_kind(())
    assert state.sx_kind=='magnetic'
    state.prep_library='first';app._sync_prepared_search_kind({'structural-training'})
    assert state.sx_kind=='structural'
