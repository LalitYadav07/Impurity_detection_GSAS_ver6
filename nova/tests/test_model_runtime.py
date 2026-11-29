"""Exercise Galaxy dispatch, packet capture, recovery and cancellation contracts."""
import copy
import json
from pathlib import Path
import shutil
import threading
from types import SimpleNamespace
import zipfile

import pytest

from radar_pd_nova.models import UtilityActionRecord,RunStatus
from radar_pd_nova.model_runtime import GalaxyModelRuntime,GalaxyChunkTransport,MODEL_TOOL_ID,active_batch_count
from radar_pd_nova.refinement_runtime import RuntimeUnavailable
from gpx_recipe.symmetry.compiler import file_sha,package_signature
from gpx_recipe.symmetry.contracts import digest
from gpx_recipe.symmetry.campaign import Campaign


class Service:
    history_id='history';galaxy_url='https://galaxy.invalid';_headers={'x-api-key':'PRIVATE-SENTINEL'}
    def __init__(self,root):self.root=root;self.data={};self.requests={};self.jobs={};self.labels={};self.submissions=[];self.lose_ack=False
    def _put(self,value,label):
        key='hda'+str(len(self.data));self.data[key]=value;self.labels[key]=label;return key
    def upload_document(self,path,*,label,**kwargs):
        from radar_pd_nova.galaxy_service import _upload_filename
        return self._put(Path(path).read_bytes(),_upload_filename(Path(path),label))
    def upload_json_document(self,value,*,name,label,**kwargs):
        from radar_pd_nova.galaxy_service import _upload_filename
        key=self._put(json.dumps(value).encode(),_upload_filename(Path(name),label));self.requests[key]=copy.deepcopy(value);return key
    def search_history_datasets(self,query,**kwargs):
        rows=[dict(id=k,name=v) for k,v in reversed(list(self.labels.items())) if query in v]
        return rows[kwargs.get('offset',0):kwargs.get('offset',0)+kwargs.get('limit',500)]
    def _download_dataset(self,key,target,**kwargs):
        data=self.data[key]
        if kwargs.get('maximum_bytes') is not None and len(data)>kwargs['maximum_bytes']:
            raise ValueError('Dataset exceeds its download bound')
        Path(target).write_bytes(data)
    def submit_utility(self,**kwargs):
        self.submissions.append(kwargs);key=kwargs['inputs']['dispatch_key']
        job=UtilityActionRecord(uid=key,tool_id=MODEL_TOOL_ID,name='RADAR-PD model '+key,galaxy_job_id='job'+str(len(self.jobs)),status=RunStatus.OK)
        self.jobs[key]=job
        if self.lose_ack:raise TimeoutError('Lost acknowledgment after acceptance')
        return job
    def refresh_utility(self,job):
        actual=next(v for v in self.jobs.values() if v.galaxy_job_id==job.galaxy_job_id)
        job.status=actual.status;job.outputs=copy.deepcopy(actual.outputs);return job
    def _job_details(self,uid):
        match=next(((key,job) for key,job in self.jobs.items() if job.galaxy_job_id==uid),None)
        if not match:return {}
        key,job=match
        return dict(id=uid,history_id=self.history_id,tool_id=job.tool_id,state=job.status.value,
                    params={'dispatch_key':key},outputs={})


@pytest.fixture
def remote(tmp_path,monkeypatch):
    service=Service(tmp_path);runtime=GalaxyModelRuntime(tmp_path/'runtime',service,poll_seconds=.001)
    monkeypatch.setattr(runtime,'find_dispatch',lambda key:service.jobs.get(key))
    monkeypatch.setattr(runtime,'wait_capacity',lambda cancel=None:None)
    p=tmp_path/'source.gpx';p.write_bytes(b'opaque-scientific-project')
    source=dict(id='scan1',dataset_id='original-data',source_path=str(p),source_sha256=file_sha(p))
    return runtime,service,source


def structural_transport(remote,tmp_path,monkeypatch):
    from test_structural_ranking_dispatch import setup_inputs
    runtime,service,source=remote
    inputs,p,document=setup_inputs(tmp_path/'structural-fixture')
    source=dict(source,source_path=str(inputs/'source.gpx'),source_sha256=p['source']['sha256'])
    campaign=Campaign(tmp_path/'structural-campaign',shared_inputs=True)
    ids=campaign.enroll(p,inputs,approved_hash=digest(p));transport=GalaxyChunkTransport(runtime,campaign)
    transport.state['inputs'][digest(p)]='fixture-assets';transport.state['sources'][digest(p)]=source
    monkeypatch.setattr(transport,'_prepared_inputs',lambda *a,**k:(document,[]))
    monkeypatch.setattr(transport,'checkpoint',lambda **k:None)
    return transport,service,p,document,ids


def test_only_one_chunk_owns_source_ranking_and_saved_advice_survives_restart(remote,tmp_path,monkeypatch):
    from test_structural_ranking_dispatch import receipt
    t,_,p,document,ids=structural_transport(remote,tmp_path,monkeypatch)
    requests=[]
    for uid in ids[:2]:
        handle=t.submit_many([(uid,t.campaign.root/'trials'/uid)],workers=1)[uid]
        requests.append(t.state['chunks'][handle['dispatch_key']]['request'])
    assert [r['rank_structural'] for r in requests]==[True,False]
    t.campaign.set_setting('structural_rankings',{digest(p):receipt(p,document)})
    restored=GalaxyChunkTransport(t.runtime,t.campaign)
    monkeypatch.setattr(restored,'_prepared_inputs',lambda *a,**k:(document,[]))
    monkeypatch.setattr(restored,'checkpoint',lambda **k:None)
    uid=ids[2];handle=restored.submit_many([(uid,t.campaign.root/'trials'/uid)],workers=1)[uid]
    assert restored.state['chunks'][handle['dispatch_key']]['request']['rank_structural'] is False
    assert len(t.campaign.trials())==4


@pytest.mark.parametrize('damaged',[False,True])
def test_source_bound_ranking_receipt_is_collected_without_hiding_native_outcomes(remote,tmp_path,monkeypatch,damaged):
    from test_structural_ranking_dispatch import receipt
    from gpx_recipe.symmetry.bundle import pack
    t,service,p,document,ids=structural_transport(remote,tmp_path,monkeypatch)
    uid=ids[0];handle=t.submit_many([(uid,t.campaign.root/'trials'/uid)],workers=1)[uid]
    dispatch=handle['dispatch_key'];received=tmp_path/'received';received.mkdir()
    ranking=receipt(p,document)
    if damaged:ranking['source_sha256']='f'*64
    response=dict(schema='radar-model-chunk-result/v1',dispatch_key=dispatch,protocol_sha256=digest(p),
        trials=[dict(id=uid,state='finished',status='unsupported')],pending=[],allocation=dict(workers=1),
        structural_ranking=ranking)
    (received/'response.json').write_text(json.dumps(response))
    trial=received/'trials'/uid;trial.mkdir(parents=True)
    (trial/'result.json').write_text(json.dumps(dict(schema='radar-symmetry-trial/v1',id=uid,
        protocol_sha256=digest(p),status='unsupported',reason='Opaque transport control')))
    archive=tmp_path/'reply.zip';pack(received,archive,['response.json','trials/'+uid+'/result.json'])
    service.jobs[dispatch].outputs={'result_bundle':service._put(archive.read_bytes(),'result')}
    assert t.poll(handle,t.campaign.root/'trials'/uid)['state']=='finished'
    assert (t.campaign.root/'trials'/uid/'result.json').is_file()
    saved=t.campaign.setting('structural_rankings',{})
    if damaged:
        assert digest(p) not in saved and 'complete native search retained' in t.campaign.setting('structural_ranking_notice')
    else:assert saved[digest(p)]==ranking


def test_native_packet_result_roundtrip_and_credentials_stay_in_nova(remote,tmp_path,monkeypatch):
    runtime,service,source=remote;source_dir=tmp_path/'prepare';source_dir.mkdir();shutil.copyfile(source['source_path'],source_dir/'source.gpx')
    monkeypatch.setenv('AZURE_ILLUMINE_API_KEY','PRIVATE-MODEL-SENTINEL')
    original=service.submit_utility
    def submit(**kwargs):
        job=original(**kwargs);request=service.requests[kwargs['inputs']['model_request']['dataset_id']]
        archive=tmp_path/'response.zip'
        content=b'{"checked":true}'
        import hashlib
        response=dict(schema='radar-model-native-result/v1',dispatch_key=request['dispatch_key'],request_sha256=digest(request),
            source_sha256=source['source_sha256'],worker_root='/worker/native',input_root='/worker/inputs-packet',
            result=dict(path='/worker/native/nested/result.json'),files={'native/nested/result.json':hashlib.sha256(content).hexdigest()},native_seconds=0.)
        with zipfile.ZipFile(archive,'w') as z:z.writestr('response.json',json.dumps(response));z.writestr('native/nested/result.json',content)
        job.outputs={'result_bundle':service._put(archive.read_bytes(),'model results')};return job
    monkeypatch.setattr(service,'submit_utility',submit)
    result,_=runtime.native('inspect',dict(source=str(source_dir/'source.gpx')),source_dir,source=source)
    assert result['path']==str(source_dir/'nested/result.json')
    assert json.loads(Path(result['path']).read_text())=={'checked':True}
    assert len(service.submissions)==1
    assert service.submissions[0]['inputs']['source_gpx']=={'dataset_id':'original-data'}
    assert 'SENTINEL' not in json.dumps(service.requests)
    for value in service.data.values():
        assert b'PRIVATE-' not in value
    import io
    packet=service.data[service.submissions[0]['inputs']['model_assets']['dataset_id']]
    with zipfile.ZipFile(io.BytesIO(packet)) as archive:
        assert archive.namelist()==['radar-model-packet.json']
        assert json.loads(archive.read('radar-model-packet.json'))==dict(schema='radar-model-packet/v1',files={})
    request=next(iter(service.requests.values()))
    assert 'radar-model-packet.json' in request['input_hashes']
    old=copy.deepcopy(request);old.pop('dispatch_key');old['input_hashes'].pop('radar-model-packet.json')
    assert request['dispatch_key']!=digest([service.history_id,source['id'],old])[:24]


def test_profiled_cache_follows_result_archive_and_rehydrates_after_viewer_loss(remote,tmp_path,monkeypatch):
    import io
    import numpy as np
    from gpx_recipe.symmetry.bundle import pack
    from gpx_recipe.symmetry.contracts import validate_protocol
    from gpx_recipe.symmetry.profiled_cache import SCHEMA,CONSTRUCTION
    runtime,service,source=remote
    inputs=tmp_path/'captured';inputs.mkdir();shutil.copyfile(source['source_path'],inputs/'source.gpx')
    candidate=dict(id='mag:fixture',magnetic_space_group="Pn'ma'",transformation_matrix=[[1,0,0],[0,1,0],[0,0,1]],origin_shift=[0,0,0])
    (inputs/'catalog.json').write_text(json.dumps(dict(schema='radar-symmetry-catalog/v1',parent_setting_sha256='a'*64,k=['0','0','0'],candidates=[candidate])))
    p=validate_protocol(dict(kind='magnetic',source=dict(path='source.gpx',sha256=file_sha(inputs/'source.gpx')),
        catalog=dict(path='catalog.json',sha256=file_sha(inputs/'catalog.json')),parent_phase='Parent',histogram='Bank',
        parent_setting_sha256='a'*64,magnetic_function_sha256='b'*64,implementation_sha256=package_signature(),
        k=['0','0','0'],candidates=[candidate],seeds=[dict(id='start'+str(i),axis='x',magnitude=3.) for i in range(3)],
        sites=[dict(label='Mn',form_factor='Mn',lande_g=2.)],policy=dict(cycles=12,timeout_seconds=60,
        maximum_trials=3,maximum_cell_multiplier=8,maximum_moment=6.,fit_band_percent=.25,maximum_mode=.5,
        adequate_rwp_percent=12.,magnetic_optimizer='profiled_quadratic',optimizer_iterations=100,moment_model='symmetry_allowed')))
    c=Campaign(tmp_path/'campaign',shared_inputs=True);ids=c.enroll(p,inputs,approved_hash=digest(p))
    t=GalaxyChunkTransport(runtime,c);t.prepare_source(p,inputs,source)
    monkeypatch.setattr(t,'checkpoint',lambda **_:None)
    first=t.submit_many([(ids[0],c.root/'trials'/ids[0])],workers=1)[ids[0]]
    key=first['dispatch_key'];chunk=t.state['chunks'][key];job=service.jobs[key]
    received=tmp_path/'server-result';received.mkdir();relative='_profiled_cache/'+'d'*64+'.npz'
    target=received/relative;target.parent.mkdir()
    np.savez_compressed(target,identity='d'*64,offset=np.zeros(5),maps=np.ones((1,3,1)),
        nuclear=np.ones(5),quadratic=np.ones((5,1,1)),background=np.ones((5,1)),linear_error=0.,
        construction=CONSTRUCTION,reference_scale=1.)
    manifest=dict(schema=SCHEMA,protocol_sha256=digest(p),entries=[dict(identity='d'*64,
        candidate='mag:fixture',path=relative,sha256=file_sha(target))])
    response=dict(schema='radar-model-chunk-result/v1',dispatch_key=key,protocol_sha256=digest(p),
        trials=[dict(id=ids[0],state='finished',status='unsupported')],pending=[],allocation=dict(workers=1),profiled_cache=manifest)
    (received/'response.json').write_text(json.dumps(response))
    trial=received/'trials'/ids[0];trial.mkdir(parents=True)
    (trial/'result.json').write_text(json.dumps(dict(schema='radar-symmetry-trial/v1',id=ids[0],
        protocol_sha256=digest(p),status='unsupported',reason='retained control')))
    archive=tmp_path/'reply.zip';pack(received,archive,['response.json',relative,'trials/'+ids[0]+'/result.json'])
    job.outputs={'result_bundle':service._put(archive.read_bytes(),'result')}
    assert t.poll(first,c.root/'trials'/ids[0])['state']=='finished'
    local=c.root/'inputs'/digest(p)/relative
    assert local.read_bytes()==target.read_bytes()
    local.unlink()  # The immutable Galaxy artifact outlives a viewer's local cache.
    t=GalaxyChunkTransport(runtime,c);monkeypatch.setattr(t,'checkpoint',lambda **_:None)
    second=t.submit_many([(ids[1],c.root/'trials'/ids[1])],workers=1)[ids[1]]
    second_chunk=t.state['chunks'][second['dispatch_key']]
    assert second_chunk['request']['profiled_cache']==manifest
    assert local.read_bytes()==target.read_bytes()
    packet=service.data[second_chunk['asset_id']]
    with zipfile.ZipFile(io.BytesIO(packet)) as bundle:assert relative in bundle.namelist()
    assert chunk['asset_id']!=second_chunk['asset_id']
    assert 'profiled_cache' not in chunk.get('request',{})
    assert len(service.submissions)==2 and len(c.trials())==3


def test_complete_model_timing_survives_collection_and_recovery_only_for_same_protocol(remote,tmp_path,monkeypatch):
    from test_symmetry_contracts import make_protocol
    from gpx_recipe.symmetry.bundle import pack
    runtime,service,source=remote
    inputs=tmp_path/'captured';p=make_protocol(inputs)
    p['implementation_sha256']=package_signature()
    p['seeds']=[dict(p['seeds'][0],id=str(i)) for i in range(3)]
    p['policy'].update(grouped_surrogate=True,magnetic_optimizer='profiled_quadratic',
        optimizer_iterations=120,moment_model='symmetry_allowed')
    source=dict(source,source_path=str(inputs/'source.gpx'),source_sha256=p['source']['sha256'])
    c=Campaign(tmp_path/'campaign',shared_inputs=True);ids=c.enroll(p,inputs,approved_hash=digest(p))
    t=GalaxyChunkTransport(runtime,c);t.prepare_source(p,inputs,source)
    monkeypatch.setattr(t,'checkpoint',lambda **_:None)
    assert t.model_groups_for(digest(p))==1
    handles=t.submit_many([(uid,c.root/'trials'/uid) for uid in ids],workers=1)
    key=handles[ids[0]]['dispatch_key'];received=tmp_path/'received';received.mkdir()
    for uid in ids:
        directory=received/'trials'/uid;directory.mkdir(parents=True)
        (directory/'result.json').write_text(json.dumps(dict(schema='radar-symmetry-trial/v1',
            id=uid,protocol_sha256=digest(p),status='inadequate_fit',reason='Telemetry-only transport fixture')))
    owner=received/'trials'/ids[0];(owner/'native.gpx').write_bytes(b'telemetry fixture, not a scientific result')
    data=owner/'group-data';data.mkdir()
    (data/'summary.json').write_text(json.dumps(dict(schema='radar-profiled-group-result/v1',
        protocol_sha256=digest(p),candidate_id=p['candidates'][0]['id'],declared=3,screened=3,
        native_verified_profiles=1,wall_seconds=20.,allocation=dict(representative_workers=1))))
    response=dict(schema='radar-model-chunk-result/v1',dispatch_key=key,protocol_sha256=digest(p),
        grouped_surrogate=True,wall_seconds=22.,allocation=dict(workers=1),pending=[],
        trials=[dict(id=uid,state='finished',status='inadequate_fit') for uid in ids])
    (received/'response.json').write_text(json.dumps(response))
    archive=tmp_path/'response.zip';pack(received,archive,
        [str(path.relative_to(received)) for path in received.rglob('*') if path.is_file()])
    service.jobs[key].outputs={'result_bundle':service._put(archive.read_bytes(),'result')}
    assert t.poll(handles[ids[0]],c.root/'trials'/ids[0])['state']=='finished'
    assert len(t.state['chunks'][key]['group_measurements'])==1
    assert t.model_groups_for(digest(p))==8
    restored=GalaxyChunkTransport(runtime,c)
    assert restored.model_groups_for(digest(p))==8
    restored.state['chunks'][key]['protocol']='another-source'
    assert restored.model_groups_for(digest(p))==1


def test_native_inspections_reuse_a_manifest_only_packet_without_copying_gpx(remote,tmp_path):
    runtime,service,source=remote
    first=runtime.packet(tmp_path,['source.gpx'],source_sha256=source['source_sha256'])
    second_file=tmp_path/'second.gpx';second_file.write_bytes(b'another exact native project')
    second=runtime.packet(tmp_path,['second.gpx'],source_sha256=file_sha(second_file))
    assert first==second and len(service.data)==1
    # A different GPX is an actual scientific asset, not the supplied source.
    third=runtime.packet(tmp_path,['second.gpx'],source_sha256=source['source_sha256'])
    assert third!=first


@pytest.mark.parametrize('cache_limit,expected_count',[(1024,2),(4,1)])
def test_different_model_batches_share_one_bounded_cache_packet(remote,tmp_path,monkeypatch,cache_limit,expected_count):
    """Different candidate subsets must not spawn redundant Galaxy uploads."""
    from gpx_recipe.symmetry import profiled_cache
    runtime,service,source=remote
    protocol=dict(source=dict(path='source.gpx',sha256=source['source_sha256']),
        catalog=dict(path='catalog.json'),candidates=[dict(id=k,child=None) for k in ['a','b']],
        policy=dict(magnetic_optimizer='profiled_quadratic'))
    sha=digest(protocol);campaign=Campaign(tmp_path/'shared-packets')
    transport=GalaxyChunkTransport(runtime,campaign)
    transport.state['inputs'][sha]='base-assets';transport.state['sources'][sha]=source
    monkeypatch.setattr(transport,'checkpoint',lambda **_:None)
    monkeypatch.setattr(profiled_cache,'MAX_BYTES',cache_limit)
    def known_hints(p,root,candidates):
        assert p==protocol and candidates=={'a','b'}
        # The helper already validates the bytes; here exercise packet identity
        # and its total byte bound independently of that native-cache contract.
        rows=[]
        for candidate in reversed(sorted(candidates)):
            path='_profiled_cache/'+candidate+'.npz'
            target=root/path;target.parent.mkdir(exist_ok=True)
            target.write_bytes((candidate*4).encode())
            rows.append(dict(candidate=candidate,path=path,sha256=file_sha(target)))
        return dict(schema=profiled_cache.SCHEMA,protocol_sha256=sha,entries=rows)
    monkeypatch.setattr(transport,'_profiled_inputs',known_hints)
    chunks=[]
    for candidate in ['a','b']:
        directory=tmp_path/('trial-'+candidate);directory.mkdir()
        (directory/'source.gpx').write_bytes(Path(source['source_path']).read_bytes())
        (directory/'catalog.json').write_text('{}')
        (directory/'protocol.json').write_text(json.dumps(protocol))
        (directory/'job.json').write_text(json.dumps(dict(schema='radar-symmetry-job/v1',
            protocol=protocol,protocol_sha256=sha,candidate_id=candidate)))
        handle=transport.submit_many([(candidate,directory)],workers=1)[candidate]
        chunks.append(transport.state['chunks'][handle['dispatch_key']])
    assert chunks[0]['asset_id']==chunks[1]['asset_id']
    assert chunks[0]['request']['profiled_cache']==chunks[1]['request']['profiled_cache']
    assert len(chunks[0]['request']['profiled_cache']['entries'])==expected_count
    assert len([label for label in service.labels.values() if 'Model inputs ' in label])==1
    assert len(service.submissions)==2


def test_invalid_native_packet_is_rejected_before_upload_or_dispatch(remote,tmp_path):
    runtime,service,source=remote
    with pytest.raises(ValueError,match='Unexpected native operation fields'):
        runtime.native('inspect',dict(source=source['source_path'],extra=True),tmp_path,source=source)
    assert not service.submissions and not service.data


def test_parent_inspection_does_not_reuse_old_zero_member_zip(remote,tmp_path):
    import io
    from gpx_recipe.symmetry.bundle import unpack
    runtime,service,source=remote
    old=service._put(b'old-zero-member-archive','old input')
    runtime.state['assets'][digest({})]=old
    current=runtime.packet(tmp_path,['source.gpx'],source_sha256=source['source_sha256'])
    assert current!=old
    packet=tmp_path/'captured.zip';packet.write_bytes(service.data[current])
    expanded=unpack(packet,tmp_path/'expanded')
    assert [p.name for p in expanded.iterdir()]==['radar-model-packet.json']
    assert source['source_sha256'] not in (expanded/'radar-model-packet.json').read_text()
    with zipfile.ZipFile(io.BytesIO(service.data[current])) as archive:
        assert all(not p.filename.endswith('.gpx')for p in archive.infolist())


def test_failed_asset_upload_does_not_poison_future_native_inspections(remote,tmp_path):
    runtime,service,source=remote
    first=runtime.packet(tmp_path,['source.gpx'],source_sha256=source['source_sha256'])
    service._dataset_metadata=lambda key:dict(state='error' if key==first else 'ok')
    second=runtime.packet(tmp_path,['source.gpx'],source_sha256=source['source_sha256'])
    assert second!=first
    assert runtime.packet(tmp_path,['source.gpx'],source_sha256=source['source_sha256'])==second


def test_supported_inline_request_avoids_an_upload_and_survives_lost_ack(remote):
    import base64
    runtime,service,source=remote
    service.tool_has_input=lambda tool,name:tool==MODEL_TOOL_ID and name=='model_request_b64'
    request={'schema':'closed-test','literal':"Fe'\n$(never_run)"}
    service.lose_ack=True
    with pytest.raises(RuntimeUnavailable):runtime._submit('native',source,request,'assets','4'*24)
    assert not service.requests  # no DATA_FETCH dependency for this request
    encoded=service.submissions[0]['inputs']['model_request_b64']
    assert json.loads(base64.b64decode(encoded,validate=True))==request
    assert 'model_request' not in service.submissions[0]['inputs']
    assert runtime._submit('native',source,request,'assets','4'*24).galaxy_job_id=='job0'
    assert len(service.submissions)==1


def test_inline_request_has_a_bounded_size_before_submission(remote):
    runtime,service,source=remote;service.tool_has_input=lambda *a:True
    with pytest.raises(ValueError,match='4 MiB'):runtime._submit('native',source,{'text':'x'*(4*1024*1024)},'assets','5'*24)
    assert not service.submissions and not runtime.state['dispatches']['5'*24]['pending']


def test_inline_capability_is_taken_from_the_registered_tool_contract(tmp_path,monkeypatch):
    from radar_pd_nova.galaxy_service import GalaxyService
    service=GalaxyService('https://galaxy.invalid','sentinel','history',output_root=tmp_path)
    seen=[]
    def get(url,**kwargs):
        seen.append(url)
        # Galaxy's summary response omits inputs unless io_details is requested.
        if kwargs.get('params') != {'io_details':'true'}:
            return SimpleNamespace(raise_for_status=lambda:None,json=lambda:{'id':MODEL_TOOL_ID})
        return SimpleNamespace(raise_for_status=lambda:None,json=lambda:{'inputs':[{'name':'model_request_b64'}]})
    monkeypatch.setattr('requests.get',get)
    assert service.tool_has_input(MODEL_TOOL_ID,'model_request_b64')
    assert not service.tool_has_input(MODEL_TOOL_ID,'nonexistent')
    assert len(seen)==1
    fresh=GalaxyService('https://galaxy.invalid','sentinel','history',output_root=tmp_path/'fresh')
    monkeypatch.setattr('requests.get',lambda *a,**kw:SimpleNamespace(raise_for_status=lambda:None,json=lambda:{}))
    with pytest.raises(RuntimeError,match='input contract'):fresh.tool_has_input(MODEL_TOOL_ID,'model_request_b64')


def test_lost_ack_is_recovered_without_resubmission(remote):
    runtime,service,source=remote;service.lose_ack=True
    with pytest.raises(RuntimeUnavailable,match='did not acknowledge'):runtime._submit('chunk',source,{},'assets','a'*24)
    assert runtime._submit('chunk',source,{},'assets','a'*24).galaxy_job_id=='job0'
    assert len(service.submissions)==1


def test_failed_request_staging_cannot_create_a_scientific_job(remote,monkeypatch):
    runtime,service,source=remote
    def failed(value,**kwargs):
        assert kwargs['wait_ready'] is True
        raise RuntimeError('Owned request upload failed')
    monkeypatch.setattr(service,'upload_json_document',failed)
    with pytest.raises(RuntimeError,match='upload failed'):
        runtime._submit('chunk',source,{},'assets','1'*24)
    assert not service.submissions and not runtime.state['dispatches']['1'*24]['pending']


def test_pending_intent_checkpoint_cannot_post_a_native_job_and_is_locally_recoverable(remote,tmp_path,monkeypatch):
    from radar_pd_nova.checkpoint_uploads import CheckpointUploadPending
    runtime,service,source=remote
    c=Campaign(tmp_path/'pending-intent');t=GalaxyChunkTransport(runtime,c)
    protocol=dict(source=dict(path='source.gpx',sha256=source['source_sha256']))
    sha=digest(protocol);t.state['inputs'][sha]='assets';t.state['sources'][sha]=source
    directory=tmp_path/'trial';directory.mkdir()
    (directory/'job.json').write_text(json.dumps(dict(schema='radar-symmetry-job/v1',protocol=protocol,protocol_sha256=sha)))
    def pending(**kwargs):raise CheckpointUploadPending('checkpoint-hda','queued')
    monkeypatch.setattr(t,'checkpoint',pending)
    with pytest.raises(CheckpointUploadPending):t.submit_many([('trial',directory)],workers=1)
    assert not service.submissions
    assert t.recover('trial',directory)==dict(state='not_started')
    monkeypatch.setattr(t,'checkpoint',lambda **kwargs:None)
    t.submit_many([('trial',directory)],workers=1)
    assert len(service.submissions)==1


def staged_wave(remote,tmp_path,monkeypatch,*,count=8):
    runtime,service,source=remote
    runtime.max_active_jobs=8;service.tool_has_input=lambda *a:True
    campaign=Campaign(tmp_path/'wave-campaign');transport=GalaxyChunkTransport(runtime,campaign)
    checkpoints=[]
    monkeypatch.setattr(transport,'checkpoint',lambda **kwargs:checkpoints.append(copy.deepcopy(transport.state)))
    entries=[];handles=[]
    transport.begin_dispatch_wave()
    for i in range(count):
        protocol=dict(source=dict(path='source.gpx',sha256=source['source_sha256']),acquisition=i%3)
        sha=digest(protocol);transport.state['inputs'][sha]='assets'
        transport.state['sources'][sha]=dict(source,id='scan'+str(i%3))
        directory=tmp_path/('wave-trial-'+str(i));directory.mkdir()
        (directory/'job.json').write_text(json.dumps(dict(schema='radar-symmetry-job/v1',protocol=protocol,protocol_sha256=sha)))
        uid='trial'+str(i);entries.append((uid,directory))
        handles.append(transport.submit_many([(uid,directory)],workers=2)[uid])
    return transport,service,entries,handles,checkpoints


def test_one_durable_wave_precedes_every_native_post_for_several_scans(remote,tmp_path,monkeypatch):
    t,service,entries,handles,checkpoints=staged_wave(remote,tmp_path,monkeypatch)
    assert not service.submissions and not checkpoints
    for (uid,directory),handle in zip(entries,handles):
        assert t.poll(handle,directory)==dict(state='running',handle=handle)
    original=service.submit_utility
    def post(**kwargs):
        assert len(checkpoints)==1
        saved=checkpoints[0]
        assert set(saved['members'])=={uid for uid,_ in entries}
        assert set(saved['chunks'])=={h['dispatch_key'] for h in handles}
        assert all(c['job'] is None for c in saved['chunks'].values())
        assert set(saved['sources'])==set(saved['inputs'])
        return original(**kwargs)
    monkeypatch.setattr(service,'submit_utility',post)
    t.flush_dispatch_wave()
    assert len(service.submissions)==8 and len(checkpoints)==1
    assert all(c['job'] for c in t.state['chunks'].values())
    assert not t._buffered_dispatches


def test_finished_acknowledged_batch_is_collected_while_a_later_post_waits(remote,tmp_path,monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    t,service,entries,handles,checkpoints=staged_wave(remote,tmp_path,monkeypatch,count=2)
    entered=threading.Event();release=threading.Event();original=t.runtime._submit
    def submit(*args,**kwargs):
        if service.submissions:
            entered.set();assert release.wait(4)
        return original(*args,**kwargs)
    monkeypatch.setattr(t.runtime,'_submit',submit)
    first=handles[0]['dispatch_key'];uid,directory=entries[0]
    result=tmp_path/'accepted-result';(result/'trials'/uid).mkdir(parents=True)
    response=dict(schema='radar-model-chunk-result/v1',dispatch_key=first,
        protocol_sha256=t.state['chunks'][first]['protocol'],
        trials=[dict(id=uid,state='finished',status='unsupported')],pending=[],allocation=dict(workers=1))
    (result/'response.json').write_text(json.dumps(response))
    (result/'trials'/uid/'result.json').write_text(json.dumps(dict(
        schema='radar-symmetry-trial/v1',id=uid,protocol_sha256=response['protocol_sha256'],status='unsupported')))
    (t.campaign.root/'trials'/uid).mkdir(parents=True)
    monkeypatch.setattr(t.runtime,'result',lambda job,target:result)
    with ThreadPoolExecutor(max_workers=1) as pool:
        work=pool.submit(t.flush_dispatch_wave)
        try:
            assert entered.wait(4)
            assert len(service.submissions)==1 and first in t._buffered_dispatches
            assert t.poll(handles[0],directory)==dict(state='finished',reason=None)
            assert json.loads((t.campaign.root/'trials'/uid/'result.json').read_text())['id']==uid
            # The second dispatch has begun waiting for capacity, but has no
            # acknowledged job. Polling must neither search nor repost it.
            assert handles[1]['dispatch_key'] in t._attempted_dispatches
            with monkeypatch.context() as scoped:
                scoped.setattr(t.runtime,'find_dispatch',lambda key:pytest.fail('No absence lookup for a buffered POST'))
                assert t.poll(handles[1],entries[1][1])==dict(state='running',handle=handles[1])
            assert len(service.submissions)==1
        finally:
            release.set();work.result(4)
    assert len(service.submissions)==2
    assert t.poll(handles[0],directory)==dict(state='finished',reason=None)
    assert not t._buffered_dispatches


def test_pending_wave_checkpoint_posts_nothing_and_keeps_all_starts_recoverable(remote,tmp_path,monkeypatch):
    from radar_pd_nova.checkpoint_uploads import CheckpointUploadPending
    t,service,entries,handles,checkpoints=staged_wave(remote,tmp_path,monkeypatch)
    def pending(**kwargs):raise CheckpointUploadPending('owned-checkpoint','queued')
    monkeypatch.setattr(t,'checkpoint',pending)
    with pytest.raises(CheckpointUploadPending):t.flush_dispatch_wave()
    assert not service.submissions
    assert t._dispatch_wave==[h['dispatch_key'] for h in handles]
    assert not any(c.get('not_dispatched') for c in t.state['chunks'].values())
    restored=GalaxyChunkTransport(t.runtime,t.campaign)
    for (uid,directory),handle in zip(entries,handles):
        assert t.poll(handle,directory)==dict(state='running',handle=handle)
        # A different process must verify remote absence. It cannot infer that
        # the original owner never posted after its saved pre-POST checkpoint.
        assert restored.recover(uid,directory)['state']=='unknown'
    monkeypatch.setattr(t,'checkpoint',lambda **kwargs:None)
    t.flush_dispatch_wave()
    assert len(service.submissions)==len(entries)


def test_pending_wave_reuses_exact_document_and_hda_while_new_receipts_arrive(remote,tmp_path,monkeypatch):
    import gzip
    from radar_pd_nova.checkpoint_uploads import CheckpointUploads,CheckpointUploadPending
    t,service,entries,handles,_=staged_wave(remote,tmp_path,monkeypatch,count=2)
    monkeypatch.setattr(t,'checkpoint',GalaxyChunkTransport.checkpoint.__get__(t))
    old=dict(id='old',protocol='prior',candidate='c',seed='s',state='running',
             handle=json.dumps(dict(dispatch_key='prior',key='old')),receipt=None)
    ledger=dict(schema='radar-model-ledger/v1',protocols=[],trials=[old],settings={})
    monkeypatch.setattr(t.campaign,'snapshot',lambda:copy.deepcopy(ledger))
    t.state['chunks']['prior']=dict(key='prior',protocol='prior',members=['old'],
        job=dict(galaxy_job_id='old-job',outputs=dict(result_bundle='old-result')),complete=False)
    t.state['members']['old']='prior'
    clock=[0.];uploads=[];states={};attempts=[]
    def upload(path,*,label):
        key='hda'+str(len(uploads)+1)
        uploads.append(json.loads(gzip.decompress(Path(path).read_bytes())))
        states[key]='queued' if len(uploads)==1 else 'ok'
        return key
    queue=CheckpointUploads(upload,lambda key,seconds:dict(id=key,state=states[key]),
        clock=lambda:clock[0],sleep=lambda seconds:clock.__setitem__(0,clock[0]+seconds))
    def save(path,**kwargs):
        attempts.append(json.loads(gzip.decompress(Path(path).read_bytes())))
        return queue.save(path,timeout=2,**kwargs)
    service.upload_checkpoint_document=save
    with pytest.raises(CheckpointUploadPending):t.flush_dispatch_wave()
    frozen=copy.deepcopy(attempts[0]);keys=list(t._dispatch_wave)
    old.update(state='terminal',receipt=json.dumps(dict(status='valid',id='old')))
    ledger['settings']['checkpoint_notice']='a later UI notice'
    t.state['chunks']['prior'].update(complete=True,result=dict(schema='radar-model-chunk-result/v1',
        dispatch_key='prior',protocol_sha256='prior',trials=[dict(id='old',state='finished')]))
    states['hda1']='ok'
    t.flush_dispatch_wave()
    assert attempts[1]==frozen and len(uploads)==1
    assert {p['inputs']['dispatch_key'] for p in service.submissions}==set(keys)
    assert len(service.submissions)==2 and t._dispatch_wave is None
    assert old['state']=='terminal' and all(t.state['chunks'][k]['job'] for k in keys)
    t.checkpoint(force=True)
    current=uploads[-1]
    assert len(uploads)==2 and current!=frozen
    assert current['ledger']['trials'][0]['state']=='terminal'
    assert current['ledger']['settings']['checkpoint_notice']=='a later UI notice'
    assert all(current['transport']['chunks'][k]['job'] for k in keys)
    assert current['transport']['receipt_hashes']['old']==digest(json.loads(old['receipt']))


@pytest.mark.parametrize('change',['pause','cancel','scope'])
def test_pending_wave_respects_pause_cancel_and_scope_before_acknowledgment(remote,tmp_path,monkeypatch,change):
    from radar_pd_nova.checkpoint_uploads import CheckpointUploadPending
    t,service,entries,handles,_=staged_wave(remote,tmp_path,monkeypatch,count=2)
    monkeypatch.setattr(t,'checkpoint',GalaxyChunkTransport.checkpoint.__get__(t))
    saved=[]
    def save(document):
        saved.append(copy.deepcopy(document))
        if len(saved)==1:raise CheckpointUploadPending('owned-hda','queued')
    monkeypatch.setattr(t.checkpointer,'save_workspace',save)
    with pytest.raises(CheckpointUploadPending):t.flush_dispatch_wave()
    if change=='pause':t.pause()
    elif change=='cancel':t.cancel(handles[0],entries[0][1])
    else:t.dispatch_guard=lambda:False
    t.flush_dispatch_wave()
    expected=1 if change=='cancel' else 0
    assert len(service.submissions)==expected
    if change=='cancel':
        assert saved[0]==saved[1]
        assert handles[0]['dispatch_key'] not in service.jobs
    assert t._dispatch_wave is None


def test_scope_guard_is_rechecked_after_request_staging_before_native_post(remote,tmp_path,monkeypatch):
    t,service,entries,handles,_=staged_wave(remote,tmp_path,monkeypatch,count=1)
    permitted=[True];t.dispatch_guard=lambda:permitted[0]
    service.tool_has_input=lambda *args:False
    original=service.upload_json_document
    def stage(*args,**kwargs):
        result=original(*args,**kwargs);permitted[0]=False;return result
    monkeypatch.setattr(service,'upload_json_document',stage)
    with pytest.raises(RuntimeUnavailable,match='paused before dispatch'):t.flush_dispatch_wave()
    assert not service.submissions


def test_partial_wave_lost_ack_recovers_that_job_without_resubmitting_peers(remote,tmp_path,monkeypatch):
    t,service,entries,handles,checkpoints=staged_wave(remote,tmp_path,monkeypatch)
    original=service.submit_utility
    def post(**kwargs):
        service.lose_ack=len(service.submissions)==1
        return original(**kwargs)
    monkeypatch.setattr(service,'submit_utility',post)
    with pytest.raises(RuntimeUnavailable,match='did not acknowledge'):t.flush_dispatch_wave()
    assert len(service.submissions)==2
    second=t.state['chunks'][handles[1]['dispatch_key']]
    assert not second.get('not_dispatched')
    service.lose_ack=False;monkeypatch.setattr(service,'submit_utility',original)
    recovered=t.submit_many([entries[1]],workers=2)
    assert recovered[entries[1][0]]==handles[1] and len(service.submissions)==2
    for uid,directory in entries[2:]:assert t.recover(uid,directory)==dict(state='not_started')
    t.submit_many([entries[2]],workers=2)
    assert len(service.submissions)==3


def test_pausing_while_wave_checkpoint_finishes_cannot_start_native_jobs(remote,tmp_path,monkeypatch):
    t,service,entries,handles,checkpoints=staged_wave(remote,tmp_path,monkeypatch)
    monkeypatch.setattr(t,'checkpoint',lambda **kwargs:t.pause())
    t.flush_dispatch_wave()
    assert not service.submissions
    assert all(t.recover(uid,directory)==dict(state='not_started') for uid,directory in entries)


def test_canceling_a_buffered_group_never_posts_it_and_preserves_other_starts(remote,tmp_path,monkeypatch):
    t,service,entries,handles,checkpoints=staged_wave(remote,tmp_path,monkeypatch)
    assert t.cancel(handles[2],entries[2][1]) is True
    t.flush_dispatch_wave()
    assert len(service.submissions)==7
    assert handles[2]['dispatch_key'] not in service.jobs
    assert t.recover(*entries[2])==dict(state='not_started')


def test_abort_during_an_inflight_post_cannot_claim_it_was_never_dispatched(remote,tmp_path,monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    t,service,entries,handles,checkpoints=staged_wave(remote,tmp_path,monkeypatch,count=2)
    entered=threading.Event();release=threading.Event();original=service.submit_utility
    def post(**kwargs):
        if not service.submissions:entered.set();assert release.wait(4)
        return original(**kwargs)
    monkeypatch.setattr(service,'submit_utility',post)
    with ThreadPoolExecutor(max_workers=1) as pool:
        work=pool.submit(t.flush_dispatch_wave);assert entered.wait(4)
        assert t.abort_dispatch_wave() is False
        assert not any(c.get('not_dispatched') for c in t.state['chunks'].values())
        t.pause();release.set();work.result(4)
    assert len(service.submissions)==1
    first=t.state['chunks'][handles[0]['dispatch_key']]
    assert first['job'] and not first.get('not_dispatched')
    assert t.recover(*entries[1])==dict(state='not_started')


def test_failed_absence_lookup_is_not_proof_that_a_saved_job_never_started(remote,tmp_path,monkeypatch):
    t,service,entries,handles,checkpoints=staged_wave(remote,tmp_path,monkeypatch,count=1)
    def unavailable(key):raise TimeoutError('PRIVATE-RESPONSE-SENTINEL')
    monkeypatch.setattr(t.runtime,'find_dispatch',unavailable)
    with pytest.raises(TimeoutError):t.flush_dispatch_wave()
    chunk=t.state['chunks'][handles[0]['dispatch_key']]
    assert not chunk.get('not_dispatched') and not service.submissions
    assert not t.runtime.state['dispatches'][chunk['key']]['absence_verified']


def test_empty_and_nested_dispatch_waves_do_not_submit_or_checkpoint(remote,tmp_path,monkeypatch):
    runtime,service,source=remote;t=GalaxyChunkTransport(runtime,Campaign(tmp_path/'empty-wave'))
    monkeypatch.setattr(t,'checkpoint',lambda **kwargs:pytest.fail('An empty wave needs no intent upload'))
    t.begin_dispatch_wave()
    with pytest.raises(RuntimeError,match='already open'):t.begin_dispatch_wave()
    t.flush_dispatch_wave()
    assert not service.submissions
    with pytest.raises(RuntimeError,match='No dispatch wave'):t.flush_dispatch_wave()


def test_background_checkpoint_cannot_capture_half_a_buffered_member_mapping(remote,tmp_path,monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    runtime,service,source=remote;t=GalaxyChunkTransport(runtime,Campaign(tmp_path/'atomic-wave'))
    protocol=dict(source=dict(path='source.gpx',sha256=source['source_sha256']))
    sha=digest(protocol);t.state['inputs'][sha]='assets';t.state['sources'][sha]=source
    directory=tmp_path/'atomic-trial';directory.mkdir()
    (directory/'job.json').write_text(json.dumps(dict(schema='radar-symmetry-job/v1',protocol=protocol,protocol_sha256=sha)))
    inserted=threading.Event();release=threading.Event();read_started=threading.Event();captured=[]
    class DelayedChunks(dict):
        def __setitem__(self,key,value):
            super().__setitem__(key,value);inserted.set();assert release.wait(4)
    t.state['chunks']=DelayedChunks()
    monkeypatch.setattr(t.checkpointer,'save_workspace',lambda document:captured.append(document))
    t.begin_dispatch_wave()
    def read():read_started.set();t.checkpoint(force=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        producer=pool.submit(t.submit_many,[('trial',directory)],workers=2)
        assert inserted.wait(4)
        snapshot=pool.submit(read);assert read_started.wait(4)
        assert not snapshot.done() and not captured
        release.set();producer.result(4);snapshot.result(4)
    saved=captured[0]['transport']
    key=saved['members']['trial']
    assert saved['chunks'][key]['members']==['trial'] and not service.submissions


def paused_request(remote,tmp_path,monkeypatch):
    runtime,service,source=remote;key='2'*24
    job=service.submit_utility(inputs={'dispatch_key':key});job.status=RunStatus.ERROR
    details=dict(id=job.galaxy_job_id,history_id='history',tool_id=MODEL_TOOL_ID,state='paused',
        params={'dispatch_key':key},
        inputs={k:{'id':k} for k in ['source_gpx','model_assets','model_request']})
    metadata={k:dict(state='ok',file_size=100) for k in ['source_gpx','model_assets']}
    metadata['model_request']=dict(state='error',file_size=0,name='RADAR-PD RADAR-PD Model request '+key+' | request.json')
    service._job_details=lambda uid:copy.deepcopy(details)
    service._dataset_metadata=lambda uid:copy.deepcopy(metadata[uid])
    # This helper represents the batch already acknowledged in this runtime.
    # Foreign/missing restored-job identity is exercised independently below.
    runtime.verify_job(job,key)
    cancellations=[]
    def cancel(*args,**kwargs):
        cancellations.append(args);details['state']='deleted';job.status=RunStatus.CANCELLED
        return SimpleNamespace(raise_for_status=lambda:None)
    monkeypatch.setattr('requests.delete',cancel)
    campaign=Campaign(tmp_path/'failed-staging');transport=GalaxyChunkTransport(runtime,campaign)
    transport.state['chunks'][key]=dict(key=key,job=job.model_dump(mode='json'),members=['trial'])
    transport.state['members']['trial']=key
    return runtime,transport,job,details,metadata,cancellations,key


def test_owned_empty_request_is_retired_before_same_starts_can_retry(remote,tmp_path,monkeypatch):
    runtime,t,job,details,metadata,cancel,key=paused_request(remote,tmp_path,monkeypatch)
    assert t.poll(dict(dispatch_key=key,key='trial'),tmp_path)=={'state':'not_started'}
    assert len(cancel)==1 and details['state']=='deleted'
    assert t.state['chunks'][key]['not_dispatched']
    # Durable intent and terminal acknowledgment survive a viewer loss.
    restored=GalaxyChunkTransport(runtime,t.campaign)
    assert restored.recover('trial',tmp_path)=={'state':'not_started'}
    assert len(cancel)==1


@pytest.mark.parametrize('change',[
    ('job','state','running'),('job','external_id','runner-1'),('job','job_runner_name','pulsar'),
    ('job','command_line','already assigned'),('job','exit_code',0),('job','history_id','other-history'),
    ('request','file_size',1),('request','state','ok'),('request','name','unowned request'),
    ('source','state','error')])
def test_ambiguous_or_started_batches_are_never_automatically_retried(remote,tmp_path,monkeypatch,change):
    runtime,t,job,details,metadata,cancel,key=paused_request(remote,tmp_path,monkeypatch)
    kind,field,value=change
    target=details if kind=='job' else metadata['model_request' if kind=='request' else 'source_gpx']
    target[field]=value
    assert t.poll(dict(dispatch_key=key,key='trial'),tmp_path)['state']=='unknown'
    assert not cancel and not t.state['chunks'][key].get('not_dispatched')


def test_staging_recovery_is_bounded_and_does_not_repeat_an_ordinary_cancellation(remote,tmp_path,monkeypatch):
    runtime,t,job,details,metadata,cancel,key=paused_request(remote,tmp_path,monkeypatch)
    for n in range(2):t.state['chunks']['previous'+str(n)]={'staging_retirement':{'job_id':str(n)}}
    assert t.poll(dict(dispatch_key=key,key='trial'),tmp_path)['state']=='unknown'
    assert not cancel
    t.cache.clear();job.status=RunStatus.CANCELLED;details['state']='deleted'
    assert t.poll(dict(dispatch_key=key,key='trial'),tmp_path)['state']=='cancelled'
    assert not cancel


def test_retirement_resumes_after_cancellation_but_before_final_checkpoint(remote,tmp_path,monkeypatch):
    runtime,t,job,details,metadata,cancel,key=paused_request(remote,tmp_path,monkeypatch)
    real=runtime.retire_failed_request
    def interrupted(*args):
        real(*args)
        raise TimeoutError('Viewer interrupted after cancellation')
    monkeypatch.setattr(runtime,'retire_failed_request',interrupted)
    with pytest.raises(TimeoutError):t.poll(dict(dispatch_key=key,key='trial'),tmp_path)
    assert details['state']=='deleted' and t.state['chunks'][key]['staging_retirement']
    monkeypatch.setattr(runtime,'retire_failed_request',real)
    restored=GalaxyChunkTransport(runtime,t.campaign)
    assert restored.poll(dict(dispatch_key=key,key='trial'),tmp_path)['state']=='not_started'
    assert len(cancel)==1


def test_execution_proof_is_rechecked_after_the_saved_retirement_intent(remote,tmp_path,monkeypatch):
    runtime,t,job,details,metadata,cancel,key=paused_request(remote,tmp_path,monkeypatch)
    proof=runtime.failed_request_proof(job,key)
    assert proof
    details['job_runner_name']='pulsar'
    with pytest.raises(RuntimeUnavailable,match='proof changed'):
        runtime.retire_failed_request(job,key,proof)
    assert not cancel


@pytest.mark.parametrize('saved_intent',[False,True])
def test_user_cancellation_wins_over_automatic_staging_recovery(remote,tmp_path,monkeypatch,saved_intent):
    runtime,t,job,details,metadata,cancel,key=paused_request(remote,tmp_path,monkeypatch)
    if saved_intent:t.state['chunks'][key]['staging_retirement']=runtime.failed_request_proof(job,key)
    t.state['chunks'][key]['cancel_requested']=True
    assert t.poll(dict(dispatch_key=key,key='trial'),tmp_path)['state']=='cancelled'
    assert not cancel and not t.state['chunks'][key].get('not_dispatched')


@pytest.mark.parametrize('limit,occupancies,expected_calls',[(1,[1,0],2),(2,[1],1),(2,[2,1],2),(4,[4,3],2),(8,[8,7],2)])
def test_history_capacity_respects_the_reviewed_batch_limit(tmp_path,monkeypatch,limit,occupancies,expected_calls):
    runtime=GalaxyModelRuntime(tmp_path/'bounded',Service(tmp_path),poll_seconds=.001,max_active_jobs=limit)
    calls=[]
    def get(url,**kwargs):
        calls.append(kwargs);jobs=[{}]*occupancies.pop(0)
        return SimpleNamespace(raise_for_status=lambda:None,json=lambda:jobs)
    monkeypatch.setattr('requests.get',get)
    runtime.wait_capacity()
    assert len(calls)==expected_calls
    assert all(q['params']['history_id']=='history' and q['params']['tool_id']==MODEL_TOOL_ID and q['params']['limit']==limit for q in calls)


@pytest.mark.parametrize('limit',[0,3,16,True,'2',1.5])
def test_parallel_batch_budget_requires_a_supported_explicit_limit(tmp_path,limit):
    with pytest.raises(ValueError,match='1, 2, 4 or 8'):
        GalaxyModelRuntime(tmp_path/'invalid',Service(tmp_path),max_active_jobs=limit)


def test_admission_refusal_does_not_leave_an_ambiguous_dispatch(remote, monkeypatch):
    from radar_pd_nova.native_job_admission import AdmissionUnavailable
    runtime, service, source = remote
    def refuse(**kwargs):
        raise AdmissionUnavailable('Scientific submission paused before dispatch')
    monkeypatch.setattr(service, 'submit_utility', refuse)
    with pytest.raises(RuntimeUnavailable, match='paused before dispatch'):
        runtime._submit('native', source, {}, 'packet', 'b'*24)
    assert runtime.state['dispatches']['b'*24]['pending'] is False
    assert not runtime.state['dispatches']['b'*24].get('job')


def test_source_lookup_failure_does_not_claim_model_post(remote, monkeypatch):
    runtime, service, source=remote
    def missing(source):raise ValueError('No exact collection member')
    monkeypatch.setattr(runtime,'dataset_id',missing)
    with pytest.raises(ValueError,match='No exact collection'):
        runtime._submit('native',source,{},'packet','c'*24)
    assert not runtime.state['dispatches']['c'*24]['pending']
    assert not service.submissions


def test_enrollment_counts_dispatched_batches_rather_than_their_member_trials():
    rows=[dict(id=str(i),state='running',handle=json.dumps({'dispatch_key':'first'})) for i in range(49)]
    assert active_batch_count(rows)==1
    rows.append(dict(id='next',state='submitting',handle=json.dumps({'dispatch_key':'second'})))
    rows.append(dict(id='done',state='terminal',handle=json.dumps({'dispatch_key':'finished'})))
    assert active_batch_count(rows)==2


def test_unresolved_ack_never_retries_and_cancel_before_post_submits_nothing(remote,monkeypatch):
    runtime,service,source=remote;service.lose_ack=True
    with pytest.raises(RuntimeUnavailable):runtime._submit('chunk',source,{},'assets','b'*24)
    service.jobs.clear()
    with pytest.raises(RuntimeUnavailable,match='no duplicate'):runtime._submit('chunk',source,{},'assets','b'*24)
    event=threading.Event();event.set()
    with pytest.raises(RuntimeUnavailable,match='paused'):runtime._submit('chunk',source,{},'assets','c'*24,cancel=event)
    assert len(service.submissions)==1


def test_restored_job_identity_is_verified_before_cancellation(remote,monkeypatch):
    runtime,service,source=remote
    wrong=UtilityActionRecord(uid='wrong',tool_id=MODEL_TOOL_ID,name='wrong',galaxy_job_id='unrelated',status=RunStatus.RUNNING)
    calls=[];monkeypatch.setattr('requests.delete',lambda *a,**k:calls.append(a))
    with pytest.raises(RuntimeUnavailable,match='does not belong'):runtime.cancel_job(wrong,'d'*24)
    assert calls==[]


@pytest.mark.parametrize('field,value',[
    ('id','another-job'),('history_id','another-history'),('history_id',None),
    ('tool_id','another-tool'),('params',{'dispatch_key':'another-key'}),
    ('params',{}),
])
def test_known_job_verification_rejects_incomplete_or_foreign_bindings(remote,monkeypatch,field,value):
    runtime,service,_=remote;key='e'*24
    job=service.submit_utility(inputs={'dispatch_key':key})
    details=service._job_details(job.galaxy_job_id);details[field]=value
    monkeypatch.setattr(service,'_job_details',lambda uid:details)
    monkeypatch.setattr(runtime,'find_dispatch',lambda key:pytest.fail('Known jobs require their own identity proof'))
    with pytest.raises(RuntimeUnavailable,match='does not belong'):runtime.verify_job(job,key)
    assert not runtime._verified_jobs


def test_known_job_verification_uses_one_full_record_without_output_search(remote,monkeypatch):
    runtime,service,_=remote;key='e'*24
    job=service.submit_utility(inputs={'dispatch_key':key});details=service._job_details(job.galaxy_job_id)
    details['parameters']=[{'name':'dispatch_key','value':key}];details.pop('params')
    calls=[]
    def read(uid):calls.append(uid);return details
    monkeypatch.setattr(service,'_job_details',read)
    monkeypatch.setattr(runtime,'find_dispatch',lambda key:pytest.fail('No output lookup for an acknowledged job'))
    runtime.verify_job(job,key);runtime.verify_job(job,key)
    assert calls==[job.galaxy_job_id]


def test_known_job_metadata_failure_is_not_cached_or_treated_as_absence(remote,monkeypatch):
    runtime,service,_=remote;key='e'*24
    job=service.submit_utility(inputs={'dispatch_key':key});details=service._job_details(job.galaxy_job_id)
    def failed(uid):raise TimeoutError('Metadata unavailable')
    monkeypatch.setattr(service,'_job_details',failed)
    with pytest.raises(TimeoutError):runtime.verify_job(job,key)
    assert not runtime._verified_jobs
    monkeypatch.setattr(service,'_job_details',lambda uid:details)
    runtime.verify_job(job,key)
    assert runtime._verified_jobs=={(job.galaxy_job_id,key)}


def test_external_cancellation_is_terminal_in_preparation_and_chunk_poll(remote,tmp_path):
    runtime,service,source=remote;key='f'*24
    job=service.submit_utility(inputs={'dispatch_key':key});job.status=RunStatus.CANCELLED
    with pytest.raises(RuntimeUnavailable,match='cancelled'):runtime.wait_job(job,key=key)
    c=Campaign(tmp_path/'campaign');t=GalaxyChunkTransport(runtime,c)
    t.state['chunks'][key]=dict(key=key,job=job.model_dump(mode='json'))
    assert t.poll(dict(dispatch_key=key,key='trial'),tmp_path)['state']=='cancelled'


def test_input_packet_is_reused_across_runtime_restart(remote,tmp_path,monkeypatch):
    runtime,service,source=remote;root=Path(source['source_path']).parent
    first=runtime.packet(root,['source.gpx']);count=len(service.data)
    second=GalaxyModelRuntime(tmp_path/'new-viewer',service)
    assert second.packet(root,['source.gpx'])==first and len(service.data)==count


def test_recovery_uses_exact_result_hda_and_provenance(tmp_path,monkeypatch):
    service=Service(tmp_path);runtime=GalaxyModelRuntime(tmp_path/'runtime',service);calls=[]
    key='e'*24
    def get(url,**kwargs):
        calls.append((url,kwargs))
        payload=({'job_id':'job1','tool_id':MODEL_TOOL_ID} if url.endswith('/provenance') else
            [dict(id='hda1',name='RADAR-PD model '+key+' results',history_content_type='dataset')])
        return SimpleNamespace(raise_for_status=lambda:None,json=lambda:payload)
    monkeypatch.setattr('requests.get',get)
    service._job_details=lambda uid:dict(id=uid,tool_id=MODEL_TOOL_ID,state='running',params={'dispatch_key':key},outputs={})
    service._job_output_ids=lambda job:{}
    job=runtime.find_dispatch(key)
    assert job.galaxy_job_id=='job1' and len(calls)==2
    assert '/histories/history/contents' in calls[0][0]
    assert calls[0][1]['params']['qv']=='RADAR-PD model '+key+' results'


def test_native_and_chunk_have_distinct_history_recovery_names(remote,tmp_path):
    runtime,service,source=remote
    campaigns=[Campaign(tmp_path/name,shared_inputs=True) for name in ['campaign-'+('a'*12),'campaign-'+('b'*12)]]
    transports=[GalaxyChunkTransport(runtime,c) for c in campaigns]
    for t in transports:t.checkpoint(force=True)
    labels=list(service.labels.values())
    assert len(labels)==2 and len(set(labels))==2
    assert all('Model campaign campaign-' in label for label in labels)


def test_checkpoint_keeps_ledger_tables_on_one_side_of_a_concurrent_commit(remote,tmp_path,monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    runtime,service,_=remote;c=Campaign(tmp_path/'snapshot');t=GalaxyChunkTransport(runtime,c)
    entered=threading.Event();release=threading.Event();writing=threading.Event();written=threading.Event();saved=[]
    original=c.snapshot
    def snapshot():
        entered.set();assert release.wait(5)
        return original()
    monkeypatch.setattr(c,'snapshot',snapshot)
    monkeypatch.setattr(t.checkpointer,'save_workspace',lambda document:saved.append(document))
    def write():
        writing.set()
        with c.connect()as db:
            db.execute('INSERT INTO protocols VALUES(?,?,?,?)',('protocol','{}','source','{}'))
            db.execute('INSERT INTO trials(id,protocol,candidate,seed,state,updated) VALUES(?,?,?,?,?,?)',
                       ('trial','protocol','candidate','seed','prepared',1.))
        written.set()
    with ThreadPoolExecutor(max_workers=2)as pool:
        backup=pool.submit(t.checkpoint);assert entered.wait(5)
        writer=pool.submit(write);assert writing.wait(5)
        assert not written.wait(.05)
        release.set();backup.result(timeout=5);writer.result(timeout=5)
    assert saved[0]['ledger']['protocols']==saved[0]['ledger']['trials']==[]
    t.checkpoint()
    assert len(saved[-1]['ledger']['protocols'])==len(saved[-1]['ledger']['trials'])==1


@pytest.mark.parametrize('lost_ack',[True,False])
@pytest.mark.parametrize('reference_binding',['direct','legacy-enrolled-copy','single-packet-alias'])
def test_lost_viewer_restores_the_existing_chunk_and_all_trial_receipts(remote,tmp_path,monkeypatch,lost_ack,reference_binding):
    from gpx_recipe.symmetry.contracts import validate_protocol
    from gpx_recipe.symmetry.templates import make_template
    from radar_pd_nova.model_campaigns import restore_history
    runtime,service,source=remote
    inputs=tmp_path/'captured';inputs.mkdir();shutil.copyfile(source['source_path'],inputs/'source.gpx')
    candidate=dict(id='mag:fixture',magnetic_space_group="Pn'ma'",transformation_matrix=[[1,0,0],[0,1,0],[0,0,1]],origin_shift=[0,0,0])
    (inputs/'catalog.json').write_text(json.dumps(dict(schema='radar-symmetry-catalog/v1',parent_setting_sha256='a'*64,k=['0','0','0'],candidates=[candidate])))
    p=validate_protocol(dict(kind='magnetic',acquisition_id=source['id'],source=dict(path='source.gpx',sha256=file_sha(inputs/'source.gpx')),
        catalog=dict(path='catalog.json',sha256=file_sha(inputs/'catalog.json')),parent_phase='Parent',histogram='Bank',
        parent_setting_sha256='a'*64,magnetic_function_sha256='b'*64,implementation_sha256=package_signature(),
        k=['0','0','0'],candidates=[candidate],seeds=[dict(id='start'+str(i),axis='x',magnitude=3.) for i in range(3)],sites=[dict(label='Mn',form_factor='Mn',lande_g=2.)],
        policy=dict(cycles=12,timeout_seconds=60,maximum_trials=3,maximum_cell_multiplier=8,maximum_moment=6.,fit_band_percent=.25,maximum_mode=.5,adequate_rwp_percent=12.)))
    source.update(experiment='IPTS-1',sample_key='specimen:A',bank='1')
    context=dict(sha256=source['source_sha256'])
    template=make_template(p,context,source,[(source,'radar')],origin='radar')
    c=Campaign(tmp_path/'original/campaign-aaaaaaaaaaaa',shared_inputs=True)
    t=GalaxyChunkTransport(runtime,c)
    if reference_binding=='legacy-enrolled-copy':
        from gpx_recipe.symmetry.compiler import prepare_shared_inputs,assets
        reference=prepare_shared_inputs(p,inputs,c.root)
        t.state['inputs'][digest(p)]=runtime.packet(reference,['protocol.json']+[a['path'] for a in assets(p)],source_sha256=p['source']['sha256'])
        p=validate_protocol(dict(p,template_sha256=digest(template)))
    if reference_binding=='single-packet-alias':
        t.prepare_reference(p,template,inputs,source)
        p=validate_protocol(dict(p,template_sha256=digest(template)))
        assert len(t.state['inputs'])==1
        assert digest(template['protocol']) in t.state['reference_aliases']
    else:
        t.prepare_source(p,inputs,source)
    assert not c.trials() and digest(p) in t.state['inputs'] and digest(p) in t.state['sources']
    c.enroll(p,inputs,approved_hash=digest(p))
    c.set_setting('template',template)
    c.set_setting('enrollments',{source['id']:dict(status='enrolled',origin='radar',
        source_sha256=source['source_sha256'],protocol=digest(p))})
    original_submit=service.submit_utility
    def submit(**kwargs):
        result=original_submit(**kwargs);result.status=RunStatus.RUNNING
        if lost_ack:raise TimeoutError('Viewer lost after the Galaxy job accepted the chunk')
        return result
    monkeypatch.setattr(service,'submit_utility',submit)
    c.tick(t,slots=2);assert len(service.submissions)==1
    assert any(label.startswith('RADAR-PD RADAR-PD Model campaign ') for label in service.labels.values())
    new=GalaxyModelRuntime(tmp_path/'new-runtime',service)
    monkeypatch.setattr(new,'find_dispatch',lambda key:service.jobs.get(key))
    service.data['original-data']=Path(source['source_path']).read_bytes()
    # Opening another beamline never hydrates this campaign's private inputs.
    download=service._download_dataset
    def irrelevant_download(key,target):
        assert 'Model campaign ' in service.labels[key]
        return download(key,target)
    with monkeypatch.context() as scoped:
        scoped.setattr(service,'_download_dataset',irrelevant_download)
        restore_history(tmp_path/'unrelated-viewer',new,experiment='OTHER')
    assert not Campaign(tmp_path/'unrelated-viewer/campaign-aaaaaaaaaaaa').trials()
    messages=[]
    restore_history(tmp_path/'new-viewer',new,experiment='IPTS-1',progress=messages.append)
    assert any('input ' in message for message in messages)
    assert any('3 saved starts' in message for message in messages)
    restored=Campaign(tmp_path/'new-viewer/campaign-aaaaaaaaaaaa',shared_inputs=True)
    transport=GalaxyChunkTransport(new,restored);restored.recover(transport)
    assert {r['state'] for r in restored.trials()}=={'running'}
    assert len(service.submissions)==1
    chunk=next(iter(transport.state['chunks'].values()));job=service.jobs[chunk['key']]
    archive=tmp_path/'finished-chunk.zip'
    response=dict(schema='radar-model-chunk-result/v1',dispatch_key=chunk['key'],protocol_sha256=digest(p),
        trials=[dict(id=uid,state='finished',status='unsupported') for uid in chunk['members']],pending=[],allocation=dict(workers=1))
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr('response.json',json.dumps(response))
        for uid in chunk['members']:z.writestr('trials/'+uid+'/result.json',json.dumps(dict(schema='radar-symmetry-trial/v1',id=uid,protocol_sha256=digest(p),status='unsupported',reason='Retained control disposition')))
    job.outputs={'result_bundle':service._put(archive.read_bytes(),'result')};job.status=RunStatus.OK
    transport.cache.clear();restored.tick(transport)
    assert {r['state'] for r in restored.trials()}=={'terminal'}
    assert len(service.submissions)==1 and len(restored.trials())==3
    # A second loss now restores compact terminal witnesses, rechecks the
    # original archive, and still performs no additional scientific POST.
    transport.checkpoint(force=True)
    import gzip
    newest_id=next(k for k,label in reversed(list(service.labels.items())) if 'Model campaign ' in label)
    newest=json.loads(gzip.decompress(service.data[newest_id]))
    assert all(row['receipt'] is None for row in newest['ledger']['trials'])
    assert len(newest['transport']['receipt_hashes'])==3
    again=GalaxyModelRuntime(tmp_path/'third-runtime',service)
    monkeypatch.setattr(again,'find_dispatch',lambda key:service.jobs.get(key))
    restore_history(tmp_path/'third-viewer',again,experiment='IPTS-1')
    third=Campaign(tmp_path/'third-viewer/campaign-aaaaaaaaaaaa',shared_inputs=True)
    third.recover(GalaxyChunkTransport(again,third))
    assert {r['state'] for r in third.trials()}=={'terminal'}
    assert len(service.submissions)==1


@pytest.mark.parametrize('alteration',[
    'conflicting-direct','wrong-source-bytes','wrong-acquisition','wrong-experiment',
    'wrong-bank','wrong-origin','unapproved-copy','unenrolled','wrong-enrolled-hash',
])
def test_legacy_reference_recovery_never_substitutes_a_different_input(alteration):
    from radar_pd_nova.model_campaigns import _recovery_source
    protocol=dict(source=dict(sha256='a'*64),acquisition_id='recipe:exact')
    template=dict(protocol=protocol,scope=dict(experiment='PG3:1',sample_key='sample:A',bank='2'),origin='recipe:r1:final')
    rebound=dict(protocol,template_sha256=digest(template));rebound_sha=digest(rebound)
    source=dict(id='recipe:exact',source_sha256='a'*64,dataset_id='exact-hda',
                experiment='PG3:1',sample_key='sample:A',bank='2')
    entry=dict(status='enrolled',origin=template['origin'],protocol=rebound_sha,source_sha256='a'*64)
    document=dict(transport=dict(sources={rebound_sha:source}),ledger=dict(
        settings=dict(enrollments={'recipe:exact':entry}),protocols=[dict(hash=rebound_sha,body=json.dumps(rebound))]))
    assert _recovery_source(document,digest(protocol),protocol,template)==source
    if alteration=='conflicting-direct':document['transport']['sources'][digest(protocol)]=dict(source,source_sha256='b'*64)
    elif alteration=='wrong-source-bytes':source['source_sha256']='b'*64
    elif alteration=='wrong-acquisition':source['id']='recipe:another'
    elif alteration=='wrong-experiment':source['experiment']='PG3:2'
    elif alteration=='wrong-bank':source['bank']='1'
    elif alteration=='wrong-origin':entry['origin']='recipe:r2:final'
    elif alteration=='unapproved-copy':document['ledger']['protocols'][0]['body']=json.dumps(dict(rebound,template_sha256='c'*64))
    elif alteration=='unenrolled':entry['status']='queued'
    elif alteration=='wrong-enrolled-hash':entry['source_sha256']='b'*64
    with pytest.raises(ValueError,match='saved source reference differs'):
        _recovery_source(document,digest(protocol),protocol,template)


def reference_alias_fixture(remote, tmp_path):
    from test_symmetry_contracts import make_protocol
    from gpx_recipe.symmetry.templates import make_template
    runtime, service, original = remote
    root = tmp_path/'alias-inputs'
    protocol = make_protocol(root)
    protocol.update(acquisition_id='scan1', implementation_sha256=package_signature())
    source = dict(original, source_path=str(root/'source.gpx'),
                  source_sha256=protocol['source']['sha256'],
                  experiment='IPTS-1', sample_key='sample:one', bank='1')
    context = dict(sha256=source['source_sha256'])
    template = make_template(protocol, context, source, [(source, 'radar')], origin='radar')
    campaign = Campaign(tmp_path/'original/campaign-bbbbbbbbbbbb', shared_inputs=True)
    campaign.set_setting('template', template)
    transport = GalaxyChunkTransport(runtime, campaign)
    return runtime, service, root, protocol, source, template, campaign, transport


def test_current_reference_stages_one_packet_and_keeps_pre_dispatch_checkpoint(remote, tmp_path, monkeypatch):
    from radar_pd_nova.model_reference_inputs import bound_reference_protocol
    runtime, service, root, protocol, source, template, campaign, transport = reference_alias_fixture(remote, tmp_path)
    transport.prepare_reference(protocol, template, root, source)
    bound = bound_reference_protocol(template, source)
    transport.prepare_source(bound, root, source)  # ordinary enrollment repeats staging
    assert len([v for v in service.labels.values() if 'Model inputs ' in v]) == 1
    assert set(transport.state['inputs']) == {digest(bound)}
    assert set(transport.state['reference_aliases']) == {digest(protocol)}
    ids = campaign.enroll(bound, root, approved_hash=digest(bound))
    submitted = service.submit_utility
    def inspect_checkpoint(**kwargs):
        import gzip
        key = next(k for k,v in reversed(list(service.labels.items())) if 'Model campaign ' in v)
        saved = json.loads(gzip.decompress(service.data[key]))
        assert saved['transport']['reference_aliases'][digest(protocol)]['bound_protocol_sha256'] == digest(bound)
        assert len(saved['ledger']['trials']) == 1
        return submitted(**kwargs)
    monkeypatch.setattr(service, 'submit_utility', inspect_checkpoint)
    campaign.tick(transport, slots=1)
    assert len(service.submissions) == 1 and len(ids) == 1


@pytest.mark.parametrize('change', ['schema', 'history', 'template', 'source_id', 'source_sha',
                                    'source_hda', 'catalog', 'policy', 'source_bytes', 'catalog_bytes',
                                    'missing_packet', 'duplicate_reference'])
def test_reference_alias_recovery_rejects_changed_binding_before_materialization(remote, tmp_path, change):
    from radar_pd_nova.model_reference_inputs import restore_reference_aliases
    runtime, service, root, protocol, source, template, campaign, transport = reference_alias_fixture(remote, tmp_path)
    transport.prepare_reference(protocol, template, root, source)
    bound_sha = next(iter(transport.state['inputs']))
    bound_root = campaign.root/'inputs'/bound_sha
    document = dict(history_id=service.history_id, transport=copy.deepcopy(transport.state))
    alias = document['transport']['reference_aliases'][digest(protocol)]
    inputs = {bound_sha:bound_root}
    if change == 'schema':alias['schema'] = 'unrecognized/v2'
    elif change == 'history':alias['history_id'] = 'another-history'
    elif change == 'template':alias['template_sha256'] = 'f'*64
    elif change == 'source_id':document['transport']['sources'][bound_sha]['id'] = 'another-source'
    elif change == 'source_sha':document['transport']['sources'][bound_sha]['source_sha256'] = 'f'*64
    elif change == 'source_hda':document['transport']['sources'][bound_sha]['dataset_id'] = 'another-hda'
    elif change in {'catalog', 'policy'}:
        p = json.loads((bound_root/'protocol.json').read_text())
        if change == 'catalog':p['catalog']['sha256'] = 'f'*64
        else:p['policy']['cycles'] += 1
        (bound_root/'protocol.json').write_text(json.dumps(p))
        # Even a consistently rehashed foreign protocol cannot use this alias.
        changed_sha=digest(p)
        alias['bound_protocol_sha256']=changed_sha
        document['transport']['sources'][changed_sha]=document['transport']['sources'][bound_sha]
        inputs={changed_sha:bound_root}
    elif change == 'source_bytes':(bound_root/'source.gpx').write_bytes(b'changed source')
    elif change == 'catalog_bytes':(bound_root/'catalog.json').write_text('{}')
    elif change == 'missing_packet':inputs.clear()
    else:inputs[digest(protocol)] = bound_root
    destination = tmp_path/'must-not-exist'
    with pytest.raises(ValueError):restore_reference_aliases(document, template, inputs, destination)
    assert not destination.exists()
    assert not service.submissions


def test_reference_alias_crash_before_enrollment_restores_unarmed_inputs(remote, tmp_path, monkeypatch):
    from radar_pd_nova.model_campaigns import restore_history, start_barrier_ready, START_BARRIER_SCHEMA
    runtime, service, root, protocol, source, template, campaign, transport = reference_alias_fixture(remote, tmp_path)
    transport.prepare_reference(protocol, template, root, source)
    campaign.set_setting('start_barrier', dict(schema=START_BARRIER_SCHEMA, state='incomplete',
                                               template_sha256=digest(template)))
    transport.checkpoint(force=True)
    service.data['original-data'] = Path(source['source_path']).read_bytes()
    again = GalaxyModelRuntime(tmp_path/'crash-runtime', service)
    restore_history(tmp_path/'crash-viewer', again, experiment='IPTS-1')
    restored = Campaign(tmp_path/'crash-viewer'/campaign.root.name, shared_inputs=True)
    assert not restored.trials() and not start_barrier_ready(restored)
    assert (restored.root/'inputs'/digest(protocol)/'source.gpx').read_bytes() == Path(source['source_path']).read_bytes()
    assert not service.submissions


@pytest.mark.parametrize('scope', ['future', 'cohort', 'different_source'])
def test_reference_alias_keeps_separate_packets_for_other_scopes(remote, tmp_path, scope):
    runtime, service, root, protocol, source, template, campaign, transport = reference_alias_fixture(remote, tmp_path)
    if scope == 'future':template['future'] = True
    elif scope == 'cohort':template['existing_ids'].append('scan2');template['seen_ids'].append('scan2')
    else:source['id'] = 'scan2'
    transport.prepare_reference(protocol, template, root, source)
    assert set(transport.state['inputs']) == {digest(protocol)}
    assert not transport.state.get('reference_aliases')


def test_reference_alias_restores_prepared_assets_without_granting_native_trust(remote, tmp_path, monkeypatch):
    from test_structural_ranking_dispatch import setup_inputs
    from gpx_recipe.execution import write_json
    from gpx_recipe.preparation import hints, structural_hints
    from gpx_recipe.symmetry.templates import make_template
    from radar_pd_nova.model_campaigns import restore_history
    runtime, service, original = remote
    inputs, protocol, prepared = setup_inputs(tmp_path/'prepared-alias')
    protocol['acquisition_id'] = 'scan1'
    source = dict(original, source_path=str(inputs/'source.gpx'),
                  source_sha256=protocol['source']['sha256'],
                  experiment='IPTS-1', sample_key='sample:one', bank='1')
    template = make_template(protocol, dict(sha256=source['source_sha256']), source,
                             [(source, 'radar')], origin='radar')
    def attach(bound, target):
        document = copy.deepcopy(prepared)
        document['protocol_sha256'] = digest(bound)
        document.pop('snapshot_sha256')
        document['snapshot_sha256'] = digest(document)
        for name in structural_hints.paths(document):
            path = target/name;path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(inputs/name, path)
        write_json(target/structural_hints.MANIFEST, document)
    runtime.preparation_provider = attach
    campaign = Campaign(tmp_path/'prepared-original/campaign-cccccccccccc', shared_inputs=True)
    campaign.set_setting('template', template)
    transport = GalaxyChunkTransport(runtime, campaign)
    transport.prepare_reference(protocol, template, inputs, source)
    packet = next(iter(transport.state['inputs'].values()))
    transport.checkpoint(force=True)
    service.data['original-data'] = Path(source['source_path']).read_bytes()
    downloaded = []
    download = service._download_dataset
    def tracked(identifier, target, **kwargs):
        downloaded.append(identifier);return download(identifier, target, **kwargs)
    monkeypatch.setattr(service, '_download_dataset', tracked)
    restored_runtime = GalaxyModelRuntime(tmp_path/'prepared-runtime', service)
    restore_history(tmp_path/'prepared-viewer', restored_runtime, experiment='IPTS-1')
    restored_root = tmp_path/'prepared-viewer'/campaign.root.name/'inputs'/digest(protocol)
    document = hints.read(restored_root, protocol)
    assert document['protocol_sha256'] == digest(protocol)
    assert document['entries'] == prepared['entries']
    assert document['ranking_models'] == prepared['ranking_models']
    assert document['observations_included'] is False
    for name in structural_hints.paths(document):
        assert file_sha(restored_root/name) == file_sha(inputs/name)
    recovered = json.loads((restored_root.parent.parent/'galaxy.json').read_text())
    assert all(row['native_qualification_required'] for row in recovered['prepared_inputs'].values())
    assert downloaded.count(packet) == 1
    assert not service.submissions


def test_partial_legacy_start_keeps_existing_reference_packet(remote, tmp_path):
    runtime, service, root, protocol, source, template, campaign, transport = reference_alias_fixture(remote, tmp_path)
    transport.prepare_source(protocol, root, source)
    original_packet = transport.state['inputs'][digest(protocol)]
    transport.prepare_reference(protocol, template, root, source)
    assert transport.state['inputs'] == {digest(protocol):original_packet}
    assert not transport.state.get('reference_aliases')
    assert len([v for v in service.labels.values() if 'Model inputs ' in v]) == 1


def test_reference_packet_and_alias_are_visible_in_the_same_saved_state(remote, tmp_path, monkeypatch):
    runtime, service, root, protocol, source, template, campaign, transport = reference_alias_fixture(remote, tmp_path)
    snapshots = []
    save = transport.save
    def observed_save():
        snapshots.append(copy.deepcopy(transport.state))
        save()
    monkeypatch.setattr(transport, 'save', observed_save)
    transport.prepare_reference(protocol, template, root, source)
    reference_sha = digest(protocol)
    assert snapshots
    for state in snapshots:
        if state['inputs']:
            alias = state['reference_aliases'][reference_sha]
            bound_sha = alias['bound_protocol_sha256']
            assert bound_sha in state['inputs'] and bound_sha in state['sources']
            assert alias['source']['dataset_id'] == state['sources'][bound_sha]['dataset_id']
    assert len([v for v in service.labels.values() if 'Model inputs ' in v]) == 1


@pytest.mark.parametrize('damage', ['missing', 'malformed', 'missing_asset', 'escaped_path'])
def test_reference_alias_optional_preparation_damage_requires_rebuild_not_failed_recovery(remote, tmp_path, damage):
    from radar_pd_nova.model_reference_inputs import restore_reference_aliases
    from gpx_recipe.preparation.hints import MANIFEST, SCHEMA
    runtime, service, root, protocol, source, template, campaign, transport = reference_alias_fixture(remote, tmp_path)
    transport.prepare_reference(protocol, template, root, source)
    bound_sha = next(iter(transport.state['inputs']))
    bound_root = campaign.root/'inputs'/bound_sha
    manifest = bound_root/MANIFEST;manifest.parent.mkdir(parents=True, exist_ok=True)
    if damage == 'malformed':manifest.write_text('{bad-json')
    elif damage in {'missing_asset', 'escaped_path'}:
        document = dict(schema=SCHEMA, protocol_sha256=bound_sha, library_id='a'*24,
            library_name='Synthetic', entries=[dict(entry='b'*24, candidate=protocol['candidates'][0]['id'],
            bank='1', identity='c'*64, path='_prepared_scattering/'+('d'*64)+'.npz',
            sha256='d'*64, entry_sha256='e'*64)], eligible_entries=1, omitted_entries=0,
            observations_included=False)
        if damage == 'escaped_path':document['entries'][0]['path']='../../untrusted.npz'
        document['snapshot_sha256']=digest(document)
        manifest.write_text(json.dumps(document))
    inputs = {bound_sha:bound_root}
    saved = dict(history_id=service.history_id, transport=copy.deepcopy(transport.state))
    destination = tmp_path/'optional-recovery'
    restore_reference_aliases(saved, template, inputs, destination)
    reference = inputs[digest(protocol)]
    assert (reference/'source.gpx').read_bytes() == (root/'source.gpx').read_bytes()
    if damage != 'missing':
        status = saved['transport']['prepared_inputs'][digest(protocol)]
        assert status['status'] == 'unavailable' and status['native_qualification_required'] is True
    assert not (tmp_path/'untrusted.npz').exists()
    assert not service.submissions
