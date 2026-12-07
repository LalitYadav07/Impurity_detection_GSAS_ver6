import json
from pathlib import Path
from types import SimpleNamespace
import zipfile
import pytest
from radar_pd_nova.models import UtilityActionRecord,RunStatus
from radar_pd_nova.refinement_runtime import GalaxyRefinementRuntime,RuntimeUnavailable
from radar_pd_nova.refinement_sources import file_sha


class Service:
 def __init__(self,root,source):
  self.submissions=[];self.requests=[];self.error=False;self.source=source
  self.archive=root/'results.zip'
  response={'schema':'radar-refinement-worker/v1','action':'inspect','status':'inspected','source_sha256':file_sha(source),'files':{}}
  with zipfile.ZipFile(self.archive,'w') as z:z.writestr('response.json',json.dumps(response))
 def upload_json_document(self,value,**kwargs):self.requests.append(value);return 'request-data'
 def submit_utility(self,**kwargs):
  self.submissions.append(kwargs)
  if self.error:raise TimeoutError('lost HTTP acknowledgement')
  return self.job()
 def job(self):return UtilityActionRecord(uid='utility',tool_id='neutrons_radar_pd_refine_recipe_prototype',name='native',galaxy_job_id='Galaxy-job',status=RunStatus.OK,outputs={'result_bundle':'bundle'})
 def _download_dataset(self,uid,target):
  import shutil
  shutil.copy2(self.archive if uid=='bundle' else self.source,target)


def runtime(tmp_path):
 p=tmp_path/'published.gpx';p.write_bytes(b'actual published bytes');service=Service(tmp_path,p)
 rt=GalaxyRefinementRuntime(tmp_path/'workspace',service,poll_seconds=0)
 source=dict(id='source',source_path=str(p),source_sha256=file_sha(p),dataset_id='original-data',record_uid='original-job')
 return rt,service,source


def test_cancelled_native_job_is_terminal_without_polling_or_result_download(tmp_path,monkeypatch):
 rt,service,source=runtime(tmp_path)
 job=service.job();job.status=RunStatus.CANCELLED
 service.job=lambda:job
 service.refresh_utility=lambda *_:pytest.fail('A cancelled job must not be polled as pending')
 with pytest.raises(RuntimeUnavailable,match='cancelled'):
  rt.call('inspect',source,tmp_path/'cancelled',dispatch_key='c'*24)


def test_transport_progress_reports_state_changes_without_resubmission_or_inline_request(tmp_path):
 rt,service,source=runtime(tmp_path)
 job=service.job();job.status=RunStatus.QUEUED
 job.inputs={'recipe_request_b64':'PRIVATE-PLAN-NOT-FOR-PROGRESS'}
 service.job=lambda:job
 states=iter([RunStatus.QUEUED,RunStatus.RUNNING,RunStatus.OK])
 service.refresh_utility=lambda current:setattr(current,'status',next(states))
 events=[]
 result=rt.call('inspect',source,tmp_path/'progress',dispatch_key='f'*24,on_progress=events.append)
 assert result['status']=='inspected' and len(service.submissions)==1
 assert [x['status'] for x in events]==['queued','running','ok']
 assert 'PRIVATE-PLAN' not in json.dumps(events)
 assert {x['galaxy_job_id'] for x in events}=={'Galaxy-job'}


@pytest.mark.parametrize('operation',['status','download'])
def test_interrupted_galaxy_transport_gives_safe_recovery_instruction(tmp_path,operation):
 import requests
 rt,service,source=runtime(tmp_path)
 job=service.job()
 if operation=='status':
  job.status=RunStatus.RUNNING
  service.refresh_utility=lambda *_:(_ for _ in ()).throw(requests.Timeout('private URL and raw diagnostic'))
 else:
  service._download_dataset=lambda *_:(_ for _ in ()).throw(requests.Timeout('private URL and raw diagnostic'))
 service.job=lambda:job
 with pytest.raises(RuntimeUnavailable) as caught:
  rt.call('inspect',source,tmp_path/'interrupted',dispatch_key='a'*24)
 message=str(caught.value)
 assert 'Galaxy-job' in message and 'no new refinement was submitted' in message
 assert 'private URL' not in message
 assert ('reconnect to the existing job' if operation=='status' else 'retry recovery') in message
 assert len(service.submissions)==1


def test_completed_job_without_bundle_refreshes_its_existing_outputs_on_recovery(tmp_path):
 rt,service,source=runtime(tmp_path)
 job=service.job();job.outputs={}
 checks=[]
 def refresh(current):
  checks.append(current.galaxy_job_id);current.outputs['result_bundle']='bundle'
 service.refresh_utility=refresh
 progress=[]
 result=rt.call('inspect',source,tmp_path/'recovered',dispatch_key='a'*24,
                resume=job.model_dump(mode='json'),on_progress=progress.append)
 assert result['status']=='inspected' and checks==['Galaxy-job']
 assert progress[-1]['outputs']['result_bundle']=='bundle'
 assert not service.submissions and not service.requests


def test_missing_completed_bundle_identifies_history_recovery_without_submitting_again(tmp_path):
 rt,service,source=runtime(tmp_path)
 job=service.job();job.outputs={};service.refresh_utility=lambda _:None
 with pytest.raises(RuntimeUnavailable,match='History outputs.*retry recovery.*no new refinement'):
  rt.call('inspect',source,tmp_path/'missing',dispatch_key='a'*24,resume=job.model_dump(mode='json'))
 assert not service.submissions


def test_capacity_refusal_does_not_claim_a_submitted_recipe(tmp_path,monkeypatch):
 from radar_pd_nova.native_job_admission import AdmissionUnavailable
 rt,s,source=runtime(tmp_path)
 def refuse(**kwargs):raise AdmissionUnavailable('Scientific capacity unavailable; nothing submitted')
 monkeypatch.setattr(s,'submit_utility',refuse)
 with pytest.raises(RuntimeUnavailable,match='nothing submitted'):
  rt.call('inspect',source,tmp_path/'refused',dispatch_key='d'*24)
 assert not (rt.root/'dispatches'/('d'*24+'.pending')).exists()
 assert not (rt.root/'dispatches'/('d'*24+'.json')).exists()


def test_source_lookup_failure_does_not_claim_recipe_post(tmp_path,monkeypatch):
 rt,s,source=runtime(tmp_path)
 def missing(source):raise ValueError('No exact collection member')
 monkeypatch.setattr(rt,'dataset_id',missing)
 with pytest.raises(ValueError,match='No exact collection'):
  rt.call('inspect',source,tmp_path/'refused',dispatch_key='e'*24)
 assert not (rt.root/'dispatches'/('e'*24+'.pending')).exists()
 assert not s.submissions


def test_fresh_dispatch_and_acknowledged_recovery_submit_exactly_once_without_crawling_history(tmp_path,monkeypatch):
 rt,s,source=runtime(tmp_path)
 monkeypatch.setattr(rt,'find_dispatch',lambda key:pytest.fail('Fresh or acknowledged work must not crawl every historical job'))
 monkeypatch.setenv('AZURE_ILLUMINE_API_KEY','SENTINEL-NOT-FOR-SCIENTIFIC-WORKER')
 actions=[]
 for index in range(2):
  response=rt.call('inspect',source,tmp_path/f'result-{index}',dispatch_key='a'*24,on_submitted=actions.append)
  assert response['status']=='inspected'
 assert len(s.submissions)==1 and len(s.requests)==1 and len(actions)==2
 assert s.submissions[0]['inputs']['source_gpx']=={'dataset_id':'original-data'}
 assert s.submissions[0]['inputs']['recipe_request']=={'dataset_id':'request-data'}
 assert 'SENTINEL' not in json.dumps(s.requests+s.submissions)


def test_parallel_recipe_and_model_inspections_capture_one_exact_gpx_without_tempfile_collision(tmp_path):
 from concurrent.futures import ThreadPoolExecutor
 import threading
 rt,s,source=runtime(tmp_path);source=dict(source,source_path=None)
 barrier=threading.Barrier(2);body=s.source.read_bytes();destinations=[]
 def download(uid,target):
  destinations.append(target)
  with target.open('wb') as f:
   f.write(body[:8]);f.flush();barrier.wait(timeout=5);f.write(body[8:])
 s._download_dataset=download
 with ThreadPoolExecutor(max_workers=2) as pool:
  results=list(pool.map(rt.resolve,[source,source]))
 assert len(set(destinations))==2
 assert {r['source_sha256'] for r in results}=={source['source_sha256']}
 assert all(Path(r['source_path']).read_bytes()==body for r in results)
 assert not list((rt.root/'downloads').glob('*.partial'))


@pytest.mark.parametrize('failure',['transfer','checksum'])
def test_failed_gpx_capture_never_publishes_or_leaves_a_partial_file(tmp_path,failure):
 rt,s,source=runtime(tmp_path);source=dict(source,source_path=None)
 def download(uid,target):
  target.write_bytes(b'incomplete or changed remote bytes')
  if failure=='transfer':raise TimeoutError('interrupted transfer')
 s._download_dataset=download
 with pytest.raises(TimeoutError if failure=='transfer' else ValueError):rt.resolve(source)
 assert not list((rt.root/'downloads').iterdir())


def test_lost_acknowledgement_is_held_then_recovered_without_second_submission(tmp_path,monkeypatch):
 rt,s,source=runtime(tmp_path);s.error=True
 with pytest.raises(RuntimeUnavailable,match='did not acknowledge'):rt.call('inspect',source,tmp_path/'first',dispatch_key='b'*24)
 monkeypatch.setattr(rt,'find_dispatch',lambda key:s.job())
 assert rt.call('inspect',source,tmp_path/'recovered',dispatch_key='b'*24)['galaxy_job_id']=='Galaxy-job'
 assert len(s.submissions)==1


def test_ambiguous_pending_submission_cannot_be_blindly_retried(tmp_path,monkeypatch):
 rt,s,source=runtime(tmp_path);s.error=True
 with pytest.raises(RuntimeUnavailable):rt.call('inspect',source,tmp_path/'first',dispatch_key='c'*24)
 monkeypatch.setattr(rt,'find_dispatch',lambda key:None)
 with pytest.raises(RuntimeUnavailable,match='No duplicate was submitted'):rt.call('inspect',source,tmp_path/'retry',dispatch_key='c'*24)
 assert len(s.submissions)==1


def test_exact_collection_element_is_required_even_when_only_one_wrong_dataset_exists(tmp_path):
 rt,s,source=runtime(tmp_path);s.collection_elements=lambda key:[dict(id='wrong',name='other.gpx')]
 with pytest.raises(ValueError,match='one exact'):rt.dataset_id(dict(collection_id='collection',collection_name='wanted.gpx'))


def test_legacy_gpx_filename_matches_one_suffixless_collection_element(tmp_path):
 rt,s,source=runtime(tmp_path)
 s.collection_elements=lambda key:[dict(id='wanted',name='03_Final_accepted_joint_cell_model'),dict(id='other',name='other')]
 assert rt.dataset_id(dict(collection_id='collection',collection_name='03_Final_accepted_joint_cell_model.gpx'))=='wanted'
 rt._collections.clear()
 s.collection_elements=lambda key:[dict(id='first',name='03_Final_accepted_joint_cell_model'),dict(id='second',name='03_Final_accepted_joint_cell_model')]
 with pytest.raises(ValueError,match='one exact'):
  rt.dataset_id(dict(collection_id='collection',collection_name='03_Final_accepted_joint_cell_model.gpx'))


def test_galaxy_stage_collection_maps_each_verified_intermediate_gpx(tmp_path):
 rt,s,source=runtime(tmp_path)
 import hashlib
 artifacts={'verified_stage-1.gpx':b'checked stage','stage-1.view.json':b'{}'}
 response={'schema':'radar-refinement-worker/v1','action':'run','status':'needs_review','source_sha256':source['source_sha256'],
           'files':{name:hashlib.sha256(value).hexdigest() for name,value in artifacts.items()},
           'stages':[{'id':'stage-1','gpx':'verified_stage-1.gpx','view':'stage-1.view.json'}]}
 with zipfile.ZipFile(s.archive,'w') as z:
  z.writestr('response.json',json.dumps(response))
  for name,value in artifacts.items():z.writestr(name,value)
 s.job=lambda:UtilityActionRecord(uid='utility',tool_id='neutrons_radar_pd_refine_recipe_prototype',name='native',
     galaxy_job_id='Galaxy-job',status=RunStatus.OK,outputs={'result_bundle':'bundle','stage_projects':'stages'})
 s.collection_elements=lambda key:[dict(id='intermediate-data',name='stage-1')]
 result=rt.call('run',source,tmp_path/'stage-result',dispatch_key='d'*24)
 assert result['status']=='needs_review'
 assert result['stage_dataset_ids']=={'stage-1':'intermediate-data'}
 assert 'final_dataset_id' not in result


def test_utility_wrapper_has_no_model_or_secret_inputs_and_publishes_only_verified_projects():
 import xml.etree.ElementTree as ET
 p=Path(__file__).resolve().parents[2]/'galaxy/radar_pd_refine_recipe.xml.in';root=ET.parse(p).getroot()
 inputs={e.attrib['name'] for e in root.findall('inputs/param')}
 assert inputs=={'action','source_gpx','recipe_request','recipe_request_b64','dispatch_key'}
 assert root.find("inputs/param[@name='recipe_request']").attrib['optional']=='true'
 collection=root.find('outputs/collection');assert 'verified_' in ET.tostring(collection,encoding='unicode')
 assert '@IMMUTABLE_BATCH_IMAGE@' in p.read_text()


def test_large_workspace_restores_beyond_generic_json_preview_limit(tmp_path):
 import shutil
 rt,s,source=runtime(tmp_path);s.history_id='history'
 remote=tmp_path/'saved-workspace.gz'
 s.upload_document=lambda path,**kwargs:(shutil.copy2(path,remote) and 'saved')
 s.search_history_datasets=lambda **kwargs:[dict(id='saved',state='ok')]
 s._download_dataset=lambda uid,path:shutil.copy2(remote,path)
 s.load_json_document=lambda uid:pytest.fail('The generic 1 MB preview must not be used for workspace recovery')
 manifest=dict(schema='radar-refinement-workspace/v1',history_id='history',payload='x'*(2*1024*1024))
 rt.save_workspace(manifest)
 assert remote.stat().st_size<10000
 assert rt.recover_workspace()==manifest
