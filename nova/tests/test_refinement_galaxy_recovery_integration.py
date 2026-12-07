"""Selected-scan recovery through the real Galaxy refinement transport."""
import json
from pathlib import Path
import shutil
import zipfile

from radar_pd_nova.models import RunStatus, UtilityActionRecord
from radar_pd_nova.refinement_runtime import GalaxyRefinementRuntime
from radar_pd_nova.refinement_sources import RefinementScope, file_sha
from radar_pd_nova.refinement_workspace import RefinementWorkspace
from test_refinement_integration import Runtime, plan, source


def test_selected_scan_recovers_one_galaxy_job_after_lost_ack_timeout_and_bad_bundle(tmp_path):
    class Service:
        def __init__(self):
            self.submissions=[];self.requests=[];self.refreshes=0;self.downloads=0
            self.history_id='history'
        def upload_json_document(self, value, **kwargs):
            self.requests.append(value);return 'request-data'
        def submit_utility(self, **kwargs):
            self.submissions.append(kwargs)
            raise TimeoutError('acknowledgement lost after Galaxy accepted the job')
        def job(self):
            return UtilityActionRecord(uid='utility',tool_id='neutrons_radar_pd_refine_recipe_prototype',
                name='native',galaxy_job_id='one-job',status=RunStatus.RUNNING,
                outputs={'result_bundle':'bundle'})
        def refresh_utility(self, job):
            self.refreshes+=1
            if self.refreshes==1:raise TimeoutError('temporary status observation failure')
            job.status=RunStatus.OK
        def _download_dataset(self, uid, target):
            assert uid=='bundle'
            self.downloads+=1
            shutil.copy2(bad_bundle if self.downloads==1 else good_bundle,target)

    class Transport(GalaxyRefinementRuntime):
        def __init__(self, root, service):
            super().__init__(root,service,poll_seconds=0)
            self.fixture=Runtime();self.backups=[]
        def call(self, action, source, directory, **kwargs):
            if action in {'inspect','preview'}:
                return self.fixture.call(action,source,directory,**kwargs)
            return super().call(action,source,directory,**kwargs)
        def find_dispatch(self, key):
            assert len(self.service.submissions)==1
            assert self.service.submissions[0]['inputs']['dispatch_key']==key
            return self.service.job()
        def save_workspace(self, document):
            self.backups.append(json.loads(json.dumps(document)))

    service=Service();transport=Transport(tmp_path/'transport',service)
    workspace=RefinementWorkspace(tmp_path/'workspace',history_id='history',runtime=transport,
        planner=lambda request,ctx,previous=None:dict(plan=plan(ctx),calls=[dict(label='test planner')]))
    inputs=[]
    for number in ('1','2','3'):
        path=tmp_path/('input-'+number+'.gpx');path.write_bytes(('artificial '+number).encode())
        inputs.append(dict(source(number,checksum=file_sha(path)),source_path=str(path),dataset_id='data-'+number))
    workspace.observe(inputs)
    draft=workspace.prepare('exp','1','background')
    scope=RefinementScope('exp','scans',scans=('source:2',))
    _,token=workspace.selection(scope)
    recipe=workspace.approve('exp',draft['generation'],scope,existing=True,future=False,
                             selection_token=token,approver='test')
    queued=workspace.start(recipe['id'],token)
    assert [job['source']['id'] for job in queued]==['2']
    key=queued[0]['id']

    assets={'verified.gpx':b'verified artificial result','baseline.view.json':b'{}',
            'final.view.json':b'{}','execution.json':b'{}','stage.view.json':b'{}'}
    files={}
    for name,body in assets.items():
        path=tmp_path/name;path.write_bytes(body);files[name]=file_sha(path)
    response=dict(schema='radar-refinement-worker/v1',action='run',status='completed',
        source_sha256=inputs[1]['source_sha256'],files=files,final_gpx='verified.gpx',
        output_sha256=files['verified.gpx'],baseline_view='baseline.view.json',
        final_view='final.view.json',execution='execution.json',
        stages=[dict(id='bg',gpx='verified.gpx',view='stage.view.json')])
    good_bundle=tmp_path/'good.zip';bad_bundle=tmp_path/'bad.zip'
    for archive,bad in ((good_bundle,False),(bad_bundle,True)):
        with zipfile.ZipFile(archive,'w') as z:
            z.writestr('response.json',json.dumps(response))
            for name,body in assets.items():
                z.writestr(name,b'changed output' if bad and name=='verified.gpx' else body)

    first=workspace.run_next()
    assert first['status']=='interrupted' and not first.get('remote_action')
    assert 'did not acknowledge' in first['message']
    restored=RefinementWorkspace(workspace.root,history_id='history',runtime=transport)
    restored.retry(key)
    second=restored.run_next()
    assert second['status']=='interrupted' and second['remote_action']['galaxy_job_id']=='one-job'
    assert 'Could not check Galaxy refinement job one-job' in second['message']
    assert 'reconnect to the existing job' in second['message']
    restored=RefinementWorkspace(workspace.root,history_id='history',runtime=transport)
    restored.retry(key)
    third=restored.run_next()
    assert third['status']=='interrupted' and 'changed or is missing' in third['message']
    assert 'Retry recovery of the existing Galaxy output' in third['message']
    assert not third.get('result')
    restored=RefinementWorkspace(workspace.root,history_id='history',runtime=transport)
    restored.retry(key)
    finished=restored.run_next()
    assert finished['status']=='completed',finished['message']
    assert finished['remote_action']['galaxy_job_id']=='one-job'
    (Path(finished['result']['directory'])/'verified.gpx').unlink()
    recovered=restored.recover_job_artifacts(key)
    assert file_sha(Path(recovered['directory'])/'verified.gpx')==files['verified.gpx']
    assert len(service.submissions)==len(service.requests)==1
    assert service.submissions[0]['inputs']['source_gpx']=={'dataset_id':'data-2'}
    assert len(restored.state['jobs'])==1 and restored.state['jobs'][key]['artifact_recoveries']==1
