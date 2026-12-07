"""Credential-free native worker shared by local NOVA and Galaxy transports."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import traceback
import zipfile

from .execution import write_json, run_plan
from .snapshot import snapshot
from .artifacts import write_project_view
from .fit_domain import histogram_domain_schema, fit_domain_digest


def trend_view(view):
    """Small persistent trend data; raw curves remain in the artifact bundle."""
    histograms=[]
    for h in view['histograms']:
        histograms.append(dict(key=h.get('key'),name=h['name'],rwp=h.get('rwp'),
            fit_domain_schema=histogram_domain_schema(h),fit_domain_sha256=fit_domain_digest(h),
            fit_statistics=h.get('fit_statistics',{})))
    return dict(histograms=histograms,parameters=view.get('parameters',[]))


def work(action, source, directory, *, plan=None, approval=None, expected_source_sha256=None):
    directory=Path(directory).resolve(); directory.mkdir(parents=True,exist_ok=True)
    # A retry needs a fresh attempt directory. Old receipts/checkpoints must
    # never be interpreted as products of the newly requested action.
    previous=[p for p in directory.iterdir() if p.name in {'response.json','baseline.view.json','model_edit.json','editing.gpx'}
              or p.name.startswith(('polished','verified_','stopped','preview.gpx'))]
    if previous:
        raise ValueError('This worker directory already contains scientific outputs; use a fresh attempt directory.')
    source=Path(source).resolve(); before=None
    response=dict(schema='radar-refinement-worker/v1',action=action,source_sha256=None,status='running')
    try:
        try:before=hashlib.sha256(source.read_bytes()).hexdigest()
        except OSError as exc:
            raise ValueError('The selected source GPX could not be read. Check that the original result is available, then refresh its published checkpoint.') from exc
        response['source_sha256']=before
        if expected_source_sha256 and before!=expected_source_sha256:raise ValueError('The supplied dataset is not the approved source GPX revision')
        if action=='prepare':
            from .battery.transport import prepare_packet
            prepared=prepare_packet(source,directory,plan)
            model=directory/'model/prepared.gpx'
            shutil.copy2(model,directory/'verified_model.gpx')
            view=write_project_view(model,directory/'baseline.view.json')
            response.update(status='model_prepared',context=json.loads((directory/'model/context.json').read_text()),
                preparation=prepared,final_gpx='verified_model.gpx',output_sha256=prepared['project_sha256'],
                view='baseline.view.json',implementation_sha256=plan['implementation_sha256'])
        elif action=='inspect':
            response['context']=snapshot(source)
            write_project_view(source,directory/'baseline.view.json')
            response['view']='baseline.view.json';response['status']='inspected'
        elif action=='edit':
            from .model_edits import edit_model
            context,receipt=edit_model(source,directory/'verified_model.gpx',plan)
            write_project_view(directory/'verified_model.gpx',directory/'baseline.view.json')
            response.update(status='model_edited',context=context,model_edit=receipt,
                final_gpx='verified_model.gpx',output_sha256=receipt['output_sha256'],view='baseline.view.json')
        elif action=='preview':
            response['preview']=run_plan(source,directory/'preview.gpx',plan,preview=True)
            response['status']='preview_passed'
        elif action=='run':
            from .compiler import compile_script
            script=directory/'refine.py';code=compile_script(plan,approval,script)
            # Execute the compiled wrapper, not a separate direct-engine path.
            import sys
            previous=sys.argv
            try:
                sys.argv=[str(script),'--source-gpx',str(source),'--output-gpx',str(directory/'polished.gpx')]
                exec(compile(code,str(script),'exec'),{'__name__':'__main__'})
            finally:sys.argv=previous
            receipt=json.loads((directory/'polished.execution.json').read_text())
            if receipt['status']!='completed_needs_scientific_review':
                raise ValueError('The worker did not complete every approved stage')
            write_project_view(source,directory/'baseline.view.json')
            stages=[]; last_refined={}
            completed_ids={row['id'] for row in receipt['stages'] if row.get('status')=='completed'}
            for stage in plan['stages']:
                if stage['id'] not in completed_ids:
                    continue
                project=directory/('polished_'+stage['id']+'.gpx')
                target=directory/('verified_'+stage['id']+'.gpx')
                view=directory/(stage['id']+'.view.json');stage_view=write_project_view(project,view)
                for parameter in stage_view.get('parameters',[]):
                    if parameter['status']=='refined':last_refined[parameter['key']]={**parameter,'refined_stage':stage['id']}
                shutil.copy2(project,target)
                stages.append(dict(id=stage['id'],title=stage['title'],gpx=target.name,view=view.name))
            final_view=write_project_view(directory/'polished.gpx',directory/'final.view.json')
            for parameter in final_view.get('parameters',[]):
                prior=last_refined.get(parameter['key'])
                if prior and abs(parameter['value']-prior['value'])<=1e-10*max(1,abs(parameter['value'])):
                    parameter.update(sigma=prior.get('sigma'),refined_stage=prior['refined_stage'],status='refined' if parameter['status']=='refined' else 'refined_in_prior_stage')
            write_json(directory/'final.view.json',final_view)
            trends=dict(baseline=trend_view(json.loads((directory/'baseline.view.json').read_text())),final=trend_view(final_view))
            shutil.copy2(directory/'polished.gpx',directory/'verified_final.gpx')
            response.update(status='completed',execution='polished.execution.json',baseline_view='baseline.view.json',
                final_view='final.view.json',final_gpx='verified_final.gpx',stages=stages,
                output_sha256=hashlib.sha256((directory/'verified_final.gpx').read_bytes()).hexdigest())
            response['stage_outcomes']=receipt['stages']
            response['rejected_stages']=receipt.get('rejected_stages',[])
            response['trend_views']=trends
        else:raise ValueError('Unknown refinement worker action')
    except Exception as exc:
        response.update(status='needs_review' if isinstance(exc,ValueError) and action=='run' else 'failed',
                        error=str(exc),error_type=type(exc).__name__)
        (directory/'failure.log').write_text(traceback.format_exc())
        for key in ['final_gpx','final_view','output_sha256','trend_views','context','model_edit','view']:
            response.pop(key,None)
        # An export can fail after refinement or a model edit has succeeded.
        # Galaxy discovers files by prefix, so withdraw them before rebuilding
        # only the stage outputs with complete, readable exports below.
        for path in directory.glob('verified_*.gpx'):
            path.replace(path.with_name('unpublished_'+path.name))
        # A partially refined project is retained as evidence, never published as a final result.
        partial=directory/'polished.gpx'
        if partial.exists():partial.replace(directory/'stopped.gpx')
        receipt=directory/('preview.execution.json' if action=='preview' else 'polished.execution.json')
        if receipt.exists():
            response['execution']=receipt.name
            try:
                saved=json.loads(receipt.read_text())
                if not isinstance(saved,dict) or not isinstance(saved.get('stages',[]),list):raise ValueError('Invalid stage list')
            except (OSError,UnicodeError,ValueError):
                saved={}
                response.setdefault('artifact_errors',[]).append(dict(stage=None,error='The saved stage receipt could not be read; no stage outputs were promoted.'))
            stages=[]
            response['stage_outcomes']=saved.get('stages',[])
            response['rejected_stages']=saved.get('rejected_stages',[])
            problem=next((row for row in reversed(response['stage_outcomes'])
                          if row.get('status') in {'failed','rejected','skipped','needs_review'}),None)
            response['diagnostic']={
                'schema':'radar-diagnostic/v1', 'code':'refinement_stage_failed',
                'severity':'error', 'operation':action,
                'stage_id':problem.get('id') if problem else None,
                'field':None, 'source':{'source_sha256':before},
                'outcome':('rejected_rolled_back' if problem and problem.get('rollback')=='previous_checkpoint_restored' else 'failed'),
                'actions':[], 'detail_ref':None}
            for stage in saved.get('stages',[]):
                project=directory/('polished_'+stage['id']+'.gpx')
                if stage.get('status')!='completed' or not project.exists():continue
                target=directory/('verified_'+stage['id']+'.gpx')
                view=directory/(stage['id']+'.view.json')
                try:
                    write_project_view(project,view)
                    shutil.copy2(project,target)
                    stages.append(dict(id=stage['id'],title=stage['title'],gpx=target.name,view=view.name))
                except Exception as export_error:
                    response.setdefault('artifact_errors',[]).append(dict(stage=stage['id'],error=str(export_error)))
            response['stages']=stages
        if action != 'prepare':
            try:
                write_project_view(source,directory/'baseline.view.json');response['baseline_view']='baseline.view.json'
            except Exception:pass
    try:after=hashlib.sha256(source.read_bytes()).hexdigest() if before is not None else None
    except OSError:after=None
    if before is not None and after!=before:
        response.update(status='failed',error='The original RADAR-PD GPX changed during processing')
        for path in directory.glob('verified_*.gpx'):path.replace(path.with_name('untrusted_'+path.name))
        response['stages']=[]
        for key in ['final_gpx','final_view','output_sha256','baseline_view','trend_views']:response.pop(key,None)
    response['files']={p.relative_to(directory).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.rglob('*')
        if p.is_file() and (action=='prepare' or p.suffix in {'.json','.py'} or p.name.startswith('verified_')) and p.name!='response.json'}
    write_json(directory/'response.json',response)
    return response


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','inspect','edit','preview','run']);p.add_argument('source');p.add_argument('directory');p.add_argument('--plan');p.add_argument('--approval');p.add_argument('--archive');args=p.parse_args()
    load=lambda value:json.loads(Path(value).read_text()) if value else None
    response=work(args.action,args.source,args.directory,plan=load(args.plan),approval=load(args.approval))
    if args.archive:
        dest=Path(args.archive).resolve();root=Path(args.directory).resolve()
        with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
            for path in sorted(root.rglob('*')):
                if path.is_file() and path.resolve()!=dest:z.write(path,path.relative_to(root).as_posix())
    print(json.dumps({k:response[k] for k in ['action','status','error'] if k in response}))


if __name__=='__main__':main()
