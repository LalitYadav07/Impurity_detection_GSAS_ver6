"""Read-only final-result adapter for original and fixed-endpoint continuations.

Never relabel the original failed owner as successful. The logical experiment
uses its original plan, while all final artifacts belong to the current owner.
No tensor/model library is imported. Reader.read(ref) must return file bytes.
"""
from copy import deepcopy
from datetime import datetime
import hashlib,json,math
from pathlib import PurePosixPath as Path

SCHEMAS={'A':'radar-hierarchical-normalization-trial/v1','B':'radar-hierarchical-normalization-trial/v1',
         'aux':'radar-mode-auxiliary-trial/v1','periodic':'radar-periodic-mode-support-trial/v1'}

def require(ok,message):
    if not ok:raise ValueError(message)

def reference(value):
    require(type(value)is dict and set(value)=={'path','bytes','sha256'},'Exact artifact reference required')
    p=Path(value['path'])
    require(not p.is_absolute()and '..'not in p.parts and len(p.parts)>0,'Confined relative path required')
    require(type(value['bytes'])is int and value['bytes']>0 and type(value['sha256'])is str and len(value['sha256'])==64 and all(c in '0123456789abcdef'for c in value['sha256']),'Artifact size/hash required')
    return value

def read(reader,ref):
    reference(ref);b=reader.read(ref)
    require(type(b)is bytes and len(b)==ref['bytes']and hashlib.sha256(b).hexdigest()==ref['sha256'],'Artifact bytes differ')
    return b

def document(reader,ref):
    return json.loads(read(reader,ref),parse_constant=lambda x:(_ for _ in()).throw(ValueError('Nonfinite JSON')))

def owner(reader,refs,*,success):
    require(type(refs)is dict and set(refs)=={'plan','intent','completion','result'},'Complete owner4 required')
    d={k:document(reader,v)for k,v in refs.items()};i,c,r=d['intent'],d['completion'],d['result']
    require(all(c.get(k)==i.get(k)and i.get(k)is not None for k in ('task_id','token','spec_sha256')),'Owner identities differ')
    require(i.get('spec_sha256')==hashlib.sha256(json.dumps(i['spec'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest(),'Task specification digest differs')
    command=i['spec']['command']
    require(command.count('--plan-sha256')==1 and command[command.index('--plan-sha256')+1]==refs['plan']['sha256'],'Owned command does not bind the plan')
    attempt=Path('runs/attempts')/i['task_id']/i['token']
    require(Path(refs['intent']['path'])==attempt/'intent.json'and Path(refs['completion']['path'])==attempt/'completion.json'and Path(refs['result']['path']).is_relative_to(attempt),'Owner is outside its exact attempt')
    result_path=str(Path(refs['completion']['path']).parent/Path(c.get('scientific_result',{}).get('path','')))
    require(result_path==refs['result']['path']and all(c['scientific_result'].get(k)==refs['result'][k]for k in ('bytes','sha256')),'Owner result publication differs')
    require(r.get('plan_sha256')==refs['plan']['sha256'],'Result plan differs')
    require(c.get('scientific_success')is success and r.get('scientific_success')is success and c.get('execution_status')==('succeeded'if success else'failed')and c.get('exit_code')==(0 if success else 1),'Wrong terminal owner status')
    require(c.get('interrupted')is False and c.get('lingering_processes')==[]and c.get('error')is None and c.get('result_error')is None,'Owner is interrupted or incomplete')
    return d

def _seconds(value):
    require(type(value)in(int,float)and math.isfinite(value)and value>=0,'Finite nonnegative service time required');return float(value)

def times(first,last,services):
    a=datetime.fromisoformat(first['started_utc']);b=datetime.fromisoformat(last['completed_utc'])
    require(a.tzinfo is not None and b.tzinfo is not None and b>=a,'Ordered timezone-aware attempt interval required')
    return dict(summed_owned_attempt_service_seconds=sum(_seconds(x['monotonic_seconds'])for x in services),
                wall_interval_seconds=(b-a).total_seconds(),wall_interval_includes_gaps=True,
                service_source='Sum completion.monotonic_seconds; not model-kernel time')

def _endpoint(lane,p,r,expected):
    require(lane in SCHEMAS and p.get('schema')==r.get('schema')==SCHEMAS[lane],'Experiment schema differs')
    require(p.get('epochs')==r.get('epochs')==60 and p.get('optimizer_updates')==r.get('optimizer_updates')==10560,'Fixed10560 endpoint required')
    require(p.get('seed')==2026112801 and p.get('batch_size')==64 and r.get('checkpoint_selection')=='fixed-final-epoch-60','Experiment schedule/selection differs')
    require(r.get('plan_sha256')==expected['sha256']and p.get('dataset')==r.get('dataset'),'Logical experiment data/plan differs')
    require(p.get('validation_used_for_selection')is False and r.get('validation_used_for_selection')is False,'Validation selection forbidden')
    require(all(x.get(k)==0 for x in(p,r)for k in('native_calls','external_TEST_forwards')),'Native/TEST work forbidden')
    if lane in ('A','B'):
        require(p.get('phase')==r.get('phase')=='fit'and p.get('arm')==r.get('arm')==('train_affine'if lane=='A'else'shared_asinh'),'Normalization arm differs')
    else:
        require(p.get('comparator_arm')==r.get('comparator_arm')=='train_affine'and p.get('lambda')==r.get('auxiliary_weight')==1. and r.get('mode_outputs')==76 and r.get('mode_prediction_units')=='asinh(E/TRAIN_scale)','Auxiliary contract differs')
    if lane=='periodic':
        require(p.get('periodic_zero_weight')==r.get('periodic_zero_weight')==1. and r.get('objective_strength_changed')is True and r.get('raw_negative_mode_predictions_preserved')is True and r.get('mode_outputs_are_absence_probabilities')is False and r.get('initial_qualification')==p.get('initial_qualification')and r.get('evaluation_contract')==p.get('evaluation_contract'),'Periodic support contract differs')

def checkpoint_references(reader,entry,current_owner):
    base=Path(current_owner['result']['path']).parent;cp=entry['final_checkpoint']
    require(set(cp)=={'marker','state'},'Final checkpoint references required')
    require(cp['marker']['path']==str(base/'checkpoint-10560/COMPLETE.json')and cp['state']['path']==str(base/'checkpoint-10560/state.pt'),'Final checkpoint outside current owner')
    marker=document(reader,cp['marker']);read(reader,cp['state'])
    require(marker.get('completed_updates')==10560 and marker.get('specification_sha256')==entry['expected_original_plan']['sha256']and marker.get('torch_version')=='2.5.1'and marker.get('device')=='cpu','Final checkpoint specification differs')
    require(marker.get('state_bytes')==cp['state']['bytes']and marker.get('state_sha256')==cp['state']['sha256'],'Final checkpoint payload differs')
    return cp


def _checkpoint(reader,entry,current_owner,p,r,lane):
    cp=checkpoint_references(reader,entry,current_owner)
    sem=owner(reader,entry['checkpoint_semantics_owner'],success=True)['result']
    require(sem.get('schema')=='radar-fixed-endpoint-checkpoint-semantics/v1'and all(sem.get(k)==0 for k in('model_constructions','optimizer_constructions','model_forwards','optimizer_steps')),'Read-only semantic proof required')
    proof=sem['proofs'][lane]
    require(proof.get('schema')=='radar-readonly-final-checkpoint-semantics/v1'and proof.get('passed')is True and proof.get('owner')==current_owner and proof.get('experiment_sha256')==entry['expected_original_plan']['sha256']and proof.get('completed_updates')==10560 and proof.get('preparation')==p['preparation'],'Semantic proof belongs to different endpoint')
    require(proof.get('checkpoint_marker')==cp['marker']and proof.get('checkpoint_state')==cp['state']and proof.get('final_weights')==r['final_weights']and proof.get('all_state_finite')is True and proof.get('final_weights_bitwise_equal')is True,'Semantic payload/weight proof differs')
    names=proof['parameter_names'];states=proof['optimizer_states'];count=70 if lane in('A','B')else 72
    require(len(proof['model_tensors'])==count and set(names)==set(proof['model_tensors'])and len(names)==len(set(names))==len(states)==count and [x['parameter_name']for x in states]==names and all(type(x['step'])is int and x['step']==10560 for x in states),'Complete final model/Adam semantics required')
    mapping={k:p['controller_files'][k]for k in('TRAIN.py','AUX.py','CHECKPOINT.py')if k in p['controller_files']}
    require(proof.get('mapping_sources')==mapping,'Semantic original source mapping differs')
    return dict(references=cp,semantics_owner=entry['checkpoint_semantics_owner'])

def inspect_endpoint(reader,entry,*,lane):
    """Authenticate endpoint metadata for a proof producer; never read predictions.

    This is not report admission: checkpoint_semantics_verified stays False.
    load_endpoint additionally requires the independent semantic proof.
    """
    require(lane in SCHEMAS,'Explicit experiment lane required');reference(entry['expected_original_plan'])
    current=entry['owner'];outer=owner(reader,current,success=True);p,r=outer['plan'],outer['result'];continuation=r.get('schema')=='radar-fixed-endpoint-continuation/v3'
    provenance=dict(kind='original',current_owner=current,original_owner=current)
    if continuation:
        require(lane in('A','B','aux')and current['plan']==entry.get('expected_continuation_plan'),'Predeclared continuation owner required')
        require(p.get('schema')=='radar-fixed-endpoint-continuation/v3'and p.get('phase')=='fit'and p.get('lane')==r.get('lane')==lane and p.get('endpoint_updates')==r.get('requested_endpoint')==r.get('completed_updates')==10560,'Continuation endpoint differs')
        require((p.get('cpus'),p.get('gpus'),p.get('memory_gib'))==(8,0,8)and p.get('native_calls')==r.get('native_calls')==0 and p.get('external_TEST_forwards')==r.get('external_TEST_forwards')==0,'Continuation resource/data scope differs')
        original=p['original_owner'];require(original==r.get('original_owner')and original['plan']==entry['expected_original_plan']and r.get('original_failed_owner_preserved')is True,'Original failed owner chain differs')
        old=owner(reader,original,success=False);op,ore=old['plan'],old['result']
        grant=old['intent'].get('allocation')
        require(type(grant)is dict and grant==outer['intent'].get('allocation')and len(grant.get('cpu_ids',[]))==8 and len(set(grant['cpu_ids']))==8 and grant.get('gpu_uuids')==[],'Continuation CPU grant differs from original')
        require(all(x['intent']['spec'].get('cpus')==8 and x['intent']['spec'].get('gpus')==0 for x in(old,outer)),'Original/continuation task CPU settings differ')
        require(_seconds(old['completion']['monotonic_seconds'])>=21580 and ore.get('schema')==SCHEMAS[lane],'Original deadline/source schema differs')
        require(ore.get('error')==('Fixed fit time budget exceeded'if lane=='aux'else'Trial time budget exceeded'),'Only internal deadline continuation accepted')
        require(r.get('checkpoint')==p['checkpoint'],'Restore anchor changed');marker=document(reader,p['checkpoint']['marker']);read(reader,p['checkpoint']['state'])
        anchor=marker['completed_updates'];prior=ore['optimizer_updates'];flag=ore['optimizer_step_interrupted']
        require(type(anchor)is type(prior)is int and 0<anchor<=prior<10560 and anchor%128==0 and type(flag)is bool,'Periodic anchor/counter required')
        require(marker.get('specification_sha256')==original['plan']['sha256']and marker.get('state_sha256')==p['checkpoint']['state']['sha256']and marker.get('state_bytes')==p['checkpoint']['state']['bytes'],'Anchor payload differs')
        require(p['checkpoint']['marker']['path']==p['checkpoint']['directory']+'/COMPLETE.json'and p['checkpoint']['state']['path']==p['checkpoint']['directory']+'/state.pt'and p['checkpoint']['directory']==str(Path(original['result']['path']).parent/('checkpoint-'+str(anchor))),'Periodic-only original-owner checkpoint location required')
        gap=prior-anchor;require(p.get('approved_replay_gap')==r.get('replayed_reported_updates')==gap,'Replay gap differs')
        policy=p.get('rollback_policy');maximum=int(flag)
        if flag:
            require(type(policy)is dict and policy.get('approved')is True and policy.get('discard_all_post_anchor_state')is True and policy.get('discard_emergency_state')is True and policy.get('anchor_updates')==anchor and policy.get('prior_reported_updates')==prior and policy.get('replayed_reported_gap')==gap and policy.get('maximum_unreported_or_partial_optimizer_calls')==1,'Explicit partial-step rollback required')
        rollback=r.get('rollback',{});require(rollback.get('uncounted_optimizer_calls')==[0,maximum]and rollback.get('policy')==policy,'Discarded-call interval differs')
        expected=dict(fixed_endpoint_updates=10560,committed_trajectory_updates=10560,prior_reported_updates=prior,anchor_updates=anchor,replayed_reported_gap=gap,suffix_reported_updates=10560-anchor,prior_uncounted_optimizer_calls=[0,maximum],suffix_uncounted_optimizer_calls=[0,0],total_reported_physical_optimizer_calls=10560+gap,total_physical_optimizer_call_interval=[10560+gap,10560+gap+maximum],physical_work_may_exceed_fixed_endpoint=gap+maximum>0)
        require(r.get('accounting')==expected,'Physical replay accounting differs')
        restored=r.get('restored',[]);require(len(restored)==1 and restored[0].get('completed_updates')==anchor and restored[0].get('original_specification')==original['plan']['sha256']and restored[0].get('schedule_sha256')==p['schedule']['sha256'],'Restored schedule/anchor differs')
        require(r.get('source_transform')==p.get('source_transform')and r['source_transform'].get('original_sha256')==p['original_source']['sha256']and r['source_transform'].get('training_body_unchanged')is True and r['source_transform'].get('math_calls_unchanged')is True,'Original mathematics changed')
        read(reader,p['original_source']);require(op['controller_files']['TRAIN.py']==p['original_source']['sha256'],'Original source not plan-bound')
        read(reader,p['schedule'])
        semantic=r['original_result'];require(semantic.get('scientific_success')is True,'Inner fixed endpoint failed')
        provenance=dict(kind='continuation',current_owner=current,original_owner=original,restore_checkpoint=p['checkpoint'],accounting=expected,source_transform=r['source_transform'],time=times(old['completion'],outer['completion'],[old['completion'],outer['completion']]))
        p,r=op,semantic
    else:
        require(current['plan']==entry['expected_original_plan'],'Predeclared original endpoint required')
        provenance['time']=times(outer['completion'],outer['completion'],[outer['completion']])
        provenance['accounting']=dict(fixed_endpoint_updates=10560,committed_trajectory_updates=10560,
            replayed_reported_gap=0,total_reported_physical_optimizer_calls=10560,
            total_physical_optimizer_call_interval=[10560,10560],physical_work_may_exceed_fixed_endpoint=False)
    _endpoint(lane,p,r,entry['expected_original_plan'])
    base=Path(current['result']['path']).parent
    require(r.get('latest_checkpoint')==str(base/'checkpoint-10560'),'Final checkpoint not current-owned')
    for field,name in [('predictions','predictions.npz'),('final_weights','final-epoch-60.npz')]:
        require(r[field]['path']==str(base/name),'Final artifact not current-owned');reference(r[field])
        if field=='final_weights':read(reader,r[field])
    checkpoint=dict(references=checkpoint_references(reader,entry,current))
    return dict(lane=lane,plan=deepcopy(p),result=deepcopy(r),owner=current,provenance=provenance,checkpoint=checkpoint,checkpoint_semantics_verified=False)


def load_endpoint(reader,entry,*,lane):
    """Report admission includes current-owner semantic proof and predictions."""
    item=inspect_endpoint(reader,entry,lane=lane)
    item['checkpoint']=_checkpoint(reader,entry,item['owner'],item['plan'],item['result'],lane)
    read(reader,item['result']['predictions'])
    item['checkpoint_semantics_verified']=True
    return item

def common_contract(loaded):
    require(set(loaded)==set(SCHEMAS),'All four fixed experiments required')
    p={k:v['plan']for k,v in loaded.items()}
    require({k:v for k,v in p['A'].items()if k!='arm'}=={k:v for k,v in p['B'].items()if k!='arm'},'A/B differ beyond declared input normalization')
    require(all(p[k]['dataset']==p['A']['dataset']and p[k]['q_edges']==p['A']['q_edges']for k in p),'Common data/Q authority differs')
    require(p['aux']['common_preparation']==p['periodic']['common_preparation']==p['A']['preparation']and p['aux']['comparator_plan']==loaded['A']['provenance']['original_owner']['plan'],'Original initialization/comparator changed')
    shared=('preparation','support_owner','common_preparation','q_edges','comparator_arm','lambda','epochs','optimizer_updates','batch_size','seed',
            'head_seed','learning_rate','weight_decay','gradient_norm_limit')
    require(all(p['aux'][k]==p['periodic'][k]for k in shared),'Auxiliary/periodic shared contract differs')
    require(all(p['aux']['controller_files'][k]==p['periodic']['controller_files'][k]for k in('AUX.py','MODEL.py','INPUT.py','LOSS.py','CHECKPOINT.py','BASE.py')),'Auxiliary shared source differs')
    return dict(endpoint=10560,epochs=60,external_TEST=0,periodic_objective_strength_changed=True,labels_only_causal_claim=False)
