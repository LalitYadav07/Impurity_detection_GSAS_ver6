from copy import deepcopy
import hashlib,json
import pytest
from benchmarks.structural_campaign import continued_fit_results as C

class Reader:
    def __init__(self):self.files={}
    def add(self,path,value):
        b=value if isinstance(value,bytes)else json.dumps(value,sort_keys=True).encode()
        self.files[path]=b;return dict(path=path,bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
    def read(self,ref):return self.files[ref['path']]
    def own(self,base,p,r,success=True,start='2026-11-29T07:00:00+00:00',end='2026-11-29T08:00:00+00:00',seconds=3600):
        base=base if base.startswith('runs/attempts/')else 'runs/attempts/'+base+'/token'
        pr=self.add(base+'/plan.json',p);r=deepcopy(r);r['plan_sha256']=pr['sha256'];rr=self.add(base+'/result.json',r)
        spec=dict(command=['worker','--plan-sha256',pr['sha256']],cpus=8,gpus=0)
        common=dict(task_id=base.split('/')[2],token='token',spec=spec,spec_sha256=hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest())
        ir=self.add(base+'/intent.json',dict(common,allocation=dict(cpu_ids=list(range(8)),gpu_uuids=[])));cr=self.add(base+'/completion.json',dict(common,scientific_success=success,execution_status='succeeded'if success else'failed',exit_code=0 if success else 1,interrupted=False,lingering_processes=[],error=None,result_error=None,scientific_result=dict(path='result.json',bytes=rr['bytes'],sha256=rr['sha256']),started_utc=start,completed_utc=end,monotonic_seconds=seconds))
        return dict(plan=pr,intent=ir,completion=cr,result=rr)

def fixture(lane='A',continued=False,*,updates=10560,escape=False,wrong_accounting=False,original_success=False):
    rd=Reader();dataset=rd.add('dataset.json',{});source=rd.add('TRAIN.py',b'source');sch=rd.add('schedule.npy',b'schedule')
    p=dict(schema=C.SCHEMAS[lane],epochs=60,optimizer_updates=10560,seed=2026112801,batch_size=64,dataset=dataset,validation_used_for_selection=False,native_calls=0,external_TEST_forwards=0,controller_files={'TRAIN.py':source['sha256'],'CHECKPOINT.py':'c'*64},preparation=dataset)
    if lane in('A','B'):p.update(phase='fit',arm='train_affine'if lane=='A'else'shared_asinh')
    else:p.update(comparator_arm='train_affine',**{'lambda':1.});p['controller_files']['AUX.py']='d'*64
    if lane=='periodic':p['periodic_zero_weight']=1.
    original_owner=None
    if continued:
        original_owner=rd.own('old',p,dict(schema=p['schema'],scientific_success=original_success,error='Trial time budget exceeded',optimizer_updates=9077,optimizer_step_interrupted=False),success=original_success,start='2026-11-29T00:00:00+00:00',end='2026-11-29T06:00:00+00:00',seconds=21594)
        expected=original_owner['plan']
    else:expected=rd.add('runs/attempts/fit/token/plan.json',p)
    base='runs/attempts/'+('new'if continued else'fit')+'/token';artifactbase='runs/attempts/old/token'if escape else base
    weights=rd.add(artifactbase+'/final-epoch-60.npz',b'weights');pred=rd.add(artifactbase+'/predictions.npz',b'predictions')
    result=dict(schema=p['schema'],scientific_success=True,epochs=60,optimizer_updates=updates,dataset=dataset,validation_used_for_selection=False,native_calls=0,external_TEST_forwards=0,checkpoint_selection='fixed-final-epoch-60',latest_checkpoint=artifactbase+'/checkpoint-10560',predictions=pred,final_weights=weights,plan_sha256=expected['sha256'])
    if lane in('A','B'):result.update(phase='fit',arm=p['arm'])
    else:result.update(comparator_arm='train_affine',auxiliary_weight=1.,mode_outputs=76,mode_prediction_units='asinh(E/TRAIN_scale)')
    if lane=='periodic':result.update(periodic_zero_weight=1.,objective_strength_changed=True,raw_negative_mode_predictions_preserved=True,mode_outputs_are_absence_probabilities=False)
    if continued:
        state=rd.add('runs/attempts/old/token/checkpoint-8960/state.pt',b'anchor');marker=rd.add('runs/attempts/old/token/checkpoint-8960/COMPLETE.json',dict(completed_updates=8960,specification_sha256=expected['sha256'],state_sha256=state['sha256'],state_bytes=state['bytes']))
        cp=dict(directory='runs/attempts/old/token/checkpoint-8960',marker=marker,state=state);transform=dict(original_sha256=source['sha256'],training_body_unchanged=True,math_calls_unchanged=True)
        op=dict(schema='radar-fixed-endpoint-continuation/v3',phase='fit',lane=lane,endpoint_updates=10560,cpus=8,gpus=0,memory_gib=8,native_calls=0,external_TEST_forwards=0,original_owner=original_owner,checkpoint=cp,approved_replay_gap=117,rollback_policy=None,source_transform=transform,original_source=source,schedule=sch)
        accounting=dict(fixed_endpoint_updates=10560,committed_trajectory_updates=10560,prior_reported_updates=9077,anchor_updates=8960,replayed_reported_gap=117,suffix_reported_updates=1600,prior_uncounted_optimizer_calls=[0,0],suffix_uncounted_optimizer_calls=[0,0],total_reported_physical_optimizer_calls=10677,total_physical_optimizer_call_interval=[10677,10677],physical_work_may_exceed_fixed_endpoint=True)
        if wrong_accounting:accounting['total_reported_physical_optimizer_calls']=10560
        rr=dict(schema='radar-fixed-endpoint-continuation/v3',scientific_success=True,lane=lane,requested_endpoint=10560,completed_updates=10560,native_calls=0,external_TEST_forwards=0,original_owner=original_owner,original_failed_owner_preserved=True,checkpoint=cp,replayed_reported_updates=117,rollback=dict(uncounted_optimizer_calls=[0,0],policy=None),accounting=accounting,restored=[dict(completed_updates=8960,original_specification=expected['sha256'],schedule_sha256=sch['sha256'])],source_transform=transform,original_result=result)
        own=rd.own(base,op,rr);entry=dict(owner=own,expected_original_plan=expected,expected_continuation_plan=own['plan'])
    else:
        own=rd.own(base,p,result);assert own['plan']==expected;entry=dict(owner=own,expected_original_plan=expected)
    state=rd.add(base+'/checkpoint-10560/state.pt',b'final state');marker=rd.add(base+'/checkpoint-10560/COMPLETE.json',dict(completed_updates=10560,specification_sha256=expected['sha256'],state_sha256=state['sha256'],state_bytes=state['bytes'],device='cpu',torch_version='2.5.1'));entry['final_checkpoint']=dict(marker=marker,state=state)
    count=70 if lane in('A','B')else 72;names=['p'+str(i)for i in range(count)]
    proof=dict(schema='radar-readonly-final-checkpoint-semantics/v1',preparation=dataset,passed=True,owner=own,experiment_sha256=expected['sha256'],completed_updates=10560,checkpoint_marker=marker,checkpoint_state=state,final_weights=weights,all_state_finite=True,final_weights_bitwise_equal=True,parameter_names=names,optimizer_states=[dict(parameter_name=n,step=10560)for n in names],model_tensors={n:{}for n in names},mapping_sources=p['controller_files'])
    sem=rd.own('semantics',{},dict(scientific_success=True,schema='radar-fixed-endpoint-checkpoint-semantics/v1',model_constructions=0,optimizer_constructions=0,model_forwards=0,optimizer_steps=0,proofs={lane:proof}));entry['checkpoint_semantics_owner']=sem
    return rd,entry

@pytest.mark.parametrize('lane',['A','B','aux','periodic'])
def test_original_owned_endpoint(lane):
    rd,e=fixture(lane);v=C.load_endpoint(rd,e,lane=lane);assert v['provenance']['kind']=='original'and v['owner']==e['owner']

def test_continued_current_paths_and_distinct_service_time():
    rd,e=fixture(continued=True);before=deepcopy(e);v=C.load_endpoint(rd,e,lane='A')
    assert v['result']['predictions']['path']=='runs/attempts/new/token/predictions.npz'and v['provenance']['original_owner']!=v['owner']and e==before
    assert v['provenance']['time']['summed_owned_attempt_service_seconds']==25194
    assert v['provenance']['time']['wall_interval_seconds']==28800

@pytest.mark.parametrize('options',[{'updates':10559},{'escape':True},{'wrong_accounting':True},{'original_success':True}])
def test_bad_continuation_refused(options):
    rd,e=fixture(continued=True,**options)
    with pytest.raises(ValueError):C.load_endpoint(rd,e,lane='A')

def test_corrupt_state_bytes_fail_before_semantic_admission():
    rd,e=fixture();rd.files[e['final_checkpoint']['state']['path']]=b'changed'
    with pytest.raises(ValueError,match='bytes'):C.load_endpoint(rd,e,lane='A')

def test_complete_adam_steps_required():
    rd,e=fixture();ref=e['checkpoint_semantics_owner']['result'];v=json.loads(rd.files[ref['path']]);v['proofs']['A']['optimizer_states'][0]['step']=10559
    # A self-consistent but scientifically wrong semantic owner remains rejected.
    e['checkpoint_semantics_owner']=rd.own('newsem',{},v)
    with pytest.raises(ValueError,match='Adam'):C.load_endpoint(rd,e,lane='A')

def test_path_escape_rejected():
    with pytest.raises(ValueError):C.reference(dict(path='../state',bytes=1,sha256='a'*64))


def test_owner_command_must_authenticate_plan_even_with_self_consistent_spec_hash():
    rd,e=fixture();ref=e['owner']['intent'];v=json.loads(rd.files[ref['path']]);v['spec']['command'][-1]='f'*64
    v['spec_sha256']=hashlib.sha256(json.dumps(v['spec'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    e['owner']['intent']=rd.add(ref['path'],v)
    cr=e['owner']['completion'];c=json.loads(rd.files[cr['path']]);c['spec_sha256']=v['spec_sha256'];e['owner']['completion']=rd.add(cr['path'],c)
    with pytest.raises(ValueError,match='command'):C.owner(rd,e['owner'],success=True)


def common_fixture():
    shared=dict(dataset={'sha256':'data'},q_edges={'sha256':'q'},epochs=60,optimizer_updates=10560,batch_size=64,seed=2026112801,
                preparation={'sha256':'base'},controller_files={n:n for n in('AUX.py','MODEL.py','INPUT.py','LOSS.py','CHECKPOINT.py','BASE.py')})
    a=dict(shared,arm='train_affine');b=dict(shared,arm='shared_asinh')
    aux=dict(shared,preparation={'sha256':'aux'},common_preparation=a['preparation'],support_owner={'sha256':'support'},comparator_arm='train_affine',comparator_plan={'sha256':'A'},**{'lambda':1.})
    aux.update(head_seed=12,learning_rate=.001,weight_decay=.01,gradient_norm_limit=1.)
    periodic=deepcopy(aux)
    return dict(A=dict(plan=a,provenance=dict(original_owner={'plan':{'sha256':'A'}})),B=dict(plan=b),aux=dict(plan=aux),periodic=dict(plan=periodic))


def test_four_original_common_contract_and_copy_immutability():
    loaded=common_fixture();before=deepcopy(loaded)
    assert C.common_contract(loaded)['endpoint']==10560 and loaded==before


@pytest.mark.parametrize('lane,key,value',[('B','seed',17),('aux','q_edges',{}),('periodic','lambda',.5)])
def test_changed_scientific_common_contract_rejected(lane,key,value):
    loaded=common_fixture();loaded[lane]['plan'][key]=value
    with pytest.raises(ValueError):C.common_contract(loaded)


def test_proof_inspection_never_reads_prediction_arrays_and_is_not_report_admission():
    rd,e=fixture(continued=True);original_read=rd.read
    def read(ref):
        if ref['path'].endswith('/predictions.npz'):raise AssertionError('No prediction reads during checkpoint proof')
        return original_read(ref)
    rd.read=read
    item=C.inspect_endpoint(rd,e,lane='A')
    assert item['checkpoint_semantics_verified']is False
    with pytest.raises(AssertionError,match='prediction'):C.load_endpoint(rd,e,lane='A')
