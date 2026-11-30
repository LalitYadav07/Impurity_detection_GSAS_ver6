import copy
import hashlib
import io
import json
from pathlib import Path
import random
import numpy as np
import pytest
from benchmarks.structural_campaign import fresh_coarse_inference_bundle as N
from benchmarks.structural_campaign import coarse_inference_bundle as B
from benchmarks.structural_campaign import cached_training_checkpoint as K

H='a'*64

def transform(arm='global_TRAIN_affine'):
    return dict(schema='fresh-joint-affine/v1',arm=arm,
        mean=[[0.25],[-0.5],[0.125]] if arm==N.ARMS[1] else [[0.0]]*3,
        scale=[[2.0],[0.5],[4.0]] if arm==N.ARMS[1] else [[1.0]]*3,
        source=dict(path='stats.json',bytes=4,sha256=H) if arm==N.ARMS[1] else None,
        input_source_sha256=H,order=N.ORDER)

def contract(t):
    from benchmarks.structural_campaign import ragged_candidate_ranker as R
    c=R.input_contract(np.linspace(.5,12.,65),transform_identity=K.digest(t))
    return dict(identity=c.identity,q_edges=c.q_edges.tolist(),transform_identity=K.digest(t))

def ref(raw,path='x'):
    return dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def blob(value):return json.dumps(value,sort_keys=True,separators=(',',':')).encode()

@pytest.mark.parametrize('arm',N.ARMS)
def test_three_channels_and_mask_exact_once(arm):
    t=transform(arm);x=np.linspace(-1,1,384,dtype=np.float32).reshape(2,3,64);valid=np.ones((2,64),bool)
    valid[:,0]=False;x[:,:,0]=np.nan
    mean,scale=N.transform_record(t);expected=np.where(valid[:,None,:],x,0);expected=(expected-mean)/scale;expected=np.where(valid[:,None,:],expected,0).astype(np.float32)
    out=N.prepared_input(x,valid,t)
    assert out.tobytes()==expected.tobytes()
    if arm==N.ARMS[1]:assert not np.array_equal(out,((expected-mean)/scale).astype(np.float32))

@pytest.mark.parametrize('change',['negative_scale','integer_constant','extra_key','old_name','negative_identity_zero'])
def test_bad_transform_rejected(change):
    t=transform(N.ARMS[0] if change=='negative_identity_zero' else N.ARMS[1])
    if change=='negative_scale':t['scale'][0][0]=-1.0
    elif change=='integer_constant':t['mean'][0][0]=0
    elif change=='extra_key':t['frozen_A_mean']=t['mean']
    elif change=='old_name':t['schema']='old-A-affine'
    else:t['mean'][0][0]=-0.0
    with pytest.raises(ValueError):N.transform_record(t)

def test_contract_changes_with_any_affine_constant():
    t=transform();ic=contract(t);N.input_contract(ic,t);other=copy.deepcopy(t);other['mean'][2][0]=0.5
    with pytest.raises(ValueError):N.input_contract(ic,other)

def test_legacy_buffers_rejected_before_model_construction():
    payload=B.ModelPayload({'frozen_A_mean':np.zeros((3,1),np.float32)},{},H,H)
    with pytest.raises(ValueError,match='Legacy'):N._restore(payload,None,transform())

def torch_parts(t,typed=False):
    torch=pytest.importorskip('torch')
    from benchmarks.structural_campaign import coarse_action_features as F,parent_candidate_contract as C
    from test_coarse_action_features import inputs
    ic=contract(t);model=N.factory(N.input_contract(ic,t));mean,scale=N.transform_record(t)
    model.input_mean.copy_(torch.from_numpy(mean));model.input_scale.copy_(torch.from_numpy(scale));model.eval()
    cat=F.compile_features(**inputs(probe='PXC'))
    if typed:
        from benchmarks.structural_campaign import typed_intermediate_features as I
        from test_typed_intermediate_features import inventory
        cat=I.augment_features(cat,inventories=[inventory(period=2)])
    value=dict(schema=cat.schema,context_key=list(cat.context_key),identity=cat.identity,parent_features=cat.parent_features.tolist(),metadata=C.plain(cat.metadata),unscored=C.plain(cat.unscored),actions=[dict(key=list(a.key),group=list(a.group),values=a.values.tolist(),operations=a.operations.tolist(),aliases=list(a.aliases))for a in cat.actions])
    data=blob(value);desc=dict(file='catalogue-0.json',bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),identity=cat.identity,context_key=list(cat.context_key),parent_id=cat.context_key[0],probe=C.plain(cat.metadata['probe']),actions=len(cat.actions),catalogue_schema=cat.schema)
    state=model.state_dict();payload=B.ModelPayload({k:v.detach().numpy().copy()for k,v in state.items()if isinstance(v,torch.Tensor)},{k:v for k,v in state.items()if not isinstance(v,torch.Tensor)},H,H)
    return torch,ic,model,cat,desc,data,payload

@pytest.mark.parametrize('arm',N.ARMS)
@pytest.mark.parametrize('typed',[False,True])
def test_synthetic_roundtrip_preserves_all_state_and_predictions(tmp_path,arm,typed):
    t=transform(arm);torch,ic,model,cat,desc,data,payload=torch_parts(t,typed);py=random.getstate();nr=np.random.get_state();tr=torch.random.get_rng_state().clone()
    digest=N.write_bundle(tmp_path,payload,contract=ic,transform=t,catalogues=[(desc,data)],provenance={'source_owner_sha256':H})
    loaded=N.load_predictor(tmp_path,digest,expected_contexts=[cat.context_key])
    assert len(list(loaded._model.named_parameters()))==88
    for key,value in model.state_dict().items():
        got=loaded._model.state_dict()[key]
        if isinstance(value,torch.Tensor):assert torch.equal(value,got)
        else:assert value==got
    assert random.getstate()==py and np.array_equal(np.random.get_state()[1],nr[1])and torch.equal(torch.random.get_rng_state(),tr)
    x=np.linspace(-.5,1,192,dtype=np.float32).reshape(1,3,64);valid=np.ones((1,64),bool);valid[:,3]=False;x[:,:,3]=np.nan
    got=loaded.predict(x,valid,context_key=cat.context_key,probe_identity=cat.context_key[2],histogram_type='PXC',input_contract_identity=ic['identity'])
    with torch.inference_mode():expected=model._score_context(model.encoder.embedding(torch.from_numpy(N.prepared_input(x,valid,t)),torch.from_numpy(valid)),cat,32).numpy()
    assert np.array_equal(got['action_logits'],expected)
    from benchmarks.structural_campaign import candidate_weak_set_loss as W
    group_result=W.group_balanced_nll(torch.from_numpy(expected).to(torch.float64),tuple(a.key for a in cat.actions),tuple(a.group for a in cat.actions),[[cat.actions[0].group]],row_parent_ids=[cat.context_key[0]],coverage_all=[True])
    probabilities=torch.softmax(group_result['group_scores'],dim=1).numpy()
    assert got['groups']==tuple(group_result['groups'])
    np.testing.assert_allclose(got['probabilities'],probabilities,rtol=0,atol=1e-14)
    with pytest.raises(ValueError):B.load_predictor(tmp_path/'model',json.loads((tmp_path/'manifest.json').read_text())['model_manifest_sha256'],expected_contexts=[cat.context_key])


def owned_checkpoint(tmp_path,arm=N.ARMS[1]):
    t=transform(arm);torch,ic,model,cat,desc,data,payload=torch_parts(t)
    optimizer=torch.optim.AdamW(list(model.parameters()),lr=.001,weight_decay=.0001,foreach=False)
    for p in model.parameters():optimizer.state[p]={'step':torch.tensor(6000.,dtype=torch.float32),'exp_avg':torch.zeros_like(p),'exp_avg_sq':torch.ones_like(p)}
    schedule=np.zeros((6000,32),np.int64)
    sourcefiles={}
    for name,digest in B.runtime_sources().items():
        if name==B.__name__:continue
        prefix='source/nova/src/' if name.startswith('gpx_recipe.') else 'source/'
        sourcefiles[prefix+name.replace('.','/')+'.py']={'sha256':digest}
    sourcefiles['INPUT.py']={'sha256':H}
    p=dict(schema='radar-fresh-joint-three-parent/v1',arm=arm,pair_id='pair',pair_tasks={arm:'fresh_task'},updates=6000,global_mean=t['mean'],global_scale=t['scale'],statistics_summary=t['source'],files=sourcefiles,runtime_versions=dict(torch=torch.__version__,numpy=np.__version__),checkpoint_contract={'schema':'fresh-joint-checkpoint/v1'},schedule_signature=K._signature(schedule))
    c=dict(p['checkpoint_contract'],arm=arm,input_contract_identity=ic['identity'],transform=t,schedule=p['schedule_signature'])
    K.save(tmp_path/'checkpoint',model,optimizer,completed_updates=6000,contract=c,schedule=schedule)
    checkpoint={name:(tmp_path/'checkpoint'/name).read_bytes()for name in('state.json','arrays.npz')}
    pb=blob(p);token='1'*32;task='fresh_task';base=f'runs/attempts/{task}/{token}/'
    result=dict(scientific_success=True,completed_updates=6000,arm=arm,contract=c,plan_sha256=ref(pb)['sha256'],outputs={'checkpoint-6000/'+name:ref(raw)for name,raw in checkpoint.items()});rb=blob(result)
    spec=dict(command=['python','/private/uploads/pair/plan.json','--plan','/private/uploads/pair/plan.json','--plan-sha256',ref(pb)['sha256']]);intent=dict(task_id=task,token=token,spec=spec,spec_sha256=K.digest(spec));ib=blob(intent)
    done=dict(task_id=task,token=token,spec_sha256=K.digest(spec),execution_status='succeeded',scientific_success=True,exit_code=0,interrupted=False,lingering_processes=[],error=None,result_error=None,scientific_result=ref(rb,'training/result.json'));cb=blob(done)
    docs=dict(plan=pb,intent=ib,completion=cb,result=rb);owner=dict(plan=ref(pb,'uploads/pair/plan.json'),intent=ref(ib,base+'intent.json'),completion=ref(cb,base+'completion.json'),result=ref(rb,base+'training/result.json'))
    return owner,docs,checkpoint,ic,t,p


def test_owned_fresh_checkpoint_extracts_no_optimizer(tmp_path):
    owner,docs,checkpoint,ic,t,p=owned_checkpoint(tmp_path)
    payload,saved=N.extract_owned(owner,docs,checkpoint,expected_arm=t['arm'],expected_pair_id='pair',expected_plan_sha256=owner['plan']['sha256'],contract=ic)
    assert saved==t and 'input_mean'in payload.arrays and 'input_scale'in payload.arrays
    assert len(payload.arrays)==90 and len(payload.metadata)==1
    assert not any(name.startswith(('optimizer','rng','schedule'))for name in payload.arrays)
    bad=copy.deepcopy(docs);d=json.loads(bad['plan']);d['pair_tasks'][t['arm']]='wrong';bad['plan']=blob(d)
    with pytest.raises(ValueError):N.extract_owned(owner,bad,checkpoint,expected_arm=t['arm'],expected_pair_id='pair',expected_plan_sha256=owner['plan']['sha256'],contract=ic)


def test_fresh_affine_buffers_must_match_declared_values_before_restore():
    payload=B.ModelPayload({'input_mean':np.zeros((3,1),np.float32),'input_scale':np.ones((3,1),np.float32)},{},H,H)
    with pytest.raises(ValueError,match='affine buffers'):N._restore(payload,None,transform())
