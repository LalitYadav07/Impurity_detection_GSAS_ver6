"""Explicit fresh-joint wrapper around the unchanged v2 model-only container.

Inputs are already prepared shared-asinh three-channel features. This module
performs no raw projection or background subtraction. It applies exactly one
declared affine transformation before the encoder's own normalization.
It preserves the fresh checkpoint's input_mean/input_scale buffers; legacy A
buffer names and loaders are deliberately incompatible with this format.
"""
from pathlib import Path
from types import MappingProxyType
import hashlib
import json
import random
import numpy as np
from . import coarse_inference_bundle as B
from . import cached_training_checkpoint as K

SCHEMA='radar-fresh-coarse-model-only/v1'
ARMS=('identity_affine','global_TRAIN_affine')
ORDER='stored_shared_asinh -> affine_once -> mask -> H_internal_RMS'


def source_hash():return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def transform_record(value):
    keys={'schema','arm','mean','scale','source','input_source_sha256','order'}
    if type(value)is not dict or set(value)!=keys or value['schema']!='fresh-joint-affine/v1' or value['arm']not in ARMS or value['order']!=ORDER:
        raise ValueError('Exact fresh input transform required')
    B._hash(value['input_source_sha256'])
    arrays=[]
    for name in('mean','scale'):
        raw=value[name]
        if type(raw)is not list or len(raw)!=3 or any(type(row)is not list or len(row)!=1 or type(row[0])is not float for row in raw):
            raise ValueError('Explicit three-channel float32 constants required')
        array=np.asarray(raw,dtype=np.float32)
        if not np.isfinite(array).all()or array.tolist()!=raw:raise ValueError('Affine constants changed by float32 conversion')
        arrays.append(array)
    mean,scale=arrays
    if not(scale>0).all():raise ValueError('Positive channel scale required')
    if value['arm']=='identity_affine':
        if value['source']is not None or mean.tobytes()!=np.zeros((3,1),np.float32).tobytes()or scale.tobytes()!=np.ones((3,1),np.float32).tobytes():raise ValueError('Identity arm must be exact zero/one without old A source')
    else:B._source_reference(value['source'])
    return mean,scale


def input_contract(value,transform):
    from . import ragged_candidate_ranker as R
    transform_record(transform)
    if type(value)is not dict or set(value)!={'identity','q_edges','transform_identity'}:raise ValueError('Exact input contract required')
    if type(value['q_edges'])is not list or not 65<=len(value['q_edges'])<=8193 or any(type(v)not in(int,float)or not np.isfinite(v)for v in value['q_edges']):raise ValueError('Bounded explicit Q grid required')
    if value['transform_identity']!=K.digest(transform):raise ValueError('Fresh transform/input identity differs')
    contract=R.input_contract(np.asarray(value['q_edges'],dtype=np.float64),transform_identity=value['transform_identity'])
    if contract.identity!=value['identity']:raise ValueError('Fresh Q-grid identity differs')
    return contract


def factory(contract):
    import torch
    from . import coarse_action_ranker as S
    model=S.network(contract,head_kind='bilinear').float()
    model.register_buffer('input_mean',torch.empty((3,1),dtype=torch.float32))
    model.register_buffer('input_scale',torch.empty((3,1),dtype=torch.float32))
    if len(list(model.named_parameters()))!=88:raise ValueError('Exact fresh88-parameter architecture required')
    return model


def _restore(payload,contract,transform):
    mean,scale=transform_record(transform)
    if any(name.startswith('frozen_A_')for name in payload.arrays):raise ValueError('Legacy A buffers cannot enter a fresh bundle')
    for name,expected in(('input_mean',mean),('input_scale',scale)):
        actual=payload.arrays.get(name)
        if not isinstance(actual,np.ndarray)or actual.dtype!=np.float32 or actual.shape!=(3,1)or actual.tobytes()!=expected.tobytes():
            raise ValueError('Checkpoint affine buffers differ from declared transform')
    return B.restore_model(payload,lambda:factory(contract))


def _training_sources(plan):
    """Every existing runtime dependency must match the sealed producer capsule."""
    runtime=B.runtime_sources()
    import torch
    if plan.get('runtime_versions',{}).get('torch')!=torch.__version__ or plan.get('runtime_versions',{}).get('numpy')!=np.__version__:raise ValueError('Export runtime differs from sealed training versions')
    for name,digest in runtime.items():
        if name==B.__name__:continue  # exporter was not a training dependency
        prefix='source/nova/src/'if name.startswith('gpx_recipe.')else'source/'
        path=prefix+name.replace('.','/')+'.py'
        if plan.get('files',{}).get(path,{}).get('sha256')!=digest:
            raise ValueError('Export runtime differs from sealed training source: '+name)
    return runtime


def extract_owned(owner,documents,checkpoint_files,*,expected_arm,expected_pair_id,expected_plan_sha256,contract):
    """Admit an exact closed6000 fresh arm, then discard all training state."""
    if type(expected_pair_id)is not str or not expected_pair_id or expected_arm not in ARMS or set(owner)!={'plan','intent','completion','result'}or set(documents)!=set(owner):
        raise ValueError('Exact fresh owner and arm required')
    for name in owner:
        B._source_reference(owner[name]);B._reference(documents[name],owner[name])
    p,i,c,r=(B._json(documents[name])for name in('plan','intent','completion','result'))
    if p.get('schema')!='radar-fresh-joint-three-parent/v1'or p.get('arm')!=expected_arm or p.get('pair_id')!=expected_pair_id or p.get('updates')!=6000:
        raise ValueError('Different fresh training plan')
    task=p.get('pair_tasks',{}).get(expected_arm);token=i.get('token')
    if type(task)is not str or B.re.fullmatch('[A-Za-z0-9_]+',task)is None or type(token)is not str or B.re.fullmatch('[0-9a-f]{32}',token)is None:raise ValueError('Exact fresh task/token required')
    for name in('intent','completion','result'):
        if not owner[name]['path'].startswith(f'runs/attempts/{task}/{token}/'):raise ValueError('Fresh owner path differs')
    if (owner['plan']['sha256']!=B._hash(expected_plan_sha256)or i.get('task_id')!=task or c.get('task_id')!=task or c.get('token')!=token
        or i.get('spec_sha256')!=K.digest(i.get('spec'))or c.get('spec_sha256')!=i.get('spec_sha256')
        or c.get('execution_status')!='succeeded'or c.get('scientific_success')is not True or type(c.get('exit_code'))is not int or c.get('exit_code')!=0
        or c.get('interrupted')is not False or c.get('lingering_processes')!=[]or c.get('error')is not None or c.get('result_error')is not None
        or r.get('scientific_success')is not True or r.get('completed_updates')!=6000 or r.get('arm')!=expected_arm or r.get('plan_sha256')!=expected_plan_sha256):
        raise ValueError('Exact completed fresh6000 owner required')
    command=i['spec'].get('command',[])
    if (type(command)is not list or command.count('--plan')!=1 or command.count('--plan-sha256')!=1
        or command[command.index('--plan-sha256')+1]!=expected_plan_sha256
        or not command[command.index('--plan')+1].endswith('/'+owner['plan']['path'])):raise ValueError('Fresh command/plan binding differs')
    published=c.get('scientific_result',{})
    if type(published)is not dict or type(published.get('path'))is not str or Path(published['path']).is_absolute()or '..'in Path(published['path']).parts or str(Path(owner['completion']['path']).parent/published['path'])!=owner['result']['path']or any(published.get(k)!=owner['result'][k]for k in('bytes','sha256')):raise ValueError('Completion did not publish result')
    _training_sources(p)
    saved=r.get('contract',{});transform=saved.get('transform');ic=input_contract(contract,transform)
    if saved.get('input_contract_identity')!=ic.identity:raise ValueError('Owned input identity differs')
    expected_transform=dict(schema='fresh-joint-affine/v1',arm=expected_arm,
        mean=([[0.0]]*3 if expected_arm=='identity_affine'else p['global_mean']),
        scale=([[1.0]]*3 if expected_arm=='identity_affine'else p['global_scale']),
        source=(None if expected_arm=='identity_affine'else p['statistics_summary']),
        input_source_sha256=p['files']['INPUT.py']['sha256'],order=ORDER)
    expected_contract=dict(p['checkpoint_contract'],arm=expected_arm,input_contract_identity=ic.identity,transform=expected_transform,schedule=p['schedule_signature'])
    if saved!=expected_contract:raise ValueError('Owned fresh checkpoint contract differs')
    if set(checkpoint_files)!={'state.json','arrays.npz'}:raise ValueError('Exact final checkpoint pair required')
    refs={}
    for name,raw in checkpoint_files.items():
        ref=r.get('outputs',{}).get('checkpoint-6000/'+name)
        if ref is None:raise ValueError('Final checkpoint not published')
        B._reference(raw,ref);refs[name]=ref
    if B._json(checkpoint_files['state.json']).get('schema')!=K.SCHEMA:raise ValueError('Fresh checkpoint must have zero incoming optimizer offsets')
    # Only the trusted architecture defines expected names and shapes.
    import torch
    py=random.getstate();nr=np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            model=factory(ic);keys=tuple(model.state_dict());ages={name:6000 for name,_ in model.named_parameters()}
    finally:random.setstate(py);np.random.set_state(nr)
    payload=B.extract_model(checkpoint_files['state.json'],checkpoint_files['arrays.npz'],state_reference=refs['state.json'],archive_reference=refs['arrays.npz'],expected_contract=expected_contract,expected_model_keys=keys,expected_updates=6000,expected_ages=ages)
    _restore(payload,ic,transform)
    return payload,transform


def write_bundle(directory,payload,*,contract,transform,catalogues,provenance):
    """Write a typed outer manifest and an unchanged v2 model-only inner bundle."""
    directory=Path(directory)
    if not directory.is_dir()or directory.is_symlink()or any(directory.iterdir()):raise ValueError('Empty fresh bundle directory required')
    ic=input_contract(contract,transform);_restore(payload,ic,transform)
    inner=directory/'model';inner.mkdir()
    import torch
    from . import coarse_action_ranker as S
    digest=B.write_bundle(inner,payload,input_contract=contract,architecture=dict(name=S.ARCHITECTURE,head_kind='bilinear'),source_hashes=B.runtime_sources(),runtime=dict(torch=str(torch.__version__),numpy=str(np.__version__)),catalogues=catalogues,provenance=provenance)
    record=dict(schema=SCHEMA,model_manifest_sha256=digest,transform=transform,adapter_sha256=source_hash())
    raw=B._blob(record)
    if sum(p.stat().st_size for p in directory.rglob('*')if p.is_file())+len(raw)>B.MAX_BUNDLE_BYTES:raise ValueError('Fresh bundle byte cap')
    (directory/'manifest.json').write_bytes(raw);return B._sha(raw)


def prepared_input(features,valid,transform):
    mean,scale=transform_record(transform)
    # The reusable affine primitive has the same mask/arithmetic order as the
    # sealed INPUT.transform. It uses these new buffers, never old A constants.
    return B.affine_input(features,valid,mean,scale)


class FreshPredictor(B.CoarsePredictor):
    def __init__(self,model,manifest,catalogues,transform):
        super().__init__(model,manifest,catalogues);self._fresh_transform=transform
    def predict(self,features,valid,*,context_key,probe_identity,histogram_type,input_contract_identity):
        import torch
        from . import coarse_action_ranker as S,candidate_weak_set_loss as W
        context=tuple(context_key)
        if context not in self._catalogues:raise ValueError('Context not in explicitly verified fresh bundle')
        cat=self._catalogues[context]
        if (context[2]!=probe_identity or cat.metadata['probe']['record']['histogram_type']!=histogram_type
            or input_contract_identity!=self._model.input_contract.identity or features.shape[-1]!=len(self._model.input_contract.q_edges)-1):raise ValueError('Fresh probe/grid/input contract differs')
        value=prepared_input(features,valid,self._fresh_transform)
        with torch.inference_mode():
            embedding=self._model.encoder.embedding(torch.from_numpy(value),torch.from_numpy(valid.copy()))
            logits=self._model._score_context(embedding,cat,S.CHUNK_ACTIONS);groups=tuple(sorted({a.group for a in cat.actions}))
            indices=[[j for j,a in enumerate(cat.actions)if a.group==g]for g in groups]
            working=logits.to(torch.float64);working=working-working.amax(dim=1,keepdim=True)
            probabilities=torch.softmax(W._group_scores(working,indices),dim=1)
        if not torch.isfinite(logits).all()or not torch.isfinite(probabilities).all():raise ValueError('Nonfinite fresh inference')
        return dict(action_logits=logits.numpy().copy(),probabilities=probabilities.numpy().copy(),groups=groups,action_keys=tuple(a.key for a in cat.actions),context_key=context,unscored=cat.unscored,score_semantics=B.SCORE_SEMANTICS)


def _load_predictor(directory,manifest_sha256,*,expected_contexts):
    directory=Path(directory);raw=B._read_file(directory/'manifest.json',B.MAX_JSON_BYTES)
    if directory.is_symlink()or set(p.name for p in directory.iterdir())!={'manifest.json','model'}or B._sha(raw)!=B._hash(manifest_sha256):raise ValueError('Fresh outer bundle differs')
    outer=B._json(raw)
    if set(outer)!={'schema','model_manifest_sha256','transform','adapter_sha256'}or outer['schema']!=SCHEMA or outer['adapter_sha256']!=source_hash():raise ValueError('Exact fresh wrapper/runtime required')
    record,payload=B.read_bundle(directory/'model',outer['model_manifest_sha256'])
    import torch
    if record['source_hashes']!=B.runtime_sources()or record['runtime']!=dict(torch=str(torch.__version__),numpy=str(np.__version__)):raise ValueError('Sealed inner runtime differs')
    ic=input_contract(record['input_contract'],outer['transform']);model=_restore(payload,ic,outer['transform'])
    contexts=tuple(tuple(x)for x in expected_contexts)
    if len(contexts)!=len(set(contexts))or set(contexts)!={tuple(x['context_key'])for x in record['catalogues']}:raise ValueError('Explicit fresh context set differs')
    cats={}
    for desc in record['catalogues']:
        data=B._read_file(directory/'model'/desc['file'],B.MAX_CATALOGUE_BYTES);B._reference(data,desc);cats[tuple(desc['context_key'])]=B._catalogue(B._json(data,B.MAX_CATALOGUE_BYTES),desc)
    return FreshPredictor(model,record,cats,outer['transform'])


def load_predictor(directory,manifest_sha256,*,expected_contexts):
    py=random.getstate();nr=np.random.get_state()
    try:
        import torch
        with torch.random.fork_rng(devices=[]):
            return _load_predictor(directory,manifest_sha256,expected_contexts=expected_contexts)
    finally:random.setstate(py);np.random.set_state(nr)
