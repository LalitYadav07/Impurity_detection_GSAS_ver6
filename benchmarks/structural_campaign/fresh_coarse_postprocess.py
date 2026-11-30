"""Fixed post-training research export and explicitly admitted pair evaluation.

No checkpoint discovery, selection, training, raw preprocessing, or refinement
is performed. Both exact final owners must exist before any model is loaded.
"""
from pathlib import Path
import hashlib
import io
import json
import zipfile
import numpy as np
from . import coarse_inference_bundle as B
from . import fresh_coarse_inference_bundle as N
from . import cached_training_checkpoint as K

ARMS=N.ARMS
CASES=('cold_vs_warm','warm_vs_warm')
SCHEMA='radar-fresh-paired-export-and-fixed-evaluation/v1'
MAX_FILE=128*1024**2


class Reader:
    def __init__(self,root):self.root=Path(root).resolve();self.references={}
    def read(self,ref):
        B._source_reference(ref);path=self.root/ref['path']
        if path.is_symlink()or not path.resolve().is_relative_to(self.root):raise ValueError('Confined input required')
        raw=B._read_file(path,MAX_FILE);B._reference(raw,ref)
        old=self.references.setdefault(ref['path'],ref)
        if old!=ref:raise ValueError('Conflicting source reference')
        return raw
    def document(self,ref):return B._json(self.read(ref),MAX_FILE)
    def owner(self,owner):
        if type(owner)is not dict or set(owner)!={'plan','intent','completion','result'}:raise ValueError('Complete saved owner required')
        docs={name:self.read(ref)for name,ref in owner.items()};p,i,c,r=(B._json(docs[name],MAX_FILE)for name in('plan','intent','completion','result'))
        if (c.get('execution_status')!='succeeded'or c.get('scientific_success')is not True or c.get('exit_code')!=0 or type(c.get('exit_code'))is not int
            or c.get('interrupted')is not False or c.get('lingering_processes')!=[]or c.get('error')is not None or c.get('result_error')is not None
            or r.get('scientific_success')is not True or r.get('plan_sha256')!=owner['plan']['sha256']
            or(i.get('task_id'),i.get('token'),i.get('spec_sha256'))!=(c.get('task_id'),c.get('token'),c.get('spec_sha256'))or K.digest(i.get('spec'))!=i.get('spec_sha256')):
            raise ValueError('Exact successful owner required')
        publication=dict(c['scientific_result'],path=str(Path(owner['completion']['path']).parent/c['scientific_result']['path']))
        if publication!=owner['result']:raise ValueError('Result publication differs')
        command=i['spec'].get('command',[])
        if command.count('--plan-sha256')!=1 or command[command.index('--plan-sha256')+1]!=owner['plan']['sha256']:raise ValueError('Intent plan differs')
        return p,r,docs
    def output(self,owner,result,name):
        if name.startswith('/')or '..'in Path(name).parts:raise ValueError('Bounded relative output required')
        ref=result['outputs'][name];full=str(Path(owner['result']['path']).parent/name)
        if 'path'in ref and ref['path']not in(name,full):raise ValueError('Output path differs')
        return dict(ref,path=full)


def ready(plan):
    if (type(plan)is not dict or plan.get('execution_authorized')is not True or plan.get('schema')!=SCHEMA or plan.get('fixed_updates')!=6000
        or plan.get('case_names')!=list(CASES)or plan.get('training_contexts_modified')is not False
        or set(plan.get('arms',{}))!=set(ARMS)or plan.get('Ru_enabled')is not False):
        raise ValueError('Exact fixed research workflow required')
    if any(type(item.get('expected_pair_id'))is not str or not item['expected_pair_id']for item in plan['arms'].values())or len({item.get('expected_pair_id')for item in plan['arms'].values()})!=1:raise ValueError('Expected paired training identity differs')
    if plan.get('reported_targets')!=[{'case':CASES[0],'space_group':12},{'case':CASES[1],'space_group':166}]:raise ValueError('Fixed NaNi report targets required')
    for arm,item in plan['arms'].items():
        if item.get('owner')is None:raise ValueError('Final training owners are still pending')
        if item.get('expected_arm')!=arm or item.get('expected_plan_sha256')!=item['owner']['plan']['sha256']:raise ValueError('Fixed arm/plan differs')
    return True


def catalogue(reader,ref):
    raw=reader.read(ref);value=B._json(raw,MAX_FILE);metadata=value['metadata']
    descriptor=dict(file='catalogue-0.json',bytes=ref['bytes'],sha256=ref['sha256'],identity=value['identity'],context_key=value['context_key'],parent_id=value['context_key'][0],probe=metadata['probe'],actions=len(value['actions']),catalogue_schema=value['schema'])
    return B._catalogue(value,descriptor),descriptor,raw


def read_pairs(raw,headers):
    """Validate all headers, decode only prepared features/mask/Q edges."""
    if set(headers)!={'features','valid','q_edges','coverage','pair_scales','shared_q'}:raise ValueError('Exact prepared pair archive required')
    with zipfile.ZipFile(io.BytesIO(raw))as z:
        if len(z.namelist())!=len(headers)or set(z.namelist())!={k+'.npy'for k in headers}:raise ValueError('Pair members differ')
        for name,expected in headers.items():
            info=z.getinfo(name+'.npy')
            if info.flag_bits&1 or info.compress_type not in(zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED):raise ValueError('Unsupported pair ZIP member')
            if info.file_size>MAX_FILE:raise ValueError('Pair member cap')
            with z.open(name+'.npy')as stream:
                version=np.lib.format.read_magic(stream)
                if version==(1,0):shape,order,dtype=np.lib.format.read_array_header_1_0(stream,max_header_size=B.MAX_HEADER_BYTES)
                elif version==(2,0):shape,order,dtype=np.lib.format.read_array_header_2_0(stream,max_header_size=B.MAX_HEADER_BYTES)
                else:raise ValueError('Unsupported pair NPY header')
                if list(shape)!=expected['shape']or dtype.str!=expected['dtype']or order or dtype.hasobject:raise ValueError('Pair layout differs')
                if len(shape)>3 or any(type(n)is not int or n<0 or n>1000000 for n in shape):raise ValueError('Pair shape cap')
                size=int(np.prod(shape,dtype=object))*dtype.itemsize
                if size>MAX_FILE or stream.tell()+size!=info.file_size:raise ValueError('Pair payload length differs')
        with np.load(io.BytesIO(raw),allow_pickle=False)as arrays:
            features=arrays['features'];valid=arrays['valid'];q=arrays['q_edges']
    if features.dtype!=np.float32 or features.shape!=(2,3,4096)or valid.dtype!=np.bool_ or valid.shape!=(2,4096)or q.dtype!=np.float64 or q.shape!=(4097,):raise ValueError('Fixed prepared pair shape differs')
    if not np.isfinite(features).all()or not np.isfinite(q).all()or not(np.diff(q)>0).all()or not np.array_equal(valid[0],valid[1])or not valid.any(axis=1).all():raise ValueError('Pair support differs')
    if np.any(features*np.logical_not(valid[:,None,:]))or not np.array_equal(features[1,0],features[1,1])or np.any(features[1,2]):raise ValueError('Prepared masks or exact warm/warm control differ')
    for value in(features,valid,q):value.setflags(write=False)
    return features,valid,q


def admit_experiment(reader,spec,training_runtime):
    fp,fr,_=reader.owner(spec['feature_owner']);np_,nr,_=reader.owner(spec['numeric_owner']);cp,cr,_=reader.owner(spec['compatibility_owner'])
    summary=fr.get('summary',{})
    if (summary.get('A_affine_applied')is not False or summary.get('background_subtracted_once')is not True or summary.get('pairs')!=list(CASES)
        or summary.get('gates',{}).get('control_zero_difference')is not True or summary.get('gates',{}).get('same_mask')is not True):raise ValueError('Prepared pre-affine pair contract differs')
    if spec['pair_features']!=reader.output(spec['feature_owner'],fr,'pairs.npz')or spec['catalogue']!=reader.output(spec['numeric_owner'],nr,'retained-features.json'):raise ValueError('Experimental input publication differs')
    if cp.get('pair_features')!=spec['pair_features']or cp.get('numeric_features')!=spec['catalogue']or cp.get('numeric_context')!=spec['context_key']:raise ValueError('Existing experimental compatibility admission differs')
    for name in('benchmarks.structural_campaign.coarse_action_features','benchmarks.structural_campaign.coarse_action_ranker','benchmarks.structural_campaign.hierarchical_pair_encoder','benchmarks.structural_campaign.typed_intermediate_features'):
        if cp.get('runtime_source_hashes',{}).get(name)!=training_runtime[name]:raise ValueError('Experimental catalogue requires an explicit cross-runtime equivalence proof')
    cat,desc,_=catalogue(reader,spec['catalogue'])
    if list(cat.context_key)!=spec['context_key']or cat.identity!=spec['identity']or len(cat.actions)!=293:raise ValueError('Fixed NaNi catalogue differs')
    features,valid,q=read_pairs(reader.read(spec['pair_features']),spec['headers'])
    if valid.sum(axis=1).tolist()!=spec['valid_bins']:raise ValueError('Fixed experimental mask changed')
    return cat,features,valid,q


def extension_record(training_digest,weight_ref,spec):
    B._hash(training_digest);B._source_reference(weight_ref)
    return dict(schema='radar-explicit-prepared-experimental-extension/v1',training_manifest_sha256=training_digest,training_weight_reference=weight_ref,
        experimental_catalogue=spec['catalogue'],experimental_numeric_owner=spec['numeric_owner'],compatibility_owner=spec['compatibility_owner'],pair_features=spec['pair_features'],feature_owner=spec['feature_owner'],context_key=spec['context_key'],case_names=list(CASES),training_contexts_modified=False,accuracy_qualified=False)


def save_prediction(predictor,features,valid,context,output):
    """One two-row call; raw arrays reach disk before any truth evaluation."""
    output=Path(output);output.mkdir(exist_ok=False)
    value=predictor.predict(features,valid,context_key=context,probe_identity=context[2],histogram_type='PXC',input_contract_identity=predictor._model.input_contract.identity)
    with(output/'raw-scores.npz').open('xb')as stream:np.savez(stream,action_logits=value['action_logits'],probabilities=value['probabilities'])
    keys=dict(groups=value['groups'],action_keys=value['action_keys'],context_key=value['context_key'],case_names=list(CASES))
    raw=B._blob(keys);(output/'keys.json').write_bytes(raw)
    return value


def run(root,plan,output):
    ready(plan);reader=Reader(root);checked={}
    # Admit both exact terminal owners before loading either checkpoint.
    for arm,spec in plan['arms'].items():
        p,r,docs=reader.owner(spec['owner'])
        if p.get('arm')!=arm or r.get('completed_updates')!=6000:raise ValueError('Fixed final6000 owner required')
        N._training_sources(p);checked[arm]=(p,r,docs)
    left,right=(checked[arm][0]for arm in ARMS)
    for key in('pair_id','shared_source_sha256','seed','sampler_seed','schedule_signature','checkpoint_contract','q_edges'):
        if left.get(key)!=right.get(key):raise ValueError('Final paired source/initialization differs: '+key)
    runtime=B.runtime_sources();cat,features,valid,pair_q=admit_experiment(reader,plan['experiment'],runtime)
    output=Path(output)
    if output.is_symlink()or not output.is_dir()or any(output.iterdir()):raise ValueError('Fresh post-training output directory required')
    results={}
    for arm in ARMS:
        spec=plan['arms'][arm];p,r,docs=checked[arm];qref=p['q_edges']
        q=read_q(reader.read(qref))
        if q.dtype!=np.float64 or q.shape!=(4097,)or not np.array_equal(q,pair_q):raise ValueError('Training/experimental prepared Q grid differs')
        transform=r['contract']['transform'];ic=N.input_contract(dict(identity=r['contract']['input_contract_identity'],q_edges=q.tolist(),transform_identity=K.digest(transform)),transform)
        contract=dict(identity=ic.identity,q_edges=q.tolist(),transform_identity=K.digest(transform))
        checkpoint={name:reader.read(reader.output(spec['owner'],r,'checkpoint-6000/'+name))for name in('state.json','arrays.npz')}
        payload,transform=N.extract_owned(spec['owner'],docs,checkpoint,expected_arm=arm,expected_pair_id=spec['expected_pair_id'],expected_plan_sha256=spec['expected_plan_sha256'],contract=contract)
        catalogues=[]
        for parent in p['parents']:
            ref=parent['catalogue'];_,desc,raw=catalogue(reader,ref);catalogues.append((desc,raw))
        directory=output/arm;directory.mkdir();bundle=directory/'training-bundle';bundle.mkdir()
        digest=N.write_bundle(bundle,payload,contract=contract,transform=transform,catalogues=catalogues,provenance={'source_owner_sha256':spec['owner']['result']['sha256']})
        trained=N.load_predictor(bundle,digest,expected_contexts=[d['context_key']for d,_ in catalogues])
        inner=json.loads((bundle/'model/manifest.json').read_text());weight_ref=dict(path='training-bundle/model/model.npz',bytes=inner['model_file']['bytes'],sha256=inner['model_file']['sha256']);record=extension_record(digest,weight_ref,plan['experiment']);extension=B._blob(record);(directory/'EXPERIMENTAL-EXTENSION.json').write_bytes(extension)
        view=N.FreshPredictor(trained._model,dict(extension_sha256=B._sha(extension)),{cat.context_key:cat},transform)
        value=save_prediction(view,features,valid,cat.context_key,directory/'NaNi-fixed-pairs')
        unchanged_bundle(bundle,digest,weight_ref)
        summary=summarize_targets(value,plan['reported_targets'])
        (directory/'NaNi-fixed-pairs/target-summary.json').write_bytes(B._blob(summary))
        results[arm]=dict(bundle_manifest_sha256=digest,extension_sha256=B._sha(extension),predicted_rows=len(value['probabilities']),training_owner=spec['owner'],target_summary=summary)
    return dict(scientific_success=True,arms=results,source_references=sorted(reader.references.values(),key=lambda r:r['path']),model_pair_predictions=2,predicted_rows=4,native_calls=0,training_calls=0,raw_preprocessing_calls=0,Ru_enabled=False,accuracy_qualified=False)


def summarize_targets(value,targets):
    """Descriptive ranks only, called after durable raw-score persistence."""
    if type(targets)is not list or len(targets)!=2:raise ValueError('Two fixed reported targets required')
    groups=tuple(value['groups']);prob=np.asarray(value['probabilities'])
    if prob.ndim!=2 or prob.shape!=(2,len(groups))or not np.isfinite(prob).all()or (prob<0).any():raise ValueError('Invalid saved group probabilities')
    sg=sorted({g[0]for g in groups});rows=[]
    for i,item in enumerate(targets):
        if item.get('case')!=CASES[i]or type(item.get('space_group'))is not int:raise ValueError('Fixed target metadata differs')
        mass={n:float(prob[i,[j for j,g in enumerate(groups)if g[0]==n]].sum())for n in sg};target=item['space_group']
        rank=None if target not in mass else[1+sum(p>mass[target]for p in mass.values()),sum(p>=mass[target]for p in mass.values())]
        rows.append(dict(case=CASES[i],target_space_group=target,target_rank_interval=rank,target_mass=mass.get(target),top5=sorted(mass,key=lambda n:(-mass[n],n))[:5]))
    return dict(cases=rows,calibrated=False,unique_structure_claim=False,metric='conditional catalogue compatibility, with exact-tie rank intervals')


def read_q(raw):
    stream=io.BytesIO(raw);version=np.lib.format.read_magic(stream)
    if version==(1,0):shape,order,dtype=np.lib.format.read_array_header_1_0(stream,max_header_size=B.MAX_HEADER_BYTES)
    elif version==(2,0):shape,order,dtype=np.lib.format.read_array_header_2_0(stream,max_header_size=B.MAX_HEADER_BYTES)
    else:raise ValueError('Unsupported Q header')
    if shape!=(4097,)or order or dtype!=np.dtype('float64')or len(raw)-stream.tell()!=4097*8:raise ValueError('Exact prepared Q array required')
    value=np.frombuffer(stream.read(),dtype=np.float64)
    if not np.isfinite(value).all()or not(np.diff(value)>0).all():raise ValueError('Finite increasing Q edges required')
    return value


def stage_runtime(source_root,training_plan_reference,overlays,destination):
    """Stage only sealed Python source plus three explicit export additions."""
    import unicodedata
    source_root=Path(source_root).resolve();B._source_reference(training_plan_reference)
    plan_path=source_root/training_plan_reference['path']
    if not plan_path.resolve().is_relative_to(source_root):raise ValueError('Training plan escaped source root')
    raw=B._read_file(plan_path,B.MAX_JSON_BYTES);B._reference(raw,training_plan_reference);plan=B._json(raw)
    if plan.get('schema')!='radar-fresh-joint-three-parent/v1':raise ValueError('Exact fresh training source plan required')
    names={
        'source/benchmarks/structural_campaign/coarse_inference_bundle.py',
        'source/benchmarks/structural_campaign/fresh_coarse_inference_bundle.py',
        'source/benchmarks/structural_campaign/fresh_coarse_postprocess.py',
    }
    if set(overlays)!=names:raise ValueError('Only explicit B/N/driver additions are permitted')
    files={};origin={};total=0
    for name,ref in plan['files'].items():
        if not(name.startswith('source/')and name.endswith('.py')):continue
        if Path(name).is_absolute()or '..'in Path(name).parts or '\\'in name:raise ValueError('Confined source path required')
        path=plan_path.parent/name
        if not path.resolve().is_relative_to(plan_path.parent.resolve()):raise ValueError('Training source escaped source root')
        content=B._read_file(path,MAX_FILE);B._reference(content,ref);files[name]=content;origin[name]='training_plan';total+=len(content)
    required={'source/benchmarks/__init__.py','source/benchmarks/structural_campaign/__init__.py','source/nova/src/gpx_recipe/__init__.py'}
    if not required<=set(files):raise ValueError('Sealed package initializers are missing')
    for name,ref in overlays.items():
        content=B._read_file(ref['file'],MAX_FILE);B._reference(content,{k:ref[k]for k in('bytes','sha256')})
        if name in files and files[name]!=content:raise ValueError('Cannot replace a sealed training source')
        if name not in files:total+=len(content)
        files[name]=content;origin[name]='explicit_export_addition'
    if total>64*1024**2:raise ValueError('Source capsule byte cap')
    folded=[unicodedata.normalize('NFC',name).casefold()for name in files]
    if len(folded)!=len(set(folded)):raise ValueError('Case-colliding source paths')
    destination=Path(destination)
    if not destination.is_dir()or destination.is_symlink()or any(destination.iterdir()):raise ValueError('Empty regular source staging directory required')
    manifest=dict(schema='radar-fresh-inference-source-capsule/v1',training_plan_reference=training_plan_reference,files={})
    for name,content in sorted(files.items()):
        target=destination/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(content)
        manifest['files'][name]=dict(bytes=len(content),sha256=B._sha(content),origin=origin[name])
    encoded=B._blob(manifest);(destination/'RUNTIME-SOURCE-MANIFEST.json').write_bytes(encoded)
    return manifest


def unchanged_weight(path,reference):
    raw=B._read_file(path,MAX_FILE)
    B._reference(raw,reference)
    return True


def unchanged_bundle(directory,manifest_sha256,weight_reference):
    directory=Path(directory)
    unchanged_weight(directory/'model/model.npz',weight_reference)
    if B._sha(B._read_file(directory/'manifest.json',B.MAX_JSON_BYTES))!=B._hash(manifest_sha256):
        raise ValueError('Training manifest changed during experimental view')
    return True
