"""Bounded model-only research bundles. No pickle or manifest-driven imports.

Publication of this code does not publish weights or qualify a new material.
An external owner admission must authenticate the original training result;
this module independently checks its exact final checkpoint and strips all
optimizer, schedule and RNG state from the inference payload.
"""
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
import hashlib
import io
import json
import math
import random
import re
import sys
import zipfile

import numpy as np

from . import cached_training_checkpoint as K

SCHEMA = 'radar-coarse-model-only-inference/v2-typed-catalogues'
SCORE_SEMANTICS = ('Compatibility scores conditional on the scored catalogue; '
                   'not physical absence or maximal observed symmetry.')
MAX_JSON_BYTES = 4 * 1024**2
MAX_ARCHIVE_BYTES = 128 * 1024**2
MAX_TENSOR_BYTES = 64 * 1024**2
MAX_TOTAL_BYTES = 128 * 1024**2
MAX_ITEMS = 1024
MAX_HEADER_BYTES = 8192
MAX_CATALOGUES = 16
MAX_CATALOGUE_BYTES = 32 * 1024**2
MAX_CATALOGUE_TOTAL_BYTES = 64 * 1024**2
MAX_BUNDLE_BYTES = 128 * 1024**2
_HEX = re.compile(r'[0-9a-f]{64}')
_KEY = re.compile(r'[A-Za-z_][A-Za-z0-9_.]*')


def _sha(raw): return hashlib.sha256(raw).hexdigest()


def _read_file(path, limit):
    path=Path(path)
    if path.is_symlink() or not path.is_file():raise ValueError('Regular bundle file required')
    with path.open('rb')as stream:raw=stream.read(limit+1)
    if len(raw)>limit:raise ValueError('Bounded file read exceeded')
    return raw


def _json(raw, limit=MAX_JSON_BYTES):
    if type(raw) is not bytes or not 0 < len(raw) <= limit:
        raise ValueError('Bounded JSON bytes required')
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result: raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    value = json.loads(raw, object_pairs_hook=pairs,
                       parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))
    if type(value) is not dict: raise ValueError('JSON object required')
    return value


def _blob(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if len(raw) > MAX_JSON_BYTES: raise ValueError('JSON size cap')
    return raw


def _hash(value):
    if type(value) is not str or _HEX.fullmatch(value) is None:
        raise ValueError('Exact SHA256 required')
    return value


def _inference_metadata(value):
    if isinstance(value,dict):
        for key,item in value.items():
            if key in {'optimizer','torch_rng','numpy_rng','python_rng','schedule','step_offsets'}:
                raise ValueError('Training state in inference metadata')
            _inference_metadata(item)
    elif isinstance(value,(list,tuple)):
        for item in value:_inference_metadata(item)


def semantic_state(input_identity):
    """Exact public semantics of the supported bilinear architecture."""
    from . import coarse_action_ranker as S,coarse_action_features as F,hierarchical_pair_encoder as H
    return dict(architecture=S.ARCHITECTURE,input_contract_identity=_hash(input_identity),
        head_schema=S.HEAD_SCHEMA,head_kind='bilinear',retrieval_width=H.FEATURES,
        features_schema=F.SCHEMA,parent_schema=F.PARENT_SCHEMA,probe_schema=F.PROBE_SCHEMA,
        action_schema=F.A.SCHEMA,max_actions=F.MAX_ACTIONS,parent_feature_schema=F.PARENT_FEATURE_SCHEMA,
        max_parent_sites=F.MAX_PARENT_SITES,site_count_scale=F.SITE_COUNT_SCALE,
        semantics='observed_weak_group_compatibility_not_physical_absence')


def _public_metadata(input_contract,architecture,source_hashes,runtime,metadata):
    """Typed exact allowlists; no caller-controlled nested metadata is copied."""
    from . import coarse_action_ranker as S,ragged_candidate_ranker as R
    if type(input_contract) is not dict or set(input_contract)!={'identity','q_edges','transform_identity'}:
        raise ValueError('Exact inference input contract fields required')
    q=input_contract['q_edges']
    if (type(q) is not list or not 65<=len(q)<=8193
            or any(type(v) not in (float,int) or not math.isfinite(v)for v in q)):
        raise ValueError('Bounded finite numeric Q edge list required')
    actual=R.input_contract(np.asarray(q,dtype=np.float64),transform_identity=_hash(input_contract['transform_identity']))
    if actual.identity!=_hash(input_contract['identity']):raise ValueError('Input identity differs')
    if (type(architecture) is not dict or set(architecture)!={'name','head_kind'}
            or any(type(v) is not str for v in architecture.values())
            or architecture!=dict(name=S.ARCHITECTURE,head_kind='bilinear')):
        raise ValueError('Exact supported architecture fields required')
    expected_sources=set(runtime_sources())
    if type(source_hashes) is not dict or set(source_hashes)!=expected_sources:
        raise ValueError('Exact source module allowlist required')
    for value in source_hashes.values():_hash(value)
    if (type(runtime) is not dict or set(runtime)!={'torch','numpy'}
            or any(type(v) is not str or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.+_-]{0,95}',v) is None for v in runtime.values())):
        raise ValueError('Exact typed runtime version fields required')
    if set(metadata)!={'_extra_state'} or type(metadata['_extra_state']) is not dict:
        raise ValueError('Exact semantic extra_state required')
    expected=semantic_state(actual.identity);extra=metadata['_extra_state']
    if set(extra)!=set(expected) or any(type(extra[k]) is not type(v) or extra[k]!=v for k,v in expected.items()):
        raise ValueError('Exact typed architecture semantics required')


def _source_reference(value):
    if (type(value) is not dict or set(value)!={'path','bytes','sha256'}
            or type(value['path']) is not str or not value['path'] or '\\' in value['path']
            or Path(value['path']).is_absolute() or '..' in Path(value['path']).parts
            or type(value['bytes']) is not int or value['bytes']<0):
        raise ValueError('Exact source reference fields required')
    _hash(value['sha256'])


def _probe_metadata(value,context):
    from . import coarse_action_features as F,parent_candidate_contract as C
    if type(value) is not dict or set(value)!={'record','reference','source_reference'}:
        raise ValueError('Exact probe metadata fields required')
    record=value['record']
    keys={'schema','parent_frame','source_context','histogram_type','type_path','parent_path','scattering_convention','scattering_path'}
    if type(record) is not dict or set(record)!=keys or record['schema']!=F.PROBE_SCHEMA:
        raise ValueError('Exact probe record fields required')
    for ref in (value['reference'],value['source_reference'],record['parent_frame'],record['source_context']):_source_reference(ref)
    for field in ('type_path','parent_path','scattering_path'):
        path=record[field]
        if (type(path) is not list or not 1<=len(path)<=8
                or any(not(type(k) is str and 1<=len(k)<=100 or type(k) is int and 0<=k<1000)for k in path)):
            raise ValueError('Typed probe source path required')
    conventions=dict(PXC='nuclear_xray',PNT='nuclear_neutron_natural',PNC='nuclear_neutron_natural')
    if (type(record['histogram_type']) is not str or type(record['scattering_convention']) is not str
            or record['histogram_type'] not in conventions
            or record['scattering_convention']!=conventions[record['histogram_type']]
            or record['source_context']!=value['source_reference']
            or record['parent_frame']['sha256']!=context[0]
            or C.digest(dict(record=record,record_reference=value['reference'],source_reference=value['source_reference']))!=context[2]):
        raise ValueError('Probe context or convention differs')


def _catalogue_budget(descriptors,model_bytes,manifest_bytes=0):
    total=sum(v['bytes']for v in descriptors)
    if total>MAX_CATALOGUE_TOTAL_BYTES or total+model_bytes+manifest_bytes>MAX_BUNDLE_BYTES:
        raise ValueError('Cumulative catalogue or bundle byte cap exceeded')


def _model_manifest(models,signatures):
    if type(models) is not dict or not 1<=len(models)<=MAX_ITEMS+1:
        raise ValueError('Bounded exact model manifest required')
    references=[];metadata={}
    for name,entry in models.items():
        if type(name) is not str or _KEY.fullmatch(name) is None or type(entry) is not dict:
            raise ValueError('Typed model manifest required')
        if set(entry)=={'tensor'}:
            if type(entry['tensor']) is not str:raise ValueError('Tensor reference required')
            references.append(entry['tensor'])
        elif set(entry)=={'metadata'} and name=='_extra_state':metadata[name]=K._unatom(entry['metadata'])
        else:raise ValueError('Only model tensors and semantic extra_state allowed')
    if len(references)!=len(set(references)) or set(references)!=set(signatures):
        raise ValueError('Unique complete model tensor references required')
    return metadata


def _reference(raw, reference):
    if (type(reference) is not dict or type(reference.get('bytes')) is not int
            or reference['bytes'] != len(raw) or _hash(reference.get('sha256')) != _sha(raw)):
        raise ValueError('Authenticated byte reference differs')


def admit_owned_checkpoint(owner, documents, checkpoint_files, *, expected_task_id,
                           expected_plan_sha256, expected_updates):
    """Admit exact saved owner documents; performs no filesystem/model operation."""
    if set(owner) != {'plan','intent','completion','result'} or set(documents) != set(owner):
        raise ValueError('Exact owner four and document set required')
    for kind in owner: _reference(documents[kind],owner[kind])
    plan,intent,done,result=(_json(documents[k])for k in ('plan','intent','completion','result'))
    token=intent.get('token');spec=intent.get('spec');command=spec.get('command',[]) if type(spec) is dict else []
    if (type(token) is not str or re.fullmatch(r'[0-9a-f]{32}',token) is None
            or done.get('token')!=token or intent.get('spec_sha256')!=K.digest(spec)
            or done.get('spec_sha256')!=intent.get('spec_sha256')):
        raise ValueError('Intent/completion identity differs')
    for kind in ('intent','completion','result'):
        path=owner[kind].get('path')
        if (type(path) is not str or '..' in Path(path).parts
                or not path.startswith(f'runs/attempts/{expected_task_id}/{token}/')):
            raise ValueError('Owner task/token path differs')
    if (type(command) is not list or command.count('--plan')!=1 or command.count('--plan-sha256')!=1
            or command[command.index('--plan-sha256')+1]!=expected_plan_sha256
            or not command[command.index('--plan')+1].endswith('/'+owner['plan']['path'])):
        raise ValueError('Intent command does not bind the plan')
    if (_hash(expected_plan_sha256)!=owner['plan']['sha256'] or plan.get('task_id')!=expected_task_id
            or intent.get('task_id')!=expected_task_id or done.get('task_id')!=expected_task_id
            or done.get('execution_status')!='succeeded' or done.get('lingering_processes')!=[]
            or done.get('exit_code')!=0 or done.get('interrupted') is not False
            or done.get('scientific_success') is not True or done.get('error') is not None
            or done.get('result_error') is not None
            or result.get('plan_sha256')!=expected_plan_sha256 or result.get('scientific_success') is not True
            or type(expected_updates) is not int or result.get('completed_updates')!=expected_updates):
        raise ValueError('Exact successful final owner required')
    if any(done.get('scientific_result',{}).get(k)!=owner['result'][k]for k in ('bytes','sha256')):
        raise ValueError('Completion did not publish this result')
    if set(checkpoint_files)!={'state.json','arrays.npz'}:raise ValueError('Exact checkpoint pair required')
    prefix=f'checkpoint-{expected_updates:04d}/'
    references={}
    for name,raw in checkpoint_files.items():
        reference=result.get('outputs',{}).get(prefix+name)
        if reference is None:raise ValueError('Final checkpoint is not source-owned output')
        _reference(raw,reference);references[name]=reference
    return result,references


def _layout(value):
    if type(value) is not dict or set(value) != {'dtype','shape','sha256'}:
        raise ValueError('Exact tensor signature required')
    dtype = np.dtype(value['dtype'])
    shape = value['shape']
    if (dtype.hasobject or dtype.fields or dtype.subdtype or dtype.kind not in 'biuf'
            or dtype.itemsize > 8 or dtype.str != value['dtype']
            or type(shape) is not list or len(shape) > 6
            or any(type(n) is not int or not 0 <= n <= 2**24 for n in shape)):
        raise ValueError('Bounded plain numeric tensor required')
    size = math.prod(shape) * dtype.itemsize
    if size > MAX_TENSOR_BYTES: raise ValueError('Tensor allocation cap')
    _hash(value['sha256'])
    return dtype, tuple(shape), size


def read_numeric_archive(raw, signatures):
    """Check ZIP and each NPY layout before allocating/decoding payloads."""
    if (type(raw) is not bytes or not 0 < len(raw) <= MAX_ARCHIVE_BYTES
            or type(signatures) is not dict or not 1 <= len(signatures) <= MAX_ITEMS
            or any(type(k) is not str or _KEY.fullmatch(k) is None for k in signatures)):
        raise ValueError('Bounded numeric archive required')
    layouts = {k: _layout(v) for k,v in signatures.items()}
    if sum(v[2] for v in layouts.values()) > MAX_TOTAL_BYTES: raise ValueError('Total tensor cap')
    result = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        infos = archive.infolist()
        expected = {k+'.npy' for k in signatures}
        if (len(infos) != len(expected) or {v.filename for v in infos} != expected
                or sum(v.file_size for v in infos) > MAX_TOTAL_BYTES + MAX_ITEMS*MAX_HEADER_BYTES):
            raise ValueError('Exact bounded archive inventory required')
        for info in infos:
            key = info.filename[:-4]; dtype, shape, size = layouts[key]
            if (info.flag_bits & 1 or info.is_dir() or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                    or not size <= info.file_size <= size + MAX_HEADER_BYTES):
                raise ValueError('Unsupported or oversized archive item')
            with archive.open(info) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1,0):
                    actual_shape, order, actual_dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=MAX_HEADER_BYTES)
                elif version == (2,0):
                    actual_shape, order, actual_dtype = np.lib.format.read_array_header_2_0(stream, max_header_size=MAX_HEADER_BYTES)
                else: raise ValueError('Unsupported NPY version')
                if (actual_shape != shape or order or actual_dtype != dtype
                        or stream.tell()+size != info.file_size):
                    raise ValueError('NPY header differs from signed tensor layout')
                data = stream.read(size+1)
                if len(data) != size or _sha(data) != signatures[key]['sha256']:
                    raise ValueError('Tensor payload differs')
            array = np.frombuffer(data, dtype=dtype).reshape(shape)
            if dtype.kind == 'f' and not np.isfinite(array).all(): raise ValueError('Nonfinite tensor')
            result[key] = array
    return MappingProxyType(result)


@dataclass(frozen=True)
class ModelPayload:
    arrays: object
    metadata: object
    source_checkpoint_sha256: str
    source_contract_sha256: str


def extract_model(state_bytes, archive_bytes, *, state_reference, archive_reference,
                  expected_contract, expected_model_keys, expected_updates, expected_ages):
    """Called only after external exact owner/result-output admission.

    Every checkpoint tensor is authenticated, including discarded training
    state. The returned payload contains only state_dict model entries.
    """
    _reference(state_bytes, state_reference); _reference(archive_bytes, archive_reference)
    header = _json(state_bytes)
    if (type(expected_updates) is not int or expected_updates < 0
            or header.get('schema') not in (K.SCHEMA,K.STEP_OFFSET_SCHEMA)
            or header.get('complete') is not True or header.get('completed_updates') != expected_updates
            or header.get('contract') != K._atom(expected_contract)
            or header.get('state_sha256') != K.digest(header.get('state'))):
        raise ValueError('Exact complete final checkpoint contract required')
    if header.get('arrays') != dict(path='arrays.npz',bytes=len(archive_bytes),sha256=_sha(archive_bytes)):
        raise ValueError('Checkpoint array reference differs')
    state = header['state']; keys = tuple(expected_model_keys)
    if set(state) != {'model','optimizer','groups','torch_rng','python_rng','numpy_rng','tensors'}:
        raise ValueError('Complete checkpoint state required')
    if (not keys or len(set(keys)) != len(keys) or set(state['model']) != set(keys)
            or any(type(k) is not str or _KEY.fullmatch(k) is None for k in keys)):
        raise ValueError('Exact model state keys required')
    all_arrays = read_numeric_archive(archive_bytes, state['tensors'])
    arrays = {}; metadata = {}
    for name in keys:
        entry = state['model'][name]
        if type(entry) is not dict: raise ValueError('Typed model state entry required')
        if set(entry) == {'tensor'}:
            arrays[name] = all_arrays[entry['tensor']]
        elif set(entry) == {'metadata'} and name == '_extra_state':
            metadata[name] = K._unatom(entry['metadata'])
            _blob(metadata[name])
        else: raise ValueError('Only model tensors and semantic extra_state allowed')
    model_refs=[v['tensor']for v in state['model'].values()if set(v)=={'tensor'}]
    if len(model_refs)!=len(set(model_refs)):raise ValueError('Duplicate model tensor reference')
    if (type(expected_ages) is not dict or set(state['optimizer']) != set(expected_ages)
            or any(type(v) is not int or v < expected_updates for v in expected_ages.values())):
        raise ValueError('Exact optimizer-age provenance required')
    names=[n for group in state['groups'] for n in group['names']]
    if len(names)!=len(set(names)) or set(names)!=set(expected_ages):raise ValueError('Optimizer group provenance differs')
    if header['schema']==K.STEP_OFFSET_SCHEMA:
        if header.get('optimizer_step_offsets')!={n:v-expected_updates for n,v in expected_ages.items()}:
            raise ValueError('Step offsets differ')
    elif any(v!=expected_updates for v in expected_ages.values()):raise ValueError('Legacy checkpoint age differs')
    for name,age in expected_ages.items():
        optimizer=state['optimizer'][name]
        if set(optimizer)!={'step','exp_avg','exp_avg_sq'} or name not in arrays:
            raise ValueError('Exact Adam state fields required')
        step=all_arrays[optimizer['step']['tensor']]
        if step.shape!=() or step.dtype!=np.float32 or float(step)!=age:raise ValueError('Adam step differs')
        for field in ('exp_avg','exp_avg_sq'):
            moment=all_arrays[optimizer[field]['tensor']]
            if moment.shape!=arrays[name].shape or moment.dtype!=arrays[name].dtype:
                raise ValueError('Adam moment layout differs')
    return ModelPayload(MappingProxyType(arrays), MappingProxyType(metadata),
                        _sha(state_bytes), K.digest(expected_contract))


def _catalogue_descriptor(value):
    from . import coarse_action_features as F,typed_intermediate_features as I
    required = {'file','bytes','sha256','identity','context_key','parent_id','probe','actions','catalogue_schema'}
    if type(value) is not dict or set(value) != required: raise ValueError('Explicit catalogue descriptor required')
    if type(value['catalogue_schema']) is not str or value['catalogue_schema'] not in (F.SCHEMA,I.SCHEMA):
        raise ValueError('Unsupported catalogue schema')
    if (type(value['file']) is not str or re.fullmatch(r'catalogue-[0-9]+\.json',value['file']) is None
            or type(value['bytes']) is not int or not 0 < value['bytes'] <= MAX_CATALOGUE_BYTES
            or type(value['actions']) is not int or not 1 <= value['actions'] <= 4099
            or type(value['context_key']) is not list or len(value['context_key']) != 3):
        raise ValueError('Bounded catalogue descriptor required')
    for field in ('sha256','identity','parent_id'): _hash(value[field])
    for part in value['context_key']: _hash(part)
    if value['context_key'][0] != value['parent_id'] or type(value['probe']) is not dict:
        raise ValueError('Parent/probe context mismatch')
    _probe_metadata(value['probe'],value['context_key'])
    return value


def write_bundle(directory, payload, *, input_contract, architecture, source_hashes,
                 runtime, catalogues, provenance):
    """Write once to a caller-owned empty directory; never include training state."""
    directory = Path(directory)
    if (not directory.is_dir() or directory.is_symlink() or any(directory.iterdir())
            or not isinstance(payload,ModelPayload)):
        raise ValueError('Empty regular caller-owned directory required')
    if type(catalogues) is not list or not 1 <= len(catalogues) <= MAX_CATALOGUES:
        raise ValueError('Explicit bounded catalogue set required')
    if type(provenance) is not dict or set(provenance) != {'source_owner_sha256'}:
        raise ValueError('Only source owner digest belongs in inference provenance')
    _hash(provenance['source_owner_sha256'])
    _public_metadata(input_contract,architecture,source_hashes,runtime,dict(payload.metadata))
    if not 1 <= len(payload.arrays) <= MAX_ITEMS:raise ValueError('Model tensor count cap')
    arrays = {}; models = {}; signatures = {};total=0
    for i,(name,array) in enumerate(sorted(payload.arrays.items())):
        if _KEY.fullmatch(name) is None or name.startswith(('optimizer.','rng.','schedule.')):
            raise ValueError('Invalid model-only key')
        key = f't{i:05d}'; signatures[key] = K._signature(array);total+=_layout(signatures[key])[2]
        if total>MAX_TOTAL_BYTES:raise ValueError('Total model tensor cap')
        if not isinstance(array,np.ndarray):raise ValueError('Explicit numeric model array required')
        array=np.array(array,copy=True,order='C')
        arrays[key] = array; models[name] = dict(tensor=key)
    for name,value in payload.metadata.items():
        if name != '_extra_state': raise ValueError('Only semantic extra_state is exportable')
        _inference_metadata(value)
        models[name] = dict(metadata=K._atom(value))
    memory=io.BytesIO();np.savez(memory,**arrays);raw=memory.getvalue()
    read_numeric_archive(raw,signatures)
    descriptors=[]
    for i,(descriptor,data) in enumerate(catalogues):
        descriptor = dict(descriptor,file=f'catalogue-{i}.json'); _catalogue_descriptor(descriptor)
        _reference(data,descriptor)
        if _json(data,MAX_CATALOGUE_BYTES).get('schema')!=descriptor['catalogue_schema']:
            raise ValueError('Catalogue payload schema differs from descriptor')
        descriptors.append(descriptor)
    _catalogue_budget(descriptors,len(raw))
    if len({tuple(x['context_key']) for x in descriptors}) != len(descriptors):
        raise ValueError('Duplicate catalogue context')
    record = dict(schema=SCHEMA,model_file=dict(file='model.npz',bytes=len(raw),sha256=_sha(raw)),
        tensors=signatures,model=models,input_contract=input_contract,architecture=architecture,
        source_hashes=source_hashes,runtime=runtime,catalogues=descriptors,
        provenance=dict(provenance,source_checkpoint_sha256=payload.source_checkpoint_sha256,
                        source_contract_sha256=payload.source_contract_sha256))
    encoded=_blob(record)
    _catalogue_budget(descriptors,len(raw),len(encoded))
    (directory/'model.npz').write_bytes(raw)
    for descriptor,(_,data) in zip(descriptors,catalogues): (directory/descriptor['file']).write_bytes(data)
    (directory/'manifest.json').write_bytes(encoded)
    return _sha(encoded)


def read_bundle(directory, manifest_sha256):
    directory = Path(directory)
    manifest = directory/'manifest.json'
    if directory.is_symlink() or manifest.is_symlink() or manifest.stat().st_size > MAX_JSON_BYTES:
        raise ValueError('Regular bounded manifest required')
    raw=_read_file(manifest,MAX_JSON_BYTES)
    if _sha(raw) != _hash(manifest_sha256): raise ValueError('Manifest differs')
    record=_json(raw)
    if set(record) != {'schema','model_file','tensors','model','input_contract','architecture','source_hashes','runtime','catalogues','provenance'} or record['schema'] != SCHEMA:
        raise ValueError('Exact inference manifest schema required')
    if set(record['provenance']) != {'source_owner_sha256','source_checkpoint_sha256','source_contract_sha256'}:
        raise ValueError('Training state must not enter inference provenance')
    for value in record['provenance'].values(): _hash(value)
    metadata=_model_manifest(record['model'],record['tensors'])
    _public_metadata(record['input_contract'],record['architecture'],record['source_hashes'],record['runtime'],metadata)
    model_ref=record['model_file']
    if (type(model_ref) is not dict or set(model_ref)!={'file','bytes','sha256'} or model_ref['file'] != 'model.npz'
            or type(model_ref['bytes']) is not int or not 0<model_ref['bytes']<=MAX_ARCHIVE_BYTES):
        raise ValueError('Exact bounded model file reference required')
    _hash(model_ref['sha256'])
    descriptors=record['catalogues']
    if type(descriptors) is not list or not 1 <= len(descriptors) <= MAX_CATALOGUES: raise ValueError('Catalogue cap')
    for descriptor in descriptors: _catalogue_descriptor(descriptor)
    _catalogue_budget(descriptors,model_ref['bytes'],len(raw))
    if len({tuple(d['context_key']) for d in descriptors}) != len(descriptors): raise ValueError('Duplicate contexts')
    expected={'manifest.json','model.npz'}|{d['file'] for d in descriptors}
    if {p.name for p in directory.iterdir()} != expected: raise ValueError('Unexpected bundle file')
    blobs={}
    for item in [model_ref]+descriptors:
        p=directory/item['file'];limit=MAX_ARCHIVE_BYTES if item is model_ref else MAX_CATALOGUE_BYTES
        if p.is_symlink() or not p.is_file() or p.stat().st_size > limit: raise ValueError('Regular bounded bundle files required')
        raw=_read_file(p,limit);_reference(raw,item);blobs[item['file']]=raw
    arrays=read_numeric_archive(blobs['model.npz'],record['tensors'])
    model={};metadata={}
    for name,value in record['model'].items():
        if type(name) is not str or _KEY.fullmatch(name) is None: raise ValueError('Model key')
        if set(value)=={'tensor'}: model[name]=arrays[value['tensor']]
        elif set(value)=={'metadata'} and name=='_extra_state':
            metadata[name]=K._unatom(value['metadata']);_inference_metadata(metadata[name])
        else:raise ValueError('Non-model inference field')
    if {v['tensor'] for v in record['model'].values() if set(v)=={'tensor'}} != set(arrays):
        raise ValueError('Unreferenced training tensor in inference bundle')
    if any(name.startswith(('optimizer.','rng.','schedule.')) for name in model):
        raise ValueError('Training state in model namespace')
    return record,ModelPayload(MappingProxyType(model),MappingProxyType(metadata),
        _hash(record['provenance']['source_checkpoint_sha256']),_hash(record['provenance']['source_contract_sha256']))


def restore_model(payload, factory):
    """Trusted code-supplied factory only; never resolved from manifest strings."""
    python_state=random.getstate();numpy_state=np.random.get_state()
    try:
        import torch
        with torch.random.fork_rng(devices=[]),torch.device('cpu'):
            model=factory();expected=model.state_dict();incoming=dict(payload.arrays);incoming.update(payload.metadata)
            if set(expected)!=set(incoming):raise ValueError('Fresh model state keys differ')
            converted={}
            for name,value in expected.items():
                other=incoming[name]
                if isinstance(value,torch.Tensor):
                    if (not isinstance(other,np.ndarray) or tuple(value.shape)!=other.shape
                            or value.detach().numpy().dtype!=other.dtype):raise ValueError('Fresh model dtype/shape differs')
                    converted[name]=torch.from_numpy(other.copy())
                elif K._atom(value)!=K._atom(other):raise ValueError('Fresh semantic extra_state differs')
                else:converted[name]=other
            model.load_state_dict(converted,strict=True);model.eval().requires_grad_(False)
            return model
    finally:
        random.setstate(python_state);np.random.set_state(numpy_state)


def runtime_sources():
    """A fixed code-owned import list, never module names from a manifest."""
    from . import (coarse_action_ranker, coarse_action_features, ragged_candidate_ranker,
                   hierarchical_pair_encoder, typed_intermediate_features,
                   typed_gamma_features, parent_candidate_contract, candidate_weak_set_loss,
                   coarse_action_type, coarse_candidate_action_contract, intermediate_block_systems,
                   invariant_candidate_contract, invariant_displacement_contract, invariant_metric_contract,
                   invariant_subspace, orbit_invariants, parent_metric_boundary, source_rational,
                   static_candidate_descriptors)
    from gpx_recipe.structural_live.optimization import physical_prior_geometry
    from gpx_recipe.preparation import structural_attention_pool
    modules=(sys.modules[__name__], K, coarse_action_ranker, coarse_action_features,
             ragged_candidate_ranker, hierarchical_pair_encoder, typed_intermediate_features,
             typed_gamma_features,parent_candidate_contract,candidate_weak_set_loss,
             coarse_action_type,coarse_candidate_action_contract,intermediate_block_systems,
             invariant_candidate_contract,invariant_displacement_contract,invariant_metric_contract,
             invariant_subspace,orbit_invariants,parent_metric_boundary,source_rational,
             static_candidate_descriptors,physical_prior_geometry,structural_attention_pool)
    return {m.__name__: _sha(Path(m.__file__).read_bytes()) for m in modules}


def affine_input(features, valid, mean, scale):
    """Exact arithmetic order of the qualified original A train-affine input."""
    if (not isinstance(features,np.ndarray) or features.dtype!=np.float32 or features.ndim!=3
            or not 1 <= len(features) <= 32 or features.shape[1]!=3 or not 64 <= features.shape[2] <= 8192
            or not isinstance(valid,np.ndarray) or valid.dtype!=np.bool_
            or valid.shape!=(features.shape[0],features.shape[2]) or not valid.any(axis=1).all()
            or not np.isfinite(features[np.broadcast_to(valid[:,None,:],features.shape)]).all()
            or not isinstance(mean,np.ndarray) or not isinstance(scale,np.ndarray)
            or mean.shape!=(3,1) or scale.shape!=mean.shape or mean.dtype!=np.float32 or scale.dtype!=np.float32
            or not np.isfinite(mean).all() or not np.isfinite(scale).all() or not (scale>0).all()):
        raise ValueError('Bounded qualified shared-asinh input and A affine required')
    safe=np.where(valid[:,None,:],features,np.float32(0))
    safe=(safe-mean)/scale
    result=np.where(valid[:,None,:],safe,0).astype(np.float32)
    if not np.isfinite(result).all():raise ValueError('Affine overflow')
    return result


def _catalogue(value, descriptor):
    from . import coarse_action_features as F,parent_candidate_contract as C,typed_intermediate_features as I
    _catalogue_descriptor(descriptor)
    if type(value) is not dict or value.get('schema')!=descriptor['catalogue_schema']:
        raise ValueError('Catalogue payload schema differs from descriptor')
    if (type(value.get('actions')) is not list or len(value['actions'])!=descriptor['actions']
            or value.get('context_key')!=descriptor['context_key'] or value.get('identity')!=descriptor['identity']
            or value.get('metadata',{}).get('probe')!=descriptor['probe']):
        raise ValueError('Catalogue context, probe or identity differs')
    actions=[]
    for a in value['actions']:
        if (type(a.get('operations')) is not list or not 1<=len(a['operations'])<=F.MAX_OPERATIONS
                or type(a.get('values')) is not list):raise ValueError('Bounded action array layout required')
        actions.append(F.ActionFeatures(tuple(a['key']),tuple(a['group']),F._array(a['values'],(F.ACTION_WIDTH,)),
            F._array(a['operations'],(len(a['operations']),F.OPERATION_WIDTH)),tuple(a['aliases'])))
    catalogue_type=I.TypedIntermediateCatalogue if descriptor['catalogue_schema']==I.SCHEMA else F.FeatureCatalogue
    cat=catalogue_type(tuple(value['context_key']),F._array(value['parent_features'],(F.PARENT_WIDTH,)),
        tuple(actions),tuple(C.freeze(x)for x in value['unscored']),C.freeze(value['metadata']),value['identity'])
    cat.check()
    probe=descriptor['probe']
    if set(probe)!={'record','reference','source_reference'}:raise ValueError('Source-bound probe metadata required')
    if C.digest(dict(record=probe['record'],record_reference=probe['reference'],source_reference=probe['source_reference']))!=cat.context_key[2]:
        raise ValueError('Probe identity differs')
    if probe['record']['parent_frame']['sha256']!=cat.context_key[0]:raise ValueError('Probe parent differs')
    return cat


class CoarsePredictor:
    def __init__(self, model, manifest, catalogues):
        self._model=model;self._manifest=manifest;self._catalogues=MappingProxyType(catalogues)

    def predict(self, features, valid, *, context_key, probe_identity, histogram_type, input_contract_identity):
        import torch
        from . import coarse_action_ranker as S,candidate_weak_set_loss as W
        context=tuple(context_key)
        if context not in self._catalogues:raise ValueError('Context not in explicitly verified bundle')
        cat=self._catalogues[context]
        if (context[2]!=probe_identity or cat.metadata['probe']['record']['histogram_type']!=histogram_type
                or input_contract_identity!=self._model.input_contract.identity):
            raise ValueError('Explicit probe/grid/input contract differs')
        if features.shape[-1]!=len(self._model.input_contract.q_edges)-1:raise ValueError('Grid length differs')
        transformed=affine_input(features,valid,self._model.frozen_A_mean.numpy(),self._model.frozen_A_scale.numpy())
        with torch.inference_mode():
            embedding=self._model.encoder.embedding(torch.from_numpy(transformed),torch.from_numpy(valid.copy()))
            logits=self._model._score_context(embedding,cat,S.CHUNK_ACTIONS)
            groups=tuple(sorted({a.group for a in cat.actions}))
            indices=[[i for i,a in enumerate(cat.actions)if a.group==g]for g in groups]
            working=logits.to(torch.float64);working=working-working.amax(dim=1,keepdim=True)
            probs=torch.softmax(W._group_scores(working,indices),dim=1)
        if not torch.isfinite(logits).all() or not torch.isfinite(probs).all():raise ValueError('Nonfinite inference output')
        return dict(action_logits=logits.numpy().copy(),probabilities=probs.numpy().copy(),
                    groups=groups,action_keys=tuple(a.key for a in cat.actions),context_key=context,
                    unscored=cat.unscored,score_semantics=SCORE_SEMANTICS)


def _load_predictor(directory, manifest_sha256, *, expected_contexts):
    """Explicit verified context allowlist; no inferred or newly compiled parent."""
    import torch
    from . import coarse_action_ranker as S,ragged_candidate_ranker as R
    record,payload=read_bundle(directory,manifest_sha256)
    if (record['source_hashes']!=runtime_sources() or record['runtime']!=dict(torch=torch.__version__,numpy=np.__version__)
            or record['architecture']!=dict(name=S.ARCHITECTURE,head_kind='bilinear')):
        raise ValueError('Exact source/runtime/architecture required')
    contexts=tuple(tuple(v)for v in expected_contexts)
    if len(set(contexts))!=len(contexts) or set(contexts)!={tuple(v['context_key'])for v in record['catalogues']}:
        raise ValueError('Out-of-band verified catalogue set required')
    ic=record['input_contract']
    contract=R.input_contract(np.array(ic['q_edges'],dtype=np.float64),transform_identity=ic['transform_identity'])
    if contract.identity!=ic['identity']:raise ValueError('Input contract identity differs')
    def factory():
        model=S.network(contract,head_kind='bilinear').float()
        model.register_buffer('frozen_A_mean',torch.empty((3,1),dtype=torch.float32))
        model.register_buffer('frozen_A_scale',torch.empty((3,1),dtype=torch.float32))
        return model
    model=restore_model(payload,factory)
    for p in model.parameters():
        if p.device.type!='cpu' or p.requires_grad:raise ValueError('Frozen CPU model required')
    cats={}
    for item in record['catalogues']:
        # JSON was byte-bound above; bounded total and per-action layout precede array construction.
        raw=_read_file(Path(directory)/item['file'],MAX_CATALOGUE_BYTES)
        _reference(raw,item)
        value=_json(raw,MAX_CATALOGUE_BYTES)
        cats[tuple(item['context_key'])]=_catalogue(value,item)
    return CoarsePredictor(model,record,cats)


def load_predictor(directory, manifest_sha256, *, expected_contexts):
    """Preserve all caller RNG streams, including any admission/load failure."""
    python_state=random.getstate();numpy_state=np.random.get_state()
    try:
        import torch
        with torch.random.fork_rng(devices=[]):
            return _load_predictor(directory,manifest_sha256,expected_contexts=expected_contexts)
    finally:
        random.setstate(python_state);np.random.set_state(numpy_state)
