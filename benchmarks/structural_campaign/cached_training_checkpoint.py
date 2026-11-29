"""Atomic CPU AdamW checkpoints using numeric NPZ plus typed JSON metadata.

No model construction, training, pickle, or data loading occurs here. Callers
must save only after committing a complete optimizer update and schedule index.
"""
from pathlib import Path
import hashlib
import json
import math
import os
import random
import uuid

import numpy as np

SCHEMA = 'radar-cached-training-checkpoint/v1'
STEP_OFFSET_SCHEMA = 'radar-cached-training-checkpoint/v2-step-offsets'
MAX_BYTES = 128 * 1024**2
MAX_EXACT_STEP = 2**24


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _atom(value):
    if value is None or type(value) in (bool, str, int):
        return dict(type=type(value).__name__, value=value)
    if type(value) is float and math.isfinite(value):
        return dict(type='float', value=value)
    if type(value) in (tuple, list):
        return dict(type=type(value).__name__, value=[_atom(v) for v in value])
    if type(value) is dict and all(type(k) is str for k in value):
        return dict(type='dict', value={k:_atom(v) for k,v in value.items()})
    raise ValueError('Only finite typed JSON metadata is supported')


def _unatom(value):
    kind, data = value['type'], value['value']
    if kind in ('NoneType','bool','str','int','float'):
        if _atom(data) != value: raise ValueError('Malformed typed scalar')
        return data
    if kind in ('tuple','list'):
        data=[_unatom(v) for v in data]
        return tuple(data) if kind=='tuple' else data
    if kind=='dict': return {k:_unatom(v) for k,v in data.items()}
    raise ValueError('Unknown metadata type')


def _signature(a):
    a=np.asarray(a)
    if a.dtype.hasobject or a.dtype.kind not in 'biuf': raise ValueError('Numeric non-object arrays required')
    if a.dtype.kind=='f' and not np.isfinite(a).all(): raise ValueError('Nonfinite checkpoint tensor')
    return dict(dtype=a.dtype.str,shape=list(a.shape),sha256=hashlib.sha256(a.tobytes(order='C')).hexdigest())


def _sync_directory(path):
    descriptor=os.open(path,os.O_RDONLY)
    try:os.fsync(descriptor)
    finally:os.close(descriptor)


def _capture(model, optimizer):
    import torch
    if type(optimizer) is not torch.optim.AdamW: raise ValueError('Exact CPU AdamW required')
    arrays={}; tensor_meta={}
    def tensor(value):
        if not isinstance(value,torch.Tensor) or value.device.type!='cpu': raise ValueError('CPU tensors required')
        a=value.detach().contiguous().numpy().copy(); key=f'a{len(arrays):05d}'
        arrays[key]=a;tensor_meta[key]=_signature(a)
        return dict(tensor=key)
    state={k:tensor(v) if isinstance(v,torch.Tensor) else dict(metadata=_atom(v)) for k,v in model.state_dict().items()}
    named=dict(model.named_parameters()); by_id={id(v):k for k,v in named.items()}
    groups=[]; used=[]
    for group in optimizer.param_groups:
        names=[by_id.get(id(v)) for v in group['params']]
        if any(n is None for n in names) or len(set(names))!=len(names):raise ValueError('Optimizer parameters must have unique model names')
        used.extend(names)
        groups.append(dict(names=names,settings=_atom({k:v for k,v in group.items() if k!='params'})))
    if len(set(used))!=len(used):raise ValueError('Parameter repeated across optimizer groups')
    opt={}
    if any(by_id.get(id(parameter)) not in used for parameter in optimizer.state):
        raise ValueError('Optimizer state outside declared groups')
    for name in used:
        parameter=named[name]
        if parameter not in optimizer.state:continue
        values=optimizer.state[parameter]
        opt[name]={k:tensor(values[k]) if isinstance(values[k],torch.Tensor) else dict(metadata=_atom(values[k])) for k in sorted(values)}
    rng=tensor(torch.random.get_rng_state())
    numpy_state=np.random.get_state()
    nk=f'a{len(arrays):05d}';arrays[nk]=numpy_state[1].copy();tensor_meta[nk]=_signature(arrays[nk])
    meta=dict(model=state,optimizer=opt,groups=groups,torch_rng=rng,python_rng=_atom(random.getstate()),
        numpy_rng=dict(kind=numpy_state[0],keys=dict(tensor=nk),position=int(numpy_state[2]),has_gauss=int(numpy_state[3]),cached_gaussian=float(numpy_state[4])),
        tensors=tensor_meta)
    return arrays,meta


def fingerprint(model,optimizer):
    """Stable tensor/optimizer/RNG fingerprint, independent of ZIP timestamps."""
    return digest(_capture(model,optimizer)[1])


def _step_offsets(offsets, names, completed_updates):
    """Explicit optimizer history at continuation step zero, never inferred."""
    if offsets is None:
        return None
    if (type(offsets) is not dict or set(offsets) != set(names)
            or any(type(k) is not str or type(v) is not int or v < 0
                   or v + completed_updates > MAX_EXACT_STEP for k, v in offsets.items())):
        raise ValueError('Exact nonnegative step offsets for every optimizer parameter required')
    return {name: offsets[name] for name in names}


def save(directory, model, optimizer, *, completed_updates, contract, schedule,
         step_offsets=None):
    """Save a committed update; explicit offsets support newly unfrozen layers.

    The default retains the original v1 contract. A v2 continuation declares
    each parameter's pre-existing Adam history: e.g. head=6000, new tail=0.
    Offsets do not alter optimizer state or reset its bias-correction counters.
    """
    import torch
    if type(completed_updates)is not int or completed_updates<0:raise ValueError('Committed nonnegative update index required')
    if not isinstance(schedule,np.ndarray) or schedule.dtype!=np.int64 or schedule.ndim!=2 or not 0<=completed_updates<=len(schedule):
        raise ValueError('Exact int64 complete schedule required')
    _atom(contract)
    arrays,state=_capture(model,optimizer)
    names = [name for group in state['groups'] for name in group['names']]
    offsets = _step_offsets(step_offsets, names, completed_updates)
    if offsets is not None and any(completed_updates + offsets[name] > 0
                                   and name not in state['optimizer'] for name in names):
        raise ValueError('Positive optimizer history requires saved AdamW state')
    by_id = {id(parameter): name for name, parameter in model.named_parameters()}
    for parameter,values in optimizer.state.items():
        step=values.get('step')
        expected = completed_updates + (offsets[by_id[id(parameter)]] if offsets is not None else 0)
        if step is None or step.numel()!=1 or float(step)!=expected:
            raise ValueError('AdamW step differs from committed schedule index')
    schedule_signature=_signature(schedule)
    directory=Path(directory)
    if directory.exists():raise ValueError('Committed checkpoint may not be overwritten')
    directory.parent.mkdir(parents=True,exist_ok=True)
    staging=directory.with_name('.'+directory.name+'.pending-'+uuid.uuid4().hex);staging.mkdir()
    try:
        data=staging/'arrays.npz'
        with data.open('xb') as stream:
            np.savez(stream,**arrays);stream.flush();os.fsync(stream.fileno())
        if data.stat().st_size>MAX_BYTES:raise ValueError('Checkpoint byte bound exceeded')
        header=dict(schema=SCHEMA if offsets is None else STEP_OFFSET_SCHEMA,complete=True,completed_updates=completed_updates,contract=_atom(contract),
            schedule=schedule_signature,state=state,state_sha256=digest(state),
            arrays=dict(path='arrays.npz',bytes=data.stat().st_size,sha256=hashlib.sha256(data.read_bytes()).hexdigest()),
            torch_version=torch.__version__)
        if offsets is not None:
            header['optimizer_step_offsets'] = offsets
        with (staging/'state.json').open('x') as stream:
            json.dump(header,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
        _sync_directory(staging)
        os.replace(staging,directory)
        _sync_directory(directory.parent)
    except BaseException:
        # An incomplete staging directory is not a checkpoint and remains evidence.
        raise
    return header


def restore(directory,model,optimizer,*,contract,schedule,step_offsets=None):
    import torch
    directory=Path(directory)
    if directory.is_symlink()or directory.name.startswith('.')or'.pending-'in directory.name:
        raise ValueError('Only a published checkpoint directory is admissible')
    header=json.loads((directory/'state.json').read_bytes())
    expected_schema = SCHEMA if step_offsets is None else STEP_OFFSET_SCHEMA
    if (header.get('schema')!=expected_schema or header.get('complete')is not True
            or header['contract']!=_atom(contract) or header['schedule']!=_signature(schedule)
            or type(header['completed_updates'])is not int or not 0<=header['completed_updates']<=len(schedule)
            or header['state_sha256']!=digest(header['state'])):
        raise ValueError('Checkpoint contract/schedule/commit differs')
    state = header['state']
    names = [name for group in state['groups'] for name in group['names']]
    offsets = _step_offsets(step_offsets, names, header['completed_updates'])
    saved_offsets = (_step_offsets(header.get('optimizer_step_offsets'), names,
                                   header['completed_updates']) if offsets is not None else None)
    if ((offsets is None and 'optimizer_step_offsets' in header)
            or (offsets is not None and saved_offsets != offsets)):
        raise ValueError('Checkpoint optimizer step offsets differ')
    ref=header['arrays'];path=directory/ref['path']
    if ref['path']!='arrays.npz' or path.is_symlink() or ref['bytes']>MAX_BYTES:
        raise ValueError('Confined bounded checkpoint required')
    raw=path.read_bytes()
    if len(raw)!=ref['bytes'] or hashlib.sha256(raw).hexdigest()!=ref['sha256']:raise ValueError('Checkpoint bytes changed')
    with np.load(path,allow_pickle=False)as archive:
        if set(archive.files)!=set(header['state']['tensors']):raise ValueError('Checkpoint tensor inventory differs')
        arrays={k:archive[k].copy() for k in archive.files}
    for k,a in arrays.items():
        if _signature(a)!=header['state']['tensors'][k]:raise ValueError('Checkpoint tensor signature differs')
    def unpack(value):
        if set(value)=={'tensor'}:return torch.from_numpy(arrays[value['tensor']].copy())
        if set(value)=={'metadata'}:return _unatom(value['metadata'])
        raise ValueError('Malformed checkpoint value')
    current=model.state_dict();incoming={k:unpack(v)for k,v in state['model'].items()}
    if set(current)!=set(incoming):raise ValueError('Model inventory differs')
    for k,v in current.items():
        n=incoming[k]
        if isinstance(v,torch.Tensor):
            if not isinstance(n,torch.Tensor)or v.shape!=n.shape or v.dtype!=n.dtype:raise ValueError('Model shape/dtype differs')
        elif _atom(v)!=_atom(n):raise ValueError('Model semantic extra-state differs')
    # Check groups, names, and settings before modifying either live state.
    named=dict(model.named_parameters());lookup={id(v):k for k,v in named.items()}
    if type(optimizer)is not torch.optim.AdamW or len(optimizer.param_groups)!=len(state['groups']):raise ValueError('AdamW groups differ')
    optimizer_state=optimizer.state_dict();ids={}
    for live,indices,saved in zip(optimizer.param_groups,optimizer_state['param_groups'],state['groups']):
        names=[lookup.get(id(v))for v in live['params']]
        if names!=saved['names'] or _atom({k:v for k,v in live.items()if k!='params'})!=saved['settings']:
            raise ValueError('Optimizer parameter order/settings differ')
        ids.update(zip(names,indices['params']))
    if not set(state['optimizer'])<=set(ids):raise ValueError('Unknown optimizer parameter state')
    if offsets is not None and any(header['completed_updates'] + offsets[name] > 0
                                   and name not in state['optimizer'] for name in ids):
        raise ValueError('Positive optimizer history requires saved AdamW state')
    restored={ids[name]:{k:unpack(v)for k,v in values.items()}for name,values in state['optimizer'].items()}
    for name,index in ids.items():
        if index not in restored:
            continue
        values=restored[index]
        if set(values)-{'step','exp_avg','exp_avg_sq','max_exp_avg_sq'}:raise ValueError('Unknown AdamW state')
        expected = header['completed_updates'] + (offsets[name] if offsets is not None else 0)
        if 'step' not in values or values['step'].numel()!=1 or float(values['step'])!=expected:
            raise ValueError('AdamW step differs from committed schedule index')
    rng=unpack(state['torch_rng'])
    if rng.dtype!=torch.uint8 or rng.ndim!=1:raise ValueError('Exact CPU RNG bytes required')
    # Shape validation for Adam moments is also performed before loading.
    for name,values in state['optimizer'].items():
        for key in ('exp_avg','exp_avg_sq','max_exp_avg_sq'):
            if key in values:
                t=unpack(values[key])
                if t.shape!=named[name].shape or t.dtype!=named[name].dtype:raise ValueError('AdamW moment layout differs')
    model.load_state_dict(incoming,strict=True)
    optimizer.load_state_dict(dict(state=restored,param_groups=optimizer_state['param_groups']))
    torch.random.set_rng_state(rng)
    random.setstate(_unatom(state['python_rng']))
    nr=state['numpy_rng'];np.random.set_state((nr['kind'],arrays[nr['keys']['tensor']].copy(),nr['position'],nr['has_gauss'],nr['cached_gaussian']))
    if fingerprint(model,optimizer)!=header['state_sha256']:raise ValueError('Restored state is not byte-identical')
    return header['completed_updates']
