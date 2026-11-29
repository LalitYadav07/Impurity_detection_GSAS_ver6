"""Read-only fixed-endpoint checkpoint proof; no models or optimizers created.

Pure validation accepts decoded NumPy payloads. Optional inspect() uses only
Torch weights_only deserialization, guarded against construction/execution.
Epoch/batch position is derived from the bound schedule, not a saved cursor.
"""
import hashlib
import math
import numpy as np

SCHEMA='radar-readonly-final-checkpoint-semantics/v1'


def tensor_record(value):
    if type(value)is not np.ndarray or value.dtype.hasobject or not np.isfinite(value).all():
        raise ValueError('Finite plain tensor arrays required')
    return dict(dtype=value.dtype.str,shape=list(value.shape),sha256=hashlib.sha256(value.tobytes(order='C')).hexdigest())


def _primitives(value):
    if isinstance(value,np.ndarray):tensor_record(value)
    elif isinstance(value,dict):
        for v in value.values():_primitives(v)
    elif isinstance(value,(list,tuple)):
        for v in value:_primitives(v)
    elif value is None or type(value)in(bool,int,str):return
    elif type(value)is float and math.isfinite(value):return
    else:raise ValueError('Finite primitive/array checkpoint state required')


def schedule_position(schedule,*,updates=10560):
    if (type(schedule)is not np.ndarray or schedule.dtype!=np.int64 or schedule.shape!=(60,11259)
            or type(updates)is not int or updates!=10560):
        raise ValueError('Exact bound sixty-epoch TRAIN schedule required')
    ordered=np.sort(schedule[0])
    if (ordered<0).any()or len(np.unique(ordered))!=11259 or any(not np.array_equal(np.sort(row),ordered)for row in schedule):
        raise ValueError('Every epoch must retain the same unique TRAIN rows')
    batches=(schedule.shape[1]+63)//64
    if batches*len(schedule)!=updates:raise ValueError('Schedule endpoint differs')
    return dict(serialized_epoch_cursor=False,serialized_batch_cursor=False,derivation='Bound schedule and unchanged original 64-row training loop',
        schedule_array_sha256=tensor_record(schedule)['sha256'],training_row_set_sha256=tensor_record(ordered)['sha256'],
        epochs_completed=60,batches_per_epoch=batches,next_batch_in_next_epoch=0,last_batch_rows=59,
        completed_updates=updates,all_epoch_memberships_equal=True)


def validate(initial,final,weights,*,lane,updates=10560):
    if lane not in('A','B','aux','periodic')or type(updates)is not int or updates!=10560:
        raise ValueError('Declared fixed10560 experiment required')
    keys={'model','optimizer','cpu_rng','parameter_names','optimizer_class'}
    if set(initial)!=keys or set(final)!=keys:raise ValueError('Exact checkpoint payload keys required')
    _primitives(initial);_primitives(final)
    count=70 if lane in('A','B')else 72
    names=initial['parameter_names']
    if (type(names)is not list or len(names)!=count or len(set(names))!=count or any(type(n)is not str or not n for n in names)
            or final['parameter_names']!=names or names!=list(initial['model'])or list(initial['model'])!=list(final['model'])or list(weights)!=list(final['model'])
            or set(names)!=set(final['model'])):
        raise ValueError('Original model/parameter/exported tensor names and order required')
    if initial['optimizer_class']!='torch.optim.adamw.AdamW'or final['optimizer_class']!=initial['optimizer_class']:
        raise ValueError('Original AdamW class required')
    headers={}
    for name,before in initial['model'].items():
        a,b,c=tensor_record(before),tensor_record(final['model'][name]),tensor_record(weights[name])
        if a['dtype']!=b['dtype']or a['shape']!=b['shape']or b!=c:raise ValueError('Final tensor/exported weights or initial layout differ')
        headers[name]=b
    first,last=initial['optimizer'],final['optimizer']
    if set(first)!={'state','param_groups'}or set(last)!=set(first)or first['state']:
        raise ValueError('Original empty Adam state required')
    groups=first['param_groups'];expected_groups=[list(range(70))]if count==70 else[list(range(70)),[70,71]]
    if (type(groups)is not list or len(groups)!=len(expected_groups)or last['param_groups']!=groups
            or [g.get('params')for g in groups]!=expected_groups
            or any(type(i)is not int for g in groups for i in g['params'])):
        raise ValueError('Original parameter groups and hyperparameters changed')
    for g in groups:
        if (g.get('lr')!=.001 or g.get('weight_decay')!=.0001 or list(g.get('betas',()))!=[.9,.999]
                or g.get('eps')!=1e-8 or g.get('amsgrad')is not False or g.get('maximize')is not False):
            raise ValueError('Fixed original AdamW settings differ')
    if count==72 and (names[-2:]!=['mode_head.weight','mode_head.bias']or headers[names[-2]]['shape']!=[76,128]or headers[names[-1]]['shape']!=[76]):
        raise ValueError('Original auxiliary head layout required')
    ids=[i for group in groups for i in group['params']]
    if set(last['state'])!=set(ids):raise ValueError('Missing or extra updated Adam parameter state')
    states=[]
    for index,name in zip(ids,names):
        value=last['state'][index]
        if set(value)!={'step','exp_avg','exp_avg_sq'}:raise ValueError('Exact Adam moments required')
        step=value['step']
        if type(step)is not np.ndarray or step.shape!=()or step.dtype!=np.float32 or float(step)!=updates:
            raise ValueError('Adam step differs from10560; do not normalize it')
        a,b=tensor_record(value['exp_avg']),tensor_record(value['exp_avg_sq']);h=headers[name]
        if a['dtype']!=h['dtype']or b['dtype']!=h['dtype']or a['shape']!=h['shape']or b['shape']!=h['shape']or(value['exp_avg_sq']<0).any():
            raise ValueError('Adam moment layout/value differs')
        states.append(dict(parameter_id=index,parameter_name=name,step=updates,exp_avg=a,exp_avg_sq=b))
    for value in(initial['cpu_rng'],final['cpu_rng']):
        if type(value)is not np.ndarray or value.dtype!=np.uint8 or value.ndim!=1 or value.shape!=initial['cpu_rng'].shape or not value.size:
            raise ValueError('Original CPU RNG layout required')
    return dict(schema=SCHEMA,passed=True,lane=lane,completed_updates=updates,model_tensors=headers,parameter_names=names,
        optimizer_class=final['optimizer_class'],param_groups=groups,optimizer_states=states,cpu_rng=tensor_record(final['cpu_rng']),
        initial_cpu_rng=tensor_record(initial['cpu_rng']),all_state_finite=True,final_weights_bitwise_equal=True,
        model_constructions=0,optimizer_constructions=0,model_forwards=0,optimizer_steps=0,
        serialized_model_class=False,model_class_authority='Bound original MODEL/AUX source plus initial named tensor layout')


def inspect(initial_path,final_path,final_weights_path,*,lane):
    import torch
    from unittest.mock import patch
    if torch.__version__!='2.5.1':raise ValueError('Pinned Torch2.5.1 CPU decoder required')
    def convert(value):
        if isinstance(value,torch.Tensor):
            if value.device.type!='cpu':raise ValueError('CPU-only decoded payload required')
            return value.detach().numpy().copy()
        if isinstance(value,dict):return {k:convert(v)for k,v in value.items()}
        if isinstance(value,list):return [convert(v)for v in value]
        if isinstance(value,tuple):return tuple(convert(v)for v in value)
        return value
    def forbidden(*args,**kwargs):raise RuntimeError('Read-only checkpoint decoder cannot construct or execute models/optimizers')
    with patch.object(torch.nn.Module,'__init__',forbidden),patch.object(torch.nn.Module,'__call__',forbidden),patch.object(torch.optim.Optimizer,'__init__',forbidden),patch.object(torch.optim.AdamW,'step',forbidden):
        initial=convert(torch.load(initial_path,map_location='cpu',weights_only=True))
        final=convert(torch.load(final_path,map_location='cpu',weights_only=True))
    with np.load(final_weights_path,allow_pickle=False)as z:weights={k:z[k].copy()for k in z.files}
    return validate(initial,final,weights,lane=lane)
