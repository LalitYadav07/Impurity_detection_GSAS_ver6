from copy import deepcopy
import numpy as np
import pytest
from benchmarks.structural_campaign import final_checkpoint_semantics as F


def payloads(lane='A'):
    n=70 if lane in('A','B')else 72
    names=['p'+str(i)for i in range(n)]
    if n==72:names[-2:]=['mode_head.weight','mode_head.bias']
    model={x:np.zeros((76,128)if x=='mode_head.weight'else(76,)if x=='mode_head.bias'else(2,),np.float32)for x in names}
    params=[list(range(70))]if n==70 else[list(range(70)),[70,71]]
    groups=[dict(params=p,lr=.001,weight_decay=.0001,betas=(.9,.999),eps=1e-8,amsgrad=False,maximize=False)for p in params]
    initial=dict(model=model,optimizer=dict(state={},param_groups=groups),cpu_rng=np.arange(8,dtype=np.uint8),parameter_names=names,optimizer_class='torch.optim.adamw.AdamW')
    final=deepcopy(initial)
    for i,x in enumerate(names):
        final['model'][x]+=1
        final['optimizer']['state'][i]=dict(step=np.array(10560.,np.float32),exp_avg=np.ones_like(model[x]),exp_avg_sq=np.ones_like(model[x]))
    weights=deepcopy(final['model']);return initial,final,weights


@pytest.mark.parametrize('lane',['A','B','aux','periodic'])
def test_all_original_layouts_are_read_only_and_weight_exact(lane):
    a,b,w=payloads(lane);before=deepcopy(b);r=F.validate(a,b,w,lane=lane)
    assert r['passed']and all(s['step']==10560 for s in r['optimizer_states'])
    assert len(r['model_tensors'])==(70 if lane in('A','B')else 72)
    for k in b['model']:assert np.array_equal(b['model'][k],before['model'][k])
    assert r['model_constructions']==r['optimizer_steps']==0


@pytest.mark.parametrize('change',[
 lambda a,b,w:b['optimizer']['state'][0].update(step=np.array(10559.,np.float32)),
 lambda a,b,w:b['optimizer']['state'].pop(0),
 lambda a,b,w:b['optimizer']['param_groups'][0].update(lr=.002),
 lambda a,b,w:w['p0'].__setitem__(0,17),
 lambda a,b,w:b['optimizer']['state'][0]['exp_avg_sq'].__setitem__(0,-1),
 lambda a,b,w:b['model']['p0'].__setitem__(0,np.nan),
 lambda a,b,w:b['parameter_names'].reverse(),
 lambda a,b,w:b.update(cpu_rng=np.zeros(2,np.uint8)),
 lambda a,b,w:a['optimizer']['state'].update({0:{}}),
])
def test_bad_state_is_classified_not_normalized(change):
    a,b,w=payloads();change(a,b,w)
    with pytest.raises(ValueError):F.validate(a,b,w,lane='A')


def test_nonidentical_export_order_rejected():
    a,b,w=payloads();w=dict(reversed(list(w.items())))
    with pytest.raises(ValueError,match='order'):F.validate(a,b,w,lane='A')


def test_exact_epoch_boundary_is_derived_and_missing_cursor_not_invented():
    schedule=np.tile(np.arange(11259,dtype=np.int64),(60,1))
    proof=F.schedule_position(schedule)
    assert proof['epochs_completed']==60 and proof['next_batch_in_next_epoch']==0
    assert proof['batches_per_epoch']==176 and proof['last_batch_rows']==59
    assert not proof['serialized_epoch_cursor']and not proof['serialized_batch_cursor']
    schedule[59,-1]=-1
    with pytest.raises(ValueError):F.schedule_position(schedule)
