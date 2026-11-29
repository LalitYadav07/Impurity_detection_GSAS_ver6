"""A matching pair of edited LR fields must not redefine a resumed schedule."""
import copy
import io
import json
import math
import warnings

import numpy as np
import pytest

torch=pytest.importorskip('torch')
from gpx_recipe.preparation import structural_training_checkpoint as checkpoint
from gpx_recipe.preparation.structural_attention import network


def state(directory,completed=0,minimum=.00001):
    model=network(4)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=4,eta_min=minimum)
    rng=np.random.default_rng(15);visited=np.zeros(20,bool)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        for _ in range(completed):scheduler.step()
    checkpoint.save(directory,'a'*64,model,optimizer,scheduler,rng,visited,
        warmup=200 if completed else 40,epochs=completed,
        history=[dict(epoch=i+1,checkpoint_eligible=False) for i in range(completed)],
        best=None,selected_epoch=None,best_key=None,elapsed_seconds=1.)
    # A fresh caller always constructs the original optimizer and scheduler.
    original=network(4)
    opt=torch.optim.AdamW(original.parameters(),lr=.0003,weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=4,eta_min=minimum)
    return original,opt,schedule,rng,visited


def edit(directory,change):
    path=directory/'training-checkpoint.npz'
    with np.load(io.BytesIO(path.read_bytes()),allow_pickle=False) as source:
        arrays={key:source[key] for key in source.files}
    metadata=json.loads(arrays['metadata'].tobytes());change(metadata)
    arrays['metadata']=np.frombuffer(json.dumps(metadata,allow_nan=False).encode(),np.uint8)
    np.savez(path,**arrays)


def restore(directory,values):
    return checkpoint.restore(directory,'a'*64,*values,epochs=4,warmup_steps=200)


@pytest.mark.parametrize('completed',[0,1,3,4])
def test_mutually_matching_lr_edits_fail_before_any_state_changes(tmp_path,completed):
    values=state(tmp_path,completed);model,opt,scheduler,rng,visited=values
    parameters={name:value.clone() for name,value in model.state_dict().items()}
    before_rng=torch.get_rng_state().clone();before_numpy=copy.deepcopy(rng.bit_generator.state)
    before_schedule=copy.deepcopy(scheduler.state_dict());before_opt=copy.deepcopy(opt.state_dict())
    def change(metadata):
        lr=metadata['optimizer_groups'][0]['lr']*.5
        metadata['optimizer_groups'][0]['lr']=lr;metadata['scheduler']['_last_lr']=[lr]
    edit(tmp_path,change)
    with pytest.raises(ValueError,match='learning rate differs'):
        restore(tmp_path,values)
    assert all(torch.equal(value,model.state_dict()[name]) for name,value in parameters.items())
    assert torch.equal(before_rng,torch.get_rng_state()) and rng.bit_generator.state==before_numpy
    assert scheduler.state_dict()==before_schedule and opt.state_dict()==before_opt
    assert not visited.any()


@pytest.mark.parametrize('completed',[0,1,3,4])
def test_unmodified_completed_boundary_restores(tmp_path,completed):
    values=state(tmp_path,completed)
    result=restore(tmp_path,values)
    expected,_=checkpoint._scheduled_learning_rate(.0003,.00001,4,completed)
    assert result['epochs']==completed
    assert values[1].param_groups[0]['lr']==expected


@pytest.mark.parametrize('field,value',[('last_epoch',True),('_step_count',True),('T_max',5),('eta_min',.00002)])
def test_changed_scheduler_progress_and_settings_fail(tmp_path,field,value):
    values=state(tmp_path,1)
    edit(tmp_path,lambda metadata:metadata['scheduler'].__setitem__(field,value))
    with pytest.raises(ValueError,match='learning-rate schedule'):
        restore(tmp_path,values)


def test_warmup_rate_is_exact_but_epoch_rounding_is_bounded(tmp_path):
    values=state(tmp_path,0)
    def change(metadata):
        lr=math.nextafter(metadata['optimizer_groups'][0]['lr'],0.)
        metadata['optimizer_groups'][0]['lr']=lr;metadata['scheduler']['_last_lr']=[lr]
    edit(tmp_path,change)
    with pytest.raises(ValueError,match='learning rate differs'):restore(tmp_path,values)
    values=state(tmp_path,3);edit(tmp_path,change)
    restore(tmp_path,values)


def test_zero_floor_restores_only_at_its_correct_epoch(tmp_path):
    values=state(tmp_path,4,minimum=0.)
    result=restore(tmp_path,values)
    assert result['epochs']==4 and values[1].param_groups[0]['lr']==0.
    values=state(tmp_path,3,minimum=0.)
    def change(metadata):
        metadata['optimizer_groups'][0]['lr']=0.
        metadata['scheduler']['_last_lr']=[0.]
    edit(tmp_path,change)
    with pytest.raises(ValueError,match='learning rate differs'):restore(tmp_path,values)


@pytest.mark.parametrize('period',[1,4,60,1000])
def test_recurrence_matches_actual_torch_schedule(period):
    parameter=torch.nn.Parameter(torch.zeros(1))
    optimizer=torch.optim.AdamW([parameter],lr=.0003)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=period,eta_min=.00001)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        for completed in range(period+1):
            expected,bound=checkpoint._scheduled_learning_rate(.0003,.00001,period,completed)
            assert abs(optimizer.param_groups[0]['lr']-expected)<=bound
            if completed<period:scheduler.step()
