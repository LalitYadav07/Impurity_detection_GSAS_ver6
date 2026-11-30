import copy
import inspect
import textwrap
import numpy as np
import pytest
import torch

from benchmarks.structural_campaign import coarse_action_ranker_direction as N
from benchmarks.structural_campaign import coarse_action_ranker as S
from benchmarks.structural_campaign import coarse_action_features as F
from benchmarks.structural_campaign import ragged_candidate_ranker as R
from test_coarse_action_features import inputs as feature_inputs


@pytest.fixture(autouse=True)
def one_thread():
    old=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def contract():return R.input_contract(np.linspace(.5,8,257),transform_identity='a'*64)


def make(direction=None,head_kind='bilinear'):
    torch.manual_seed(317)
    return S.network(contract(),head_kind=head_kind) if direction is None else N.network(contract(),d_direction=direction,head_kind=head_kind)


def arrays():
    gen=torch.Generator().manual_seed(41)
    b=torch.randn((2,1,256),generator=gen);c=b+.02*torch.randn((2,1,256),generator=gen)
    return torch.cat((b,c,c-b),dim=1),torch.ones((2,256),dtype=torch.bool)


def catalogue():return F.compile_features(**feature_inputs())


def call(m,x,v,cat):return m(x,v,row_contexts=[cat.context_key]*2,catalogues={cat.context_key:cat})


@pytest.mark.parametrize('head_kind',['bilinear','concat'])
def test_false_is_exact_original_factory_state_and_rng(head_kind):
    old=make(head_kind=head_kind);state=torch.get_rng_state().clone();new=make(False,head_kind=head_kind)
    assert type(old).__name__==type(new).__name__
    assert torch.equal(state,torch.get_rng_state())
    assert old.get_extra_state()==new.get_extra_state()
    assert old.state_dict().keys()==new.state_dict().keys()
    for key,value in old.state_dict().items():
        if isinstance(value,torch.Tensor):assert torch.equal(value,new.state_dict()[key])
        else:assert value==new.state_dict()[key]


def test_both_modes_keep_all88_initial_values_and_rng():
    old=make();rng=torch.get_rng_state().clone();new=make(True)
    a=dict(old.named_parameters());b=dict(new.named_parameters())
    assert len(a)==len(b)==88
    assert sum(v.numel()for v in a.values())==sum(v.numel()for v in b.values())==441058
    assert set(a)==set(b)
    assert all(torch.equal(a[k],b[k])for k in a)
    assert torch.equal(rng,torch.get_rng_state())
    assert new.encoder.local[0].in_channels==3


def test_implicit_legacy_default_matches_BASE_concat():
    torch.manual_seed(317);old=S.network(contract());rng=torch.get_rng_state().clone()
    torch.manual_seed(317);new=N.network(contract())
    assert old.head_kind==new.head_kind=='concat'
    assert torch.equal(rng,torch.get_rng_state()) and old.get_extra_state()==new.get_extra_state()
    assert old.state_dict().keys()==new.state_dict().keys()
    assert all(torch.equal(p,dict(new.named_parameters())[n])for n,p in old.named_parameters())
    assert N.description()==S.description()


@pytest.mark.parametrize('direction',[False,True])
def test_one_encoder_initialization_only(monkeypatch,direction):
    calls=[];old=S.H.network;new=N.DIRECTION.network
    def old_call(*a,**kw):calls.append('old');return old(*a,**kw)
    def new_call(*a,**kw):calls.append(('new',kw['d_direction']));return new(*a,**kw)
    monkeypatch.setattr(S.H,'network',old_call);monkeypatch.setattr(N.DIRECTION,'network',new_call)
    make(direction)
    assert calls==[('new',direction)]


def test_false_logits_loss_and_all_gradients_match():
    a=make().train();b=make(False).train();x,v=arrays();cat=catalogue()
    target=[[cat.actions[0].group],[cat.actions[-1].group]]
    torch.manual_seed(71);left=call(a,x,v,cat);rng=torch.get_rng_state().clone()
    la=S.weak_loss(left,target)['weighted_mean'];la.backward()
    torch.manual_seed(71);right=call(b,x,v,cat);lb=N.weak_loss(right,target)['weighted_mean'];lb.backward()
    assert torch.equal(left.contexts[0].scores,right.contexts[0].scores)
    assert torch.equal(la,lb) and torch.equal(rng,torch.get_rng_state())
    assert all(torch.equal(p.grad,dict(b.named_parameters())[n].grad)for n,p in a.named_parameters())


@pytest.mark.parametrize('chunk',[1,2,32])
def test_head_logits_and_loss_unchanged_for_same_embeddings(chunk):
    a=make().eval();b=make(True).eval();cat=catalogue();observed=torch.randn(2,128)
    aa=a._score_context(observed,cat,chunk);bb=b._score_context(observed,cat,chunk)
    assert torch.equal(aa,bb)
    aa.square().mean().backward();bb.square().mean().backward()
    assert all(torch.equal(p.grad,dict(b.named_parameters())[n].grad)for n,p in a.named_parameters()if not n.startswith('encoder.'))
    assert N.weak_loss is S.weak_loss and N.ContextScores is S.ContextScores and N.ScoredBatch is S.ScoredBatch


def test_public_direction_forward_backward_preserves_catalogue():
    m=make(True).train();x,v=arrays();cat=catalogue();out=call(m,x,v,cat)
    assert len(out.contexts)==1 and out.contexts[0].action_keys==tuple(a.key for a in cat.actions)
    assert out.contexts[0].declared_groups==tuple(a.group for a in cat.actions)
    loss=N.weak_loss(out,[[cat.actions[0].group],[cat.actions[-1].group]])['weighted_mean'];loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in m.parameters())


def test_direction_amplitude_is_original_and_B_C_are_unchanged():
    old=make().eval();new=make(True).eval();x,v=arrays();cat=catalogue();seen={}
    hooks=[]
    for name,m in [('old',old),('new',new)]:
        hooks += [m.encoder.amplitude.register_forward_pre_hook(lambda _,a,k=name:seen.__setitem__(k+'a',a[0].clone())),
                  m.encoder.local[0].register_forward_pre_hook(lambda _,a,k=name:seen.__setitem__(k+'x',a[0].clone()))]
    try:call(old,x,v,cat);call(new,x,v,cat)
    finally:
        for h in hooks:h.remove()
    assert torch.equal(seen['olda'],seen['newa'])
    assert torch.equal(seen['oldx'][:,:2],seen['newx'][:,:2])
    assert not torch.equal(seen['oldx'][:,2],seen['newx'][:,2])


def test_new_extra_state_and_normalization_digest_survive_extraction():
    old=make();new=make(True);extra=new.get_extra_state()
    assert extra['architecture']==N.ARCHITECTURE!=old.get_extra_state()['architecture']
    assert extra['encoder_normalization']==N.DIRECTION.input_contract()
    assert extra['joint_input_identity']!=extra['input_contract_identity']
    assert 'encoder.'+N.DIRECTION.DIRECTION_DIGEST_KEY in new.state_dict()
    assert 'encoder.'+N.DIRECTION.DIRECTION_STATE_KEY in new.state_dict()


@pytest.mark.parametrize('strict',[False,True])
def test_cross_mode_checkpoint_rejected(strict):
    a=make(False);b=make(True)
    with pytest.raises(ValueError):b.load_state_dict(a.state_dict(),strict=strict)
    with pytest.raises(ValueError):a.load_state_dict(b.state_dict(),strict=strict)


@pytest.mark.parametrize('strict',[False,True])
def test_factory_bare_encoder_cross_load_rejected(strict):
    # This guarantee belongs to these factory-produced encoders, not arbitrary
    # raw BASE models whose historical strict=False behavior is unchanged.
    a=make(False).encoder;b=make(True).encoder
    with pytest.raises(ValueError):a.load_state_dict(b.state_dict(),strict=strict)
    with pytest.raises(ValueError):b.load_state_dict(a.state_dict(),strict=strict)


def test_new_state_roundtrip_is_exact():
    a=make(True).eval();b=make(True).eval();b.load_state_dict(copy.deepcopy(a.state_dict()))
    x,v=arrays();cat=catalogue()
    assert torch.equal(call(a,x,v,cat).contexts[0].scores,call(b,x,v,cat).contexts[0].scores)


def test_contract_corruption_rejected_before_forward_and_load():
    m=make(True);x,v=arrays();cat=catalogue();state=copy.deepcopy(m.state_dict())
    m.encoder._input_normalization_contract['relative_floor']=.1
    with pytest.raises(ValueError):call(m,x,v,cat)
    with pytest.raises(ValueError):m.load_state_dict(state,strict=False)


@pytest.mark.parametrize('bad',[1,None,'true'])
def test_explicit_mode_required(bad):
    with pytest.raises(ValueError):N.network(contract(),d_direction=bad)


def test_new_mode_only_bilinear_and_description_scope():
    with pytest.raises(ValueError):N.network(contract(),d_direction=True,head_kind='concat')
    assert N.description(d_direction=False)==S.description()
    d=N.description(d_direction=True,head_kind='bilinear')
    assert d['supported_device_types']==['cpu'] and d['normalization_float64_intermediates']
    assert 'encoder_CPU_synthetic_qualified' not in d


def test_canonical_factory_imports_qualified_encoder_module():
    assert N.DIRECTION.__name__ == 'benchmarks.structural_campaign.hierarchical_pair_encoder_direction'
