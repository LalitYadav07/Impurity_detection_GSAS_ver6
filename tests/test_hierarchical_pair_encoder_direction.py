import copy
import pytest
import torch
from benchmarks.structural_campaign import hierarchical_pair_encoder as L
from benchmarks.structural_campaign import hierarchical_pair_encoder_direction as D


@pytest.fixture(autouse=True)
def one_thread():
    old=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def model(module=L,direction=False):
    torch.manual_seed(317)
    return (module.network(4,d_direction=direction) if module is D else module.network(4)).eval()


def inputs():
    generator=torch.Generator().manual_seed(44)
    x=torch.randn((2,3,256),generator=generator)
    valid=torch.ones((2,256),dtype=torch.bool)
    valid[0,:12]=False;valid[1,-14:]=False
    return x,valid


def statistics(x,valid):
    safe=x.masked_fill(~valid[:,None,:],0.)
    peak=safe.abs().amax(-1,keepdim=True).clamp_min(torch.finfo(x.dtype).tiny)
    squared=(safe/peak).square().sum(-1)/valid.sum(-1,keepdim=True)
    positive=squared>0
    rms=peak[:,:,0]*torch.where(positive,torch.sqrt(torch.where(positive,squared,torch.ones_like(squared))),torch.zeros_like(squared))
    shared=rms[:,:2].amax(1,keepdim=True).clamp_min(1e-4)
    return safe,rms,shared


def capture(m,x,valid):
    got={}
    def first(_,args):got['spatial']=args[0].detach().clone()
    def amplitude(_,args):got['amplitude']=args[0].detach().clone()
    handles=[m.encoder.local[0].register_forward_pre_hook(first),m.encoder.amplitude.register_forward_pre_hook(amplitude)]
    try:got['logits']=m(x,valid)
    finally:
        for h in handles:h.remove()
    return got


def test_default_matches_legacy_bitwise_and_rng():
    a=model();rng=torch.get_rng_state().clone();b=model(D)
    assert torch.equal(rng,torch.get_rng_state())
    assert a.state_dict().keys()==b.state_dict().keys()
    assert all(torch.equal(a.state_dict()[k],v)for k,v in b.state_dict().items())
    x,v=inputs();aa=capture(a,x,v);bb=capture(b,x,v)
    assert all(torch.equal(aa[k],bb[k])for k in aa)
    assert D.description()==L.description()


def test_direction_preserves_initial_parameters_rng_and_channel_count():
    a=model();rng=torch.get_rng_state().clone();b=model(D,True)
    assert torch.equal(rng,torch.get_rng_state())
    assert dict(a.named_parameters()).keys()==dict(b.named_parameters()).keys()
    assert all(torch.equal(p,dict(b.named_parameters())[k])for k,p in a.named_parameters())
    assert b.encoder.local[0].in_channels==3
    assert b._portable_architecture==D.DIRECTION_ARCHITECTURE!=a._portable_architecture


def test_original_amplitudes_and_reference_channels_exact():
    a=model();b=model(D,True);x,v=inputs()
    aa=capture(a,x,v);bb=capture(b,x,v)
    assert torch.equal(aa['amplitude'],bb['amplitude'])
    assert torch.equal(aa['spatial'][:,:2],bb['spatial'][:,:2])
    safe,rms,shared=statistics(x,v)
    expected=(safe[:,2:3].double()/torch.maximum(rms[:,2:3].double(),D.RELATIVE_FLOOR*shared.double())[:,:,None]).float()
    assert torch.equal(bb['spatial'][:,2:3],expected)


def test_D_direction_scaling_above_floor_and_amplitude_retention():
    x,v=inputs();x[:,2]*=.1
    a=capture(model(D,True),x,v);xx=x.clone();xx[:,2]*=20
    b=capture(model(D,True),xx,v)
    assert torch.allclose(a['spatial'][:,2],b['spatial'][:,2],rtol=2e-7,atol=2e-7)
    assert torch.equal(a['spatial'][:,:2],b['spatial'][:,:2])
    assert torch.equal(a['amplitude'][:,:2],b['amplitude'][:,:2])
    assert torch.all(b['amplitude'][:,2]>a['amplitude'][:,2])


def test_relative_floor_damps_without_thresholding():
    x=torch.ones((1,3,256));x[:,2]=1e-6;v=torch.ones((1,256),dtype=torch.bool)
    safe,rms,shared=statistics(x,v);spatial,amp=D.direction_inputs(safe,v,rms,shared)
    assert torch.allclose(spatial[:,2],torch.full((1,256),.01),atol=2e-9,rtol=1e-7)
    assert torch.all(spatial[:,2]!=0)
    assert torch.equal(amp,torch.log1p(rms/shared))


def test_zero_D_stays_zero_and_matches_legacy():
    x,v=inputs();x[:,2]=0
    a=capture(model(),x,v);b=capture(model(D,True),x,v)
    assert torch.count_nonzero(b['spatial'][:,2])==0
    assert torch.equal(a['amplitude'],b['amplitude'])
    assert torch.equal(a['logits'],b['logits'])


def test_masked_nan_inf_removed_before_arithmetic_and_zero_gradients():
    x,v=inputs();baseline=capture(model(D,True),x,v)
    x[0,:,~v[0]]=float('nan');x[1,:,~v[1]]=float('inf');x.requires_grad_()
    m=model(D,True);got=capture(m,x,v)
    assert torch.equal(baseline['logits'],got['logits'])
    assert torch.count_nonzero(got['spatial'].masked_select(~v[:,None,:]))==0
    got['logits'].sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.count_nonzero(x.grad.masked_select(~v[:,None,:]))==0


@pytest.mark.parametrize('before,current,difference',[
    (0.,0.,0.),(1e-38,2e-38,1e-44),(1.,1.,1e-44),
    (0.,0.,1e38),(1e38,2e38,1e38),(1e-30,1e-30,-3e38),
])
def test_extreme_finite_inputs_and_gradients(before,current,difference):
    x=torch.empty((1,3,256));x[:,0]=before;x[:,1]=current;x[:,2]=difference;x.requires_grad_()
    v=torch.ones((1,256),dtype=torch.bool);m=model(D,True)
    with torch.no_grad():m.encoder.amplitude.weight.fill_(.01)
    got=capture(m,x,v)
    assert torch.isfinite(got['spatial']).all() and torch.isfinite(got['amplitude']).all()
    assert torch.isfinite(got['logits']).all()
    got['logits'].square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all()for p in m.parameters())


def test_direct_original_amplitude_loss_has_finite_extreme_gradients():
    x=torch.zeros((1,3,256));x[:,2]=3e38;x.requires_grad_();v=torch.ones((1,256),dtype=torch.bool)
    safe,rms,shared=statistics(x,v);spatial,amp=D.direction_inputs(safe,v,rms,shared)
    expected=torch.log1p(rms.double()/shared.double()).float()
    assert torch.equal(amp,expected)
    (amp.sum()+spatial.square().mean()).backward()
    assert torch.isfinite(x.grad).all()


def test_checkpoint_roundtrip_and_cross_schema_rejection():
    a=model(D,True);b=model(D,True);state=copy.deepcopy(a.state_dict());b.load_state_dict(state)
    x,v=inputs();assert torch.equal(a(x,v),b(x,v))
    with pytest.raises(ValueError):a.load_state_dict(model().state_dict(),strict=False)
    with pytest.raises(ValueError):model(D).load_state_dict(state,strict=False)


def test_exact_frozen_legacy_rejects_direction_checkpoint():
    with pytest.raises(RuntimeError):model().load_state_dict(model(D,True).state_dict())


def test_signed_D_direction_is_preserved():
    x,v=inputs();a=capture(model(D,True),x,v);x[:,2]*=-1;b=capture(model(D,True),x,v)
    assert torch.equal(a['amplitude'],b['amplitude'])
    assert torch.equal(a['spatial'][:,2],-b['spatial'][:,2])


@pytest.mark.parametrize('marker',[torch.tensor([1]),torch.tensor([2.]),torch.tensor(2),torch.tensor([2,2])])
def test_bad_checkpoint_identity(marker):
    m=model(D,True);state=copy.deepcopy(m.state_dict());state['encoder.'+D.DIRECTION_STATE_KEY]=marker
    with pytest.raises(ValueError):m.load_state_dict(state)


def test_extracted_encoder_keeps_contract_and_rejects_old_state():
    new=model(D,True).encoder;old=model().encoder
    assert D.DIRECTION_STATE_KEY in new.state_dict()
    assert D.DIRECTION_DIGEST_KEY in new.state_dict()
    assert new._input_normalization_contract==D.input_contract()
    with pytest.raises(ValueError):new.load_state_dict(old.state_dict(),strict=False)
    with pytest.raises(ValueError):model(D).encoder.load_state_dict(new.state_dict(),strict=False)


def test_wrapped_encoder_rejects_old_state_even_non_strict():
    new=torch.nn.Module();new.encoder=model(D,True).encoder
    old=torch.nn.Module();old.encoder=model().encoder
    with pytest.raises(ValueError):new.load_state_dict(old.state_dict(),strict=False)


def test_default_training_output_rng_and_gradient_parity():
    a=model().train();b=model(D).train();x,v=inputs()
    torch.manual_seed(901);aa=a(x,v);end=torch.get_rng_state().clone();aa.square().mean().backward()
    torch.manual_seed(901);bb=b(x,v);bb.square().mean().backward()
    assert torch.equal(aa,bb) and torch.equal(end,torch.get_rng_state())
    assert all(torch.equal(p.grad,dict(b.named_parameters())[k].grad)for k,p in a.named_parameters())


def test_input_contract_has_new_identity_and_fixed_numerical_floor():
    contract=D.input_contract()
    assert contract['architecture']==D.DIRECTION_ARCHITECTURE
    assert contract['relative_floor']==1e-4 and contract['additional_channels']==0


def test_changed_floor_rejected_on_forward(monkeypatch):
    m=model(D,True);x,v=inputs();monkeypatch.setattr(D,'RELATIVE_FLOOR',2e-4)
    with pytest.raises(ValueError,match='floor/formula/input'):m(x,v)


def test_same_version_future_floor_rejects_old_checkpoint(monkeypatch):
    state=copy.deepcopy(model(D,True).state_dict());architecture=D.DIRECTION_ARCHITECTURE
    monkeypatch.setattr(D,'RELATIVE_FLOOR',2e-4);future=model(D,True)
    assert future._portable_architecture==architecture
    with pytest.raises(ValueError,match='floor/formula'):future.load_state_dict(state,strict=False)


@pytest.mark.parametrize('operation',['forward','load'])
def test_mutated_python_contract_rejected(operation):
    m=model(D,True);state=copy.deepcopy(m.state_dict());x,v=inputs()
    m.encoder._input_normalization_contract['spatial_D']='D / shared_RMS'
    with pytest.raises(ValueError,match='floor/formula/input'):
        if operation=='forward':m(x,v)
        else:m.load_state_dict(state,strict=False)


def test_corrupt_persistent_digest_rejected_on_load():
    m=model(D,True);state=copy.deepcopy(m.state_dict());state['encoder.'+D.DIRECTION_DIGEST_KEY][0]^=1
    with pytest.raises(ValueError,match='floor/formula'):m.load_state_dict(state,strict=False)


def test_marker_without_full_contract_is_not_loadable():
    m=model(D,True);state=copy.deepcopy(m.state_dict());del state['encoder.'+D.DIRECTION_DIGEST_KEY]
    with pytest.raises(ValueError,match='floor/formula'):m.load_state_dict(state,strict=False)


def test_corrupt_persistent_digest_rejected_on_forward():
    m=model(D,True);x,v=inputs();getattr(m.encoder,D.DIRECTION_DIGEST_KEY)[0]^=1
    with pytest.raises(ValueError,match='Persisted'):m(x,v)


def test_changed_formula_implementation_rejected(monkeypatch):
    m=model(D,True);x,v=inputs();original=D.direction_inputs
    def alternative(safe,valid,rms,shared):
        return original(safe,valid,rms,shared)
    monkeypatch.setattr(D,'direction_inputs',alternative)
    with pytest.raises(ValueError,match='floor/formula/input'):m(x,v)


def test_future_formula_rejects_checkpoint_with_same_version(monkeypatch):
    old=copy.deepcopy(model(D,True).state_dict());original=D.direction_inputs
    def future_formula(safe,valid,rms,shared):
        return original(safe,valid,rms,shared)
    monkeypatch.setattr(D,'direction_inputs',future_formula)
    future=model(D,True)
    with pytest.raises(ValueError,match='floor/formula'):future.load_state_dict(old,strict=False)


def test_description_and_option_contract():
    d=D.description(d_direction=True)
    assert d['D_relative_floor']==1e-4 and d['additional_input_channels']==0
    assert d['floor_is_detectability_threshold'] is False and d['accuracy_qualified'] is False
    with pytest.raises(ValueError):D.network(4,d_direction=1)
    with pytest.raises(ValueError):D.description(d_direction=1)


@pytest.mark.parametrize('bad', ['nonfinite','empty_support','dtype','shape'])
def test_existing_input_guards_preserved(bad):
    x,v=inputs()
    if bad=='nonfinite':x[0,0,30]=float('inf')
    if bad=='empty_support':v[0]=False
    if bad=='dtype':x=x.double()
    if bad=='shape':x=x[:,:2]
    with pytest.raises(ValueError):model(D,True)(x,v)


def test_canonical_import_keeps_qualified_normalization_identity():
    assert D.__name__ == 'benchmarks.structural_campaign.hierarchical_pair_encoder_direction'
    assert D._contract_digest(D.input_contract()).hex() == 'a1728ac4fcd47df7c79d656725a7f801e9bd6b96eda0d14771d175e897b7d784'
