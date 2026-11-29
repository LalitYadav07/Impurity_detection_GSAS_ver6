import pytest

torch=pytest.importorskip('torch')
from benchmarks.structural_campaign import hierarchical_pair_encoder as h


@pytest.fixture(autouse=True)
def single_thread():
    old=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def inputs(length=256,partial=False):
    g=torch.Generator().manual_seed(91)
    b=torch.randn((2,1,length),generator=g);c=b+.03*torch.randn((2,1,length),generator=g)
    values=torch.cat((b,c,c-b),1)
    valid=torch.ones((2,length),dtype=torch.bool)
    if partial:valid[:,100:130]=False
    return values,valid


def test_three_input_contract_and_feature_shape():
    torch.manual_seed(1);model=h.network(7).eval();x,m=inputs()
    with torch.no_grad():
        assert model(x,m).shape==(2,7)
        assert model.encoder.embedding(x,m).shape==(2,h.FEATURES)
    assert model._portable_architecture==h.ARCHITECTURE
    assert model.encoder.local[0].in_channels==3
    assert h.description()['additional_input_channels']==0


def test_invalid_values_cannot_change_prediction():
    model=h.network(3).eval();x,m=inputs(partial=True);changed=x.clone()
    changed.masked_fill_(~m[:,None,:],float('nan'))
    with torch.no_grad():
        torch.testing.assert_close(model(x,m),model(changed,m),rtol=0,atol=0)


def test_zero_difference_has_finite_input_and_parameter_gradients():
    model=h.network(3);x,m=inputs();x[:,1,:]=x[:,0,:];x[:,2,:]=0
    x.requires_grad_();model(x,m).square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_every_attention_stage_and_readout_receive_gradients():
    model=h.network(5);x,m=inputs(partial=True)
    model(x,m).square().mean().backward()
    for block in [model.encoder.local[0],model.encoder.residual[0],model.encoder.local_attention,
                  model.encoder.global_attention[0],model.encoder.global_attention[1],
                  model.encoder.query_attention,model.head]:
        assert any(p.grad is not None and torch.count_nonzero(p.grad)>0 for p in block.parameters())


def test_whole_masked_attention_windows_are_safe():
    model=h.network(3).eval();x,m=inputs(512);m[:,150:400]=False
    with torch.no_grad():assert torch.isfinite(model(x,m)).all()


def test_no_remaining_receptive_field_is_rejected():
    model=h.network(3);x,m=inputs();m[:]=False;m[:,100]=True
    with pytest.raises(ValueError,match='receptive'):model(x,m)


@pytest.mark.parametrize('damage',['channels','mask_type','all_masked','nonfinite','too_short'])
def test_bad_inputs_are_rejected(damage):
    model=h.network(3);x,m=inputs()
    if damage=='channels':x=x[:,:2,:]
    if damage=='mask_type':m=m.float()
    if damage=='all_masked':m[:]=False
    if damage=='nonfinite':x[0,0,1]=float('nan')
    if damage=='too_short':x=x[:,:,:32];m=m[:,:32]
    with pytest.raises(ValueError):model(x,m)


def test_zero_input_is_finite_and_backpropagates():
    model=h.network(3);x=torch.zeros((1,3,256),requires_grad=True);m=torch.ones((1,256),dtype=torch.bool)
    model(x,m).sum().backward()
    assert torch.isfinite(x.grad).all()


def test_deterministic_eval_for_fixed_seed_without_mutating_inputs():
    x,m=inputs();saved=x.clone();torch.manual_seed(9);left=h.network(3).eval()
    torch.manual_seed(9);right=h.network(3).eval()
    with torch.no_grad():torch.testing.assert_close(left(x,m),right(x,m),rtol=0,atol=0)
    torch.testing.assert_close(x,saved,rtol=0,atol=0)


def test_parameter_roundtrip_preserves_eval():
    x,m=inputs();left=h.network(3).eval();right=h.network(3).eval()
    right.load_state_dict(left.state_dict(),strict=True)
    with torch.no_grad():torch.testing.assert_close(left(x,m),right(x,m),rtol=0,atol=0)


def test_large_finite_intensities_have_stable_rms():
    model=h.network(3).eval();x,m=inputs();large=x*1e20
    with torch.no_grad():
        torch.testing.assert_close(model(x,m),model(large,m),atol=2e-6,rtol=2e-5)


def test_nondivisible_length_keeps_exact_input_grid():
    model=h.network(3).eval();x,m=inputs(269,partial=True)
    with torch.no_grad():
        result=model(x,m)
    assert result.shape==(2,3) and torch.isfinite(result).all()


def test_mask_erosion_matches_independent_receptive_field_enumeration():
    model=h.network(3).eval();x,m=inputs(512,partial=True)
    expected=m[0].tolist()
    for kernel,stride,padding in [(9,1,4),(7,2,3),(5,2,2),(5,1,2),(3,1,1),(5,1,2),(3,1,1)]:
        length=(len(expected)+2*padding-kernel)//stride+1
        expected=[all(expected[i] for i in range(j*stride-padding,j*stride-padding+kernel)
                      if 0<=i<len(expected)) for j in range(length)]
    captured=[]
    handle=model.encoder.local_attention.register_forward_pre_hook(lambda _,args:captured.append(args[1].detach().clone()))
    try:
        with torch.no_grad():model(x,m)
    finally:handle.remove()
    assert len(captured)==1
    torch.testing.assert_close(captured[0][0],torch.tensor(expected,dtype=torch.bool),rtol=0,atol=0)


def test_invalid_input_locations_have_zero_gradient():
    model=h.network(3);x,m=inputs(partial=True);x.requires_grad_()
    model(x,m).square().mean().backward()
    assert torch.count_nonzero(x.grad.masked_select(~m[:,None,:]))==0
