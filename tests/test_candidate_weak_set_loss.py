import pytest
import torch
import math
from benchmarks.structural_campaign.candidate_weak_set_loss import group_balanced_nll as _loss
PID='f'*64
def loss(scores,ids,groups,targets,**kw):
    return _loss(scores,[(PID,x*64)for x in ids],groups,targets,row_parent_ids=[PID]*len(targets),**kw)

def call(s,ids=('a','b','c'),groups=((1,1,1),(1,1,1),(2,1,1)),target=(((1,1,1),),)):
    return loss(s,ids,groups,target,coverage_all=[True]*len(target))
def test_equal_group_mass_not_number_of_charts():
    r=call(torch.zeros((1,3),dtype=torch.float64));assert torch.allclose(r['weighted_mean'],torch.log(torch.tensor(2.,dtype=torch.float64)))
def test_partial_positive_set_uses_all_known_groups():
    s=torch.tensor([[1000.,999.,-1000.]],dtype=torch.float64,requires_grad=True);r=call(s,target=(((1,1,1),(2,1,1)),));assert r['weighted_mean']==0;r['weighted_mean'].backward();assert torch.isfinite(s.grad).all()
def test_extreme_scores_and_gradients():
    s=torch.tensor([[-10000.,-9999.,10000.]],dtype=torch.float64,requires_grad=True);r=call(s);assert torch.isfinite(r['weighted_mean']);r['weighted_mean'].backward();assert torch.isfinite(s.grad).all()and s.grad.abs().sum()>0
def test_exact_candidate_duplication_is_invariant():
    s=torch.tensor([[1.,2.,3.]],dtype=torch.float64);a=call(s);b=call(torch.tensor([[1.,2.,3.,1.]],dtype=torch.float64),ids=('a','b','c','a'),groups=((1,1,1),(1,1,1),(2,1,1),(1,1,1)));assert torch.equal(a['weighted_mean'],b['weighted_mean'])
def test_candidate_permutation_is_bitwise_invariant():
    s=torch.tensor([[1.,2.,3.]],dtype=torch.float64);a=call(s);b=call(s[:,[2,0,1]],ids=('c','a','b'),groups=((2,1,1),(1,1,1),(1,1,1)));assert torch.equal(a['weighted_mean'],b['weighted_mean'])
def test_conflicting_duplicate_rejected():
    with pytest.raises(ValueError):call(torch.tensor([[1.,2.,3.]]),ids=('a','a','c'))
def test_missing_group_never_dropped():
    with pytest.raises(ValueError):call(torch.zeros((1,3)),target=(((1,1,1),(15,2,1)),))
def test_explicit_partial_coverage_rejected():
    with pytest.raises(ValueError):loss(torch.zeros((1,1)),['a'],[(1,1,1)],[[(1,1,1)]],coverage_all=[False])
def test_nonfinite_rejected():
    with pytest.raises(ValueError):call(torch.tensor([[float('nan'),0.,0.]]))
def test_unrepresentable_loss_is_rejected():
    with pytest.raises(ValueError):call(torch.tensor([[-1e308,-1e308,1e308]],dtype=torch.float64))
def test_unrepresentable_centered_group_is_rejected_even_for_max_target():
    with pytest.raises(ValueError):call(torch.tensor([[1e308,1e308,-1e308]],dtype=torch.float64))
def test_empty_positive_rejected():
    with pytest.raises(ValueError):call(torch.zeros((1,3)),target=((),))
def test_row_weights_and_no_fine_chart_supervision():
    s=torch.tensor([[1.,2.,3.],[3.,2.,1.]],dtype=torch.float64);r=loss(s,['a','b','c'],[(1,1,1),(1,1,1),(2,1,1)],[[(1,1,1)],[(2,1,1)]],coverage_all=[True,True],sample_weight=torch.tensor([1.,0.],dtype=torch.float64));assert r['weighted_mean']==r['loss_per_row'][0]and not r['fine_chart_supervised']
def test_large_finite_weights_normalized_without_overflow():
    r=loss(torch.tensor([[1.,2.,3.],[1.,2.,3.]],dtype=torch.float64),['a','b','c'],[(1,1,1),(1,1,1),(2,1,1)],[[(1,1,1)],[(1,1,1)]],coverage_all=[True,True],sample_weight=torch.tensor([1e308,1e308],dtype=torch.float64))
    assert torch.isfinite(r['weighted_mean'])and r['weighted_mean']==r['loss_per_row'][0]
@pytest.mark.parametrize('dtype,value',[(torch.float32,1e20),(torch.float64,1e300)])
def test_uniform_huge_shift_preserves_log_group_count_and_gradient(dtype,value):
    s=torch.full((1,3),value,dtype=dtype,requires_grad=True);r=call(s)
    assert torch.allclose(r['weighted_mean'],torch.log(torch.tensor(2.,dtype=torch.float64)))
    r['weighted_mean'].backward();assert torch.isfinite(s.grad).all()and s.grad.abs().sum()>0
def test_float32_extreme_target_difference_uses_float64_work():
    s=torch.tensor([[-3e38,-3e38,3e38]],dtype=torch.float32,requires_grad=True);r=call(s)
    assert torch.isfinite(r['weighted_mean'])and r['weighted_mean']>1e38
    r['weighted_mean'].backward();assert torch.isfinite(s.grad).all()
def test_same_coarse_keys_cannot_mix_parents():
    with pytest.raises(ValueError):_loss(torch.zeros((1,2)),[(PID,'a'*64),('e'*64,'b'*64)],[(1,1,1),(1,1,1)],[[(1,1,1)]],row_parent_ids=[PID],coverage_all=[True])
def test_row_parent_must_match_inventory():
    with pytest.raises(ValueError):_loss(torch.zeros((1,1)),[(PID,'a'*64)],[(1,1,1)],[[(1,1,1)]],row_parent_ids=['e'*64],coverage_all=[True])

def test_full_source_plus_three_query_capacity_is_not_truncated():
    scores = torch.zeros((1, 4099), dtype=torch.float32, requires_grad=True)
    ids = [(PID, f'{i:064x}') for i in range(4099)]
    groups = [(1 + i % 2, 1, 1) for i in range(4099)]
    result = _loss(scores, ids, groups, [[(1, 1, 1)]], row_parent_ids=[PID], coverage_all=[True])
    assert float(result['weighted_mean']) == pytest.approx(math.log(2), abs=1e-14)
    result['weighted_mean'].backward()
    assert torch.isfinite(scores.grad).all()

def test_capacity_above4099_is_rejected_before_group_reduction():
    scores = torch.zeros((1, 4100), dtype=torch.float32)
    with pytest.raises(ValueError, match='Complete bounded'):
        _loss(scores, [(PID, f'{i:064x}') for i in range(4100)], [(1, 1, 1)]*4100,
            [[(1, 1, 1)]], row_parent_ids=[PID], coverage_all=[True])
