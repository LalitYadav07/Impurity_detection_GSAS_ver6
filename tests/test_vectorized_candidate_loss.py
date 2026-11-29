import pytest
import torch

from benchmarks.structural_campaign import candidate_weak_set_loss as W

PID = 'a'*64


def compare(monkeypatch, scores, ids, groups, targets, weight=None):
    fast = scores.clone().requires_grad_()
    slow = scores.clone().requires_grad_()
    options = dict(row_parent_ids=[PID]*len(scores), coverage_all=[True]*len(scores), sample_weight=weight)
    new = W.group_balanced_nll(fast, ids, groups, targets, **options)
    new['weighted_mean'].backward()
    with monkeypatch.context() as patch:
        patch.setattr(W, '_group_scores', W._loop_group_scores)
        patch.setattr(W, '_target_losses', W._loop_target_losses)
        old = W.group_balanced_nll(slow, ids, groups, targets, **options)
        old['weighted_mean'].backward()
    assert new['groups'] == old['groups']
    assert new['parent_id'] == old['parent_id']
    for key in ('group_scores', 'loss_per_row', 'weighted_mean', 'row_score_shift'):
        torch.testing.assert_close(new[key], old[key], rtol=2e-12, atol=2e-12)
    torch.testing.assert_close(fast.grad, slow.grad, rtol=1e-6, atol=1e-7)
    assert torch.isfinite(fast.grad).all()
    return new


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('kind', ['ordinary', 'ties', 'large_shift', 'extreme'])
def test_ragged_reductions_match_old_values_and_gradients(monkeypatch, dtype, kind):
    generator = torch.Generator().manual_seed(81)
    values = torch.randn((4, 11), dtype=dtype, generator=generator)*7
    if kind == 'ties': values.zero_()
    elif kind == 'large_shift': values.fill_(1e20 if dtype == torch.float32 else 1e300)
    elif kind == 'extreme': values = values.sign() * (3e38 if dtype == torch.float32 else 1e100)
    ids = [(PID, f'{i:064x}') for i in range(11)]
    keys = [(1, 1, 1), (2, 1, 1), (3, 1, 1), (4, 1, 1)]
    groups = [keys[i] for i in [2, 0, 3, 2, 1, 3, 3, 0, 2, 3, 3]]
    targets = [[keys[0]], [keys[0], keys[3]], keys, [keys[1]]]
    compare(monkeypatch, values, ids, groups, targets,
            weight=torch.tensor([1., 0., 10000., 2.], dtype=dtype))


def test_exact_duplicates_have_same_values_and_representative_gradients(monkeypatch):
    values = torch.tensor([[3., 1., 2., 3.], [-1., 4., 1., -1.]], dtype=torch.float64)
    ids = [(PID, i*64) for i in ['c', 'a', 'b', 'c']]
    groups = [(2, 1, 1), (1, 1, 1), (2, 1, 1), (2, 1, 1)]
    compare(monkeypatch, values, ids, groups, [[(1, 1, 1)], [(2, 1, 1)]])


@pytest.mark.parametrize('actions,ngroups', [(1, 1), (328, 328), (1222, 328), (4099, 127)])
def test_full_group_capacities_and_singletons_match(monkeypatch, actions, ngroups):
    generator = torch.Generator().manual_seed(20)
    values = torch.randn((3, actions), dtype=torch.float32, generator=generator)
    keys = [(1, i+1, 1) for i in range(ngroups)]
    groups = [keys[i % ngroups] for i in range(actions)]
    ids = [(PID, f'{i:064x}') for i in range(actions)]
    compare(monkeypatch, values, ids, groups, [[keys[0]], [keys[-1]], keys])


def test_cpu_does_not_call_per_group_reference_reducer(monkeypatch):
    def forbidden(*args):
        raise AssertionError('Per-group loop used by CPU loss')
    monkeypatch.setattr(W, '_loop_group_scores', forbidden)
    monkeypatch.setattr(W, '_loop_target_losses', forbidden)
    result = W.group_balanced_nll(torch.zeros((1, 2)), [(PID, 'b'*64), (PID, 'c'*64)],
        [(1, 1, 1), (2, 1, 1)], [[(1, 1, 1)]], row_parent_ids=[PID], coverage_all=[True])
    assert result['weighted_mean'].item() == pytest.approx(.6931471805599453)
