"""Synthetic CPU qualification only; CUDA allocation is deliberately absent."""
from unittest.mock import patch
import pytest

torch = pytest.importorskip('torch')
from benchmarks.structural_campaign import coarse_tensor_inputs as T
from benchmarks.structural_campaign import candidate_weak_set_loss as W
from test_coarse_action_ranker import expanded, model, curves


@pytest.fixture(autouse=True)
def one_thread():
    old = torch.get_num_threads(); torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize('head', ['concat', 'bilinear'])
def test_three_training_steps_match_logits_loss_all_gradients_and_weights(head):
    cat = expanded(35, [1, 3, 17, 2])
    left = model(head_kind=head).train(); right = model(head_kind=head).train()
    right.load_state_dict(left.state_dict())
    a = torch.optim.AdamW(left.parameters(), lr=.001, foreach=False)
    b = torch.optim.AdamW(right.parameters(), lr=.001, foreach=False)
    x, mask = curves(length=256)
    cached = T.prepare(cat, device=torch.device('cpu'), dtype=torch.float32)
    calls = []
    hook = right.parent_encoder.register_forward_hook(lambda *args: calls.append(True))
    first = None
    for step in range(3):
        a.zero_grad(set_to_none=True); b.zero_grad(set_to_none=True)
        rng = torch.random.get_rng_state()
        l = left._score_context(left.encoder.embedding(x, mask), cat, 32)
        torch.random.set_rng_state(rng)
        r = right._score_context(right.encoder.embedding(x, mask), cat, 32, static_inputs=cached)
        assert torch.equal(l, r)
        if first is None: first = r.detach().clone()
        keys = tuple(v.key for v in cat.actions); groups = tuple(v.group for v in cat.actions)
        args = dict(candidate_ids=keys, candidate_groups=groups, targets=[[(1,3,1)],[(2,3,1)]],
                    row_parent_ids=[cat.context_key[0]]*2, coverage_all=[True]*2)
        la = W.group_balanced_nll(l, **args)['weighted_mean']
        lb = W.group_balanced_nll(r, **args)['weighted_mean']
        assert torch.equal(la, lb)
        la.backward(); lb.backward()
        assert len(list(left.named_parameters())) == len(list(right.named_parameters()))
        for (n, p), (m, q) in zip(left.named_parameters(), right.named_parameters()):
            assert n == m and p.grad is not None and q.grad is not None
            assert torch.equal(p.grad, q.grad), n
        a.step(); b.step()
        for p, q in zip(left.parameters(), right.parameters()): assert torch.equal(p, q)
    hook.remove()
    assert len(calls) == 3 and not torch.equal(first, r.detach())
    assert all(not v.requires_grad for v in [cached.parent, *[c.actions for c in cached.chunks]])


def test_cache_hit_does_not_allocate_again_and_lru_is_bounded():
    one = expanded(5); two = expanded(7)
    size = max(T._layout(one,32)[1], T._layout(two,32)[1])
    cache = T.StaticTensorCache(maximum_bytes=size)
    first = cache.get(one, device='cpu', dtype=torch.float32)
    with patch.object(torch, 'tensor', side_effect=AssertionError('Unexpected allocation')):
        assert cache.get(one, device='cpu', dtype=torch.float32) is first
    second = cache.get(two, device='cpu', dtype=torch.float32)
    assert second is not first and len(cache.entries) == 1 and cache.nbytes <= size
    cache.clear(); assert cache.nbytes == 0 and not cache.entries


def test_budget_rejected_before_tensor_allocation():
    cat = expanded(5)
    with patch.object(torch, 'tensor', side_effect=AssertionError('Allocation before budget check')):
        with pytest.raises(ValueError, match='budget'):
            T.prepare(cat, device='cpu', dtype=torch.float32, maximum_bytes=1)


def test_cache_rejects_untyped_or_empty_before_allocation():
    from dataclasses import replace
    cat = expanded(2)
    cache = T.StaticTensorCache()
    with patch.object(torch, 'tensor', side_effect=AssertionError('Unexpected allocation')):
        for invalid in (object(), replace(cat, actions=())):
            with pytest.raises(ValueError, match='Nonempty qualified'):
                cache.get(invalid, device='cpu', dtype=torch.float32)
    assert not cache.entries and cache.nbytes == 0


def test_cache_hit_cannot_bypass_exact_chunk_type_or_catalogue_type():
    from dataclasses import replace
    from benchmarks.structural_campaign import coarse_action_features as F
    cat = expanded(2)
    cache = T.StaticTensorCache()
    cache.get(cat, device='cpu', dtype=torch.float32, chunk_size=1)
    with pytest.raises(ValueError): cache.get(cat, device='cpu', dtype=torch.float32, chunk_size=True)
    class Forged(F.FeatureCatalogue):
        def check(self): raise AssertionError('Unrecognized type was admitted')
    forged = Forged(**vars(cat))
    with pytest.raises(ValueError, match='qualified'):
        cache.get(forged, device='cpu', dtype=torch.float32)


@pytest.mark.parametrize('device,dtype', [('cuda', torch.float32), ('cpu', torch.float64), ('mps', torch.float32)])
def test_device_and_dtype_requests_are_explicit(device, dtype):
    cat = expanded(2)
    with patch.object(torch, 'tensor', side_effect=AssertionError('Unapproved allocation')):
        with pytest.raises(ValueError): T.prepare(cat, device=device, dtype=dtype)


def test_mutation_context_and_chunk_mismatch_are_rejected():
    cat = expanded(5); cached = T.prepare(cat, device='cpu', dtype=torch.float32)
    x = torch.ones((2,128)); m = model()
    with pytest.raises(ValueError): m._score_context(x, cat, 3, static_inputs=cached)
    with pytest.raises(ValueError): m._score_context(x.double(), cat, 32, static_inputs=cached)
    with pytest.raises(ValueError): m._score_context(x, expanded(6), 32, static_inputs=cached)
    cached.parent.add_(1)
    with pytest.raises(ValueError, match='mutated'): m._score_context(x, cat, 32, static_inputs=cached)


def test_cache_can_be_built_and_used_inside_inference_mode():
    cat = expanded(35, [1,17,2]); m = model(head_kind='bilinear').eval(); x, mask = curves()
    cache = T.StaticTensorCache()
    with torch.inference_mode():
        prepared = cache.get(cat, device='cpu', dtype=torch.float32)
        observed = m.encoder.embedding(x, mask)
        baseline = m._score_context(observed, cat, 32)
        cached = m._score_context(observed, cat, 32, static_inputs=prepared)
        assert torch.equal(baseline, cached)
        assert prepared.parent._version == 0
    # The same raw inputs can subsequently participate in a training graph.
    m.train(); m._score_context(m.encoder.embedding(x,mask), cat,32,static_inputs=prepared).sum().backward()
    assert m.parent_encoder[0].weight.grad is not None


@pytest.mark.parametrize('field', ['parent', 'actions', 'operations', 'support'])
def test_corrupt_tensor_shape_or_dtype_is_rejected(field):
    from dataclasses import replace
    cat = expanded(5); cached = T.prepare(cat, device='cpu', dtype=torch.float32)
    if field == 'parent': bad = replace(cached, parent=cached.parent[:-1])
    else:
        c = cached.chunks[0]; value = getattr(c, field)
        value = value.float() if field == 'support' else value[:-1]
        bad = replace(cached, chunks=(replace(c, **{field:value}),))
    with pytest.raises(ValueError, match='shape or dtype'):
        model()._score_context(torch.ones((2,128)),cat,32,static_inputs=bad)


def test_cache_tensor_chunks_keep_ragged_zero_padding_and_order():
    cat = expanded(35, [1,17,2]); cached = T.prepare(cat, device='cpu', dtype=torch.float32)
    assert [(c.start,c.stop) for c in cached.chunks] == [(0,32),(32,35)]
    for chunk in cached.chunks:
        for local, action in enumerate(cat.actions[chunk.start:chunk.stop]):
            count = len(action.operations)
            assert chunk.support[local,:count].all() and not chunk.support[local,count:].any()
            assert torch.equal(chunk.actions[local], torch.tensor(action.values,dtype=torch.float32))
            assert torch.equal(chunk.operations[local,:count], torch.tensor(action.operations,dtype=torch.float32))
            assert not chunk.operations[local,count:].any()
