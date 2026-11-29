import copy
from dataclasses import replace
import hashlib
import io
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')
from benchmarks.structural_campaign import hierarchical_pair_encoder as H
from benchmarks.structural_campaign import hierarchical_token_cache as T


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def inputs(length=256, kind='ordinary'):
    g = torch.Generator().manual_seed(704)
    values = torch.randn((2, 3, length), generator=g)
    valid = torch.ones((2, length), dtype=torch.bool)
    if kind == 'gap':
        valid[:, length // 3:2 * length // 3] = False
    if kind == 'zero':
        values.zero_()
    if kind == 'large':
        values *= 1e20
    return values, valid


def model():
    torch.manual_seed(29)
    result = H.network(7).eval()
    T.configure_tail(result.encoder)
    return result


def test_original_encoder_source_and_parameter_names_unchanged():
    assert hashlib.sha256(Path(H.__file__).read_bytes()).hexdigest() == '1826f09cb56e1eeadc94355de4f5ba2d49aa05ab297fdb43d9566b75ed41774d'
    m = H.network(7)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    prefix, tail = T.configure_tail(m.encoder)
    assert len(prefix) == 31 and len(tail) == 37
    assert sum(p.numel() for n, p in m.encoder.named_parameters() if n in prefix) == 158849
    assert sum(p.numel() for n, p in m.encoder.named_parameters() if n in tail) == 134144
    assert before.keys() == m.state_dict().keys()
    assert all(torch.equal(v, m.state_dict()[k]) for k, v in before.items())


def test_configuration_clears_preexisting_frozen_prefix_gradients():
    m = H.network(7).eval(); values, valid = inputs()
    m(values, valid).sum().backward()
    prefix, _ = T.parameter_partition(m.encoder)
    assert any(p.grad is not None for n, p in m.encoder.named_parameters() if n in prefix)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    T.configure_tail(m.encoder)
    assert all(p.grad is None for n, p in m.encoder.named_parameters() if n in prefix)
    assert all(torch.equal(v, m.state_dict()[k]) for k, v in before.items())


@pytest.mark.parametrize('length,kind', [(64, 'ordinary'), (256, 'ordinary'),
    (269, 'gap'), (512, 'gap'), (256, 'zero'), (256, 'large'), (4096, 'gap')])
def test_exact_original_embedding_and_forward_parity(length, kind):
    m = model(); values, valid = inputs(length, kind)
    old_values = values.clone(); old_mask = valid.clone()
    rng = torch.random.get_rng_state().clone()
    with torch.no_grad():
        expected = m.encoder.embedding(values, valid)
        forward = m(values, valid)
        cache = T.pre_global(m.encoder, values, valid)
        actual = T.embedding_from_tokens(m.encoder, cache)
        actual_forward = m.head(actual)
    assert torch.equal(expected, actual)
    assert torch.equal(forward, actual_forward)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert torch.equal(values, old_values) and torch.equal(valid, old_mask)
    assert cache.pooled.shape == (2, 64, min(256, (length + 3) // 4))


def test_cache_matches_actual_original_global_input_including_positions():
    m = model(); values, valid = inputs(269, 'gap')
    with torch.no_grad():m.encoder.position_scale.fill_(1.7)
    captured = []
    hook = m.encoder.global_attention[0].register_forward_pre_hook(
        lambda module, args: captured.append(args[0].detach().clone()))
    try:
        with torch.no_grad():m.encoder.embedding(values, valid)
    finally:hook.remove()
    cache = T.pre_global(m.encoder, values, valid)
    assert torch.equal(captured[0], cache.pooled.transpose(1, 2))


def test_npz_roundtrip_preserves_exact_tail_layout_and_embedding():
    m = model(); values, valid = inputs(512, 'gap')
    cache = T.pre_global(m.encoder, values, valid)
    stream = io.BytesIO()
    np.savez(stream, pooled=cache.pooled.numpy(), support=cache.support.numpy(), amplitude=cache.amplitude.numpy())
    with np.load(io.BytesIO(stream.getvalue()), allow_pickle=False) as saved:
        restored = T.PreGlobalTokens(*(torch.from_numpy(saved[k].copy())
            for k in ('pooled', 'support', 'amplitude')), full_length=512)
    assert restored.pooled.is_contiguous()
    assert restored.pooled.transpose(1, 2).stride() == cache.pooled.transpose(1, 2).stride()
    with torch.no_grad():
        assert torch.equal(m.encoder.embedding(values, valid), T.embedding_from_tokens(m.encoder, restored))


def test_amplitude_bypass_is_retained_even_when_learned_nonzero():
    m = model(); values, valid = inputs()
    with torch.no_grad():
        m.encoder.amplitude.weight.fill_(.13)
        m.encoder.amplitude.bias.fill_(.07)
    cache = T.pre_global(m.encoder, values, valid)
    with torch.no_grad():
        expected = m.encoder.embedding(values, valid)
        assert torch.equal(expected, T.embedding_from_tokens(m.encoder, cache))
        missing = T.embedding_from_tokens(m.encoder, replace(cache, amplitude=torch.zeros_like(cache.amplitude)))
    assert not torch.equal(expected, missing)


def test_gradients_reach_all_tail_tensors_and_no_frozen_prefix_or_input():
    m = model(); values, valid = inputs(512, 'gap'); values.requires_grad_()
    prefix, tail = T.parameter_partition(m.encoder)
    cache = T.pre_global(m.encoder, values, valid)
    assert not cache.pooled.requires_grad and not cache.amplitude.requires_grad
    embedded = T.embedding_from_tokens(m.encoder, cache)
    target = torch.randn(embedded.shape, generator=torch.Generator().manual_seed(75))
    (embedded * target).sum().backward()
    for name, p in m.encoder.named_parameters():
        if name in prefix:
            assert p.grad is None and not p.requires_grad
        else:
            assert name in tail and p.requires_grad and p.grad is not None
            assert torch.isfinite(p.grad).all() and torch.count_nonzero(p.grad) > 0
    assert values.grad is None


def test_tail_gradient_matches_original_complete_encoder():
    left = model(); right = copy.deepcopy(left); values, valid = inputs(269, 'gap')
    rng = torch.random.get_rng_state().clone()
    expected = left.encoder.embedding(values, valid)
    cache = T.pre_global(right.encoder, values, valid)
    actual = T.embedding_from_tokens(right.encoder, cache)
    target = torch.randn(expected.shape, generator=torch.Generator().manual_seed(61))
    (expected * target).sum().backward(); (actual * target).sum().backward()
    assert torch.equal(expected, actual)
    for (name, a), (other, b) in zip(left.encoder.named_parameters(), right.encoder.named_parameters()):
        assert name == other
        assert (a.grad is None) == (b.grad is None)
        if a.grad is not None:assert torch.equal(a.grad, b.grad)
    assert torch.equal(rng, torch.random.get_rng_state())


def test_invalid_source_values_do_not_enter_cache():
    m = model(); values, valid = inputs(512, 'gap'); changed = values.clone()
    changed.masked_fill_(~valid[:, None, :], float('nan'))
    a = T.pre_global(m.encoder, values, valid); b = T.pre_global(m.encoder, changed, valid)
    assert torch.equal(a.pooled, b.pooled) and torch.equal(a.amplitude, b.amplitude)


@pytest.mark.parametrize('damage', ['train_mode', 'prefix_gradient'])
def test_unfrozen_or_stochastic_prefix_is_rejected(damage):
    m = model(); values, valid = inputs()
    if damage == 'train_mode':m.encoder.train()
    else:m.encoder.local[0].weight.requires_grad_(True)
    with pytest.raises(ValueError):T.pre_global(m.encoder, values, valid)


@pytest.mark.parametrize('damage', ['dtype', 'shape', 'support_type', 'empty',
    'amplitude_nan', 'pooled_grad', 'wrong_length', 'unsupported_nonzero'])
def test_bad_cache_is_rejected(damage):
    m = model(); values, valid = inputs(); c = T.pre_global(m.encoder, values, valid)
    if damage == 'dtype':c = replace(c, pooled=c.pooled.double())
    if damage == 'shape':c = replace(c, pooled=c.pooled[:, :63].contiguous())
    if damage == 'support_type':c = replace(c, support=c.support.float())
    if damage == 'empty':c = replace(c, support=torch.zeros_like(c.support))
    if damage == 'amplitude_nan':c = replace(c, amplitude=torch.full_like(c.amplitude, float('nan')))
    if damage == 'pooled_grad':c = replace(c, pooled=c.pooled.clone().requires_grad_())
    if damage == 'wrong_length':c = replace(c, full_length=257)
    if damage == 'unsupported_nonzero':
        support = c.support.clone(); support[:, 0] = False
        pooled = c.pooled.clone(); pooled[:, :, 0] = 1
        c = replace(c, support=support, pooled=pooled)
    with pytest.raises(ValueError):T.embedding_from_tokens(m.encoder, c)


@pytest.mark.parametrize('damage', ['channels', 'mask_type', 'all_masked', 'nonfinite', 'short', 'isolated'])
def test_original_input_rejections_remain(damage):
    m = model(); values, valid = inputs()
    if damage == 'channels':values = values[:, :2]
    if damage == 'mask_type':valid = valid.float()
    if damage == 'all_masked':valid[:] = False
    if damage == 'nonfinite':values[0, 0, 0] = float('nan')
    if damage == 'short':values = values[:, :, :32]; valid = valid[:, :32]
    if damage == 'isolated':valid[:] = False; valid[:, 100] = True
    with pytest.raises(ValueError):T.pre_global(m.encoder, values, valid)
