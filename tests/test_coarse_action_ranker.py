from dataclasses import replace
import math
import resource
import time
import numpy as np
import pytest

torch = pytest.importorskip('torch')
from benchmarks.structural_campaign import coarse_action_ranker as S
from benchmarks.structural_campaign import coarse_action_features as F
from benchmarks.structural_campaign import parent_candidate_contract as C
from benchmarks.structural_campaign import ragged_candidate_ranker as R
from test_coarse_action_features import inputs as feature_inputs


@pytest.fixture(autouse=True)
def one_thread():
    old = torch.get_num_threads(); torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def model(length=256):
    torch.manual_seed(17)
    return S.network(R.input_contract(np.linspace(.5, 8, length + 1, dtype=np.float64), transform_identity='a' * 64))


def curves(rows=2, length=256):
    g = torch.Generator().manual_seed(71)
    before = torch.randn((rows, 1, length), generator=g)
    current = before + .03 * torch.randn((rows, 1, length), generator=g)
    return torch.cat((before, current, current - before), dim=1), torch.ones((rows, length), dtype=torch.bool)


def expanded(count, operation_lengths=None):
    """Synthetic internal fixture, not an external feature-admission path."""
    original = F.compile_features(**feature_inputs())
    actions = []
    for i in range(count):
        template = original.actions[i % len(original.actions)]
        values = template.values.copy(); values[-1] += i / max(count, 1)
        operations = template.operations
        if operation_lengths is not None:
            length = operation_lengths[i % len(operation_lengths)]
            operations = F._array(np.resize(operations, (length, F.OPERATION_WIDTH)), (length, F.OPERATION_WIDTH))
        actions.append(F.ActionFeatures((original.context_key[0], f'{i + 1:064x}'),
            (1 + i % 2, 3, 1), F._array(values, (F.ACTION_WIDTH,)), operations, (f'{i + 10000:064x}',)))
    metadata = C.plain(original.metadata)
    metadata['fine_record_ids'] = [a.aliases[0] for a in actions]
    metadata['fine_mode_identities'] = [dict(artifact_identity=a.aliases[0], static_identity=a.key[1], declared_group=a.group,
        mode_identity=dict(keys=[[original.context_key[0], f'synthetic-mode-{i}']], status='namespaced',
            units='occupancy_weighted_reference_Cartesian_angstrom_squared')) for i, a in enumerate(actions)]
    provisional = F.FeatureCatalogue(original.context_key, original.parent_features, tuple(actions), (), C.freeze(metadata), '')
    result = replace(provisional, identity=C.digest(F._record(provisional)))
    result.check()
    return result


def scored(cat, scores):
    return S.ScoredBatch((S.ContextScores(cat.context_key, tuple(range(len(scores))),
        tuple(a.key for a in cat.actions), tuple(a.group for a in cat.actions), scores, cat.unscored),), len(scores), 'a' * 64)


def test_shared_exactly_three_curve_encoder_and_ragged_output():
    cat = F.compile_features(**feature_inputs()); m = model().eval(); x, mask = curves()
    with torch.no_grad():
        result = m(x, mask, row_contexts=[cat.context_key] * 2, catalogues={cat.context_key: cat})
    assert result.contexts[0].scores.shape == (2, 2)
    assert m.encoder.local[0].in_channels == 3 and not hasattr(m, 'head')
    assert S.description()['encoder_features'] == 128


@pytest.mark.parametrize('sites', [9, 128])
def test_larger_parent_forward_and_backward_are_finite(sites):
    cat = F.compile_features(**feature_inputs(positions=[[f'{i}/{sites}', 0, 0] for i in range(sites)]))
    m = model().train(); x, mask = curves(1)
    out = m(x, mask, row_contexts=[cat.context_key], catalogues={cat.context_key:cat})
    loss = S.weak_loss(out, [[(1, 3, 1)]])['weighted_mean']; loss.backward()
    assert torch.isfinite(loss) and m.parent_encoder[0].in_features == 1411
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_v1_checkpoint_semantics_cannot_load_into_v2():
    m = model(); state = m.state_dict()
    state['_extra_state'] = dict(state['_extra_state'], architecture='three-curve-chunked-coarse-action/research-v1')
    with pytest.raises(ValueError, match='semantics differ'):
        model().load_state_dict(state, strict=True)


def test_chunked_scores_loss_and_parameter_gradients_match_all_at_once():
    cat = expanded(67); left = model().train(); right = model().train()
    right.load_state_dict(left.state_dict(), strict=True)
    torch.manual_seed(29)
    x = torch.randn((2, 128), requires_grad=True); y = x.detach().clone().requires_grad_()
    a = left._score_context(x, cat, 32); b = right._score_context(y, cat, 67)
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    targets = [[(1, 3, 1)], [(2, 3, 1)]]
    la = S.weak_loss(scored(cat, a), targets)['weighted_mean']
    lb = S.weak_loss(scored(cat, b), targets)['weighted_mean']
    torch.testing.assert_close(la, lb, rtol=1e-6, atol=1e-7)
    la.backward(); lb.backward()
    torch.testing.assert_close(x.grad, y.grad, rtol=2e-5, atol=2e-6)
    for p, q in zip(left.parameters(), right.parameters()):
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, rtol=2e-5, atol=2e-6)


def test_static_tower_has_no_dropout_or_random_consumption():
    cat = expanded(35); m = model().train()
    for block in (m.parent_encoder, m.action_encoder, m.operation_encoder, m.condition, m.compatibility):
        assert not any(isinstance(x, torch.nn.Dropout) for x in block.modules())
    observed = torch.ones((1, 128)); before = torch.random.get_rng_state().clone()
    m._score_context(observed, cat, 32)
    assert torch.equal(before, torch.random.get_rng_state())


def test_operation_tower_batches_variable_lengths_without_padding_bias():
    cat = expanded(7); m = model().eval(); observed = torch.ones((1, 128))
    calls = []
    handle = m.operation_encoder.register_forward_pre_hook(lambda _, args: calls.append((args[0].shape, args[0].requires_grad)))
    actual = m._score_context(observed, cat, 3)
    handle.remove()
    assert len(calls) == 3 and all(len(shape) == 3 and not grad for shape, grad in calls)
    tensor = lambda a: torch.tensor(np.array(a, copy=True), dtype=torch.float32)
    parent = m.parent_encoder(tensor(cat.parent_features)[None, :])
    expected = []
    for action in cat.actions:
        static = m.action_encoder(tensor(action.values)[None, :])
        ops = m.operation_encoder(tensor(action.operations)).mean(dim=0)[None, :]
        c = m.condition(torch.cat((parent, static, ops), dim=1))
        expected.append(m.compatibility(torch.cat((observed, c, observed * c), dim=1)))
    torch.testing.assert_close(actual, torch.cat(expected, dim=1), rtol=1e-5, atol=1e-6)


def test_joint_group_normalization_does_not_treat_chunks_as_classes():
    cat = expanded(65)
    zero = torch.zeros((1, 65), requires_grad=True)
    loss = S.weak_loss(scored(cat, zero), [[(1, 3, 1)]])
    assert float(loss['weighted_mean']) == pytest.approx(math.log(2), abs=1e-14)
    loss['weighted_mean'].backward()
    assert torch.isfinite(zero.grad).all()


def test_full4099_action_bound_reaches_scorer_and_weak_loss(record_property):
    started = time.perf_counter()
    cat = expanded(4099, (1, 4, 8, 16, 192)); m = model(4096).eval(); x, mask = curves(1, 4096)
    setup_seconds = time.perf_counter() - started
    started = time.perf_counter()
    with torch.no_grad():
        result = m(x, mask, row_contexts=[cat.context_key], catalogues={cat.context_key: cat})
    scoring_seconds = time.perf_counter() - started
    scores = result.contexts[0].scores
    assert scores.shape == (1, 4099) and torch.isfinite(scores).all()
    assert torch.isfinite(S.weak_loss(scored(cat, scores), [[(1, 3, 1)]])['weighted_mean'])
    record_property('full_catalogue_timing', dict(actions=4099, rows=1, channels=3, bins=4096,
        operation_histogram={str(n): sum(len(a.operations) == n for a in cat.actions) for n in (1, 4, 8, 16, 192)},
        operation_scope='synthetic repeated tokens for capacity measurement; not new authenticated symmetry groups',
        setup_seconds=setup_seconds, scoring_seconds=scoring_seconds,
        scoring_scope='public forward: catalogue validation + shared curve encoder + chunked action scoring',
        process_peak_rss_native_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak_scope='whole synthetic test process so far; not incremental scoring allocation',
        real_data=False, optimizer_steps=0))


def test_wrong_probe_context_is_rejected_before_encoder():
    cat = F.compile_features(**feature_inputs()); m = model(); x, mask = curves()
    bad = (cat.context_key[0], cat.context_key[1], 'b' * 64)
    m.encoder.embedding = lambda *_: (_ for _ in ()).throw(AssertionError('Encoder entered'))
    with pytest.raises(ValueError, match='supplied row contexts'):
        m(x, mask, row_contexts=[bad] * 2, catalogues={cat.context_key: cat})


def test_same_parent_different_probes_are_explicit_contexts():
    neutron = F.compile_features(**feature_inputs(probe='PNT'))
    xray = F.compile_features(**feature_inputs(probe='PXC'))
    assert neutron.context_key[0] == xray.context_key[0] and neutron.context_key != xray.context_key
    x, mask = curves(); m = model().eval()
    result = m(x, mask, row_contexts=[neutron.context_key, xray.context_key],
        catalogues={neutron.context_key: neutron, xray.context_key: xray})
    loss = S.weak_loss(result, [[(1, 3, 1)], [(2, 3, 1)]])
    assert loss['context_count'] == 2 and loss['parent_count'] == 1


def test_unknown_target_group_is_never_dropped():
    cat = expanded(3); output = scored(cat, torch.zeros((1, 3)))
    with pytest.raises(ValueError, match='no ANY/ALL dropout'):
        S.weak_loss(output, [[(1, 3, 1), (15, 2, 1)]])


def test_unsupported_parent_has_empty_scores_and_visible_reason():
    cat = F.compile_features(**feature_inputs(species=['57Fe', '57Fe']))
    x, mask = curves(1); result = model()(x, mask, row_contexts=[cat.context_key], catalogues={cat.context_key: cat})
    assert result.contexts[0].scores.shape == (1, 0) and len(result.contexts[0].unscored) == 2
    with pytest.raises(ValueError, match='Unscored/missing'):
        S.weak_loss(result, [[(1, 3, 1)]])


def test_zero_difference_backward_and_masks_are_finite():
    cat = F.compile_features(**feature_inputs()); m = model(); x, mask = curves()
    x[:, 1] = x[:, 0]; x[:, 2] = 0; x.requires_grad_(); mask[:, 100:120] = False
    output = m(x, mask, row_contexts=[cat.context_key] * 2, catalogues={cat.context_key: cat})
    S.weak_loss(output, [[(1, 3, 1)], [(2, 3, 1)]])['weighted_mean'].backward()
    assert torch.isfinite(x.grad).all()


def test_duplicate_and_permuted_source_catalogues_keep_predictions():
    args = feature_inputs(); first = F.compile_features(**args)
    document = __import__('json').loads(args['catalogue_bytes'])
    document['candidates'] = list(reversed(document['candidates'])) + [document['candidates'][0]]
    from test_coarse_candidate_action_contract import regroup, encoded
    regroup(document); args['catalogue_bytes'], args['catalogue_reference'] = encoded(document, 'catalogue.json')
    second = F.compile_features(**args)
    x, mask = curves(); m = model().eval()
    with torch.no_grad():
        a = m(x, mask, row_contexts=[first.context_key] * 2, catalogues={first.context_key: first})
        b = m(x, mask, row_contexts=[second.context_key] * 2, catalogues={second.context_key: second})
    assert a.contexts[0].action_keys == b.contexts[0].action_keys
    assert torch.equal(a.contexts[0].scores, b.contexts[0].scores)


def test_checkpoint_binds_feature_probe_and_grid_contract():
    m = model(); state = m.state_dict(); state['_extra_state'] = dict(state['_extra_state'], probe_schema='wrong')
    with pytest.raises(ValueError, match='semantics differ'):
        model().load_state_dict(state, strict=True)
    changed = S.network(R.input_contract(np.linspace(.5, 9, 257, dtype=np.float64), transform_identity='a' * 64))
    with pytest.raises(ValueError, match='semantics differ'):
        changed.load_state_dict(m.state_dict(), strict=True)


@pytest.mark.parametrize('length', [4096, 8192])
def test_fixed_physical_grid_sizes_are_retained(length):
    cat = F.compile_features(**feature_inputs()); x, mask = curves(1, length); m = model(length).eval()
    with torch.no_grad():
        result = m(x, mask, row_contexts=[cat.context_key], catalogues={cat.context_key: cat})
    assert result.contexts[0].scores.shape == (1, 2)
