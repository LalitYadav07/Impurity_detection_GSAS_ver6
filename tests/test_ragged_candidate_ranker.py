from dataclasses import replace
import numpy as np
import pytest

torch = pytest.importorskip('torch')
from benchmarks.structural_campaign import ragged_candidate_ranker as R
from benchmarks.structural_campaign import static_candidate_descriptors as D
from test_static_candidate_descriptors import catalogue


@pytest.fixture(autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def inputs(b=2, length=256):
    g = torch.Generator().manual_seed(49)
    before = torch.randn((b, 1, length), generator=g)
    current = before + .02 * torch.randn((b, 1, length), generator=g)
    return torch.cat((before, current, current - before), dim=1), torch.ones((b, length), dtype=torch.bool)


def model(length=256):
    torch.manual_seed(3)
    contract = R.input_contract(np.linspace(.5, 8, length + 1, dtype=np.float64), transform_identity='a' * 64)
    return R.network(contract)


def test_shared_three_curve_encoder_scores_ragged_parent_catalogues(tmp_path):
    a, _, _ = catalogue(tmp_path / 'a')
    b, _, _ = catalogue(tmp_path / 'b', fixed=True, second=False)
    m = model().eval(); x, mask = inputs()
    with torch.no_grad():
        output = m(x, mask, row_parent_ids=[a.parent_id, b.parent_id], catalogues={a.parent_id: a, b.parent_id: b})
    assert [tuple(p.scores.shape) for p in output.parents] == [
        (1, len({a.parent_id: a, b.parent_id: b}[p.parent_id].descriptors)) for p in output.parents]
    assert m.encoder.local[0].in_channels == 3
    assert not hasattr(m, 'head') and output.fine_chart_truth == 'unknown'
    assert R.description()['embedding_features'] == 128


def test_duplicate_and_catalogue_permutation_cannot_change_scores(tmp_path):
    a, inventory, pairs = catalogue(tmp_path, duplicate=True)
    from benchmarks.structural_campaign import static_candidate_descriptors as descriptors
    reversed_inventory = replace(inventory, candidates=tuple(reversed(inventory.candidates)))
    b = descriptors.compile_catalogue(tmp_path, reversed_inventory, [kw for _, kw in reversed(pairs)])
    m = model().eval(); x, mask = inputs()
    with torch.no_grad():
        first = m(x, mask, row_parent_ids=[a.parent_id] * 2, catalogues={a.parent_id: a})
        second = m(x, mask, row_parent_ids=[b.parent_id] * 2, catalogues={b.parent_id: b})
    assert first.parents[0].candidate_keys == second.parents[0].candidate_keys
    assert torch.equal(first.parents[0].scores, second.parents[0].scores)


def test_extra_artifact_alias_cannot_change_training_mode_dropout_or_scores(tmp_path):
    a, inventory, pairs = catalogue(tmp_path, duplicate=True)
    without_alias = replace(inventory, candidates=tuple(q for q, _ in pairs[:2]))
    b = D.compile_catalogue(tmp_path, without_alias, [kw for _, kw in pairs[:2]])
    m = model().train(); x, mask = inputs()
    torch.manual_seed(142)
    first = m(x, mask, row_parent_ids=[a.parent_id] * 2, catalogues={a.parent_id: a})
    torch.manual_seed(142)
    second = m(x, mask, row_parent_ids=[b.parent_id] * 2, catalogues={b.parent_id: b})
    assert torch.equal(first.parents[0].scores, second.parents[0].scores)


def test_same_coarse_groups_from_different_parents_remain_separate(tmp_path):
    a, _, _ = catalogue(tmp_path / 'a')
    b, _, _ = catalogue(tmp_path / 'b', fixed=True)
    m = model(); x, mask = inputs()
    output = m(x, mask, row_parent_ids=[a.parent_id, b.parent_id], catalogues={a.parent_id: a, b.parent_id: b})
    loss = R.weak_loss(output, [[(2, 1, 1)], [(47, 1, 1)]])
    loss['weighted_mean'].backward()
    assert loss['parent_count'] == 2 and torch.isfinite(loss['loss_per_row']).all()
    for layer in (m.encoder.local[0], m.parent_encoder, m.static_encoder, m.operation_encoder, m.condition, m.compatibility):
        assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in layer.parameters())


def test_adding_predeclared_query_requires_no_output_head_resize(tmp_path):
    a, inventory, pairs = catalogue(tmp_path)
    only = replace(inventory, candidates=(pairs[0][0],))
    single = D.compile_catalogue(tmp_path, only, [pairs[0][1]])
    m = model().eval(); x, mask = inputs()
    with torch.no_grad():
        one = m(x, mask, row_parent_ids=[a.parent_id] * 2, catalogues={a.parent_id: single})
        two = m(x, mask, row_parent_ids=[a.parent_id] * 2, catalogues={a.parent_id: a})
    key = one.parents[0].candidate_keys[0]
    index = two.parents[0].candidate_keys.index(key)
    torch.testing.assert_close(one.parents[0].scores[:, 0], two.parents[0].scores[:, index], rtol=1e-5, atol=1e-6)


def test_unscored_candidate_stays_visible_and_missing_group_fails(tmp_path):
    from benchmarks.structural_campaign import parent_candidate_contract as C
    c, inv, pairs = catalogue(tmp_path)
    extra = C.Candidate('d' * 64, C.freeze({}), C.freeze({}), (15, 2, 1), 'e' * 64)
    c = D.compile_catalogue(tmp_path, replace(inv, candidates=inv.candidates + (extra,)), [kw for _, kw in pairs])
    m = model().eval(); x, mask = inputs()
    output = m(x, mask, row_parent_ids=[c.parent_id] * 2, catalogues={c.parent_id: c})
    assert len(output.parents[0].unscored) == 1
    with pytest.raises(ValueError, match='no ANY/ALL dropout'):
        R.weak_loss(output, [[(2, 1, 1), (15, 2, 1)], [(2, 1, 1)]])
    assert torch.isfinite(R.weak_loss(output, [[(2, 1, 1)], [(47, 1, 1)]])['weighted_mean'])


def test_all_unscored_catalogue_has_no_fabricated_logits(tmp_path):
    from benchmarks.structural_campaign import parent_candidate_contract as C
    from types import MappingProxyType
    extra = C.Candidate('d' * 64, C.freeze({}), C.freeze({}), (15, 2, 1), 'e' * 64)
    c = D.compile_catalogue(tmp_path, C.Inventory('a' * 64, (extra,), MappingProxyType({}), C.freeze({})), [])
    x, mask = inputs(1); output = model()(x, mask, row_parent_ids=[c.parent_id], catalogues={c.parent_id: c})
    assert output.parents[0].scores.shape == (1, 0)
    with pytest.raises(ValueError, match='Unscored/missing'):
        R.weak_loss(output, [[(15, 2, 1)]])


def test_extreme_weights_are_normalized_without_overflow(tmp_path):
    c, _, _ = catalogue(tmp_path)
    x, mask = inputs(); m = model()
    output = m(x, mask, row_parent_ids=[c.parent_id] * 2, catalogues={c.parent_id: c})
    target = [[(2, 1, 1)], [(47, 1, 1)]]
    plain = R.weak_loss(output, target)
    huge = R.weak_loss(output, target, sample_weight=torch.tensor([3e38, 3e38]))
    assert torch.equal(plain['weighted_mean'], huge['weighted_mean'])


@pytest.mark.parametrize('damage', ['wrong_parent', 'extra_parent', 'four_channels', 'wrong_grid', 'float_mask'])
def test_invalid_admission_fails_before_encoder(tmp_path, damage):
    c, _, _ = catalogue(tmp_path); m = model(); x, mask = inputs()
    parents = [c.parent_id] * 2; catalogues = {c.parent_id: c}
    if damage == 'wrong_parent': parents[0] = 'f' * 64
    if damage == 'extra_parent': catalogues['f' * 64] = c
    if damage == 'four_channels': x = torch.cat((x, x[:, :1]), 1)
    if damage == 'wrong_grid': x = x[:, :, :-1]; mask = mask[:, :-1]
    if damage == 'float_mask': mask = mask.float()
    called = []
    hook = m.encoder.register_forward_pre_hook(lambda *_: called.append(True))
    m.encoder.embedding = lambda *_: (_ for _ in ()).throw(AssertionError('Encoder entered'))
    with pytest.raises(ValueError):
        m(x, mask, row_parent_ids=parents, catalogues=catalogues)
    hook.remove(); assert not called


def test_invalid_masked_values_do_not_change_score(tmp_path):
    c, _, _ = catalogue(tmp_path); m = model().eval(); x, mask = inputs()
    mask[:, 100:120] = False; changed = x.clone(); changed.masked_fill_(~mask[:, None, :], float('nan'))
    with torch.no_grad():
        a = m(x, mask, row_parent_ids=[c.parent_id] * 2, catalogues={c.parent_id: c})
        b = m(changed, mask, row_parent_ids=[c.parent_id] * 2, catalogues={c.parent_id: c})
    assert torch.equal(a.parents[0].scores, b.parents[0].scores)


def test_fixed_parameter_roundtrip_and_zero_difference_gradients(tmp_path):
    c, _, _ = catalogue(tmp_path); left = model().eval(); right = model().eval()
    right.load_state_dict(left.state_dict(), strict=True)
    x, mask = inputs(); x[:, 1] = x[:, 0]; x[:, 2] = 0; x.requires_grad_()
    a = left(x, mask, row_parent_ids=[c.parent_id] * 2, catalogues={c.parent_id: c})
    b = right(x, mask, row_parent_ids=[c.parent_id] * 2, catalogues={c.parent_id: c})
    assert torch.equal(a.parents[0].scores, b.parents[0].scores)
    R.weak_loss(a, [[(2, 1, 1)], [(47, 1, 1)]])['weighted_mean'].backward()
    assert torch.isfinite(x.grad).all()


def test_uniform_physical_grid_contract_rejects_nonuniform_edges():
    edges = np.linspace(.5, 8, 257); edges[9] += .001
    with pytest.raises(ValueError, match='uniform'):
        R.input_contract(edges, transform_identity='a' * 64)


def test_direct_reconstructed_nonuniform_contract_is_rejected():
    from benchmarks.structural_campaign import parent_candidate_contract as C
    edges = np.linspace(.5, 8, 257); edges[9] += .001
    edges = np.frombuffer(edges.tobytes(), dtype=np.float64)
    identity = C.digest(dict(q_edges=edges.tolist(), transform_identity='a' * 64,
        channels=['before', 'current', 'signed_difference_before_transform']))
    with pytest.raises(ValueError, match='uniform'):
        R.network(R.InputContract(edges, 'a' * 64, identity))


def test_checkpoint_refuses_different_preprocessing_or_physical_grid():
    source = model()
    changed = R.network(R.input_contract(np.linspace(.5, 9, 257, dtype=np.float64), transform_identity='a' * 64))
    with pytest.raises(ValueError, match='Checkpoint input'):
        changed.load_state_dict(source.state_dict(), strict=True)


def test_checkpoint_refuses_legacy_descriptor_semantics():
    state = model().state_dict()
    state['_extra_state'] = dict(state['_extra_state'], descriptor_schema='radar-static-invariant-descriptors/research-v1')
    with pytest.raises(ValueError, match='Checkpoint input/descriptor/semantic contract'):
        model().load_state_dict(state, strict=True)


def test_both_existing_fourk_and_eightk_limits_use_exact_stored_grid(tmp_path):
    c, _, _ = catalogue(tmp_path, second=False)
    for length in (4096, 8192):
        m = model(length).eval(); x, mask = inputs(1, length)
        with torch.no_grad():
            output = m(x, mask, row_parent_ids=[c.parent_id], catalogues={c.parent_id: c})
        assert output.parents[0].scores.shape == (1, 1) and torch.isfinite(output.parents[0].scores).all()
