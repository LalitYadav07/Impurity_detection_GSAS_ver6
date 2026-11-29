"""Synthetic embeddings/catalogues only; no raw curve encoder, data or fit."""
from dataclasses import FrozenInstanceError, replace
import gc
import random
import weakref

import numpy as np
import pytest

torch = pytest.importorskip('torch')
from benchmarks.structural_campaign import coarse_action_ranker as S
from benchmarks.structural_campaign import coarse_action_features as F
from benchmarks.structural_campaign import frozen_bilinear_readout as B
from benchmarks.structural_campaign import parent_candidate_contract as C
from benchmarks.structural_campaign.candidate_weak_set_loss import group_balanced_nll
from test_coarse_action_ranker import model, expanded, scored, one_thread


def frozen_model():
    return model(head_kind='bilinear').eval().requires_grad_(False)


def embeddings(rows):
    return torch.randn((rows, 128), generator=torch.Generator().manual_seed(81))


def bindings(cache):
    """Test owner's selected version, captured before any source changes."""
    return dict(expected_model_identity=cache.model_identity,
        expected_artifact_identity=cache.artifact_identity,
        expected_context_key=cache.context_key,
        expected_input_contract_identity=cache.input_contract_identity)


@pytest.mark.parametrize('rows', [1, 32])
@pytest.mark.parametrize('count', [1, 32, 33, 67])
def test_exact_chunk32_logits_group_loss_and_ranks(rows, count):
    m = frozen_model(); cat = expanded(count, (1, 3, 17, 192)); h = embeddings(rows)
    with torch.no_grad():
        baseline = m._score_context(h, cat, 32)
    cache = B.prepare(m, cat); expected = bindings(cache)
    actual = cache.score(h, **expected)
    assert torch.equal(actual, baseline)
    assert [c.rows for c in cache.chunks] == [min(32, count - i) for i in range(0, count, 32)]
    targets = [[cat.actions[i % count].group] for i in range(rows)]
    weights = torch.arange(1, rows + 1, dtype=torch.float32)
    left = S.weak_loss(scored(cat, baseline), targets, sample_weight=weights)
    context = cache.score_context(h, **expected)
    right = S.weak_loss(S.ScoredBatch((context,), rows, cache.input_contract_identity), targets, sample_weight=weights)
    assert torch.equal(left['loss_per_row'], right['loss_per_row'])
    assert torch.equal(left['weighted_mean'], right['weighted_mean'])
    # Repeated declared groups span chunk boundaries: verify actual group
    # scores and stable rank order as well as the final weighted loss.
    def groups(logits):
        return group_balanced_nll(logits, cache.action_keys, cache.declared_groups, targets,
            row_parent_ids=[cat.context_key[0]] * rows, coverage_all=[True] * rows)
    a, b = groups(baseline), groups(actual)
    assert a['groups'] == b['groups']
    assert torch.equal(a['group_scores'], b['group_scores'])
    assert torch.equal(torch.argsort(a['group_scores'], stable=True), torch.argsort(b['group_scores'], stable=True))


def test_noncontiguous_embeddings_preserve_linear_arithmetic():
    m = frozen_model(); cat = expanded(33)
    h = torch.randn((32, 256), generator=torch.Generator().manual_seed(80))[:, ::2]
    assert not h.is_contiguous()
    with torch.no_grad():
        baseline = m._score_context(h, cat, 32)
    cache = B.prepare(m, cat)
    assert torch.equal(cache.score(h, **bindings(cache)), baseline)


def test_preparation_once_no_encoder_rng_or_source_mutation(monkeypatch):
    m = frozen_model(); cat = expanded(33, (1, 7)); h = embeddings(2)
    def forbidden(*args, **kwargs):
        raise AssertionError('Live source/encoder must not be entered')
    monkeypatch.setattr(m.encoder, 'embedding', forbidden)
    before = {k: v.detach().clone() for k, v in m.named_parameters()}
    state = (torch.random.get_rng_state().clone(), np.random.get_state(), random.getstate())
    record = C.digest(F._record(cat)); counts = dict(model=0, catalogue=0, projection=0)
    for name, counter in [('_model_snapshot', 'model'), ('_catalogue_check', 'catalogue'),
                          ('_project_chunks', 'projection')]:
        original = getattr(B, name)
        def count(*args, _counter=counter, _original=original, **kwargs):
            counts[_counter] += 1
            return _original(*args, **kwargs)
        monkeypatch.setattr(B, name, count)
    cache = B.prepare(m, cat); expected = bindings(cache)
    assert counts == dict(model=2, catalogue=2, projection=1)
    # The hot path cannot revalidate or project any live source.
    for name in ('_model_snapshot', '_catalogue_check', '_project_chunks', '_sha_bytes'):
        monkeypatch.setattr(B, name, forbidden)
    cache.score(h, **expected); cache.score(h, **expected)
    assert counts == dict(model=2, catalogue=2, projection=1)
    assert torch.equal(torch.random.get_rng_state(), state[0])
    now = np.random.get_state()
    assert now[0] == state[1][0] and np.array_equal(now[1], state[1][1]) and now[2:] == state[1][2:]
    assert random.getstate() == state[2]
    assert all(torch.equal(before[k], v) and not v.requires_grad for k, v in m.named_parameters())
    assert all(not module.training for module in m.modules())
    assert C.digest(F._record(cat)) == record


@pytest.mark.parametrize('name', ['encoder.query', 'parent_encoder.0.weight', 'action_encoder.0.bias',
    'operation_encoder.2.weight', 'condition.2.bias', 'observation_projection.weight',
    'candidate_projection.weight', 'candidate_bias.bias'])
@pytest.mark.parametrize('mutation', ['inplace', 'data', 'numpy', 'replacement'])
def test_snapshot_is_independent_of_all_model_towers(name, mutation):
    m = frozen_model(); cat = expanded(3); cache = B.prepare(m, cat); expected = bindings(cache)
    h = embeddings(1); before = cache.score(h, **expected)
    tensor = dict(m.named_parameters())[name]
    if mutation == 'inplace': tensor.add_(.125)
    elif mutation == 'data': tensor.data.add_(.125)
    elif mutation == 'numpy': tensor.numpy().flat[0] += .125
    else:
        path, attr = name.rsplit('.', 1)
        setattr(m.get_submodule(path), attr, torch.nn.Parameter(tensor.clone() + .125, requires_grad=False))
    # An old artifact remains exactly its old version, even after source edits.
    assert torch.equal(cache.score(h, **expected), before)
    replacement = B.prepare(m, cat)
    assert replacement.model_identity != cache.model_identity
    assert replacement.artifact_identity != cache.artifact_identity
    with pytest.raises(ValueError, match='expected model/artifact'):
        cache.score(h, **bindings(replacement))


def test_content_identities_are_reproducible_without_object_identity():
    m = frozen_model(); cat = expanded(3); first = B.prepare(m, cat)
    clone = frozen_model(); clone.load_state_dict(m.state_dict())
    second = B.prepare(clone, replace(cat))
    assert first.model_identity == second.model_identity
    assert first.artifact_identity == second.artifact_identity
    clone.condition[2].eps *= 2
    changed = B.prepare(clone, cat)
    assert first.model_identity != changed.model_identity
    assert first.artifact_identity != changed.artifact_identity


def test_catalogue_mutation_cannot_change_old_snapshot():
    m = frozen_model(); cat = expanded(3); cache = B.prepare(m, cat); expected = bindings(cache)
    h = embeddings(1); before = cache.score(h, **expected); keys = cache.action_keys
    values = cat.actions[0].values.copy(); values[0] += .125
    actions = (replace(cat.actions[0], values=F._array(values, values.shape)),) + cat.actions[1:]
    object.__setattr__(cat, 'actions', actions)
    object.__setattr__(cat, 'identity', C.digest(F._record(cat)))
    cat.check()
    new = B.prepare(m, cat)
    assert new.model_identity == cache.model_identity
    assert new.catalogue_identity != cache.catalogue_identity
    assert new.artifact_identity != cache.artifact_identity
    assert cache.action_keys == keys and torch.equal(cache.score(h, **expected), before)
    with pytest.raises(ValueError, match='expected model/artifact'):
        cache.score(h, **bindings(new))


@pytest.mark.parametrize('key', ['expected_model_identity', 'expected_artifact_identity',
                                 'expected_context_key', 'expected_input_contract_identity'])
@pytest.mark.parametrize('invalid_type', [False, True])
def test_all_expected_bindings_are_required_and_exact(key, invalid_type):
    m = frozen_model(); cat = expanded(3); cache = B.prepare(m, cat); expected = bindings(cache)
    if invalid_type: expected[key] = None
    elif key == 'expected_context_key': expected[key] = ('f' * 64,) + cache.context_key[1:]
    else: expected[key] = 'f' * 64
    with pytest.raises(ValueError, match='expected model/artifact'):
        cache.score(embeddings(1), **expected)
    expected = bindings(cache); del expected[key]
    with pytest.raises(TypeError):
        cache.score(embeddings(1), **expected)


def test_score_has_no_live_source_references():
    m = frozen_model(); cat = expanded(3); cache = B.prepare(m, cat); expected = bindings(cache)
    h = embeddings(1); before = cache.score(h, **expected)
    model_ref = weakref.ref(m); catalogue_ref = weakref.ref(cat)
    del m, cat; gc.collect()
    assert model_ref() is None and catalogue_ref() is None
    assert torch.equal(cache.score(h, **expected), before)
    with pytest.raises(TypeError):
        cache.score(h, model=None, catalogue=None)


def test_payload_is_immutable_and_replacement_gets_a_new_seal():
    cache = B.prepare(frozen_model(), expanded(3)); expected = bindings(cache); h = embeddings(1)
    assert isinstance(cache.observation_weight, bytes)
    assert isinstance(cache.chunks[0].candidates, bytes) and isinstance(cache.chunks[0].bias, bytes)
    with pytest.raises(FrozenInstanceError): cache.byte_count = 0
    with pytest.raises(FrozenInstanceError): cache.chunks[0].rows = 1
    with pytest.raises(ValueError): np.frombuffer(cache.observation_weight, dtype=np.float32)[0] = 2
    weight = np.frombuffer(cache.observation_weight, dtype=np.float32).copy(); weight[0] += .125
    changed = replace(cache, observation_weight=weight.tobytes())
    assert changed.artifact_identity != cache.artifact_identity
    with pytest.raises(ValueError, match='expected model/artifact'):
        changed.score(h, **expected)
    first = cache.score(h, **expected); before = first.clone(); first.fill_(100.)
    assert torch.equal(cache.score(h, **expected), before)


@pytest.mark.parametrize('source', ['model', 'catalogue', 'equal_parameter_replacement'])
def test_preparation_changes_cannot_issue_an_artifact(monkeypatch, source):
    m = frozen_model(); cat = expanded(3); original = B._project_chunks
    def change_during_preparation(*args):
        result = original(*args)
        if source == 'model':
            m.observation_projection.weight.add_(.125)
        elif source == 'equal_parameter_replacement':
            m.candidate_bias.bias = torch.nn.Parameter(m.candidate_bias.bias.clone(), requires_grad=False)
        else:
            values = cat.actions[0].values.copy(); values[0] += .125
            actions = (replace(cat.actions[0], values=F._array(values, values.shape)),) + cat.actions[1:]
            object.__setattr__(cat, 'actions', actions)
            object.__setattr__(cat, 'identity', C.digest(F._record(cat)))
        return result
    monkeypatch.setattr(B, '_project_chunks', change_during_preparation)
    with pytest.raises(ValueError, match='changed during preparation'):
        B.prepare(m, cat)


@pytest.mark.parametrize('kind', ['train', 'grad', 'double', 'meta', 'concat', 'nonfinite', 'hook',
                                 'unrelated', 'custom_projection', 'custom_static'])
def test_prepare_requires_frozen_canonical_cpu_float32_bilinear(kind):
    m = frozen_model(); cat = expanded(3)
    if kind == 'train': m.action_encoder.train()
    elif kind == 'grad': m.requires_grad_(True)
    elif kind == 'double': m.double()
    elif kind == 'meta': m.to('meta')
    elif kind == 'concat': m = model(head_kind='concat').eval().requires_grad_(False)
    elif kind == 'nonfinite': m.candidate_bias.bias.fill_(float('nan'))
    elif kind == 'hook': m.candidate_bias.register_forward_hook(lambda *_: None)
    elif kind == 'custom_projection': m.observation_projection.forward = lambda x: x
    elif kind == 'custom_static': m.condition.forward = lambda x: x[:, :128]
    else: m = torch.nn.Linear(128, 1)
    with pytest.raises(ValueError): B.prepare(m, cat)


@pytest.mark.parametrize('kind', ['empty', 'too_many', 'width', 'rank', 'double', 'meta', 'grad', 'nan', 'list'])
def test_embedding_bound_and_type_checks(kind):
    cache = B.prepare(frozen_model(), expanded(3)); h = embeddings(1)
    if kind == 'empty': h = torch.empty((0, 128))
    elif kind == 'too_many': h = embeddings(33)
    elif kind == 'width': h = torch.zeros((1, 127))
    elif kind == 'rank': h = torch.zeros((1, 1, 128))
    elif kind == 'double': h = h.double()
    elif kind == 'meta': h = h.to('meta')
    elif kind == 'grad': h.requires_grad_(True)
    elif kind == 'nan': h[0, 0] = float('nan')
    else: h = h.tolist()
    with pytest.raises(ValueError, match='128D embeddings'):
        cache.score(h, **bindings(cache))


def test_autocast_is_rejected_in_prepare_and_score():
    m = frozen_model(); cat = expanded(3); cache = B.prepare(m, cat)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        with pytest.raises(ValueError, match='autocast'): B.prepare(m, cat)
        with pytest.raises(ValueError, match='autocast'): cache.score(embeddings(1), **bindings(cache))


def test_payload_memory_budget_and_action_bounds():
    m = frozen_model(); cat = expanded(33); needed = B.OBSERVATION_BYTES + 33 * 129 * 4
    cache = B.prepare(m, cat, max_cache_bytes=needed)
    assert cache.byte_count == needed == len(cache.observation_weight) + sum(len(c.candidates) + len(c.bias) for c in cache.chunks)
    with pytest.raises(ValueError, match='byte budget exceeded'):
        B.prepare(m, cat, max_cache_bytes=needed - 1)
    for budget in [True, -1, 0, B.OBSERVATION_BYTES - 1, B.MAX_CACHE_BYTES + 1, 1.5]:
        with pytest.raises(ValueError, match='integer readout byte budget'):
            B.prepare(m, cat, max_cache_bytes=budget)
    with pytest.raises(ValueError, match='Bounded immutable action metadata'):
        replace(cache, action_keys=cache.action_keys * B.MAX_ACTIONS, declared_groups=cache.declared_groups * B.MAX_ACTIONS)
    with pytest.raises(ValueError, match='chunk32 boundaries'):
        replace(cache, chunks=cache.chunks[::-1])


def test_empty_catalogue_and_row_metadata():
    cache = B.prepare(frozen_model(), expanded(0), max_cache_bytes=B.OBSERVATION_BYTES); h = embeddings(2)
    assert cache.byte_count == B.OBSERVATION_BYTES and cache.chunks == ()
    assert cache.score(h, **bindings(cache)).shape == (2, 0)
    for rows in [(0, 0), (0, 32), (0,), (False, 1)]:
        with pytest.raises(ValueError, match='row indices'):
            cache.score_context(h, row_indices=rows, **bindings(cache))


def test_unscored_metadata_is_frozen_and_retained():
    original = expanded(3); last = original.actions[-1]
    pending = dict(artifact_identity=last.aliases[0], declared_group=last.group, reason='synthetic unscored')
    provisional = replace(original, actions=original.actions[:-1], unscored=(pending,), identity='')
    cat = replace(provisional, identity=C.digest(F._record(provisional))); cat.check()
    cache = B.prepare(frozen_model(), cat)
    pending['reason'] = 'modified after preparation'
    assert cache.unscored[0]['reason'] == 'synthetic unscored'
    with pytest.raises(TypeError): cache.unscored[0]['reason'] = 'modified'
    context = cache.score_context(embeddings(1), **bindings(cache))
    assert context.unscored == cache.unscored
