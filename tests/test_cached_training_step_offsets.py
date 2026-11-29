import json
import random

import numpy as np
import pytest

torch = pytest.importorskip('torch')
from benchmarks.structural_campaign import cached_training_checkpoint as C


class Transfer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.tail = torch.nn.Linear(2, 2).requires_grad_(False)
        self.dropout = torch.nn.Dropout(.2)
        self.head = torch.nn.Linear(2, 1)

    def forward(self, x):
        return self.head(self.dropout(self.tail(x)))


SCHEDULE = np.arange(24, dtype=np.int64).reshape(6, 4)
DATA = torch.arange(48, dtype=torch.float32).reshape(24, 2) / 48
CONTRACT = {'purpose': 'synthetic mixed-age continuation', 'old_head_updates': 2}


def steps(model, optimizer, start, stop):
    for row in SCHEDULE[start:stop]:
        optimizer.zero_grad(set_to_none=True)
        loss = model(DATA[row]).square().mean() * (1 + random.random() + float(np.random.random()))
        loss.backward()
        optimizer.step()


def make(seed=4, warm=True):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    m = Transfer()
    o = torch.optim.AdamW(m.head.parameters(), lr=.001, weight_decay=.0001)
    if warm:
        steps(m, o, 0, 2)
    m.tail.requires_grad_(True)
    o.add_param_group({'params': list(m.tail.parameters()), 'lr': .0001})
    offsets = {name: 2 if name.startswith('head.') else 0 for name, _ in m.named_parameters()}
    return m, o, offsets


def test_mixed_history_resume_matches_uninterrupted_weights_adam_and_rng(tmp_path):
    torch.set_num_threads(1)
    a, oa, offsets = make()
    initial = C.fingerprint(a, oa)
    header = C.save(tmp_path/'initial', a, oa, completed_updates=0,
                    contract=CONTRACT, schedule=SCHEDULE, step_offsets=offsets)
    assert header['schema'] == C.STEP_OFFSET_SCHEMA
    assert header['optimizer_step_offsets'] == offsets
    assert C.fingerprint(a, oa) == initial
    steps(a, oa, 0, 3)
    checkpoint = C.fingerprint(a, oa)
    C.save(tmp_path/'step3', a, oa, completed_updates=3,
           contract=CONTRACT, schedule=SCHEDULE, step_offsets=offsets)
    assert all(float(oa.state[p]['step']) == 5 for p in a.head.parameters())
    assert all(float(oa.state[p]['step']) == 3 for p in a.tail.parameters())
    steps(a, oa, 3, 6)
    expected = C.fingerprint(a, oa)
    b, ob, _ = make(seed=91, warm=False)
    assert C.restore(tmp_path/'step3', b, ob, contract=CONTRACT,
                     schedule=SCHEDULE, step_offsets=offsets) == 3
    assert C.fingerprint(b, ob) == checkpoint
    steps(b, ob, 3, 6)
    assert C.fingerprint(b, ob) == expected


def test_initial_offset_checkpoint_retains_old_moments_and_new_empty_state(tmp_path):
    a, oa, offsets = make()
    before = C.fingerprint(a, oa)
    C.save(tmp_path/'initial', a, oa, completed_updates=0,
           contract=CONTRACT, schedule=SCHEDULE, step_offsets=offsets)
    b, ob, _ = make(seed=33, warm=False)
    C.restore(tmp_path/'initial', b, ob, contract=CONTRACT,
              schedule=SCHEDULE, step_offsets=offsets)
    assert C.fingerprint(b, ob) == before
    assert all(float(ob.state[p]['step']) == 2 for p in b.head.parameters())
    assert all(p not in ob.state for p in b.tail.parameters())


@pytest.mark.parametrize('change', ['missing', 'extra', 'negative', 'boolean', 'fractional', 'too_large'])
def test_invalid_offset_contract_rejected_without_checkpoint(tmp_path, change):
    m, o, offsets = make()
    name = 'head.weight'
    if change == 'missing': offsets.pop(name)
    elif change == 'extra': offsets['unknown.weight'] = 0
    elif change == 'negative': offsets[name] = -1
    elif change == 'boolean': offsets[name] = True
    elif change == 'fractional': offsets[name] = 2.5
    else: offsets[name] = C.MAX_EXACT_STEP + 1
    before = C.fingerprint(m, o)
    with pytest.raises(ValueError, match='offsets'):
        C.save(tmp_path/'invalid', m, o, completed_updates=0,
               contract=CONTRACT, schedule=SCHEDULE, step_offsets=offsets)
    assert not (tmp_path/'invalid').exists()
    assert C.fingerprint(m, o) == before


def test_legacy_default_still_rejects_mixed_optimizer_steps(tmp_path):
    m, o, _ = make()
    steps(m, o, 0, 1)
    with pytest.raises(ValueError, match='step'):
        C.save(tmp_path/'invalid', m, o, completed_updates=1,
               contract=CONTRACT, schedule=SCHEDULE)


def test_missing_positive_optimizer_history_fails_before_publication(tmp_path):
    m, o, offsets = make(warm=False)
    with pytest.raises(ValueError, match='Positive optimizer history'):
        C.save(tmp_path/'invalid', m, o, completed_updates=0,
               contract=CONTRACT, schedule=SCHEDULE, step_offsets=offsets)
    assert not (tmp_path/'invalid').exists()


@pytest.mark.parametrize('change', ['omitted', 'different', 'header', 'header_boolean'])
def test_restore_requires_exact_offsets_before_mutating_live_state(tmp_path, change):
    a, oa, offsets = make()
    steps(a, oa, 0, 1)
    C.save(tmp_path/'step1', a, oa, completed_updates=1,
           contract=CONTRACT, schedule=SCHEDULE, step_offsets=offsets)
    requested = dict(offsets)
    if change == 'omitted': requested = None
    elif change == 'different': requested['head.weight'] = 3
    else:
        p = tmp_path/'step1/state.json'
        h = json.loads(p.read_text())
        if change == 'header_boolean':
            h['optimizer_step_offsets']['tail.weight'] = False  # False == 0 must not pass.
        else:
            h['optimizer_step_offsets']['head.weight'] = 3
        p.write_text(json.dumps(h))
    b, ob, _ = make(seed=33, warm=False)
    before = C.fingerprint(b, ob)
    with pytest.raises(ValueError):
        C.restore(tmp_path/'step1', b, ob, contract=CONTRACT,
                  schedule=SCHEDULE, step_offsets=requested)
    assert C.fingerprint(b, ob) == before


def test_v1_is_still_v1_and_cannot_silently_acquire_offsets(tmp_path):
    a, oa, _ = make()
    # Retain only the already-trained head group for a genuine legacy save.
    oa.param_groups.pop()
    h = C.save(tmp_path/'legacy', a, oa, completed_updates=2,
               contract=CONTRACT, schedule=SCHEDULE)
    assert h['schema'] == C.SCHEMA and 'optimizer_step_offsets' not in h
    before = C.fingerprint(a, oa)
    with pytest.raises(ValueError):
        C.restore(tmp_path/'legacy', a, oa, contract=CONTRACT,
                  schedule=SCHEDULE, step_offsets={n: 0 for n, _ in a.head.named_parameters()})
    assert C.fingerprint(a, oa) == before
