from fractions import Fraction as F
import hashlib
from itertools import permutations, product
import json
import pytest

from benchmarks.structural_campaign import gamma_subgroup_candidates as G
from benchmarks.structural_campaign import metric_stabilizer_candidates as M
from benchmarks.structural_campaign import parent_candidate_contract as C


def run(rotations, translations=None, primitive=C.E, **kwargs):
    raw = json.dumps(dict(rotations=C.plain(rotations),
        translations=C.plain(translations or [C.Z] * len(rotations)))).encode()
    ref = dict(path='parent.json', bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    return G.enumerate_candidates(parent_frame_bytes=raw, parent_frame_reference=ref,
                                  parent_primitive_basis=C.plain(primitive), **kwargs), raw, ref


def cubic():
    return sorted({C.mat([[signs[i] if perm[i] == j else 0 for j in range(3)] for i in range(3)])
                   for perm in permutations(range(3)) for signs in product((-1, 1), repeat=3)})


def test_complete_cubic_subgroups_retain_all_metric_candidates():
    result, raw, ref = run(cubic())
    metric = M.enumerate_candidates(parent_frame_bytes=raw, parent_frame_reference=ref,
                                   parent_primitive_basis=C.plain(C.E))
    assert result['complete'] and result['discovered_groups'] == 98
    assert {c['action_identity'] for c in metric['candidates']} < {c['action_identity'] for c in result['candidates']}
    assert all(c['primitive_translation_index'] == (1, 1) for c in result['candidates'])
    assert all(c['space_group_number'] is None and not c['fixed_space_or_faithful_distortion_verified']
               and not c['training_admitted'] for c in result['candidates'])


def test_exhaustive_subset_oracle_for_dihedral_group():
    r = C.mat([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    s = C.mat([[1, 0, 0], [0, -1, 0], [0, 0, 1]])
    value = C.E
    rotations = set()
    for _ in range(4):
        rotations.update((value, C.mm(value, s)))
        value = C.mm(value, r)
    rotations = sorted(rotations)
    expected = set()
    for flags in product((False, True), repeat=len(rotations)):
        group = frozenset(r for r, flag in zip(rotations, flags) if flag)
        if C.E in group and all(C.mm(a, b) in group for a in group for b in group):
            expected.add(group)
    result, _, _ = run(rotations)
    actual = {frozenset(r for r, _ in C.operations(c['definition']['child_operations'])[0])
              for c in result['candidates']}
    assert result['complete'] and actual == expected


def test_screw_and_centering_fibres_are_preserved():
    rotation = C.mat([[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
    center, screw = (F(1, 2), F(1, 2), F(0)), (F(0), F(1, 2), F(0))
    rotations = [C.E, C.E, rotation, rotation]
    translations = [C.Z, center, screw, C.mod(tuple(a + b for a, b in zip(center, screw)))]
    primitive = C.mat([[F(1, 2), 0, 0], [F(1, 2), 1, 0], [0, 0, 1]])
    result, _, _ = run(rotations, translations, primitive)
    assert sorted(c['operation_count'] for c in result['candidates']) == [2, 4]
    for c in result['candidates']:
        _, centering = C.operations(c['definition']['child_operations'])
        assert centering == {C.Z, center}


def test_shear_and_operation_order_preserve_subgroup_counts():
    transform = C.mat([[1, 1, 0], [0, 1, 0], [0, 0, 1]])
    original, _, _ = run(cubic())
    changed, _, _ = run([C.mm(C.mm(C.inv(transform), r), transform) for r in reversed(cubic())])
    assert sorted(c['point_operation_count'] for c in original['candidates']) == sorted(
        c['point_operation_count'] for c in changed['candidates'])


@pytest.mark.parametrize('maximum', [1, 2, 7])
def test_truncation_cannot_report_complete(maximum):
    result, _, _ = run(cubic(), max_groups=maximum)
    assert not result['complete'] and result['discovered_groups'] == maximum


@pytest.mark.parametrize('maximum', [True, 0, -1, 4097, 1.0])
def test_invalid_bound_rejected(maximum):
    with pytest.raises(ValueError, match='max_groups'):
        run([C.E], max_groups=maximum)


def test_wrong_primitive_basis_and_unclosed_group_rejected():
    with pytest.raises(ValueError, match='Primitive basis'):
        run([C.E], primitive=C.mat([[2, 0, 0], [0, 1, 0], [0, 0, 1]]))
    rotation = C.mat([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    with pytest.raises(ValueError, match='closed'):
        run([C.E, rotation])
