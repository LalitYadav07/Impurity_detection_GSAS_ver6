from fractions import Fraction as F
import hashlib
from itertools import permutations, product
import json

import pytest

from benchmarks.structural_campaign import parent_candidate_contract as C
from benchmarks.structural_campaign import metric_stabilizer_candidates as M


def cubic():
    return sorted({tuple(tuple(F(signs[i] if perm[i] == j else 0) for j in range(3))
                         for i in range(3)) for perm in permutations(range(3))
                   for signs in product((-1, 1), repeat=3)})


def frame(rotations, translations=None):
    if translations is None:
        translations = [C.Z] * len(rotations)
    data = dict(rotations=C.plain(rotations), translations=C.plain(translations),
                source_sha256='a' * 64, positions=[[0, 0, 0]], lattice=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    raw = json.dumps(data, separators=(',', ':')).encode()
    return raw, dict(path='parent.json', bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def run(rotations, translations=None, primitive=C.E, **kwargs):
    raw, ref = frame(rotations, translations)
    return M.enumerate_candidates(parent_frame_bytes=raw, parent_frame_reference=ref,
                                  parent_primitive_basis=C.plain(primitive), **kwargs)


def test_cubic_complete_metric_lattice():
    result = run(cubic())
    assert result['complete'] and result['discovered_spaces'] == 22
    dimensions = sorted(c['metric_dimension'] for c in result['candidates'])
    assert dimensions == [1] + [2] * 7 + [3] * 4 + [4] * 9 + [6]
    assert len({c['action_identity'] for c in result['candidates']}) == 22
    assert all(c['space_group_number'] is None and not c['training_admitted']
               and c['primitive_translation_index'] == (1, 1) for c in result['candidates'])
    assert result['native_calls'] == result['model_calls'] == 0


def test_noncentrosymmetric_parent_does_not_gain_inversion():
    r = C.mat([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    rotations = [C.E, r, C.mm(r, r), C.mm(C.mm(r, r), r)]
    result = run(rotations)
    neg = tuple(tuple(-x for x in row) for row in C.E)
    assert sorted(c['point_operation_count'] for c in result['candidates']) == [1, 2, 4]
    for candidate in result['candidates']:
        ops, _ = C.operations(candidate['definition']['child_operations'])
        assert all(rotation != neg for rotation, _ in ops)


def test_inversion_kernel_cannot_be_broken_by_metric():
    neg = tuple(tuple(-x for x in row) for row in C.E)
    result = run([C.E, neg])
    assert len(result['candidates']) == 1
    assert result['candidates'][0]['metric_dimension'] == 6
    assert result['candidates'][0]['point_operation_count'] == 2


def test_all_centering_and_nonsymmorphic_lifts_are_restored():
    rotation = C.mat([[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
    center = (F(1, 2), F(1, 2), F(0))
    screw = (F(0), F(1, 2), F(0))
    rotations = [C.E, C.E, rotation, rotation]
    translations = [C.Z, center, screw, C.mod(tuple(a + b for a, b in zip(screw, center)))]
    primitive = C.mat([[F(1, 2), 0, 0], [F(1, 2), 1, 0], [0, 0, 1]])
    result = run(rotations, translations, primitive)
    assert sorted(c['operation_count'] for c in result['candidates']) == [2, 4]
    original, centers = C.operations(C.wire(list(zip(rotations, translations))))
    for candidate in result['candidates']:
        ops, actual = C.operations(candidate['definition']['child_operations'])
        assert actual == centers
        assert set(ops) <= set(original)
        if candidate['point_operation_count'] == 2:
            assert (rotation, screw) in ops


def test_shear_basis_preserves_dimensions_and_group_sizes():
    transform = C.mat([[1, 1, 0], [0, 1, 0], [0, 0, 1]])
    rotations = [C.mm(C.mm(C.inv(transform), r), transform) for r in cubic()]
    a, b = run(cubic()), run(rotations)
    assert sorted((c['metric_dimension'], c['point_operation_count']) for c in a['candidates']) == sorted(
        (c['metric_dimension'], c['point_operation_count']) for c in b['candidates'])


def test_closed_small_group_matches_exhaustive_subgroup_fixed_spaces():
    r = C.mat([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    s = C.mat([[1, 0, 0], [0, -1, 0], [0, 0, 1]])
    rotation = C.E
    rotations = set()
    for _ in range(4):
        rotations.update([rotation, C.mm(rotation, s)])
        rotation = C.mm(rotation, r)
    rotations = sorted(rotations)
    expected = set()
    for flags in product((False, True), repeat=len(rotations)):
        group = {r for r, flag in zip(rotations, flags) if flag}
        if C.E not in group or any(C.mm(a, b) not in group for a in group for b in group):
            continue
        equations = tuple(row for r in group for row in M._equations(r))
        basis, _ = M._nullspace(equations, 6)
        expected.add(tuple(r for r in rotations if M._fixes(M._equations(r), basis)))
    result = run(rotations)
    actual = set()
    for candidate in result['candidates']:
        ops, _ = C.operations(candidate['definition']['child_operations'])
        actual.add(tuple(sorted({r for r, _ in ops})))
    assert actual == expected


def test_input_order_does_not_change_discovered_actions():
    a = run(cubic())
    b = run(list(reversed(cubic())))
    # Parent bytes differ; compare only the exact action geometries and spaces.
    def content(result):
        return {C.digest((c['definition']['child_operations'], c['exact_metric_basis_vectors']))
                for c in result['candidates']}
    assert content(a) == content(b)


@pytest.mark.parametrize('maximum', [1, 2, 7])
def test_truncated_inventory_is_explicit(maximum):
    result = run(cubic(), max_spaces=maximum)
    assert not result['complete']
    assert result['processed_spaces'] == result['discovered_spaces'] == maximum
    assert not result['training_admitted']


@pytest.mark.parametrize('maximum', [0, -1, 4097, True, 1.0, '2'])
def test_bad_space_bound_rejected(maximum):
    with pytest.raises(ValueError, match='max_spaces'):
        run([C.E], max_spaces=maximum)


def test_hash_size_and_duplicate_key_rejected():
    raw, ref = frame([C.E])
    for field, value in [('sha256', '0' * 64), ('bytes', len(raw) + 1)]:
        bad = dict(ref, **{field: value})
        with pytest.raises(ValueError, match='hash-bound'):
            M.enumerate_candidates(parent_frame_bytes=raw, parent_frame_reference=bad,
                                   parent_primitive_basis=C.plain(C.E))
    raw = b'{"rotations": [],"rotations": [],"translations": []}'
    ref = dict(path='parent.json', bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    with pytest.raises(ValueError, match='Duplicate'):
        M.enumerate_candidates(parent_frame_bytes=raw, parent_frame_reference=ref,
                               parent_primitive_basis=C.plain(C.E))


def test_invalid_parent_closure_and_primitive_basis_rejected():
    r = C.mat([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    with pytest.raises(ValueError, match='closed'):
        run([C.E, r])
    with pytest.raises(ValueError, match='Primitive basis'):
        run([C.E], primitive=C.mat([[2, 0, 0], [0, 1, 0], [0, 0, 1]]))
