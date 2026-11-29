from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace
import numpy as np
import pytest
import spglib

from benchmarks.structural_campaign import parent_candidate_contract as C
from benchmarks.structural_campaign import coarse_action_type as T

I = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
NEG = [[-1, 0, 0], [0, -1, 0], [0, 0, -1]]
TWOFOLD = [[-1, 0, 0], [0, 1, 0], [0, 0, -1]]


def op(rotation=I, translation=(0, 0, 0)):
    return dict(rotation=deepcopy(rotation), translation=list(translation))


def parent_source(lattice=None):
    frame = dict(lattice=deepcopy(lattice or I))
    raw = (json.dumps(frame, sort_keys=True) + '\n').encode()
    return raw, dict(path='frame.json', bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()), frame


def definition(operations=None, basis=None, origin=None, parent_lattice=None):
    operations = operations or [op()]
    basis = basis or I
    _, centerings = C.operations(operations)
    _, reference, frame = parent_source(parent_lattice)
    return dict(parent_frame_sha256=reference['sha256'], parent_frame_content_sha256=C.digest(frame),
        parent_primitive_basis=deepcopy(I), child_basis_rows=deepcopy(basis),
        child_origin=list(origin or [0, 0, 0]), child_operations=operations,
        child_centerings=C.plain(sorted(centerings)),
        child_lattice_in_parent_primitive=C.plain(C.transpose(C.mat(basis))))


def classify(value, parent_lattice=None):
    raw, reference, _ = parent_source(parent_lattice)
    return T.classify(value, expected_identity=C.digest(value),
                      parent_frame_bytes=raw, parent_frame_reference=reference)


@pytest.mark.parametrize('operations,basis,number', [
    ([op()], I, 1),
    ([op(), op(NEG)], I, 2),
    ([op(), op(TWOFOLD, (0, '1/2', 0))], [[2, 0, 0], [0, 2, 0], [0, 0, 2]], 4),
    ([op(), op(TWOFOLD), op(translation=('1/2', '1/2', 0)),
      op(TWOFOLD, ('1/2', '1/2', 0))], [[2, 0, 0], [0, 2, 0], [0, 0, 2]], 5),
])
def test_real_library_names_complete_actions_without_atomic_positions(monkeypatch, operations, basis, number):
    monkeypatch.setattr(spglib, 'get_symmetry_dataset', lambda *_args, **_kwargs:
                        (_ for _ in ()).throw(AssertionError('Atomic symmetry search is forbidden')))
    result = classify(definition(operations, basis))
    assert result['status'] == 'identified' and result['group_type']['number'] == number
    assert result['spglib_type_calls'] == 2 and not result['atomic_positions_used']
    assert not result['maximal_observed_symmetry_established'] and not result['training_target_admitted']


def test_integer_sheared_coordinates_preserve_group_type():
    first = definition([op(), op(TWOFOLD, (0, '1/2', 0))], [[2, 0, 0], [0, 2, 0], [0, 0, 2]])
    s = C.mat([[1, 1, 0], [0, 1, 0], [0, 0, 1]])
    inverse = C.inv(s)
    transformed = [dict(rotation=C.plain(C.mm(C.mm(inverse, r), s)),
                        translation=C.plain(C.mod(C.mv(inverse, t))))
                   for r, t in C.operations(first['child_operations'])[0]]
    basis = C.plain(C.mm(C.transpose(s), C.mat(first['child_basis_rows'])))
    second = definition(transformed, basis)
    a, b = classify(first), classify(second)
    assert a['group_type']['number'] == b['group_type']['number'] == 4
    assert b['action_identity'] != a['action_identity']


def test_operation_order_and_literal_origin_do_not_erase_action_identity():
    a = definition([op(), op(NEG)], [[3, 0, 0], [0, 1, 0], [0, 0, 1]])
    b = deepcopy(a); b['child_origin'] = [1, 0, 0]; b['child_operations'].reverse()
    first, second = classify(a), classify(b)
    assert first['group_type'] == second['group_type']
    assert first['action_identity'] != second['action_identity']
    assert first['operations_sha256'] == second['operations_sha256']


@pytest.mark.parametrize('damage', ['identity', 'centering', 'lattice', 'nonclosed', 'labels'])
def test_corrupt_or_nonstatic_input_fails_before_naming(monkeypatch, damage):
    value = definition()
    identity = C.digest(value)
    if damage == 'identity': value['child_origin'] = [1, 0, 0]
    elif damage == 'centering': value['child_centerings'] += [['1/2', 0, 0]]
    elif damage == 'lattice': value['child_lattice_in_parent_primitive'][0][0] = '2'
    elif damage == 'nonclosed': value['child_operations'] += [op(translation=('1/3', 0, 0))]
    else: value['declared_SG'] = 1
    if damage != 'identity': identity = C.digest(value)
    monkeypatch.setattr(spglib, 'get_spacegroup_type_from_symmetry', lambda *_args, **_kwargs:
                        (_ for _ in ()).throw(AssertionError('Naming entered before validation')))
    with pytest.raises(ValueError):
        raw, reference, _ = parent_source()
        T.classify(value, expected_identity=identity,
                   parent_frame_bytes=raw, parent_frame_reference=reference)


def test_wrong_naming_library_version_is_rejected(monkeypatch):
    monkeypatch.setattr(spglib, '__version__', 'unqualified')
    with pytest.raises(ValueError, match='Pinned'):
        classify(definition())


@pytest.mark.parametrize('mode', ['none', 'tolerance'])
def test_unresolved_library_answer_cannot_become_a_label(monkeypatch, mode):
    calls = []
    def name(*args, **kwargs):
        calls.append(kwargs['symprec'])
        if mode == 'none': return None
        return SimpleNamespace(number=len(calls), international_short='placeholder',
                               hall_number=len(calls), hall_symbol='placeholder', choice='')
    monkeypatch.setattr(spglib, 'get_spacegroup_type_from_symmetry', name)
    result = classify(definition())
    assert result['status'] == 'unresolved' and result['group_type'] is None
    assert calls == list(T.TOLERANCES)


def test_naming_metric_is_not_the_physical_source_cell():
    value = definition([op(), op(TWOFOLD, (0, '1/2', 0))], [[2, 0, 0], [0, 4, 0], [0, 0, 6]])
    result = classify(value)
    assert result['group_type']['number'] == 4
    assert result['invariant_metric_used_for_naming_only'] and not result['physical_cell_replaced']
    assert np.allclose(np.asarray(result['naming_metric'], float), np.eye(3))


def screw_four():
    rotation = C.mat([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    shift = C.vec([0, 0, '1/4'])
    r, t = C.E, C.Z
    result = []
    for _ in range(4):
        result.append(dict(rotation=C.plain(r), translation=C.plain(t)))
        t = C.mod(tuple(a + b for a, b in zip(C.mv(rotation, t), shift)))
        r = C.mm(rotation, r)
    return result


def test_enantiomorphic_type_uses_the_actual_child_handedness():
    operators = screw_four()
    reflection = C.mat([[-1, 0, 0], [0, 1, 0], [0, 0, 1]])
    converted = C.wire([(C.mm(C.mm(reflection, r), reflection), C.mod(C.mv(reflection, t)))
                        for r, t in C.operations(operators)[0]])
    right = classify(definition(operators))
    same_physical = classify(definition(converted, C.plain(reflection)))
    opposite_physical = classify(definition(operators, C.plain(reflection)))
    assert right['group_type']['number'] == same_physical['group_type']['number'] == 76
    assert opposite_physical['group_type']['number'] == 78
    assert same_physical['source_child_frame_orientation'] == -1
    assert same_physical['source_to_right_handed_fractional_transform'] == tuple(map(tuple, C.plain(reflection)))
    assert right['action_identity'] != same_physical['action_identity']


def test_parent_lattice_handedness_is_not_assumed_from_child_basis():
    reflection = [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]
    value = definition(screw_four(), reflection, parent_lattice=reflection)
    result = classify(value, reflection)
    assert result['parent_frame_orientation'] == -1 and result['source_child_frame_orientation'] == 1
    assert result['group_type']['number'] == 76


def test_changed_parent_frame_cannot_change_naming_orientation_silently():
    value = definition()
    raw, reference, _ = parent_source([[-1, 0, 0], [0, 1, 0], [0, 0, 1]])
    with pytest.raises(ValueError, match='parent frame'):
        T.classify(value, expected_identity=C.digest(value),
                   parent_frame_bytes=raw, parent_frame_reference=reference)
