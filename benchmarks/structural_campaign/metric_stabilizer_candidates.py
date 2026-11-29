"""Enumerate homogeneous-metric stabilizers inside a finite parent group.

This is an exact, finite candidate generator, not a structural classifier.
It covers every stabilizer of a positive reciprocal metric *within* the
supplied parent, retaining its complete translations and affine lifts. It
does not enumerate displacement subgroups, supercells or symmetry outside
the parent. Source atoms and labels do not determine candidate selection;
no diffraction arrays are read.
"""
from collections import deque
from fractions import Fraction as F
import hashlib
import json

from . import parent_candidate_contract as C
from .invariant_subspace import _nullspace

SCHEMA = 'radar-parent-metric-stabilizer-candidates/v1'
COEFFICIENTS = ('G11', 'G22', 'G33', '2G12', '2G13', '2G23')


def _tensor(vector):
    return ((vector[0], vector[3] / 2, vector[4] / 2),
            (vector[3] / 2, vector[1], vector[5] / 2),
            (vector[4] / 2, vector[5] / 2, vector[2]))


def _coefficients(matrix):
    return (matrix[0][0], matrix[1][1], matrix[2][2],
            2 * matrix[0][1], 2 * matrix[0][2], 2 * matrix[1][2])


def _equations(rotation):
    units = [tuple(F(i == j) for i in range(6)) for j in range(6)]
    images = [_coefficients(C.mm(C.mm(rotation, _tensor(v)),
                                      C.transpose(rotation))) for v in units]
    return tuple(tuple(images[j][i] - units[j][i] for j in range(6))
                 for i in range(6))


def _intersection(basis, equations):
    # Nullspaces are canonical in these fixed coefficient axes: increasing
    # pivot columns and identity on free coordinates. No floating thresholds.
    annihilator, _ = _nullspace(basis, 6)
    result, _ = _nullspace(tuple(annihilator) + equations, 6)
    return tuple(result)


def _fixes(equations, basis):
    return all(sum(x * y for x, y in zip(row, vector)) == 0
               for row in equations for vector in basis)


def _frame(raw, reference):
    reference = C._ref(reference)
    if (type(raw) is not bytes or not 0 < len(raw) <= 2 * 1024 ** 2
            or len(raw) != reference['bytes']
            or hashlib.sha256(raw).hexdigest() != reference['sha256']):
        raise ValueError('Exact hash-bound parent frame bytes required')
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate parent frame key')
            result[key] = value
        return result
    frame = json.loads(raw, object_pairs_hook=pairs,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite parent frame')))
    if not isinstance(frame, dict):
        raise ValueError('Parent frame object required')
    rotations, translations = frame['rotations'], frame['translations']
    if (not isinstance(rotations, list) or not isinstance(translations, list)
            or len(rotations) != len(translations)):
        raise ValueError('Complete equal-length parent operation arrays required')
    ops, centers = C.operations([dict(rotation=r, translation=t)
                                for r, t in zip(rotations, translations)])
    if any(abs(x) > 512 for r, _ in ops for row in r for x in row):
        raise ValueError('Bounded parent coordinate representation required')
    return frame, reference, ops, centers


def enumerate_candidates(*, parent_frame_bytes, parent_frame_reference,
                         parent_primitive_basis, max_spaces=4096):
    """Return all discovered exact metric stabilizers; report any truncation.

    For any subgroup H, Fix(H) is an intersection of individual fixed spaces.
    The traversal visits every such intersection. Its pointwise stabilizer
    S has exactly that fixed space; a generic positive tensor there has no
    additional parent operations. A parent-invariant positive Reynolds tensor
    belongs to every space, so positivity removes none of the candidates.

    File hashes bind content but do not establish external ownership. The
    caller must separately authenticate the source and its primitive basis.
    No output is automatically a training target or an observed structure.
    """
    if type(max_spaces) is not int or not 1 <= max_spaces <= 4096:
        raise ValueError('max_spaces must be an integer from1 to4096')
    frame, reference, ops, centers = _frame(parent_frame_bytes, parent_frame_reference)
    primitive = C.mat(parent_primitive_basis)
    inverse = C.inv(primitive)
    if (not C.integral(inverse) or abs(C.det(inverse)) != len(centers)
            or any(any(x.denominator != 1 for x in C.mv(inverse, t)) for t in centers)):
        raise ValueError('Primitive basis must exactly generate the parent translations')
    rotations = tuple(sorted({r for r, _ in ops}))
    equations = {r: _equations(r) for r in rotations}
    identity_basis = tuple(tuple(F(i == j) for i in range(6)) for j in range(6))
    reached = {identity_basis}
    queue = deque([identity_basis])
    processed = {}
    intersections = 0
    complete = True
    # Positive definite by identity term; invariant under every parent rotation
    # by left permutation of this finite group. It is a feasibility witness,
    # not the physical metric and usually not generic within a candidate space.
    positive = tuple(tuple(sum(sum(r[i][k] * r[j][k] for k in range(3))
                               for r in rotations) for j in range(3)) for i in range(3))
    positive_coefficients = _coefficients(positive)
    while queue:
        basis = queue.popleft()
        stabilizer = tuple(r for r in rotations if _fixes(equations[r], basis))
        processed[basis] = stabilizer
        for rotation in rotations:
            if rotation in stabilizer:
                continue
            child = _intersection(basis, equations[rotation])
            if not child or len(child) >= len(basis):
                raise ValueError('Invalid exact fixed-space intersection')
            intersections += 1
            if child not in reached:
                if len(reached) >= max_spaces:
                    complete = False
                    continue
                reached.add(child)
                queue.append(child)
    candidates = []
    for basis, stabilizer in processed.items():
        subgroup, actual_centers = C.operations(C.wire([
            (r, t) for r, t in ops if r in stabilizer]))
        if actual_centers != centers:
            raise ValueError('Metric stabilizer lost parent translations')
        all_equations = tuple(row for r in stabilizer for row in equations[r])
        fixed, _ = _nullspace(all_equations, 6)
        if tuple(fixed) != basis:
            raise ValueError('Pointwise stabilizer has a different fixed space')
        annihilator, _ = _nullspace(basis, 6)
        if not _fixes(annihilator, (positive_coefficients,)):
            raise ValueError('Positive parent tensor missing from fixed space')
        definition = dict(parent_frame_sha256=reference['sha256'],
            parent_frame_content_sha256=C.digest(frame), parent_primitive_basis=C.plain(primitive),
            child_basis_rows=C.plain(C.E), child_origin=C.plain(C.Z),
            child_operations=C.wire(subgroup), child_centerings=C.plain(sorted(centers)),
            child_lattice_in_parent_primitive=C.plain(inverse))
        candidates.append(dict(action_identity=C.digest(definition), definition=definition,
            reciprocal_metric_coefficients=COEFFICIENTS,
            exact_metric_basis_vectors=C.plain(basis), metric_dimension=len(basis),
            point_operation_count=len(stabilizer), operation_count=len(subgroup),
            primitive_translation_index=[1, 1], space_group_number=None,
            maximal_within_parent_for_generic_metric=True,
            maximal_in_all_crystallographic_operations=False,
            state_membership_verified=False, training_admitted=False))
    candidates.sort(key=lambda x: x['action_identity'])
    if len({x['action_identity'] for x in candidates}) != len(candidates):
        raise ValueError('Different fixed spaces produced duplicate stabilizers')
    result = dict(schema=SCHEMA, parent_frame=reference,
        parent_frame_content_sha256=C.digest(frame), candidates=candidates,
        complete=complete, discovered_spaces=len(reached), processed_spaces=len(processed),
        intersection_count=intersections, maximum_spaces=max_spaces,
        parent_point_operation_count=len(rotations), parent_operation_count=len(ops),
        positive_feasibility_metric=C.plain(positive), physical_metric_replaced=False,
        coverage='homogeneous reciprocal-metric stabilizers within this parent; full parent translations retained',
        exclusions=['atomic displacement subgroups', 'supercells and nonzero k',
                    'symmetry outside supplied parent', 'experimental structural assignment'],
        source_labels_used=False, atomic_coordinates_used=False,
        native_calls=0, model_calls=0, training_admitted=False)
    result['identity'] = C.digest(result)
    return C.freeze(result)
