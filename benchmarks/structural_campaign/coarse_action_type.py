"""Name an exact supplied chart action without reading atomic positions.

The caller authenticates the action's owner. This module checks its content,
finite group and child-lattice algebra, then uses a pinned naming library.
The invariant metric is a numerical aid for naming, never a physical cell or
a replacement for the source's diffraction model. A named subgroup is not a
unique experimental structure, a maximal stabilizer, or a training target.
"""
import hashlib
import json
import numpy as np

from . import parent_candidate_contract as C

SCHEMA = 'radar-exact-coarse-action-type/v1'
TOLERANCES = (1e-7, 1e-5)
EXPECTED_SPGLIB = '2.8.0'
FIELDS = frozenset(('parent_frame_sha256', 'parent_frame_content_sha256',
    'parent_primitive_basis', 'child_basis_rows', 'child_origin', 'child_operations',
    'child_centerings', 'child_lattice_in_parent_primitive'))


def checked_action(definition, expected_identity):
    """Validate the closed action and recover a group-invariant naming metric."""
    C._sha(expected_identity)
    if not hasattr(definition, 'keys') or set(definition) != FIELDS:
        raise ValueError('Exact static action fields required; no labels or atom fields')
    if C.digest(definition) != expected_identity:
        raise ValueError('Action identity differs')
    for name in ('parent_frame_sha256', 'parent_frame_content_sha256'):
        C._sha(definition[name])
    parent = C.mat(definition['parent_primitive_basis'])
    child = C.mat(definition['child_basis_rows'])
    C.vec(definition['child_origin'])  # Preserve literal origin in the bound identity.
    lattice = C.mm(C.inv(parent), C.transpose(child))
    if (lattice != C.mat(definition['child_lattice_in_parent_primitive'])
            or not C.integral(lattice) or not C.det(lattice)):
        raise ValueError('Exact non-singular child translation lattice required')
    operations, centerings = C.operations(definition['child_operations'])
    declared_centerings = tuple(C.vec(v) for v in definition['child_centerings'])
    if len(set(declared_centerings)) != len(declared_centerings) or set(declared_centerings) != centerings:
        raise ValueError('Full normalized centering group differs')
    if any(any(x.denominator != 1 for x in C.mv(lattice, t)) for t in centerings):
        raise ValueError('Child centering is outside the parent translation lattice')
    index = abs(C.det(lattice)) / len(centerings)
    if index.denominator != 1 or not 1 <= index <= 4096:
        raise ValueError('Bounded integral primitive translation index required')
    rotations = sorted({r for r, _ in operations})
    if any(abs(x) > 512 for r in rotations for row in r for x in row):
        raise ValueError('Naming rotation bound exceeded')
    metric = tuple(tuple(sum(sum(r[k][i] * r[k][j] for k in range(3))
                             for r in rotations) for j in range(3)) for i in range(3))
    scale = sum(metric[i][i] for i in range(3)) / 3
    metric = tuple(tuple(x / scale for x in row) for row in metric)
    if (metric[0][0] <= 0 or metric[0][0] * metric[1][1] - metric[0][1] ** 2 <= 0
            or C.det(metric) <= 0):
        raise ValueError('Positive naming metric required')
    if any(C.mm(C.mm(C.transpose(r), metric), r) != metric for r in rotations):
        raise ValueError('Naming metric is not exactly group invariant')
    return operations, metric, index


def _parent_orientation(raw, reference, definition):
    reference = C._ref(reference)
    if (type(raw) is not bytes or not 0 < len(raw) <= 2 * 1024 ** 2
            or len(raw) != reference['bytes']
            or hashlib.sha256(raw).hexdigest() != reference['sha256']
            or reference['sha256'] != definition['parent_frame_sha256']):
        raise ValueError('Exact authenticated parent frame bytes required')
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate parent-frame key')
            result[key] = value
        return result
    frame = json.loads(raw, object_pairs_hook=pairs,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite parent frame')))
    if not isinstance(frame, dict) or C.digest(frame) != definition['parent_frame_content_sha256']:
        raise ValueError('Parent frame content differs')
    values = frame['lattice']
    if (not isinstance(values, list) or len(values) != 3
            or any(not isinstance(row, list) or len(row) != 3 for row in values)
            or any(type(x) not in (int, float) for row in values for x in row)):
        raise ValueError('Literal numeric parent row lattice required')
    lattice = np.asarray(values, dtype=np.float64)
    if (not np.isfinite(lattice).all() or np.max(np.abs(lattice)) > 1e6
            or np.linalg.cond(lattice) > 1e10):
        raise ValueError('Stable finite parent lattice required')
    determinant = np.linalg.det(lattice)
    if not np.isfinite(determinant) or determinant == 0:
        raise ValueError('Non-singular parent row lattice required')
    return (1 if determinant > 0 else -1), reference


def classify(definition, *, expected_identity, parent_frame_bytes,
             parent_frame_reference, expected_spglib_version=EXPECTED_SPGLIB):
    """Classify only the supplied exact action, retaining unresolved outcomes.

    Numerical naming must agree at both recorded tolerances. Neither source
    SG labels nor atomic positions are inputs. Different literal origins and
    embeddings retain their identities even if their international type agrees.
    A left-handed child frame is explicitly converted to a right-handed frame,
    using the authenticated physical parent lattice to establish handedness.
    """
    operations, metric, index = checked_action(definition, expected_identity)
    parent_sign, parent_ref = _parent_orientation(parent_frame_bytes, parent_frame_reference, definition)
    basis_sign = 1 if C.det(C.mat(definition['child_basis_rows'])) > 0 else -1
    child_sign = parent_sign * basis_sign
    transform = C.E if child_sign > 0 else C.mat([[-1, 0, 0], [0, 1, 0], [0, 0, 1]])
    source_operations = operations
    if child_sign < 0:
        operations, _ = C.operations(C.wire([
            (C.mm(C.mm(transform, rotation), transform), C.mod(C.mv(transform, translation)))
            for rotation, translation in operations]))
        metric = C.mm(C.mm(C.transpose(transform), metric), transform)
    import spglib
    if expected_spglib_version != EXPECTED_SPGLIB or spglib.__version__ != EXPECTED_SPGLIB:
        raise ValueError('Pinned spglib2.8.0 naming runtime required')
    numeric_metric = np.asarray(metric, dtype=np.float64)
    if not np.isfinite(numeric_metric).all() or np.linalg.cond(numeric_metric) > 1e10:
        raise ValueError('Numerically stable invariant naming metric required')
    lattice = np.linalg.cholesky(numeric_metric)
    rotations = np.asarray([r for r, _ in operations], dtype=np.intc)
    translations = np.asarray([t for _, t in operations], dtype=np.float64)
    calls = []
    for tolerance in TOLERANCES:
        value = spglib.get_spacegroup_type_from_symmetry(rotations, translations,
                                                        lattice=lattice, symprec=tolerance)
        if value is None:
            calls.append(None)
        else:
            record = {name: getattr(value, name) for name in
                      ('number', 'international_short', 'hall_number', 'hall_symbol', 'choice')}
            if not 1 <= record['number'] <= 230 or not 1 <= record['hall_number'] <= 530:
                raise ValueError('Naming library returned an invalid group type')
            calls.append(record)
    resolved = calls[0] is not None and calls[0] == calls[1]
    return C.freeze(dict(schema=SCHEMA, action_identity=expected_identity,
        status='identified' if resolved else 'unresolved',
        group_type=calls[0] if resolved else None,
        reason=None if resolved else 'Naming unavailable or inconsistent between the two tolerances',
        naming_results=calls, naming_tolerances=list(TOLERANCES),
        spglib_version=spglib.__version__, primitive_translation_index=[index.numerator, index.denominator],
        operations_sha256=C.digest(C.wire(source_operations)),
        normalized_operations_sha256=C.digest(C.wire(operations)), naming_metric=C.plain(metric),
        parent_frame=parent_ref, parent_frame_orientation=parent_sign,
        source_child_frame_orientation=child_sign,
        source_to_right_handed_fractional_transform=C.plain(transform),
        invariant_metric_used_for_naming_only=True, physical_cell_replaced=False,
        classification_scope='international type of the supplied exact action',
        source_SG_labels_used=False, atomic_positions_used=False,
        maximal_observed_symmetry_established=False, experimental_structure_established=False,
        training_target_admitted=False, model_calls=0, diffraction_calls=0,
        spglib_type_calls=len(calls)))
