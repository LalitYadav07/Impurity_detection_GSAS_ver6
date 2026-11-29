"""Exact, local realizability within fixed-occupancy/isotropic-ADP coordinates.

All original Gamma hypotheses are retained. A forced alias describes only
this displacement-plus-metric parameter space, never a globally absent group.
Uniform translations are quotiented out before testing generic stabilizers.
No observed arrays, space-group labels, native engines or models are used.
"""
from fractions import Fraction as F
import hashlib
import json
import math

from . import parent_candidate_contract as C
from . import invariant_subspace as I
from . import invariant_displacement_contract as D
from . import metric_stabilizer_candidates as M

SCHEMA = 'radar-gamma-fixed-field-realizability/v1'
FIELD_SCHEMA = 'radar-frame-bound-fixed-isotropic-fields/v1'
MAX_SITES = 8
MAX_COORDINATES = 30
MAX_OPERATIONS = 48
MAX_CANDIDATES = 133


def _require(value, message):
    if not value:
        raise ValueError(message)


def _json(raw, reference, maximum):
    reference = C._ref(reference)
    _require(type(raw) is bytes and 0 < len(raw) <= maximum
             and len(raw) == reference['bytes']
             and hashlib.sha256(raw).hexdigest() == reference['sha256'],
             'Exact bounded source bytes required')
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, 'Duplicate source key')
            result[key] = value
        return result
    value = json.loads(raw, object_pairs_hook=pairs,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite source value')))
    _require(isinstance(value, dict), 'Source object required')
    return value, reference


def _identity(n):
    return tuple(tuple(F(i == j) for j in range(n)) for i in range(n))


def _sparse(matrix):
    return tuple(tuple((j, x) for j, x in enumerate(row) if x) for row in matrix)


def _dense(rows, n):
    return tuple(tuple(dict(row).get(j, F(0)) for j in range(n)) for row in rows)


def _compose(left, right):
    result = []
    for row in left:
        values = {}
        for k, a in row:
            for j, b in right[k]:
                values[j] = values.get(j, F(0)) + a * b
        result.append(tuple((j, x) for j, x in sorted(values.items()) if x))
    return tuple(result)


def _apply(rows, matrix):
    n = len(matrix[0])
    return tuple(tuple(sum((a * matrix[k][j] for k, a in row), F(0))
                       for j in range(n)) for row in rows)


def _trace(matrix):
    return sum((row[i] for i, row in enumerate(matrix)), F(0))


def _mean(actions, indices, n):
    rows = [[F(0)] * n for _ in range(n)]
    for index in indices:
        for i, row in enumerate(actions[index]):
            for j, x in row:
                rows[i][j] += x
    return tuple(tuple(x / len(indices) for x in row) for row in rows)


def _gauge(matrix, weights, sites):
    total = sum(weights)
    means = [tuple(sum((weights[i] * matrix[3*i+a][j] for i in range(sites)), F(0)) / total
                   for j in range(len(matrix[0]))) for a in range(3)]
    return tuple(tuple(x - means[i % 3][j] for j, x in enumerate(row))
                 if i < 3 * sites else row for i, row in enumerate(matrix))


def _image_basis(matrix, dimension):
    # im(P) = ker(P^T)^perp. The two canonical nullspaces avoid any assumption
    # that the rational projector is orthogonal in the raw coordinate axes.
    left_null, _ = I._nullspace(tuple(zip(*matrix)), len(matrix))
    basis, rank = I._nullspace(left_null, len(matrix))
    _require(len(basis) == dimension and rank == len(matrix) - dimension,
             'Projector image rank differs from trace')
    _require(all(tuple(sum((row[k] * vector[k] for k in range(len(matrix))), F(0))
                       for row in matrix) == tuple(vector) for vector in basis),
             'Canonical image basis is outside projector image')
    return tuple(basis)


def _literal_metric(frame, ops):
    value = frame.get('lattice')
    _require(isinstance(value, list) and len(value) == 3
             and all(isinstance(row, list) and len(row) == 3 for row in value),
             'Literal parent row lattice required')
    _require(all(type(x) in (int, float) and math.isfinite(x) and abs(x) <= 1e6
                 for row in value for x in row), 'Finite bounded literal lattice required')
    lattice = tuple(tuple(F(x) if type(x) is int else F.from_float(x) for x in row)
                    for row in value)
    metric = C.mm(lattice, C.transpose(lattice))
    _require(C.det(lattice) != 0 and metric[0][0] > 0
             and metric[0][0] * metric[1][1] > metric[0][1] ** 2,
             'Non-singular positive parent metric required')
    _require(all(C.mm(C.mm(C.transpose(r), metric), r) == metric for r, _ in ops),
             'Literal parent metric needs a separate exact isometry witness; no rounding or projection')
    reciprocal = C.inv(metric)
    _require(all(C.mm(C.mm(r, reciprocal), C.transpose(r)) == reciprocal for r, _ in ops),
             'Reciprocal parent metric isometry differs')
    return metric, reciprocal


def _fields(raw, reference, frame, frame_ref, points):
    value, reference = _json(raw, reference, 64 * 1024)
    _require(set(value) == {'schema', 'parent_frame_sha256', 'site_order_sha256',
                           'species', 'occupancy', 'uiso'}
             and value['schema'] == FIELD_SCHEMA
             and value['parent_frame_sha256'] == frame_ref['sha256']
             and value['site_order_sha256'] == C.digest(frame['positions']),
             'Complete frame-bound fixed isotropic fields required')
    n = len(points)
    _require(all(isinstance(value[k], list) and len(value[k]) == n
                 for k in ('species', 'occupancy', 'uiso')), 'One complete field record per site required')
    species = value['species']
    _require(all(isinstance(s, str) and 0 < len(s) <= 64 for s in species), 'Explicit species required')
    # Scalar source fields retain the existing invariant-displacement
    # contract's exact 128-bit ratios, including binary-float provenance.
    # The stricter crystallographic-operation denominator cap is not a
    # source-field precision limit and must not round these values.
    occupancy = tuple(D._ratio(x) for x in value['occupancy'])
    uiso = tuple(D._ratio(x) for x in value['uiso'])
    _require(all(0 < x <= 1 for x in occupancy) and all(x >= 0 for x in uiso),
             'Positive fixed occupancies and nonnegative isotropic ADPs required')
    labels = tuple(C.digest([s, o, u]) for s, o, u in zip(species, occupancy, uiso))
    return value, reference, labels


def _representation(points, labels, ops, weights):
    sites = len(points)
    n = 3 * sites + 6
    permutations = D._permutations(points, labels, ops)
    _require(all(weights[i] == weights[j] for p in permutations for i, j in enumerate(p)),
             'Acoustic weights must be invariant under the full parent action')
    actions = []
    for (rotation, _), permutation in zip(ops, permutations):
        rows = [[] for _ in range(n)]
        for i, target in enumerate(permutation):
            for a in range(3):
                rows[3*target+a] = [(3*i+b, rotation[a][b]) for b in range(3) if rotation[a][b]]
        equations = M._equations(rotation)
        for a in range(6):
            rows[3*sites+a] = [(3*sites+b, equations[a][b] + F(a == b))
                              for b in range(6) if equations[a][b] + F(a == b)]
        actions.append(tuple(tuple(row) for row in rows))
    lookup = {operation: i for i, operation in enumerate(ops)}
    for i, (r, t) in enumerate(ops):
        for j, (s, u) in enumerate(ops):
            product = C.mm(r, s), C.mod(tuple(a+b for a, b in zip(t, C.mv(r, u))))
            _require(_compose(actions[i], actions[j]) == actions[lookup[product]],
                     'Parent action is not an exact representation')
    q = _gauge(_identity(n), weights, sites)
    _require(_gauge(q, weights, sites) == q and _trace(q) == n-3,
             'Acoustic quotient is not an exact rank-three removal')
    for axis in range(3):
        uniform = tuple(F(i < 3*sites and i % 3 == axis) for i in range(n))
        _require(all(sum((x*y for x,y in zip(row,uniform)), F(0)) == 0 for row in q),
                 'Uniform translation was not removed by the acoustic quotient')
    for action in actions:
        _require(_apply(action, q) == _gauge(_dense(action, n), weights, sites),
                 'Acoustic quotient does not commute with parent action')
    return tuple(actions), permutations, q


def audit(*, parent_frame_bytes, parent_frame_reference, site_fields_bytes,
          site_fields_reference, enumeration_bytes, enumeration_reference,
          acoustic_weights=None):
    """Prove every supplied H's generic stabilizer in this parameter space.

    The caller authenticates field provenance independently; this function
    binds exact bytes and checks complete field-preserving parent actions.
    Fixed source occupancies and isotropic ADPs cannot order in this space.
    No native calculations or actual-pattern comparisons occur.
    """
    frame, frame_ref, ops, centers = M._frame(parent_frame_bytes, parent_frame_reference)
    _require(len(ops) <= MAX_OPERATIONS, 'Small parent operation scope exceeded')
    positions = frame.get('positions')
    _require(isinstance(positions, list) and 1 <= len(positions) <= MAX_SITES,
             'At most eight unique exact parent sites required')
    points = tuple(C.mod(C.vec(x)) for x in positions)
    _require(1 <= len(points) <= MAX_SITES and len(set(points)) == len(points),
             'At most eight unique exact parent sites required')
    n = 3 * len(points) + 6
    _require(n <= MAX_COORDINATES, 'Coordinate scope exceeded')
    fields, fields_ref, labels = _fields(site_fields_bytes, site_fields_reference, frame, frame_ref, points)
    _require(acoustic_weights is None or isinstance(acoustic_weights, (tuple,list)),
             'Explicit acoustic weight vector required')
    weights = tuple(F(1) for _ in points) if acoustic_weights is None else tuple(C.q(x) for x in acoustic_weights)
    _require(len(weights) == len(points) and all(x > 0 for x in weights),
             'One positive exact acoustic weight per site required')
    metric, reciprocal = _literal_metric(frame, ops)
    actions, permutations, q = _representation(points, labels, ops, weights)
    inventory, inventory_ref = _json(enumeration_bytes, enumeration_reference, 8 * 1024 ** 2)
    identity = inventory.pop('identity', None)
    _require(identity == C.digest(inventory)
             and inventory.get('schema') == 'radar-parent-gamma-subgroup-candidates/v1'
             and inventory.get('parent_frame') == frame_ref
             and inventory.get('parent_frame_content_sha256') == C.digest(frame),
             'Bound Gamma enumeration required')
    candidates = inventory.get('candidates')
    _require(isinstance(candidates, list) and 1 <= len(candidates) <= MAX_CANDIDATES
             and inventory.get('discovered_groups') == len(candidates)
             and type(inventory.get('complete')) is bool, 'Bounded retained Gamma inventory required')
    op_ids = {op: i for i, op in enumerate(ops)}
    parsed = []
    by_operations = {}
    expected_fields = {'parent_frame_sha256', 'parent_frame_content_sha256', 'parent_primitive_basis',
                       'child_basis_rows', 'child_origin', 'child_operations', 'child_centerings',
                       'child_lattice_in_parent_primitive'}
    for candidate in candidates:
        definition = candidate['definition'];action_id = candidate['action_identity']
        _require(set(definition) == expected_fields and C.digest(definition) == action_id,
                 'Exact original Gamma action required')
        _require(definition['parent_frame_sha256'] == frame_ref['sha256']
                 and definition['parent_frame_content_sha256'] == C.digest(frame)
                 and C.mat(definition['child_basis_rows']) == C.E
                 and C.vec(definition['child_origin']) == C.Z,
                 'Original parent setting and origin required')
        subgroup, child_centers = C.operations(definition['child_operations'])
        primitive = C.mat(definition['parent_primitive_basis']);inverse = C.inv(primitive)
        _require(C.integral(inverse) and abs(C.det(inverse)) == len(centers)
                 and all(all(x.denominator == 1 for x in C.mv(inverse, t)) for t in centers)
                 and C.mat(definition['child_lattice_in_parent_primitive']) == inverse,
                 'Exact parent primitive translation basis required')
        _require(set(subgroup) <= set(ops) and child_centers == centers
                 and len(definition['child_centerings']) == len(centers)
                 and set(C.vec(t) for t in definition['child_centerings']) == centers,
                 'Full parent translations and contained operations required')
        key = frozenset(op_ids[op] for op in subgroup)
        _require(key not in by_operations, 'Duplicate Gamma subgroup')
        by_operations[key] = action_id;parsed.append((action_id, key))
    parameter_space = dict(parent_frame=frame_ref, site_fields=fields_ref,
        fixed_fields='species, occupancy and isotropic ADPs; no occupational or ADP ordering',
        fractional_displacements='all 3N coordinates near the original fixed site correspondence',
        metric_coefficients=M.COEFFICIENTS, acoustic_weights=C.plain(weights),
        acoustic_gauge='exact weighted zero mean; full uniform-translation subspace removed',
        coordinate_masks='none; complete displacement and metric coordinates',
        parent_action_sha256=C.digest(actions), gauge_sha256=C.digest(q))
    space_id = C.digest(parameter_space)
    cache = {}
    def projector(indices):
        if indices not in cache:
            raw = _mean(actions, sorted(indices), n)
            internal = _gauge(raw, weights, len(points))
            _require(_apply(_sparse(raw), raw) == raw and _apply(_sparse(internal), internal) == internal,
                     'Reynolds or acoustic-quotient projector is not idempotent')
            cache[indices] = raw, internal
        return cache[indices]
    rows = []
    for action_id, subgroup in parsed:
        raw, projected = projector(subgroup)
        dimension = _trace(projected);raw_dimension = _trace(raw)
        _require(dimension.denominator == raw_dimension.denominator == 1, 'Noninteger projector rank')
        basis = _image_basis(projected, int(dimension))
        fixed_acoustic = raw_dimension - dimension
        vector_trace = sum((sum(ops[i][0][a][a] for a in range(3)) for i in subgroup), F(0))/len(subgroup)
        _require(0 <= fixed_acoustic <= 3 and fixed_acoustic == vector_trace,
                 'Acoustic fixed dimension differs from vector representation')
        stabilizer = frozenset(i for i, action in enumerate(actions) if _apply(action, projected) == projected)
        _require(subgroup <= stabilizer, 'Original H is not contained in its parameter-space stabilizer')
        stable_ops, stable_centers = C.operations(C.wire([ops[i] for i in sorted(stabilizer)]))
        _require(stable_centers == centers and projector(stabilizer)[1] == projected,
                 'Recovered stabilizer changed the allowed parameter space')
        target = by_operations.get(stabilizer)
        _require(target is not None or not inventory['complete'], 'Complete inventory omitted recovered stabilizer')
        metric_dimension = sum((projected[i][i] for i in range(3*len(points), n)), F(0))
        _require(metric_dimension.denominator == 1 and 0 <= metric_dimension <= dimension,
                 'Metric projector dimension differs')
        rows.append(dict(action_identity=action_id, parameter_space_id=space_id,
            raw_fixed_dimension=int(raw_dimension), fixed_dimension=int(dimension),
            internal_displacement_dimension=int(dimension-metric_dimension), metric_dimension=int(metric_dimension),
            fixed_acoustic_dimension=int(fixed_acoustic), exact_projector=C.plain(projected),
            exact_image_basis=C.plain(basis), stabilizer_action_identity=target,
            stabilizer_operations=C.wire(stable_ops), stabilizer_contains_original=True,
            stabilizer_fixed_space_identical=True,
            forced_alias_in_this_parameter_space=stabilizer != subgroup,
            generic_parent_relative_stabilizer_is_original=stabilizer == subgroup,
            local_near_parent_fixed_permutations=True, globally_absent=False,
            occupational_or_adp_ordering_considered=False, training_admitted=False))
    result = dict(schema=SCHEMA, parent_frame=frame_ref, site_fields=fields_ref,
        enumeration=inventory_ref, parameter_space_id=space_id, parameter_space=parameter_space,
        site_count=len(points), raw_coordinate_dimension=n, quotient_coordinate_dimension=n-3,
        source_positions=C.plain(points), source_fields=fields, parent_operations=C.wire(ops),
        parent_permutations=C.plain(permutations), sparse_parent_actions=C.plain(actions),
        exact_acoustic_projector=C.plain(q), literal_direct_metric=C.plain(metric),
        literal_reciprocal_metric=C.plain(reciprocal), literal_parent_metric_isometry_exact=True,
        candidates=rows, input_catalogue_complete=inventory['complete'], all_original_hypotheses_retained=True,
        proof_complete=True, parent_representation_verified=True,
        acoustic_translation_kernel_verified=True, source_fields_externally_authenticated=False,
        native_calls=0, naming_calls=0, model_calls=0, observed_rows_read=0,
        training_admitted=False, maximal_observed_symmetry_established=False)
    result['identity'] = C.digest(result)
    return C.freeze(result)
