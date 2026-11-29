"""Research-only exact equations for a captured parent-contained subgroup.

This module does not discover a space group or read/round native coordinates.
The caller supplies exact rational coordinates, mode coefficients and a complete
operation list in one captured input cell. Floating native maps require a
separate verified representation step; silently rounding them is forbidden.
No native generation, fitting, data selection or class relabelling occurs here.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from .source_rational import parse as _source_q

SCHEMA = "radar-exact-invariant-subspace-proposal/v1"


def _q(value):
    if isinstance(value, bool) or not isinstance(value, (int, str, Fraction)):
        raise ValueError("Exact integer/rational strings required; do not round floating native maps")
    try:
        result = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("Invalid exact rational") from exc
    if result.denominator > 10**9 or abs(result.numerator) > 10**15:
        raise ValueError("Exact coefficient exceeds the bounded rational representation")
    return result


def _matrix(value, rows=3, columns=3):
    if not isinstance(value, (tuple, list)) or len(value) != rows:
        raise ValueError("Exact matrix has the wrong row count")
    if any(not isinstance(row, (tuple, list)) or len(row) != columns for row in value):
        raise ValueError("Exact matrix has the wrong column count")
    return tuple(tuple(_q(x) for x in row) for row in value)


def _site_matrix(value, rows):
    """Site precision is independent of the bounded operation coefficients."""
    if (not isinstance(value, (tuple, list)) or len(value) != rows or
            any(not isinstance(row, (tuple, list)) or len(row) != 3 for row in value)):
        raise ValueError('Exact site matrix has the wrong shape')
    return tuple(tuple(_source_q(x) for x in row) for row in value)


def _transpose(a):
    return tuple(tuple(row[i] for row in a) for i in range(len(a[0])))


def _multiply(a, b):
    return tuple(tuple(sum((a[i][k] * b[k][j] for k in range(len(b))), Fraction(0))
                       for j in range(len(b[0]))) for i in range(len(a)))


def _det(a):
    return (a[0][0] * (a[1][1]*a[2][2] - a[1][2]*a[2][1])
            - a[0][1] * (a[1][0]*a[2][2] - a[1][2]*a[2][0])
            + a[0][2] * (a[1][0]*a[2][1] - a[1][1]*a[2][0]))


def _strings(value):
    if isinstance(value, (tuple, list)):
        return [_strings(x) for x in value]
    return str(value)


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _operation(value):
    if not isinstance(value, dict) or set(value) != {"rotation", "translation"}:
        raise ValueError("An exact operation contains only rotation and translation")
    r = _matrix(value["rotation"])
    if any(x.denominator != 1 for row in r for x in row) or abs(_det(r)) != 1:
        raise ValueError("An input-cell crystallographic rotation must be integral and unimodular")
    t = _matrix([value["translation"]], 1, 3)[0]
    return r, tuple(x % 1 for x in t)


def _operations(values):
    if not isinstance(values, (tuple, list)) or not 1 <= len(values) <= 192:
        raise ValueError("Supply a bounded complete captured subgroup operation list")
    ops = tuple(_operation(x) for x in values)
    return _closed_operations(ops)


@lru_cache(maxsize=64)
def _closed_operations(ops):
    """Reuse closure for the exact immutable tuple, retaining caller order.

    Parsing and operation-count limits run before cache lookup. Distinct
    orders have distinct entries, and an invalid inventory never populates
    the cache. No site mapping, matrix rank or numeric field is cached here.
    """
    if len(set(ops)) != len(ops):
        raise ValueError("Duplicate input-cell operation")
    identity = _matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    if (identity, (Fraction(0),)*3) not in ops:
        raise ValueError("Captured operation group has no identity")
    inventory = set(ops)
    reached = {(identity, (Fraction(0),)*3)}
    generators = []
    # Integral rotations act on translations modulo the input-cell lattice.
    # Closure under right multiplication by generators therefore proves full
    # closure: every element is a generator word. Add an unreached operation
    # until the complete supplied inventory has been generated. This checks
    # exactly the same group law as all pairs, without N-squared products.
    for generator in ops:
        if generator in reached:
            continue
        generators.append(generator)
        queue = list(reached)
        for r, t in queue:
            for s, u in generators:
                ru = tuple(sum((r[i][j]*u[j] for j in range(3)), Fraction(0)) for i in range(3))
                composed = _multiply(r, s), tuple((ru[i]+t[i]) % 1 for i in range(3))
                if composed not in inventory:
                    raise ValueError("Captured operation inventory is not closed in this input cell")
                if composed not in reached:
                    reached.add(composed)
                    queue.append(composed)
    if reached != inventory:
        raise ValueError("Captured operation generators did not reach the complete inventory")
    return ops


def _nullspace(rows, columns):
    """Exact nullspace; no amplitude cutoff, SVD tolerance or discarded mode."""
    a = [list(row) for row in rows if any(row)]
    pivot_columns = []
    cursor = 0
    for column in range(columns):
        pivot = next((i for i in range(cursor, len(a)) if a[i][column]), None)
        if pivot is None:
            continue
        a[cursor], a[pivot] = a[pivot], a[cursor]
        factor = a[cursor][column]
        a[cursor] = [x/factor for x in a[cursor]]
        for i in range(len(a)):
            if i != cursor and a[i][column]:
                factor = a[i][column]
                a[i] = [x-factor*y for x, y in zip(a[i], a[cursor])]
        pivot_columns.append(column)
        cursor += 1
        if cursor == len(a):
            break
    free = [i for i in range(columns) if i not in pivot_columns]
    vectors = []
    for column in free:
        v = [Fraction(0)]*columns
        v[column] = Fraction(1)
        for row, pivot in enumerate(pivot_columns):
            v[pivot] = -a[row][column]
        vectors.append(tuple(v))
    if any(sum((r[i]*v[i] for i in range(columns)), Fraction(0))
           for r in rows for v in vectors):
        raise ValueError("Internal exact nullspace residual is nonzero")
    return tuple(vectors), len(pivot_columns)


def derive(*, positions, identities, operations, displacement_map,
           reciprocal_metric, reciprocal_metric_modes, source_bindings):
    """Propose separate invariant displacement and reciprocal-strain kernels.

    positions are fractional column coordinates in the captured input cell;
    displacement_map is [atom, xyz, native parameter]. Each site identity must
    include all immutable species/occupancy distinctions. Mode and strain maps
    remain in the caller's declared parameter order. SG labels play no role.
    The exact-input requirement is intentional: this helper cannot certify an
    approximate rationalization of a refined native geometry.
    """
    if not isinstance(positions, (tuple, list)) or not 1 <= len(positions) <= 256:
        raise ValueError("Bounded parent atom inventory required")
    n = len(positions)
    x = _site_matrix(positions, n)
    if (not isinstance(identities, (tuple, list)) or len(identities) != n
            or any(not isinstance(z, str) or not z or len(z) > 200 for z in identities)):
        raise ValueError("One explicit species/occupancy identity per parent site is required")
    if (not isinstance(displacement_map, (tuple, list)) or len(displacement_map) != n
            or not displacement_map[0] or not displacement_map[0][0]):
        raise ValueError("Full native displacement map required")
    p = len(displacement_map[0][0])
    if not 1 <= p <= 256:
        raise ValueError("Bounded native displacement dimension required")
    m = tuple(_matrix(z, 3, p) for z in displacement_map)
    if not isinstance(reciprocal_metric_modes, (tuple, list)) or len(reciprocal_metric_modes) > 6:
        raise ValueError("At most six original reciprocal-metric coordinates are allowed")
    gm = tuple(_matrix(z) for z in reciprocal_metric_modes)
    g = _matrix(reciprocal_metric)
    if (g != _transpose(g) or g[0][0] <= 0
            or g[0][0]*g[1][1]-g[0][1]**2 <= 0 or _det(g) <= 0
            or any(z != _transpose(z) for z in gm)):
        raise ValueError("Positive reciprocal metric and symmetric native metric directions required")
    ops = _operations(operations)
    if len(ops)*n*3*p > 2_000_000:
        raise ValueError("Exact constraint proposal exceeds the research bound; decompose it explicitly")
    required = {"parent_sha256", "native_basis_sha256", "setting_sha256", "captured_operations_sha256"}
    if (not isinstance(source_bindings, dict) or set(source_bindings) != required
            or any(not isinstance(v, str) or len(v) != 64
                   or any(c not in "0123456789abcdef" for c in v) for v in source_bindings.values())):
        raise ValueError("Explicit source/setting/basis/operation SHA256 bindings required")
    op_payload = [{"rotation": _strings(r), "translation": _strings(t)} for r, t in ops]
    if source_bindings["captured_operations_sha256"] != _hash(op_payload):
        raise ValueError("Captured operation identity does not match exact operation content")
    perms = []
    for r, t in ops:
        if _multiply(_multiply(r, g), _transpose(r)) != g:
            raise ValueError("Captured subgroup does not preserve the zero-parent reciprocal metric")
        permutation = []
        for i, row in enumerate(x):
            target = tuple((sum((r[a][j]*row[j] for j in range(3)), Fraction(0))+t[a]) % 1 for a in range(3))
            matches = [j for j, point in enumerate(x)
                       if identities[i] == identities[j] and all((target[a]-point[a]) % 1 == 0 for a in range(3))]
            if len(matches) != 1:
                raise ValueError("Zero-parent atom map is missing or ambiguous; no nearest-atom assignment allowed")
            permutation.append(matches[0])
        if len(set(permutation)) != n:
            raise ValueError("Zero-parent operation is not a species-preserving permutation")
        perms.append(tuple(permutation))
    displacement_rows = []
    metric_rows = []
    for (r, _), permutation in zip(ops, perms):
        for i, j in enumerate(permutation):
            rm = _multiply(r, m[i])
            displacement_rows.extend(tuple(m[j][a][k]-rm[a][k] for k in range(p)) for a in range(3))
        transformed = tuple(_multiply(_multiply(r, mode), _transpose(r)) for mode in gm)
        for i in range(3):
            for j in range(i, 3):
                metric_rows.append(tuple(transformed[k][i][j]-gm[k][i][j] for k in range(len(gm))))
    displacement_basis, displacement_rank = _nullspace(displacement_rows, p)
    metric_basis, metric_rank = _nullspace(metric_rows, len(gm))
    result = dict(schema=SCHEMA, status="exact_input_equations_solved",
        source_bindings=dict(source_bindings), externally_verified_source_files=False,
        parent_preserved=True, input_cell_operation_count=len(ops), atom_count=n,
        operation_permutations=[list(x) for x in perms],
        native_displacement_parameters=p, displacement_constraint_rank=displacement_rank,
        displacement_subspace_dimension=len(displacement_basis),
        displacement_basis_native_coordinates=_strings(displacement_basis),
        native_metric_parameters=len(gm), metric_constraint_rank=metric_rank,
        metric_subspace_dimension=len(metric_basis),
        metric_basis_native_coordinates=_strings(metric_basis),
        parameter_order_changed=False, exact_constraint_residual_zero=True,
        reference_content_sha256=_hash(dict(positions=_strings(x), identities=list(identities), reciprocal_metric=_strings(g))),
        basis_content_sha256=_hash(dict(displacement_map=_strings(m), reciprocal_metric_modes=_strings(gm))),
        exact_captured_operations_sha256=_hash(op_payload),
        native_symmetry_confirmed=False, generic_space_group_confirmed=False,
        calculated_patterns=False, new_independent_trajectories=0,
        limitation="Exact supplied equations only; actual captured parent/basis admission and four bounded native nonzero-point checks remain mandatory.")
    result["proposal_sha256"] = _hash(result)
    return result


def operation_digest(operations):
    """Canonical exact content hash for an already reviewed captured operation list."""
    return _hash([{"rotation": _strings(r), "translation": _strings(t)} for r, t in _operations(operations)])
