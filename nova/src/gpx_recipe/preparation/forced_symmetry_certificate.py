"""Exact, conditional certificates for unavoidable extra site symmetry.

This module examines supplied reference sites and *complete allowed linear
spaces*, never sampled states. A successful certificate means the supplied
finite operation group fixes every allowed displacement and metric. It does
not name a space group, prove global maximality, establish completeness from
samples, or remove hypothesis aliases. Callers must independently authenticate
and prove the three completeness claims whose evidence hashes are retained.

Coordinates use columns; frame.basis_rows.T maps to the common parent frame.
Atomic basis rows are fractional displacements (three rows per active site).
Metric columns use reciprocal coefficients (G11,G22,G33,2G12,2G13,2G23).
Sites must be the full nonoverlapping occupied reference with fixed, exact
species/occupancy/isotropic-U labels. Mixtures, changing ADPs, nonlinear modes,
and changing the allowed metric space require a different certificate.
"""
from fractions import Fraction
import copy
import hashlib
import json
import re

SCHEMA = 'radar-forced-symmetry-certificate/v1'
MAX_SITES = 4096
MAX_OPERATIONS = 192
MAX_BASIS_ENTRIES = 2_000_000
_SHA = re.compile(r'[0-9a-f]{64}\Z')


def _q(x):
    if type(x) not in (int, str) or (isinstance(x, str) and len(x) > 160):
        raise ValueError('Exact integer or rational-string coordinates required')
    try:
        q = Fraction(x)
    except (ValueError, ZeroDivisionError):
        raise ValueError('Invalid exact rational') from None
    if max(q.numerator.bit_length(), q.denominator.bit_length()) > 256:
        raise ValueError('Rational exceeds certificate arithmetic bound')
    return q


def _matrix(value, rows, columns=None):
    if not isinstance(value, (list, tuple)) or len(value) != rows:
        raise ValueError('Complete rectangular matrix required')
    if columns is None:
        if rows and not isinstance(value[0], (list, tuple)):
            raise ValueError('Complete rectangular matrix required')
        columns = len(value[0]) if rows else 0
    if rows * columns > MAX_BASIS_ENTRIES or any(
            not isinstance(r, (list, tuple)) or len(r) != columns for r in value):
        raise ValueError('Bounded complete rectangular matrix required')
    return tuple(tuple(_q(x) for x in r) for r in value)


def _vector(value, n):
    return _matrix([value], 1, n)[0]


def _transpose(a):
    return tuple(zip(*a))


def _mul(a, b):
    return tuple(tuple(sum(x*y for x, y in zip(r, c)) for c in zip(*b)) for r in a)


def _mv(a, x):
    return tuple(sum(p*q for p, q in zip(r, x)) for r in a)


def _eye(n):
    return tuple(tuple(Fraction(i == j) for j in range(n)) for i in range(n))


def _det(a):
    return (a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])
            - a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])
            + a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0]))


def _inverse(a):
    n = len(a)
    rows = [list(r)+list(e) for r, e in zip(a, _eye(n))]
    for i in range(n):
        pivot = next((j for j in range(i, n) if rows[j][i]), None)
        if pivot is None:
            raise ValueError('Nonsingular frame required')
        rows[i], rows[pivot] = rows[pivot], rows[i]
        d = rows[i][i]
        rows[i] = [x/d for x in rows[i]]
        for j in range(n):
            if j != i:
                d = rows[j][i]
                rows[j] = [x-d*y for x, y in zip(rows[j], rows[i])]
    return tuple(tuple(r[n:]) for r in rows)


def _rank(a):
    rows = [list(r) for r in a]
    rank = 0
    for c in range(len(rows[0])):
        p = next((i for i in range(rank, len(rows)) if rows[i][c]), None)
        if p is None:
            continue
        rows[rank], rows[p] = rows[p], rows[rank]
        d = rows[rank][c]
        rows[rank] = [x/d for x in rows[rank]]
        for i in range(rank+1, len(rows)):
            d = rows[i][c]
            rows[i] = [x-d*y for x, y in zip(rows[i], rows[rank])]
        rank += 1
        if rank == len(rows):
            break
    return rank


def _mod(v):
    return tuple(x % 1 for x in v)


def _operation(value, *, normalize_translation=True):
    if not isinstance(value, dict) or set(value) != {'rotation', 'translation'}:
        raise ValueError('Exact Seitz operation required')
    r = _matrix(value['rotation'], 3, 3)
    t = _vector(value['translation'], 3)
    if normalize_translation:
        t = _mod(t)
    if any(x.denominator != 1 for row in r for x in row) or abs(_det(r)) != 1:
        raise ValueError('Integral unimodular operation rotation required')
    return r, t


def _group(values):
    if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= MAX_OPERATIONS:
        raise ValueError('Bounded complete finite group required')
    ops = tuple(_operation(v) for v in values)
    group = set(ops)
    if len(group) != len(ops) or (_eye(3), (Fraction(0),)*3) not in group:
        raise ValueError('Unique operations and identity required')
    for r, t in ops:
        for s, u in ops:
            if (_mul(r, s), _mod(tuple(x+y for x, y in zip(_mv(r, u), t)))) not in group:
                raise ValueError('Supplied operation list is not a closed finite group')
    return ops


def _frame(value):
    if not isinstance(value, dict) or set(value) != {'basis_rows', 'origin'}:
        raise ValueError('Explicit basis and origin required')
    s = _transpose(_matrix(value['basis_rows'], 3, 3))
    return s, _inverse(s), _vector(value['origin'], 3)


def _tensor(v):
    a, b, c, d, e, f = v
    return ((a, d/2, e/2), (d/2, b, f/2), (e/2, f/2, c))


def _serialized(value):
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, (tuple, list)):
        return [_serialized(x) for x in value]
    return value


def _digest(value):
    try:
        raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    except (ValueError, TypeError):
        raise ValueError('Finite JSON metadata required') from None
    if len(raw) > 32*1024**2:
        raise ValueError('Certificate input metadata exceeds 32 MiB')
    return hashlib.sha256(raw).hexdigest()


def certify_group_extension(*, sites, atomic_basis, metric_basis,
        reference_metric, reference_frame, operation_frame, operations,
        required_operations, completeness, aliases=(), parent_alignment=None):
    """Prove a supplied group fixes a supplied full reference/linear space.

    ``required_operations`` are the original hypothesis in reference coords.
    ``parent_alignment`` explicitly conjugates the candidate in parent coords.
    Completeness is an externally established premise: exact keys ``reference``,
    ``atomic``, ``metric`` each give its independently authenticated proof hash.
    This function checks dimensions/independence, not those external proofs.
    Negative symmetry findings return a failed certificate; malformed inputs
    raise ValueError. All aliases are retained without deduplication or relabeling.
    """
    if not isinstance(aliases, (list, tuple)) or len(aliases) > 4099:
        raise ValueError('Explicit bounded alias roster required')
    if (not isinstance(completeness, dict) or set(completeness) != {'reference', 'atomic', 'metric'}
            or any(not isinstance(x, str) or not _SHA.fullmatch(x) for x in completeness.values())):
        raise ValueError('Three explicit external completeness-evidence hashes required')
    if not isinstance(sites, (list, tuple)) or not 1 <= len(sites) <= MAX_SITES:
        raise ValueError('Complete bounded active-site reference required')
    reference = []
    for site in sites:
        if not isinstance(site, dict) or set(site) != {'fractional', 'species', 'occupancy', 'uiso'}:
            raise ValueError('Exact fixed isotropic-site attributes required')
        if not isinstance(site['species'], str) or not 1 <= len(site['species']) <= 100:
            raise ValueError('Explicit species required')
        occ, u = _q(site['occupancy']), _q(site['uiso'])
        if not 0 < occ <= 1 or u < 0:
            raise ValueError('Occupied, nonnegative-isotropic sites required')
        reference.append((_mod(_vector(site['fractional'], 3)), (site['species'], occ, u)))
    if len({p for p, _ in reference}) != len(reference):
        raise ValueError('Overlapping or mixed-site reference is unsupported')
    lookup = {value: i for i, value in enumerate(reference)}
    ab = _matrix(atomic_basis, 3*len(sites))
    mb = _matrix(metric_basis, 6)
    ad, md = len(ab[0]), len(mb[0])
    if _rank(ab) != ad or _rank(mb) != md:
        raise ValueError('Independent basis columns required')
    g = _tensor(_vector(reference_metric, 6))
    if g[0][0] <= 0 or g[0][0]*g[1][1]-g[0][1]**2 <= 0 or _det(g) <= 0:
        raise ValueError('Positive definite reference reciprocal metric required')
    source, _, so = _frame(operation_frame)
    target, ti, to = _frame(reference_frame)
    si = _inverse(source)
    q, u = _operation(parent_alignment or {'rotation': [[1,0,0],[0,1,0],[0,0,1]], 'translation': [0,0,0]}, normalize_translation=False)
    qi = _inverse(q)
    candidate = _group(operations)
    required = set(_group(required_operations))
    mapped = []
    for r, t in candidate:
        rp = _mul(_mul(source, r), si)
        tp = tuple(x+y-z for x, y, z in zip(_mv(source, t), so, _mv(rp, so)))
        rq = _mul(_mul(q, rp), qi)
        tq = tuple(x+y-z for x, y, z in zip(_mv(q, tp), u, _mv(rq, u)))
        rm = _mul(_mul(ti, rq), target)
        tm = _mod(_mv(ti, tuple(x+y-z for x, y, z in zip(_mv(rq, to), tq, to))))
        if any(x.denominator != 1 for row in rm for x in row):
            raise ValueError('Mapped operations do not preserve the reference cell lattice')
        mapped.append((rm, tm))
    if len(set(mapped)) != len(mapped):
        raise ValueError('Mapping collapsed distinct supplied operations')
    _group([{'rotation': _serialized(r), 'translation': _serialized(t)} for r, t in mapped])
    checks = []
    tensors = tuple(_tensor(v) for v in zip(*mb))
    for r, t in mapped:
        permutation = [lookup.get((_mod(tuple(x+y for x, y in zip(_mv(r, p), t))), attrs))
                       for p, attrs in reference]
        fixed_reference = None not in permutation and len(set(permutation)) == len(reference)
        fixed_atomic = fixed_reference and all(
            _mul(r, ab[3*i:3*i+3]) == ab[3*j:3*j+3] for i, j in enumerate(permutation))
        fixed_metric = all(_mul(_mul(r, v), _transpose(r)) == v for v in (g, *tensors))
        checks.append(dict(rotation=_serialized(r), translation=_serialized(t),
            additional=(r,t) not in required, preserves_reference=fixed_reference,
            fixes_all_atomic_columns=bool(fixed_atomic), fixes_reference_and_all_metric_columns=fixed_metric))
    contains = required <= set(mapped)
    fixed = contains and all(c['preserves_reference'] and c['fixes_all_atomic_columns']
                             and c['fixes_reference_and_all_metric_columns'] for c in checks)
    inputs = dict(sites=sites, atomic_basis=atomic_basis, metric_basis=metric_basis,
        reference_metric=reference_metric, reference_frame=reference_frame,
        operation_frame=operation_frame, operations=operations,
        required_operations=required_operations, completeness=completeness,
        aliases=aliases, parent_alignment=parent_alignment)
    return dict(schema=SCHEMA, input_sha256=_digest(inputs), conditional_certificate=bool(fixed),
        original_hypothesis_contained=contains, active_sites=len(sites),
        atomic_dimensions=ad, metric_dimensions=md, supplied_operations=len(mapped),
        forced_extra_operations=sum(c['additional'] for c in checks) if fixed else None,
        checks=checks, aliases=copy.deepcopy(list(aliases)), completeness=copy.deepcopy(completeness),
        scope='All supplied complete linear spaces and fixed active-site attributes; external completeness/ownership proof required',
        globally_maximal_group_proven=False, state_classifications=0, native_calls=0)
