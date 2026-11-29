"""Bounded, source-authenticated static descriptors for invariant queries.

This is a research feature contract, not a complete candidate enumeration or a
trained representation. Admission recompiles the owner-bound invariant query.
Ordinary sampled/named-mode charts without that numeric contract stay unscored.
Hashes, labels, folds, observed coordinates, energies and mode targets never
enter numeric arrays. Parent IDs are routing metadata, not learned embeddings.

Projectors use exact Euclidean subspaces in the authenticated fractional frame.
They are invariant to signs and invertible changes of basis within each space;
they are not physical energy tensors. A simultaneous permutation of source
sites and basis rows is canonicalized by exact static source-site coordinates.
Unit-cell changes and origin changes are distinct inputs, not assumed gauges.
"""
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
import re
import numpy as np

from . import parent_candidate_contract as C
from . import invariant_candidate_contract as Q
from .invariant_displacement_contract import _ratio as source_ratio


SCHEMA = 'radar-static-invariant-descriptors/research-v2-ionic-species'
MAX_SITES = 8
MAX_OPERATIONS = 48
MAX_CANDIDATES = 256
MAX_RECORDS = C.MAX_SOURCES + 3
SITE_WIDTH = 10
PARENT_WIDTH = 128 + SITE_WIDTH * MAX_SITES
OPERATION_WIDTH = 15
CANDIDATE_WIDTH = 15 + 2 * (3 * MAX_SITES) ** 2 + 2 * 6 ** 2 + 4
ELEMENTS = ('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn '
            'Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce '
            'Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At '
            'Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn '
            'Nh Fl Mc Lv Ts Og').split()
_ION = re.compile(r'([A-Z][a-z]?)(?:([1-9][0-9]{0,2})([+-])|([+-])([1-9][0-9]{0,2}))\Z')


class UnsupportedDescriptor(ValueError):
    """A valid candidate whose static numeric representation is not provided."""


def species_fields(value):
    """Return element and declared integer charge without changing source data.

    Both ``Fe2+`` and ``Fe+2`` are explicit ionic notation. The charge is an
    input declaration, not a validated oxidation state or a scattering-factor
    choice. Isotope, mixed-species and ambiguous charge syntax remain unscored.
    """
    if isinstance(value, str) and value in ELEMENTS:
        return value, 0
    match = _ION.fullmatch(value) if isinstance(value, str) else None
    if match is None or match[1] not in ELEMENTS:
        raise UnsupportedDescriptor('Element or explicit integer-charge label required; isotope/mixed species are not implemented')
    magnitude = int(match[2] or match[5])
    if magnitude > len(ELEMENTS):
        raise UnsupportedDescriptor('Declared integer charge exceeds the bounded descriptor range')
    sign = match[3] or match[4]
    return match[1], magnitude if sign == '+' else -magnitude


def _array(value, shape):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all() or np.max(np.abs(a), initial=0) > 1e6:
        raise ValueError('Bounded finite static feature array required')
    # An immutable bytes owner prevents re-enabling WRITEABLE on a view.
    return np.frombuffer(a.tobytes(), dtype=np.float64).reshape(shape)


def _array_id(a):
    return dict(shape=list(a.shape), dtype=a.dtype.str, sha256=hashlib.sha256(a.tobytes()).hexdigest())


def _inverse(a):
    n = len(a)
    rows = [list(row) + [Fraction(i == j) for j in range(n)] for i, row in enumerate(a)]
    for j in range(n):
        pivot = next((i for i in range(j, n) if rows[i][j]), None)
        if pivot is None:
            raise ValueError('Dependent static subspace columns')
        rows[j], rows[pivot] = rows[pivot], rows[j]
        d = rows[j][j]
        rows[j] = [x / d for x in rows[j]]
        for i in range(n):
            if i != j:
                d = rows[i][j]
                rows[i] = [x - d * y for x, y in zip(rows[i], rows[j])]
    return [row[n:] for row in rows]


def _projector(basis, rows, columns):
    """Exact B(B^T B)^-1 B^T, including the genuine zero-dimensional case."""
    if not 0 <= columns <= rows <= 24 or len(basis) != rows or any(len(x) != columns for x in basis):
        raise ValueError('Bounded exact subspace shape required')
    b = [[C.q(x) for x in row] for row in basis]
    if not columns:
        return np.zeros((rows, rows), dtype=np.float64)
    gram = [[sum(b[k][i] * b[k][j] for k in range(rows)) for j in range(columns)] for i in range(columns)]
    inverse = _inverse(gram)
    dual = [[sum(b[i][k] * inverse[k][j] for k in range(columns)) for j in range(columns)] for i in range(rows)]
    return np.array([[float(sum(dual[i][k] * b[j][k] for k in range(columns)))
                      for j in range(rows)] for i in range(rows)], dtype=np.float64)


def _numeric(static):
    """Private implementation. Public admission is compile_catalogue()."""
    atom, metric, chart = static['atomic'], static['metric'], static['chart']
    positions = [C.mod(C.vec(p)) for p in atom['source_positions']]
    n = len(positions)
    species = list(atom['source_species'])
    # Native-source fields may retain the exact binary-float rational, unlike
    # symmetry coefficients governed by C.q's tighter denominator bound.
    occ = [source_ratio(x) for x in atom['source_occupancy']]
    uiso = [source_ratio(x) for x in atom['source_uiso']]
    if not 1 <= n <= MAX_SITES or len(set(positions)) != n or any(len(v) != n for v in (species, occ, uiso)):
        raise ValueError('Small complete static site inventory required')
    parsed_species = [species_fields(s) for s in species]
    elements = [item[0] for item in parsed_species]
    charges = [item[1] for item in parsed_species]
    if any(not 0 < x <= 1 for x in occ) or any(x < 0 for x in uiso):
        raise ValueError('Positive occupancy and nonnegative static Uiso required')
    lattice = np.asarray(atom['lattice_rows'], dtype=np.float64)
    if lattice.shape != (3, 3) or not np.isfinite(lattice).all() or np.linalg.det(lattice) <= 0:
        raise ValueError('Positive authenticated row lattice required')
    total = sum(occ)
    composition = [float(sum(o for s, o in zip(elements, occ) if s == element) / total) for element in ELEMENTS]
    gram = lattice @ lattice.T
    trace = np.trace(gram)
    parent = composition + [float(gram[i, j] / trace) for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
    parent += [math.log(np.linalg.det(lattice)), math.log(float(total)),
               math.log1p(float(sum(o * u for o, u in zip(occ, uiso)) / total)), n / MAX_SITES]
    # Only authenticated parent-reference positions are admitted here, never
    # coordinates or mode amplitudes from an observed/sampled row.
    order = sorted(range(n), key=lambda i: (positions[i], species[i], occ[i], uiso[i]))
    sites = []
    for i in order:
        sites += [(ELEMENTS.index(elements[i]) + 1) / len(ELEMENTS), charges[i] / len(ELEMENTS),
                  float(occ[i]), math.log1p(float(uiso[i]))]
        sites += [f(2 * math.pi * float(x)) for x in positions[i] for f in (math.sin, math.cos)]
    parent += sites + [0.] * (SITE_WIDTH * (MAX_SITES - n))
    da = len(atom['exact_combined_basis'][0])
    dp = atom['parent_dimensions']
    dm = len(metric['exact_combined_basis'][0])
    mp = metric['parent_dimensions']
    if any(type(x) is not int for x in (dp, mp)) or not 0 <= dp <= da <= 3 * n or not 0 <= mp <= dm <= 6:
        raise ValueError('Exact parent/complement dimensions required')
    basis = [atom['exact_combined_basis'][3 * i + a] for i in order for a in range(3)]
    projectors = []
    for count in (da, dp):
        p = _projector([row[:count] for row in basis], 3 * n, count)
        padded = np.zeros((3 * MAX_SITES, 3 * MAX_SITES))
        padded[:3 * n, :3 * n] = p
        projectors.extend(padded.ravel())
    for count in (dm, mp):
        projectors.extend(_projector([row[:count] for row in metric['exact_combined_basis']], 6, count).ravel())
    subgroup = chart['subgroup']
    basis_rows = [float(x) for row in C.mat(subgroup['basis_rows']) for x in row]
    origin = C.mod(C.vec(subgroup['origin']))
    origin_phase = [f(2 * math.pi * float(x)) for x in origin for f in (math.sin, math.cos)]
    candidate = basis_rows + origin_phase + projectors + [da / 24, dp / 24, dm / 6, mp / 6]
    ops, _ = C.operations(subgroup['operations'])
    if len(ops) > MAX_OPERATIONS:
        raise ValueError('Small operation inventory required')
    tokens = [[float(x) for row in r for x in row] +
              [f(2 * math.pi * float(x)) for x in t for f in (math.sin, math.cos)] for r, t in sorted(ops)]
    return _array(parent, (PARENT_WIDTH,)), _array(candidate, (CANDIDATE_WIDTH,)), _array(tokens, (len(tokens), OPERATION_WIDTH))


@dataclass(frozen=True)
class Descriptor:
    key: tuple
    group: tuple
    features: np.ndarray
    operations: np.ndarray
    aliases: tuple
    identity: str


@dataclass(frozen=True)
class Catalogue:
    parent_id: str
    parent_features: np.ndarray | None
    descriptors: tuple
    unscored: tuple
    provenance: object
    identity: str

    def check(self):
        """Protect the compiled feature packet from replacement/mutation."""
        _validate(self)
        if self.identity != C.digest(_record(self)):
            raise ValueError('Compiled descriptor packet changed')


def _record(catalogue):
    return dict(schema=SCHEMA, parent_id=catalogue.parent_id,
                parent=None if catalogue.parent_features is None else _array_id(catalogue.parent_features),
                descriptors=[dict(key=d.key, group=d.group, features=_array_id(d.features), operations=_array_id(d.operations),
                                  aliases=d.aliases, identity=d.identity) for d in catalogue.descriptors],
                unscored=C.plain(catalogue.unscored), provenance=C.plain(catalogue.provenance),
                native_qualified=False, training_admitted=False)


def _validate(c):
    C._sha(c.parent_id)
    if (not 0 <= len(c.descriptors) <= MAX_CANDIDATES
            or not 1 <= len(c.descriptors) + len(c.unscored) <= MAX_RECORDS):
        raise ValueError('Nonempty bounded catalogue required')
    arrays = []
    if c.parent_features is not None:
        if c.parent_features.shape != (PARENT_WIDTH,):
            raise ValueError('Parent feature shape changed')
        arrays.append(c.parent_features)
    if bool(c.descriptors) != (c.parent_features is not None):
        raise ValueError('Scored candidates require parent features')
    keys = []
    for d in c.descriptors:
        if d.key[0] != c.parent_id or len(d.key) != 2:
            raise ValueError('Parent-local static key required')
        C._sha(d.key[1]); C._sha(d.identity); C.group_key(d.group)
        if d.features.shape != (CANDIDATE_WIDTH,) or d.operations.ndim != 2 or d.operations.shape[1] != OPERATION_WIDTH or not 1 <= len(d.operations) <= MAX_OPERATIONS:
            raise ValueError('Candidate feature shape changed')
        arrays += [d.features, d.operations]
        keys.append(d.key)
    if keys != sorted(set(keys)):
        raise ValueError('Unique sorted static keys required')
    if any(a.dtype != np.float64 or a.flags.writeable or not np.isfinite(a).all() for a in arrays):
        raise ValueError('Immutable finite float64 descriptors required')


def compile_catalogue(root, inventory, query_bindings):
    """Authenticate each numeric query and keep the rest explicitly unscored.

    ``query_bindings`` contains the exact keyword arguments accepted by
    compile_invariant_query. The caller chooses the complete catalogue before
    row labels are seen. This function reads metadata only, never row arrays.
    """
    if not isinstance(inventory, C.Inventory) or not 1 <= len(inventory.candidates) <= MAX_RECORDS:
        raise ValueError('Bounded immutable candidate inventory required')
    if not isinstance(query_bindings, (tuple, list)) or len(query_bindings) > MAX_CANDIDATES:
        raise ValueError('Bounded explicit query bindings required')
    C._sha(inventory.parent_id)
    candidates = {c.identity: c for c in inventory.candidates}
    if len(candidates) != len(inventory.candidates):
        raise ValueError('Inventory artifact identities must already be unique')
    authenticated = {}
    binding_records = {}
    for bindings in query_bindings:
        q = Q.compile_invariant_query(root, **bindings)
        if q.identity not in candidates or q != candidates[q.identity]:
            raise ValueError('Authenticated query is absent/different in chosen inventory')
        if q.metadata['parent_frame']['sha256'] != inventory.parent_id:
            raise ValueError('Query belongs to a different parent')
        authenticated[q.identity] = q
        binding_records[q.identity] = dict(candidate_identity=q.identity, bindings=C.plain(bindings))
    grouped, unscored = {}, []
    parent = None
    for c in sorted(inventory.candidates, key=lambda x: x.identity):
        if c.identity not in authenticated:
            unscored.append(C.freeze(dict(artifact_identity=c.identity, static_identity=c.static_descriptor_identity,
                coarse_group=c.coarse_group, reason='No authenticated numeric invariant-query descriptor')))
            continue
        q = authenticated[c.identity]
        static = q.metadata['static_definition']
        if C.digest(static) != q.static_descriptor_identity:
            raise ValueError('Static definition changed')
        try:
            p, features, ops = _numeric(static)
        except UnsupportedDescriptor as error:
            unscored.append(C.freeze(dict(artifact_identity=c.identity, static_identity=c.static_descriptor_identity,
                coarse_group=c.coarse_group, reason=str(error))))
            continue
        if parent is not None and not np.array_equal(p, parent):
            raise ValueError('One parent catalogue has conflicting static physical parent fields')
        parent = p
        key = (inventory.parent_id, q.static_descriptor_identity)
        existing = grouped.get(key)
        if existing is not None:
            if existing['group'] != q.coarse_group or not np.array_equal(features, existing['features']) or not np.array_equal(ops, existing['operations']):
                raise ValueError('Conflicting exact static duplicate')
            existing['aliases'].append(q.identity)
        else:
            grouped[key] = dict(group=q.coarse_group, features=features, operations=ops, aliases=[q.identity])
    descriptors = []
    for key, entry in sorted(grouped.items()):
        aliases = tuple(sorted(set(entry['aliases'])))
        identity = C.digest(dict(key=key, group=entry['group'], features=_array_id(entry['features']), operations=_array_id(entry['operations'])))
        descriptors.append(Descriptor(key, entry['group'], entry['features'], entry['operations'], aliases, identity))
    provenance = C.freeze(dict(inventory_status=inventory.status, inventory_provenance_digest=C.digest(inventory.provenance),
        candidate_identities=sorted(candidates),
        query_bindings=[binding_records[k] for k in sorted(binding_records)]))
    provisional = Catalogue(inventory.parent_id, parent, tuple(descriptors), tuple(unscored), provenance, '')
    result = Catalogue(provisional.parent_id, parent, provisional.descriptors, provisional.unscored,
                       provenance, C.digest(_record(provisional)))
    result.check()
    return result


def description():
    return dict(schema=SCHEMA, parent_width=PARENT_WIDTH, candidate_width=CANDIDATE_WIDTH,
        operation_width=OPERATION_WIDTH, max_sites=MAX_SITES, max_operations=MAX_OPERATIONS,
        max_inventory_records=MAX_RECORDS, max_scored_static_candidates=MAX_CANDIDATES,
        numeric_inputs=['parent element composition/declared site charge/row-lattice/Uiso/periodic reference-site fields', 'candidate basis/origin/Seitz operations',
                        'exact fractional full/parent subspace projectors'],
        species_policy='Bare elements and explicit integer ionic charges; no isotope/mixed-species inference or oxidation-state validation',
        excluded=['SG/index labels', 'IDs/hashes/paths', 'row/fold/known masks', 'energies/q/current geometry'],
        frame_policy='Authenticated fixed fractional frame; no arbitrary cell/origin equivalence',
        feature_complete_identity=False, complete_catalogue=False, trained=False, native_qualified=False)
