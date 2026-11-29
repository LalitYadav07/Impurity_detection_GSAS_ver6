"""Exact atomic displacement spaces from small site-stabilizer problems.

The full displacement space is a direct sum over occupied-site orbits. Each
orbit needs a nullspace with only three columns, rather than a dense 3N-column
system. This is algebra for explicitly supplied sites and operations; it does
not establish a native model, physical chemistry, irrep labels, or a subgroup
catalogue. Global origin gauges are retained for a separate audited quotient.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache

from . import invariant_subspace as exact

MAX_SITES = 4096
MAX_OPERATIONS = 384
MAX_DENSE_SCALARS = 4_000_000
IDENTITY = exact._matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]])


def _mv(rotation, point):
    return tuple(sum((a*b for a, b in zip(row, point)), F(0)) for row in rotation)


def _image(rotation, translation, point):
    return tuple((a+b) % 1 for a, b in zip(_mv(rotation, point), translation))


def _group(values):
    if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= MAX_OPERATIONS:
        raise ValueError('A bounded complete operation group is required')
    ops = tuple(sorted(exact._operation(v) for v in values))
    return _closed_group(ops)


@lru_cache(maxsize=64)
def _closed_group(ops):
    """Reuse closure proofs only for the same parsed exact immutable group.

    Every caller still passes the bounded, strict rational-operation parser.
    The key and result contain only nested tuples and Fractions, so neither
    caller mutation nor operation order can change a cached proof. Failed
    closure checks are not cached. This does not cache sites or field ranks.
    """
    members = set(ops)
    if len(members) != len(ops) or (IDENTITY, (F(0),)*3) not in members:
        raise ValueError('Operations must be unique and contain the identity')
    products, shifts = {}, {}
    for r, t in ops:
        for s, u in ops:
            rs = products.setdefault((r, s), None)
            if rs is None:
                rs = exact._multiply(r, s)
                products[r, s] = rs
            ru = shifts.setdefault((r, u), None)
            if ru is None:
                ru = _mv(r, u)
                shifts[r, u] = ru
            if (rs, tuple((a+b) % 1 for a, b in zip(ru, t))) not in members:
                raise ValueError('Operation inventory is not a complete closed group')
    return ops


@dataclass(frozen=True)
class Orbit:
    anchor: int
    indices: tuple
    blocks: tuple
    start: int
    dimensions: int
    stabilizer_order: int


@dataclass(frozen=True)
class OrbitBasis:
    positions: tuple
    identities: tuple
    operations: tuple
    orbits: tuple
    dimensions: int
    source_bindings: tuple

    def permutations(self):
        """Materialize site actions in this object's canonical operation order."""
        lookup = {(label, point): i for i, (label, point) in enumerate(zip(self.identities, self.positions))}
        result = []
        for r, t in self.operations:
            action = tuple(lookup[(label, _image(r, t, point))]
                           for label, point in zip(self.identities, self.positions))
            if len(set(action)) != len(self.positions):
                raise ValueError('An operation is not a complete site permutation')
            result.append(action)
        return tuple(result)

    def dense(self, *, maximum_scalars=MAX_DENSE_SCALARS):
        """Materialize only when a downstream consumer explicitly has room."""
        if (type(maximum_scalars) is not int or not 0 <= maximum_scalars <= MAX_DENSE_SCALARS
                or 3*len(self.positions)*self.dimensions > maximum_scalars):
            raise ValueError('Dense displacement map exceeds its explicit scalar budget')
        matrix = [[F(0)]*self.dimensions for _ in range(3*len(self.positions))]
        for orbit in self.orbits:
            for site, block in zip(orbit.indices, orbit.blocks):
                for axis in range(3):
                    matrix[3*site+axis][orbit.start:orbit.start+orbit.dimensions] = block[axis]
        return matrix

    def apply(self, amplitudes):
        """Apply independent orbit coordinates without a global dense matrix."""
        if not isinstance(amplitudes, (list, tuple)) or len(amplitudes) != self.dimensions:
            raise ValueError('Every exact orbit amplitude is required')
        a = tuple(exact._q(v) for v in amplitudes)
        displacement = [(F(0),)*3 for _ in self.positions]
        for orbit in self.orbits:
            values = a[orbit.start:orbit.start+orbit.dimensions]
            for site, block in zip(orbit.indices, orbit.blocks):
                displacement[site] = _mv(block, values)
        return tuple(displacement)

    def summary(self):
        blocks = sum(3*o.dimensions*len(o.indices) for o in self.orbits)
        return dict(schema='radar-exact-orbit-displacement-basis/v1',
            sites=len(self.positions), operation_count=len(self.operations),
            orbit_count=len(self.orbits), full_invariant_dimensions=self.dimensions,
            local_nullspace_columns=3, retained_block_scalars=blocks,
            dense_scalars=3*len(self.positions)*self.dimensions,
            site_orbits=[dict(anchor=o.anchor, sites=len(o.indices),
                             dimensions=o.dimensions, stabilizer_order=o.stabilizer_order)
                         for o in self.orbits],
            exact_group_closure=True, all_transport_witnesses_agree=True,
            origin_gauge_removed=False, physical_normalization_performed=False,
            irrep_labels_assigned=False, native_qualified=False, source_files_verified=False,
            source_bindings=dict(self.source_bindings),
            positions_sha256=exact._hash(dict(positions=exact._strings(self.positions), identities=self.identities)),
            operations_sha256=exact._hash(exact._strings(self.operations)))


def build(*, positions, identities, operations, source_bindings):
    """Construct the complete invariant displacement space orbit by orbit."""
    if not isinstance(positions, (list, tuple)) or not 1 <= len(positions) <= MAX_SITES:
        raise ValueError('A bounded complete occupied-site inventory is required')
    x = tuple(tuple(v % 1 for v in row) for row in exact._site_matrix(positions, len(positions)))
    if (not isinstance(identities, (list, tuple)) or len(identities) != len(x)
            or any(not isinstance(v, str) or not 1 <= len(v) <= 256 for v in identities)):
        raise ValueError('Explicit site identities must include chemical/occupancy distinctions')
    if (not isinstance(source_bindings, dict) or not 1 <= len(source_bindings) <= 16
            or any(not isinstance(k, str) or not k or len(k) > 64
                   or not isinstance(v, str) or len(v) != 64 or set(v)-set('0123456789abcdef')
                   for k, v in source_bindings.items())):
        raise ValueError('Explicit source content hashes are required')
    ids = tuple(identities)
    lookup = {(label, point): i for i, (label, point) in enumerate(zip(ids, x))}
    if len(lookup) != len(x):
        raise ValueError('Duplicate indistinguishable sites give an ambiguous action')
    ops = _group(operations)
    unseen, orbits, dimension = set(range(len(x))), [], 0
    while unseen:
        anchor = min(unseen)
        witnesses, stabilizer = {}, []
        for r, t in ops:
            j = lookup.get((ids[anchor], _image(r, t, x[anchor])))
            if j is None:
                raise ValueError('An exact species-preserving site image is missing')
            witnesses.setdefault(j, []).append(r)
            if j == anchor:
                stabilizer.append(r)
        sites = tuple(sorted(witnesses))
        if not set(sites) <= unseen or len(sites)*len(stabilizer) != len(ops):
            raise ValueError('Occupied-site orbits or stabilizer orders are inconsistent')
        equations = sorted(set(tuple(r[i][j]-IDENTITY[i][j] for j in range(3))
                               for r in stabilizer for i in range(3)))
        vectors, _ = exact._nullspace(equations, 3)
        seed = tuple(tuple(v[i] for v in vectors) for i in range(3))
        blocks = []
        for site in sites:
            alternatives = [exact._multiply(r, seed) for r in witnesses[site]]
            if any(block != alternatives[0] for block in alternatives):
                raise ValueError('Site displacement transport depends on its operation witness')
            blocks.append(alternatives[0])
        orbits.append(Orbit(anchor, sites, tuple(blocks), dimension, len(vectors), len(stabilizer)))
        dimension += len(vectors)
        unseen.difference_update(sites)
    return OrbitBasis(x, ids, ops, tuple(orbits), dimension, tuple(sorted(source_bindings.items())))
