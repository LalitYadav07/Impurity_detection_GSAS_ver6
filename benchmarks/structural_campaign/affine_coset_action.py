"""Exact finite coset action for a certified embedded space subgroup.

This constructs G/H, not new diffraction patterns or a named subgroup. The
caller authenticates the original frame/action bytes. Existing primitive
translation and parent-containment certificates are replayed without using
atomic coordinates, fitted parameters, or numerical symmetry tolerances.
"""
from collections import deque
from dataclasses import dataclass
from fractions import Fraction

from . import parent_candidate_contract as C
from . import intermediate_block_systems as B
from . import integer_lattice_basis as Z


def multiply(a, b):
    r, t = a; s, u = b
    return C.mm(r, s), tuple(x+y for x,y in zip(t,C.mv(r,u)))


def _finite_generators(operations):
    """Generators of G/Z^3; explicit integer translations are added later."""
    identity = (C.E, C.Z)
    generators = []
    generated = {identity}
    for op in operations:
        if op in generated:
            continue
        generators.append(op)
        pending = deque(generated)
        while pending:
            previous = pending.popleft()
            for generator in generators:
                r,t = multiply(generator,previous); value = (r,C.mod(t))
                if value not in generated:
                    generated.add(value);pending.append(value)
    if generated != set(operations):
        raise AssertionError('Finite parent generators do not recover its operation set')
    return tuple(generators)


def _coset_key(op, lattice_inverse, embedded):
    r,t=op;choices=[]
    for hr,ht in embedded:
        rr=C.mm(r,hr)
        tt=tuple(x+y for x,y in zip(t,C.mv(r,ht)))
        # Use the orientation of each final representative, not the input g.
        # Although rL and rhL span the same lattice, their coordinate tuples
        # differ by an integer change of basis. Equal right cosets must use
        # the same final rr basis before selecting the canonical tuple.
        translated_inverse=C.mm(lattice_inverse,C.inv(rr))
        choices.append((rr,C.mod(C.mv(translated_inverse,tt))))
    return min(choices)


@dataclass(frozen=True)
class CosetAction:
    parent_frame_identity: str
    subgroup_action_identity: str
    primitive_translation_index: int
    degree: int
    generators: tuple
    representatives: tuple
    permutations: tuple
    subgroup_generators: tuple


def build_coset_action(parent_frame, definition, action_identity, *, maximum_cosets=B.MAX_DEGREE):
    """Return an exact transitive G/H action with H represented by point zero."""
    if (type(maximum_cosets) is not int or not 1<=maximum_cosets<=B.MAX_DEGREE
            or C.digest(definition)!=C._sha(action_identity)
            or definition['parent_frame_content_sha256']!=C.digest(parent_frame)):
        raise ValueError('Bounded, content-bound parent and subgroup required')
    parent_id=C._sha(definition['parent_frame_sha256'])
    parent_values=[dict(rotation=r,translation=t) for r,t in
                   zip(parent_frame['rotations'],parent_frame['translations'])]
    if len(parent_values)!=len(parent_frame['rotations']) or len(parent_values)!=len(parent_frame['translations']):
        raise ValueError('Complete parent operation list required')
    parent,_=C.operations(parent_values)
    child,centers=C.operations(definition['child_operations'])
    chart=dict(parent_primitive_basis=definition['parent_primitive_basis'],
        source_parent_sha256=parent_frame['source_sha256'],
        subgroup=dict(operations=definition['child_operations'],
            basis_rows=definition['child_basis_rows'],origin=definition['child_origin']))
    certificate=C.certify_primitive_index(chart,parent_frame,parent_frame_sha256=parent_id)
    if certificate['status']!='certified':
        raise ValueError('Embedded subgroup certification failed: '+certificate['reason'])
    lattice=C.transpose(C.mat(definition['child_basis_rows']));inverse=C.inv(lattice)
    primitive=C.mat(definition['parent_primitive_basis'])
    if (C.mat(definition['child_lattice_in_parent_primitive'])!=C.mm(C.inv(primitive),lattice)
            or set(C.vec(t) for t in definition['child_centerings'])!=centers
            or len(definition['child_centerings'])!=len(centers)):
        raise ValueError('Original translation/centering definition differs')
    origin=C.vec(definition['child_origin'])
    embedded=[]
    for r,t in child:
        rp=C.mm(C.mm(lattice,r),inverse)
        tp=tuple(x+y-z for x,y,z in zip(C.mv(lattice,t),origin,C.mv(rp,origin)))
        embedded.append((rp,tp))
    degree=abs(C.det(lattice))*Fraction(len(parent),len(child))
    if degree.denominator!=1 or not 1<=degree<=maximum_cosets:
        raise ValueError('Finite group index exceeds the reviewed coset bound')
    degree=int(degree)

    def key(op):
        # gH is the set of g*h modulo the right-translated L Z^3 lattice.
        # H rotations preserve L Z^3, so this representative set is independent
        # of which element of gH was supplied, including centered child cells.
        return _coset_key(op,inverse,embedded)

    translations=tuple((C.E,tuple(Fraction(i==j)for i in range(3)))for j in range(3))
    generators=tuple(sorted(set(_finite_generators(parent)+translations)))
    if len(generators)>B.MAX_GENERATORS:
        raise ValueError('Parent generator count exceeds finite-action bound')
    identity=(C.E,C.Z);representatives=[identity];lookup={key(identity):0};queue=deque([0])
    while queue:
        i=queue.popleft()
        for g in generators:
            candidate=multiply(g,representatives[i]);identity_key=key(candidate)
            if identity_key not in lookup:
                if len(representatives)==degree:
                    raise AssertionError('Coset action exceeded the certified group index')
                lookup[identity_key]=len(representatives);representatives.append(candidate);queue.append(len(representatives)-1)
    if len(representatives)!=degree:
        raise AssertionError('Coset action did not reach the certified group index')
    permutations=tuple(tuple(lookup[key(multiply(g,r))]for r in representatives)for g in generators)
    B._generators(permutations)
    child_translations=tuple((C.E,tuple(lattice[i][j]for i in range(3)))for j in range(3))
    subgroup_generators=tuple(sorted(set(tuple(embedded)+child_translations)))
    if any(key(h)!=key(identity)for h in subgroup_generators):
        raise AssertionError('A source subgroup generator does not fix the base coset')
    return CosetAction(C.digest(parent_frame),action_identity,certificate['index'][0],degree,
        generators,tuple(representatives),permutations,subgroup_generators)


def enumerate_intermediate_blocks(action, *, maximum_systems=B.MAX_SYSTEMS):
    if type(action) is not CosetAction:
        raise ValueError('An exact constructed coset action is required')
    return B.enumerate_blocks(action.permutations,maximum_systems=maximum_systems)


def lift_intermediate_action(parent_frame, definition, action, block):
    """Lift one invariant block to exact primitive-cell Seitz operations.

    This is a mathematical intermediate subgroup, not a claim that an observed
    state has that symmetry. No SG number is assigned; operator naming is a
    separate step. The returned primitive lattice has a two-sided integer-span
    witness, and containment of both H in K and K in G is checked exactly.
    """
    if (type(action)is not CosetAction or type(block)is not B.BlockSystem
            or action.parent_frame_identity!=C.digest(parent_frame)
            or action.subgroup_action_identity!=C.digest(definition)
            or len(block.partition)!=action.degree
            or B._validate(block.partition,action.permutations)!=block):
        raise ValueError('Matching exact coset action and invariant block required')
    child,_=C.operations(definition['child_operations'])
    old_lattice=C.transpose(C.mat(definition['child_basis_rows']));old_inverse=C.inv(old_lattice)
    origin=C.vec(definition['child_origin']);embedded=[]
    for r,t in child:
        rp=C.mm(C.mm(old_lattice,r),old_inverse)
        tp=tuple(x+y-z for x,y,z in zip(C.mv(old_lattice,t),origin,C.mv(rp,origin)))
        embedded.append((rp,tp))
    if len(block.base_block)*len(embedded)>65536:
        raise ValueError('Exact Seitz lift exceeds bounded finite representative count')
    lifts=tuple(multiply(action.representatives[i],h)for i in block.base_block for h in embedded)
    parent_basis=C.mat(definition['parent_primitive_basis']);parent_inverse=C.inv(parent_basis)
    translation_vectors=[]
    for t in [tuple(old_lattice[i][j]for i in range(3))for j in range(3)]+[t for r,t in lifts if r==C.E]:
        value=C.mv(parent_inverse,t)
        if any(x.denominator!=1 for x in value):
            raise AssertionError('Intermediate translation leaves the parent primitive lattice')
        translation_vectors.append(tuple(int(x)for x in value))
    proof=Z.basis(translation_vectors)
    primitive_integer=C.mat(C.transpose(proof.columns))
    lattice=C.mm(parent_basis,primitive_integer);inverse=C.inv(lattice)
    operations=set()
    for r,t in lifts:
        rr=C.mm(C.mm(inverse,r),lattice)
        if not C.integral(rr):raise AssertionError('Intermediate rotation does not preserve its translation lattice')
        operations.add((rr,C.mod(C.mv(inverse,t))))
    operations,centers=C.operations(C.wire(sorted(operations)))
    if centers!=frozenset((C.Z,)):
        raise AssertionError('Intermediate cell is not primitive')
    operation_set=set(operations)
    for r,t in action.subgroup_generators:
        rr=C.mm(C.mm(inverse,r),lattice)
        if not C.integral(rr)or (rr,C.mod(C.mv(inverse,t)))not in operation_set:
            raise AssertionError('Intermediate action lost a source subgroup generator')
    result=dict(parent_frame_sha256=definition['parent_frame_sha256'],
        parent_frame_content_sha256=definition['parent_frame_content_sha256'],
        parent_primitive_basis=C.plain(parent_basis),child_basis_rows=C.plain(C.transpose(lattice)),
        child_origin=C.plain(C.Z),child_operations=C.wire(operations),
        child_centerings=C.plain(sorted(centers)),child_lattice_in_parent_primitive=C.plain(primitive_integer))
    chart=dict(parent_primitive_basis=C.plain(parent_basis),source_parent_sha256=parent_frame['source_sha256'],
        subgroup=dict(operations=result['child_operations'],basis_rows=result['child_basis_rows'],origin=result['child_origin']))
    certificate=C.certify_primitive_index(chart,parent_frame,parent_frame_sha256=result['parent_frame_sha256'])
    if certificate['status']!='certified':
        raise AssertionError('Lifted intermediate action is not contained in parent')
    parent_ops,_=C.operations([dict(rotation=r,translation=t)for r,t in
                              zip(parent_frame['rotations'],parent_frame['translations'])])
    index=Fraction(len(parent_ops),len(operations))*abs(C.det(lattice))
    if index!=block.number_of_blocks or index*len(block.base_block)!=action.degree:
        raise AssertionError('Lifted group index differs from the exact block-system index')
    return C.freeze(dict(action_identity=C.digest(result),definition=result,
        primitive_translation_index=certificate['index'],parent_group_index=int(index),
        source_action_identity=action.subgroup_action_identity,base_block=block.base_block,
        translation_generators=translation_vectors,integer_basis=proof.columns,
        integer_basis_combinations=proof.combinations,integer_generator_coordinates=proof.coordinates,
        original_origin_preserved_in_operations=True,space_group_number=None,
        observed_symmetry_established=False,training_admitted=False))
