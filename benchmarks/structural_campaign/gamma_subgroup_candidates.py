"""Exact full-translation subgroup hypotheses, independent of target labels.

The finite point quotient is enumerated exhaustively. Its full Seitz preimages
are all subgroups of the supplied parent that retain every parent translation.
This is not a claim that every subgroup is the exact symmetry of an available
atomic distortion: fixed spaces and their stabilizers must be checked later.
"""
from . import parent_candidate_contract as C
from .metric_stabilizer_candidates import _frame

SCHEMA = 'radar-parent-gamma-subgroup-candidates/v1'


def enumerate_candidates(*, parent_frame_bytes, parent_frame_reference,
                         parent_primitive_basis, max_groups=4096):
    """Enumerate Γ/full-translation hypotheses, preserving conjugate embeddings.

    Canonical operation sets, not names, identify groups. File hashes bind the
    source bytes; ownership remains the caller's separate responsibility.
    Reaching the work cap returns an explicitly incomplete catalogue.
    """
    if type(max_groups) is not int or not 1 <= max_groups <= 4096:
        raise ValueError('max_groups must be an integer from1 to4096')
    frame, reference, ops, centers = _frame(parent_frame_bytes, parent_frame_reference)
    primitive = C.mat(parent_primitive_basis)
    inverse = C.inv(primitive)
    if (not C.integral(inverse) or abs(C.det(inverse)) != len(centers)
            or any(any(x.denominator != 1 for x in C.mv(inverse, t)) for t in centers)):
        raise ValueError('Primitive basis must exactly generate the parent translations')
    rotations = tuple(sorted({r for r, _ in ops}))
    ids = {r: i for i, r in enumerate(rotations)}
    table = tuple(tuple(ids[C.mm(a, b)] for b in rotations) for a in rotations)
    identity = ids[C.E]
    if (any(table[identity][i] != i or table[i][identity] != i for i in range(len(rotations)))
            or any(not any(table[i][j] == identity == table[j][i] for j in range(len(rotations)))
                   for i in range(len(rotations)))):
        raise ValueError('Finite quotient identity or inverses differ')

    def generated(generators):
        reached = {identity}
        pending = [identity]
        while pending:
            element = pending.pop()
            for generator in generators:
                product = table[element][generator]
                if product not in reached:
                    reached.add(product)
                    pending.append(product)
        return frozenset(reached)

    trivial = frozenset((identity,))
    groups = {trivial: ()}
    queue = [trivial]
    complete = True
    closures = 0
    while queue:
        group = queue.pop()
        for element in range(len(rotations)):
            if element in group:
                continue
            generators = groups[group] + (element,)
            child = generated(generators)
            closures += 1
            if not group < child:
                raise ValueError('Strict subgroup extension failed')
            if child not in groups:
                if len(groups) >= max_groups:
                    complete = False
                    continue
                groups[child] = generators
                queue.append(child)
    candidates = []
    for group in groups:
        subgroup, actual_centers = C.operations(C.wire([
            (r, t) for r, t in ops if ids[r] in group]))
        if actual_centers != centers or len(subgroup) != len(group) * len(centers):
            raise ValueError('Full quotient preimage lost a parent translation fibre')
        definition = dict(parent_frame_sha256=reference['sha256'],
            parent_frame_content_sha256=C.digest(frame), parent_primitive_basis=C.plain(primitive),
            child_basis_rows=C.plain(C.E), child_origin=C.plain(C.Z),
            child_operations=C.wire(subgroup), child_centerings=C.plain(sorted(centers)),
            child_lattice_in_parent_primitive=C.plain(inverse))
        candidates.append(dict(action_identity=C.digest(definition), definition=definition,
            point_operation_count=len(group), operation_count=len(subgroup),
            parent_relative_point_index=len(rotations) // len(group),
            primitive_translation_index=[1, 1], space_group_number=None,
            fixed_space_or_faithful_distortion_verified=False,
            maximal_observed_symmetry_established=False, training_admitted=False))
    candidates.sort(key=lambda c: c['action_identity'])
    if len({c['action_identity'] for c in candidates}) != len(candidates):
        raise ValueError('Distinct quotient subgroups produced duplicate preimages')
    result = dict(schema=SCHEMA, parent_frame=reference,
        parent_frame_content_sha256=C.digest(frame), candidates=candidates,
        complete=complete, discovered_groups=len(groups), maximum_groups=max_groups,
        closure_count=closures, parent_point_operation_count=len(rotations),
        parent_operation_count=len(ops),
        coverage='All supplied-parent subgroups retaining the full parent translation lattice',
        excluded=['nonzero-k or enlarged-translation cells', 'symmetries outside parent',
                  'faithful atomic-mode realization', 'experimental structure assignment'],
        conjugate_embeddings_merged=False, source_labels_used=False,
        atomic_coordinates_used=False, native_calls=0, model_calls=0, training_admitted=False)
    result['identity'] = C.digest(result)
    return C.freeze(result)
