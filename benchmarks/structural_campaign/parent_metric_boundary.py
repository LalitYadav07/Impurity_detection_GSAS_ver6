"""Exact operation hypotheses for an atomic-parent, metric-only boundary.

This is group algebra, not a symmetry classifier or a state-admission API.
The source point operations preserve its declared invariant metric space.
Parent translations and parent inversion preserve every homogeneous metric.
Their closure is therefore a valid conditional hypothesis when the atoms
remain in the authenticated parent invariant space. No SG number is inferred.
"""
from . import parent_candidate_contract as C
from fractions import Fraction

SCHEMA='radar-parent-metric-boundary-operations/v1'
NEGATIVE_IDENTITY=tuple(tuple(-x for x in row)for row in C.E)


def compose(a,b):
    r,t=a;s,u=b
    return C.mm(r,s),C.mod(tuple(x+y for x,y in zip(t,C.mv(r,u))))


def _checked(hypothesis):
    if hypothesis.get('schema')!=SCHEMA:raise ValueError('Boundary hypothesis required')
    record=C.plain(hypothesis);identity=record.pop('identity',None)
    if C.digest(record)!=identity:raise ValueError('Boundary hypothesis identity changed')
    return C.operations(list(hypothesis['operations']))[0]


def derive(parent_frame,source_chart,*,parent_frame_sha256):
    """Return an immutable exact subgroup in the original parent cell.

    The caller authenticates file bytes. The result separately binds parsed
    content and requires an external atomic-parent and metric-span witness.
    It deliberately provides no inferred SG, mode basis, or training label.
    """
    C._sha(parent_frame_sha256)
    certificate=C.certify_primitive_index(source_chart,parent_frame,
        parent_frame_sha256=parent_frame_sha256)
    if certificate['status']!='certified':
        raise ValueError('Certified source containment/index required')
    parent_values=[dict(rotation=r,translation=t)for r,t in zip(parent_frame['rotations'],parent_frame['translations'])]
    parent,centres=C.operations(parent_values)
    parent_set=set(parent)
    sub=source_chart['subgroup'];s=C.transpose(C.mat(sub['basis_rows']));si=C.inv(s);o=C.vec(sub['origin'])
    source,_=C.operations(sub['operations']);inherited=set()
    for r,t in source:
        rp=C.mm(C.mm(s,r),si)
        tp=C.mod(tuple(a+b-c for a,b,c in zip(C.mv(s,t),o,C.mv(rp,o))))
        if (rp,tp)not in parent_set:raise ValueError('Source operation outside parent')
        inherited.add((rp,tp))
    inversions={x for x in parent if x[0]==NEGATIVE_IDENTITY}
    if not inversions:raise ValueError('Parent has no authenticated inversion')
    translations={(C.E,t)for t in centres}
    generators=inherited|translations|inversions
    closure={(C.E,C.Z)};pending=list(closure)
    while pending:
        a=pending.pop()
        for b in generators:
            value=compose(a,b)
            if value not in parent_set:raise ValueError('Closure escaped authenticated parent')
            if value not in closure:closure.add(value);pending.append(value)
            if len(closure)>len(parent):raise ValueError('Parent operation bound exceeded')
    ordered=tuple(sorted(closure));verified,actual_centres=C.operations(C.wire(ordered))
    if actual_centres!=centres:raise ValueError('Parent translations were not restored')
    # The output uses the original conventional parent cell. With the full
    # original centering subgroup, its primitive lattice index is exactly one.
    b=C.mat(source_chart['parent_primitive_basis']);index=abs(C.det(C.inv(b)))/len(actual_centres)
    if index!=1:raise ValueError('Parent primitive lattice witness changed')
    record=dict(schema=SCHEMA,parent_frame_sha256=parent_frame_sha256,
        parent_frame_content_digest=C.digest(parent_frame),source_chart_sha256=C.digest(source_chart),
        original_primitive_index=C.plain(certificate['index']),
        basis_rows=C.plain(C.E),origin=C.plain(C.Z),parent_primitive_basis=C.plain(b),
        operations=C.wire(verified),operations_sha256=C.digest(C.wire(verified)),
        inherited_operations=C.wire(tuple(sorted(inherited))),
        parent_translation_count=len(centres),point_operation_count=len(verified)//len(centres),
        operation_count=len(verified),primitive_index=[1,1],
        space_group_number=None,state_membership_verified=False,training_admitted=False,
        requirements=['Authenticated current atoms remain in the parent invariant space',
                      'Current metric lies in the source invariant metric space'],
        metric_argument='Translations and inversion preserve any homogeneous metric; inherited source rotations require the source metric-span witness')
    record['identity']=C.digest(record)
    return C.freeze(record)


def certify_metric_span(hypothesis, *, basis_rows, exact_child_basis):
    """Prove every declared reciprocal-metric direction preserves the group.

    This concerns the exact symbolic span, not a rounded saved tensor's
    membership in that span. The latter needs a separately reported residual.
    Six coefficients mean G11,G22,G33,2G12,2G13,2G23.
    """
    ops=_checked(hypothesis)
    if not isinstance(exact_child_basis,(list,tuple))or len(exact_child_basis)!=6:
        raise ValueError('Six coefficient rows required')
    n=len(exact_child_basis[0])
    if not 1<=n<=6 or any(not isinstance(x,(list,tuple))or len(x)!=n for x in exact_child_basis):
        raise ValueError('Bounded rectangular metric basis required')
    rows=tuple(tuple(C.q(x)for x in row)for row in exact_child_basis)
    echelon=[list(row)for row in rows];rank=0
    for column in range(n):
        pivot=next((i for i in range(rank,6)if echelon[i][column]),None)
        if pivot is None:continue
        echelon[rank],echelon[pivot]=echelon[pivot],echelon[rank]
        divisor=echelon[rank][column]
        echelon[rank]=[x/divisor for x in echelon[rank]]
        for i in range(rank+1,6):
            scale=echelon[i][column]
            echelon[i]=[x-scale*y for x,y in zip(echelon[i],echelon[rank])]
        rank+=1
    if rank!=n:raise ValueError('Independent nonzero metric columns required')
    s=C.transpose(C.mat(basis_rows))
    for c in zip(*rows):
        g=((c[0],c[3]/2,c[4]/2),(c[3]/2,c[1],c[5]/2),(c[4]/2,c[5]/2,c[2]))
        gp=C.mm(C.mm(s,g),C.transpose(s))
        if any(C.mm(C.mm(r,gp),C.transpose(r))!=gp for r,_ in ops):
            raise ValueError('Exact metric span does not preserve hypothesis')
    return C.freeze(dict(schema=SCHEMA+'/metric-span',hypothesis_identity=hypothesis['identity'],
        basis_sha256=C.digest(dict(basis_rows=basis_rows,exact_child_basis=exact_child_basis)),
        directions=n,exact_rank=rank,operations=len(ops),all_directions_invariant=True,
        saved_tensor_membership='requires independent numerical residual; no maximality claim'))


def certify_parent_sites(hypothesis, parent_frame, *, species, occupancy, uiso):
    """Exact baseline parent permutations and isotropic scattering fields.

    Scalars must be exact ratios supplied by an authenticated source adapter.
    Rank-two isotropic ADPs are invariant once metric isometries are proved.
    Anisotropic tensors and displaced-state membership are not admitted here.
    """
    ops=_checked(hypothesis)
    if C.digest(parent_frame)!=hypothesis['parent_frame_content_digest']:
        raise ValueError('Exact bound parent frame required')
    points=tuple(C.mod(C.vec(p))for p in parent_frame['positions']);n=len(points)
    if not 1<=n<=4096 or len(set(points))!=n:raise ValueError('Unique bounded parent sites required')
    if any(not isinstance(x,(tuple,list))or len(x)!=n for x in (species,occupancy,uiso)):
        raise ValueError('Complete parent scattering fields required')
    if any(not isinstance(s,str)or not s or len(s)>64 for s in species):raise ValueError('Exact species labels required')
    def field_ratio(x):
        if type(x)is Fraction:
            if max(abs(x.numerator).bit_length(),x.denominator.bit_length())>128:
                raise ValueError('Bounded exact field ratio required')
            return x
        return C.q(x)
    occ=tuple(field_ratio(x)for x in occupancy);u=tuple(field_ratio(x)for x in uiso)
    if any(not 0<x<=1 for x in occ)or any(x<0 for x in u):raise ValueError('Positive occupancy/nonnegative Uiso required')
    lookup={p:i for i,p in enumerate(points)};perms=[]
    for r,t in ops:
        try:p=tuple(lookup[C.mod(tuple(a+b for a,b in zip(C.mv(r,x),t)))]for x in points)
        except KeyError as error:raise ValueError('Parent point set not invariant')from error
        if sorted(p)!=list(range(n)):raise ValueError('Parent permutation not bijective')
        if any((species[i],occ[i],u[i])!=(species[j],occ[j],u[j])for i,j in enumerate(p)):
            raise ValueError('Parent scattering fields not invariant')
        perms.append(list(p))
    return C.freeze(dict(schema=SCHEMA+'/isotropic-parent-sites',hypothesis_identity=hypothesis['identity'],
        parent_sites=n,permutations=perms,fields_sha256=C.digest(dict(species=species,occupancy=occupancy,uiso=uiso)),
        isotope_species_occupancy_uiso_invariant=True,anisotropic_admitted=False,
        displaced_state_membership=False,metric_isometry_required=True))
