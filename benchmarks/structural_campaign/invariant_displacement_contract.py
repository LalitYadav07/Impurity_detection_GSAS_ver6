"""Small, source-bound invariant displacement coordinates; never irrep labels.

Only the three reviewed primitive hypotheses (<=8 sites, <=48 operations) are
in scope. Caller-authenticated files and their parsed content are both bound.
No current coordinates, sampled energies, fold labels or target values enter.
"""
from fractions import Fraction as F
import math
import re
import numpy as np
from gpx_recipe.structural_live.optimization.physical_prior_geometry import (
    displacement_gram, orthonormal_lift)
from . import parent_candidate_contract as C
from . import parent_metric_boundary as boundary
from . import invariant_subspace as exact
from . import orbit_invariants as orbit

SCHEMA='radar-small-invariant-displacement-contract/v1'
MAX_SITES=8
MAX_OPERATIONS=48
MAX_CONSTRAINT_SCALARS=27648


def _ratio(value):
    if type(value)not in (int,str,F):raise ValueError('Exact field ratio required')
    if isinstance(value,str)and(len(value)>128 or not re.fullmatch(r'[+-]?\d+(?:/[1-9]\d*)?',value)):
        raise ValueError('Bounded field fraction syntax required')
    x=F(value)
    if max(abs(x.numerator).bit_length(),x.denominator.bit_length())>128:
        raise ValueError('Field ratio exceeds bit bound')
    return x


def _rank(matrix):
    columns=len(matrix[0])if matrix else 0
    return exact._nullspace(matrix,columns)[1]if columns else 0


def _permutations(points,labels,ops):
    lookup={(p,label):i for i,(p,label)in enumerate(zip(points,labels))}
    if len(lookup)!=len(points):raise ValueError('Ambiguous repeated source site')
    rows=[]
    for r,t in ops:
        try:perm=tuple(lookup[(C.mod(tuple(a+b for a,b in zip(C.mv(r,p),t))),label)]for p,label in zip(points,labels))
        except KeyError as error:raise ValueError('Missing field-preserving site image')from error
        if sorted(perm)!=list(range(len(points))):raise ValueError('Site action not bijective')
        rows.append(perm)
    return tuple(rows)


def _space(points,labels,ops,bindings):
    """Orbit path versus independently assembled full 3N equations."""
    n=len(points);m=3*n;perms=_permutations(points,labels,ops)
    if len(ops)*m*m>MAX_CONSTRAINT_SCALARS:raise ValueError('Dense constraint cap exceeded')
    equations=[]
    for (r,_),perm in zip(ops,perms):
        for i in range(n):
            for axis in range(3):
                row=[F(0)]*m;row[3*perm[i]+axis]+=1
                for b in range(3):row[3*i+b]-=r[axis][b]
                equations.append(tuple(row))
    null,rank=exact._nullspace(equations,m)
    built=orbit.build(positions=C.plain(points),identities=list(labels),
        operations=C.wire(ops),source_bindings=bindings)
    basis=built.dense(maximum_scalars=576);d=built.dimensions
    if d!=m-rank or len(null)!=d or _rank(basis)!=d:
        raise ValueError('Orbit/direct nullspace dimensions disagree')
    if any(sum(a*b for a,b in zip(row,column))for row in equations for column in zip(*basis)):
        raise ValueError('Orbit column violates direct equations')
    joined=[list(row)+[v[i]for v in null]for i,row in enumerate(basis)]
    if _rank(joined)!=d:raise ValueError('Orbit/direct nullspace spans disagree')
    character=sum(F(sum(i==j for i,j in enumerate(perm)))*sum(r[a][a]for a in range(3))
                  for (r,_),perm in zip(ops,perms))/len(ops)
    if character.denominator!=1 or character!=d:raise ValueError('Character dimension disagrees')
    gauge_eq=[tuple(r[a][b]-C.E[a][b]for b in range(3))for r,_ in ops for a in range(3)]
    gauges,_=exact._nullspace(gauge_eq,3)
    for g in gauges:
        vector=tuple(g[a]for _ in range(n)for a in range(3))
        if any(sum(a*b for a,b in zip(row,vector))for row in equations):raise ValueError('Gauge outside invariant space')
    return dict(basis=basis,equations=equations,permutations=perms,dimensions=d,
        constraint_rank=rank,character_dimension=int(character),gauge=gauges,
        constraint_sha256=C.digest(equations),orbit_summary=built.summary())


def _matrix_product(a,b):
    if not a:return []
    width=len(b[0])if b else 0
    return [[sum(x*y for x,y in zip(row,col))for col in zip(*b)]for row in a]if width else [[]for _ in a]


def _literal_lattice(value,operations):
    lattice=np.asarray(value,dtype=np.float64)
    if lattice.shape!=(3,3)or not np.isfinite(lattice).all()or np.linalg.det(lattice)<=0:
        raise ValueError('Positive finite source row lattice required')
    literal=tuple(tuple(F.from_float(float(x))for x in row)for row in lattice)
    metric=C.mm(literal,C.transpose(literal))
    if any(C.mm(C.mm(C.transpose(r),metric),r)!=metric for r,_ in operations):
        raise ValueError('Literal parent lattice needs a certified metric witness; exact stored-metric isometry not established')
    return lattice


def compile_space(parent_frame,hypothesis,site_fields,*,authenticated_refs):
    """Return an immutable complete coordinate-space record, not a state label.

    Files must be hashed by the caller before parsing. Parsed contents, exact
    operations, field identities and normalization are also hashed here.
    Nonzero translation gauges are explicit but outside this first admission.
    """
    hops=boundary._checked(hypothesis)
    if C.digest(parent_frame)!=hypothesis['parent_frame_content_digest']:
        raise ValueError('Bound parent-frame content differs')
    if set(authenticated_refs)not in ({'parent_frame','hypothesis','site_fields'},
                                      {'parent_frame','hypothesis','site_fields','source_model'}):
        raise ValueError('Explicit source reference roles required')
    refs={k:C._ref(v)for k,v in authenticated_refs.items()}
    if refs['parent_frame']['sha256']!=hypothesis['parent_frame_sha256']:
        raise ValueError('Parent file reference differs')
    if set(site_fields)!={'species','occupancy','uiso'}:raise ValueError('Only complete source scattering fields accepted')
    points=tuple(C.mod(C.vec(x))for x in parent_frame['positions']);n=len(points)
    if not 1<=n<=MAX_SITES or len(set(points))!=n:raise ValueError('Small unique parent site inventory required')
    species=site_fields['species'];occ=tuple(_ratio(x)for x in site_fields['occupancy']);u=tuple(_ratio(x)for x in site_fields['uiso'])
    if (not isinstance(species,(list,tuple))or len(species)!=n or len(occ)!=n or len(u)!=n
        or any(not isinstance(x,str)or not 1<=len(x)<=64 for x in species)
        or any(not 0<x<=1 for x in occ)or any(x<0 for x in u)):
        raise ValueError('Complete positive occupancy/isotropic-ADP source fields required')
    labels=tuple(C.digest([s,o,v])for s,o,v in zip(species,occ,u))
    if len(parent_frame['rotations'])!=len(parent_frame['translations']):raise ValueError('Parent operation lengths differ')
    pops,_=C.operations([dict(rotation=r,translation=t)for r,t in zip(parent_frame['rotations'],parent_frame['translations'])])
    if len(pops)>MAX_OPERATIONS or len(hops)>MAX_OPERATIONS:raise ValueError('Small operation scope exceeded')
    if not set(hops)<=set(pops):raise ValueError('Hypothesis outside full parent')
    lattice=_literal_lattice(parent_frame['lattice'],pops)
    bindings={k:v['sha256']for k,v in refs.items()}
    parent=_space(points,labels,pops,bindings);child=_space(points,labels,hops,bindings)
    if parent['gauge']or child['gauge']:
        raise ValueError('Nonzero rigid-translation gauge is explicit but outside first admission')
    bp=parent['basis'];bh=child['basis'];dp=parent['dimensions'];dh=child['dimensions']
    if any(sum(a*b for a,b in zip(row,col))for row in child['equations']for col in zip(*bp)):
        raise ValueError('Parent displacement space is not contained in child')
    joined=[list(row)for row in bp];chosen=[]
    for j in range(dh):
        trial=[row+[bh[i][j]]for i,row in enumerate(joined)]
        if _rank(trial)>len(joined[0]):joined=trial;chosen.append(j)
    if _rank(joined)!=dh or len(chosen)!=dh-dp:raise ValueError('Incomplete parent plus child-only direct sum')
    direct=lattice@lattice.T;weights=np.array([float(x)for x in occ]);total=math.fsum(weights)
    if not np.isfinite(total)or total<=0:raise ValueError('Finite positive total occupancy required')
    raw=np.array(joined,float).reshape(n,3,dh)
    normalized=np.empty((n,3,0),dtype=np.float64)
    if dp:
        pg=displacement_gram(raw[:,:,:dp],direct,weights)
        normalized=np.einsum('aij,jk->aik',raw[:,:,:dp],orthonormal_lift(pg))
    if dh>dp:
        breaking=raw[:,:,dp:].copy()
        if dp:
            both=np.concatenate((normalized,breaking),axis=2)
            cross=displacement_gram(both,direct,weights)[:dp,dp:]
            breaking-=np.einsum('aij,jk->aik',normalized,cross)
        bg=displacement_gram(breaking,direct,weights)
        normalized=np.concatenate((normalized,np.einsum('aij,jk->aik',breaking,orthonormal_lift(bg))),axis=2)
    gram=displacement_gram(normalized,direct,weights)
    if not np.isfinite(normalized).all()or not np.allclose(gram,np.eye(dh),rtol=1e-10,atol=1e-10):
        raise ValueError('Complete physical normalization failed')
    for r,perm in zip((r for r,_ in hops),child['permutations']):
        transformed=np.einsum('ij,ajk->aik',np.array(r,float),normalized)
        if not np.allclose(normalized[list(perm)],transformed,rtol=1e-10,atol=1e-12):
            raise ValueError('Normalized coordinate lost covariance')
    record=dict(schema=SCHEMA,source_refs=refs,parent_frame_content_sha256=C.digest(parent_frame),
        hypothesis_identity=hypothesis['identity'],site_fields_sha256=C.digest(site_fields),
        source_positions=C.plain(points),source_species=list(species),source_occupancy=C.plain(occ),source_uiso=C.plain(u),
        lattice_rows=lattice.tolist(),parent_operations=C.wire(pops),child_operations=C.wire(hops),
        parent_permutations=C.plain(parent['permutations']),child_permutations=C.plain(child['permutations']),
        parent_dimensions=dp,child_dimensions=dh,child_only_dimensions=dh-dp,
        parent_constraint_rank=parent['constraint_rank'],child_constraint_rank=child['constraint_rank'],
        parent_constraint_sha256=parent['constraint_sha256'],child_constraint_sha256=child['constraint_sha256'],
        parent_character_dimension=parent['character_dimension'],child_character_dimension=child['character_dimension'],
        exact_parent_basis=C.plain(bp),exact_child_basis=C.plain(bh),exact_combined_basis=C.plain(joined),
        child_complement_columns=chosen,parent_gauge_basis=C.plain(parent['gauge']),child_gauge_basis=C.plain(child['gauge']),
        normalized_basis=normalized.reshape(3*n,dh).tolist(),normalized_basis_shape=[3*n,dh],
        normalized_gram=gram.tolist(),coordinate_units='occupancy_weighted_reference_Cartesian_angstrom',
        normalized_basis_units='parent_fractional_displacement_per_angstrom',lattice_units='angstrom',
        coordinate_norm='sum_i (occupancy_i / total_occupancy) * ||v_i @ lattice_rows||^2',
        literal_parent_metric_isometry_exact=True,
        coordinate_kind='unnamed invariant coordinates; not irreducible representations',
        exact_completeness=True,source_files_authenticated_by_caller=True,
        numeric_features_admitted=False,irrep_labels_assigned=False,training_admitted=False,native_qualified=False)
    record['identity']=C.digest(record)
    return C.freeze(record)
