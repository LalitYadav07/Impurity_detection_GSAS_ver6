"""Small exact invariant reciprocal-metric spaces, without native/row data."""
from fractions import Fraction as F
import numpy as np
from gpx_recipe.structural_live.optimization.physical_prior_geometry import reciprocal_metric_gram,orthonormal_lift
from . import parent_candidate_contract as C
from . import parent_metric_boundary as B
from . import invariant_displacement_contract as D
from . import invariant_subspace as exact

SCHEMA='radar-small-invariant-metric-contract/v1'

def tensor(v):return ((v[0],v[3]/2,v[4]/2),(v[3]/2,v[1],v[5]/2),(v[4]/2,v[5]/2,v[2]))
def coefficients(a):return (a[0][0],a[1][1],a[2][2],2*a[0][1],2*a[0][2],2*a[1][2])
def directions(b):return np.asarray([tensor(c)for c in zip(*b)],float).reshape(-1,3,3)

def _space(ops):
    unit=[tensor([F(i==j)for i in range(6)])for j in range(6)];rows=[]
    for r,_ in ops:
        images=[C.mm(C.mm(r,a),C.transpose(r))for a in unit]
        rows.extend(tuple(v[i][j]-a[i][j]for v,a in zip(images,unit))for i in range(3)for j in range(3))
    vectors,rank=exact._nullspace(rows,6);basis=[[v[i]for v in vectors]for i in range(6)];d=len(vectors)
    trace=F(0)
    for r,_ in ops:
        t=sum(r[i][i]for i in range(3));rr=C.mm(r,r)
        trace+=(t*t+sum(rr[i][i]for i in range(3)))/2
    if trace/len(ops)!=d or D._rank(basis)!=d:raise ValueError('Independent symmetric-tensor dimension failed')
    return dict(basis=basis,equations=rows,rank=rank,dimensions=d,character_dimension=d)

def compile_metric(parent_frame,hypothesis,*,authenticated_refs):
    hops=B._checked(hypothesis)
    if C.digest(parent_frame)!=hypothesis['parent_frame_content_digest']:raise ValueError('Parent frame content changed')
    if set(authenticated_refs)!={'parent_frame','hypothesis'}:raise ValueError('Exact metric source roles required')
    refs={k:C._ref(v)for k,v in authenticated_refs.items()}
    if refs['parent_frame']['sha256']!=hypothesis['parent_frame_sha256']:raise ValueError('Parent file differs')
    if len(parent_frame['rotations'])!=len(parent_frame['translations']):raise ValueError('Incomplete parent operations')
    pops,_=C.operations([dict(rotation=r,translation=t)for r,t in zip(parent_frame['rotations'],parent_frame['translations'])])
    if len(pops)>48 or len(hops)>48 or not set(hops)<=set(pops):raise ValueError('Small parent-contained metric scope required')
    lattice=D._literal_lattice(parent_frame['lattice'],pops)
    literal=tuple(tuple(F.from_float(float(x))for x in row)for row in lattice)
    g0=C.inv(C.mm(literal,C.transpose(literal)));gf=np.array(g0,float)
    parent,child=_space(pops),_space(hops);bp=parent['basis'];bc=child['basis'];dp=parent['dimensions'];dc=child['dimensions']
    if any(sum(a*b for a,b in zip(row,c))for row in child['equations']for c in zip(*bp)):
        raise ValueError('Parent metric span is not contained in child')
    combined=[list(x)for x in bp];chosen=[]
    for j in range(dc):
        test=[row+[bc[i][j]]for i,row in enumerate(combined)]
        if D._rank(test)>len(combined[0]):combined=test;chosen.append(j)
    if len(chosen)!=dc-dp or D._rank(combined)!=dc:raise ValueError('Incomplete metric direct sum')
    raw=np.array(combined,float);pn=raw[:,:dp]@orthonormal_lift(reciprocal_metric_gram(gf,directions(raw[:,:dp])))
    bn=raw[:,dp:].copy()
    if dc>dp:
        cross=reciprocal_metric_gram(gf,directions(np.c_[pn,bn]))[:dp,dp:]
        bn-=pn@cross;bn=bn@orthonormal_lift(reciprocal_metric_gram(gf,directions(bn)))
    normalized=np.c_[pn,bn];gram=reciprocal_metric_gram(gf,directions(normalized))
    if not np.isfinite(normalized).all()or not np.allclose(gram,np.eye(dc),rtol=1e-10,atol=1e-10):
        raise ValueError('Full-rank metric normalization failed')
    record=dict(schema=SCHEMA,source_refs=refs,parent_frame_content_sha256=C.digest(parent_frame),
        hypothesis_identity=hypothesis['identity'],parent_operations=C.wire(pops),child_operations=C.wire(hops),
        basis_rows=C.plain(C.E),origin=C.plain(C.Z),primitive_index=C.plain(hypothesis['primitive_index']),
        lattice_rows=lattice.tolist(),baseline_reciprocal_metric_exact=C.plain(g0),baseline_reciprocal_metric=gf.tolist(),
        parent_dimensions=dp,child_dimensions=dc,child_only_dimensions=dc-dp,
        parent_constraint_rank=parent['rank'],child_constraint_rank=child['rank'],
        parent_character_dimension=parent['character_dimension'],child_character_dimension=child['character_dimension'],
        exact_parent_basis=C.plain(bp),exact_child_basis=C.plain(bc),exact_combined_basis=C.plain(combined),
        child_complement_columns=chosen,normalized_basis=normalized.tolist(),normalized_gram=gram.tolist(),
        coefficient_order=['G11','G22','G33','2G12','2G13','2G23'],coordinate_kind='linear_reciprocal_metric',
        coordinate_units='dimensionless_relative_reciprocal_metric_trace',
        normalized_basis_units='reciprocal_angstrom_squared_per_dimensionless_coordinate',
        normalization='tr[(G0^-1 dG)^2]',finite_real_strain=False,exact_completeness=True,
        literal_parent_metric_isometry_exact=True,irrep_labels_assigned=False,native_qualified=False,training_admitted=False)
    record['identity']=C.digest(record)
    return C.freeze(record)
