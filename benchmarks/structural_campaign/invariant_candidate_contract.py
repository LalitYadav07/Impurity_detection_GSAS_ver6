"""Typed, untrained invariant-coordinate queries; no legacy mode identities."""
from pathlib import Path
from types import MappingProxyType
from fractions import Fraction as F
import hashlib,json
import numpy as np
from . import parent_candidate_contract as C
from . import invariant_displacement_contract as A
from . import invariant_metric_contract as M
from . import parent_metric_boundary as B

SCHEMA='radar-invariant-coordinate-candidate/v1'
ATOMIC_RESULT='radar-small-invariant-displacement-qualification/v1'
METRIC_RESULT='radar-small-invariant-metric-qualification/v1'
MAX_BYTES=32*1024**2

def read(root,ref):
    C._ref(ref);root=Path(root).resolve();p=root/ref['path']
    if p.is_symlink()or root not in p.resolve().parents or ref['bytes']>MAX_BYTES:
        raise ValueError('Bounded confined artifact required')
    b=p.read_bytes()
    if len(b)!=ref['bytes']or hashlib.sha256(b).hexdigest()!=ref['sha256']:
        raise ValueError('Artifact hash/size differs')
    return json.loads(b)

def closed_owner(root,owner,*,result_schema):
    if set(owner)!={'plan','intent','completion','result'}:raise ValueError('Complete owner4 required')
    p,i,c,r=(read(root,owner[k])for k in ('plan','intent','completion','result'))
    if (c.get('exit_code')!=0 or c.get('execution_status')!='succeeded' or c.get('scientific_success')is not True
        or c.get('interrupted')is not False or c.get('lingering_processes')
        or (c.get('task_id'),c.get('token'),c.get('spec_sha256'))!=(i.get('task_id'),i.get('token'),i.get('spec_sha256'))
        or r.get('scientific_success')is not True or r.get('schema')!=result_schema
        or r.get('plan_sha256')!=owner['plan']['sha256']):
        raise ValueError('Source owner is not closed successfully')
    sr=c.get('scientific_result',{})
    C._ref(sr)
    path=str(Path(owner['completion']['path']).parent/sr.get('path',''))
    if path!=owner['result']['path']or any(sr.get(k)!=owner['result'][k]for k in ('bytes','sha256')):
        raise ValueError('Owner publication differs')
    if any(r.get(k)!=0 for k in ('native_calls','classifier_calls','new_training_rows')):
        raise ValueError('Source owner contains other work')
    return p,r

def owned_artifact(root,owner,ref,*,result_schema):
    p,r=closed_owner(root,owner,result_schema=result_schema);base=Path(owner['result']['path']).parent
    found=[]
    for v in r.get('outputs',{}).values():
        C._ref(v)
        if str(base/v['path'])==ref['path']and all(v[k]==ref[k]for k in ('bytes','sha256')):found.append(v)
    if len(found)!=1:raise ValueError('Artifact is not a unique closed-owner output')
    return read(root,ref)

def _identity(record,schema):
    if record.get('schema')!=schema:raise ValueError('Typed invariant record required')
    q=dict(record);identity=q.pop('identity',None)
    if C.digest(q)!=identity:raise ValueError('Invariant model identity differs')
    if any(record.get(k)is not False for k in ('irrep_labels_assigned','native_qualified','training_admitted')):
        raise ValueError('Unqualified source cannot claim native, irrep or training authority')

def _basis(record,*,atomic):
    n=3*len(record['source_positions'])if atomic else 6
    d=record['child_dimensions'];p=record['parent_dimensions']
    if not 1<=n<=24 or any(type(x)is not int for x in (d,p))or not 0<=p<=d<=n or record['child_only_dimensions']!=d-p:
        raise ValueError('Complete parent/child dimension split required')
    exact=record['exact_combined_basis']
    if len(exact)!=n or any(len(row)!=d for row in exact):raise ValueError('Exact basis shape differs')
    parsed=[[C.q(x)for x in row]for row in exact]
    if A._rank(parsed)!=d:raise ValueError('Complete independent columns required')
    b=np.asarray(record['normalized_basis'],dtype=np.float64)
    if b.shape!=(n,d)or not np.isfinite(b).all():raise ValueError('Complete normalized basis required')
    if atomic:
        if (record['normalized_basis_shape']!=[n,d]or record['normalized_basis_units']!='parent_fractional_displacement_per_angstrom'
            or record['coordinate_units']!='occupancy_weighted_reference_Cartesian_angstrom'
            or record['parent_gauge_basis']or record['child_gauge_basis']):raise ValueError('Atomic coordinate convention differs')
        w=np.array([float(F(x))for x in record['source_occupancy']]);l=np.array(record['lattice_rows']);g=l@l.T
        points=[C.vec(x)for x in record['source_positions']]
        labels=[C.digest([s,o,u])for s,o,u in zip(record['source_species'],record['source_occupancy'],record['source_uiso'])]
        for name,count,columns in [('parent',p,p),('child',d,d)]:
            ops,_=C.operations(record[name+'_operations']);perms=A._permutations(points,labels,ops)
            if C.plain(perms)!=record[name+'_permutations']:raise ValueError('Exact field permutations differ')
            char=sum(F(sum(i==j for i,j in enumerate(pm)))*sum(r[a][a]for a in range(3))for (r,t),pm in zip(ops,perms))/len(ops)
            if char!=count:raise ValueError('Atomic character dimension differs')
            for (r,t),pm in zip(ops,perms):
                if any(sum(r[a][b]*parsed[3*i+b][j]for b in range(3))!=parsed[3*pm[i]+a][j]
                       for i in range(n//3)for a in range(3)for j in range(columns)):
                    raise ValueError('Atomic basis leaves exact invariant space')
                numeric=b.reshape(n//3,3,d)[:,:,:columns]
                if not np.allclose(numeric[list(pm)],np.einsum('ij,ajk->aik',np.asarray(r,float),numeric),rtol=1e-10,atol=1e-12):
                    raise ValueError('Normalized atomic basis leaves invariant subspace')
        from gpx_recipe.structural_live.optimization.physical_prior_geometry import displacement_gram
        gram=displacement_gram(b.reshape(n//3,3,d),g,w)
    else:
        if (record['coordinate_units']!='dimensionless_relative_reciprocal_metric_trace'
            or record['coordinate_kind']!='linear_reciprocal_metric'
            or record['normalized_basis_units']!='reciprocal_angstrom_squared_per_dimensionless_coordinate'):
            raise ValueError('Metric coordinate convention differs')
        from gpx_recipe.structural_live.optimization.physical_prior_geometry import reciprocal_metric_gram
        for name,count,columns in [('parent',p,p),('child',d,d)]:
            ops,_=C.operations(record[name+'_operations']);space=M._space(ops)
            if space['dimensions']!=count:raise ValueError('Metric dimension differs')
            if any(sum(a*b for a,b in zip(eq,col))for eq in space['equations']for col in zip(*[r[:columns]for r in parsed])):
                raise ValueError('Metric basis leaves exact invariant space')
            for r,t in ops:
                rf=np.asarray(r,float)
                if any(not np.allclose(rf@g@rf.T,g,rtol=1e-10,atol=1e-12)for g in M.directions(b[:,:columns])):
                    raise ValueError('Normalized metric basis leaves invariant subspace')
        gram=reciprocal_metric_gram(record['baseline_reciprocal_metric'],M.directions(b))
    if not np.allclose(gram,np.eye(d),rtol=1e-10,atol=1e-10):raise ValueError('Normalized basis does not retain every coordinate')
    return n,d,p

def _source_fields(root,atomic,frame):
    source=read(root,atomic['source_refs']['site_fields']);n=len(frame['positions'])
    if set(source)=={'species','occupancy','uiso'}:
        species=source['species'];occ=[A._ratio(v)for v in source['occupancy']];u=[A._ratio(v)for v in source['uiso']]
    elif source.get('schema')=='radar-generic-atomic-model/v3'and source.get('source_parent_sha256')==frame['source_sha256']:
        species=[];occ=[];u=[]
        for i in range(n):
            sites=[x['site']for x in source['sites']if x['parent_primitive_index']==i]
            if not sites or any(x!=sites[0]for x in sites):raise ValueError('Source parent field copies disagree')
            species.append(sites[0]['species']);occ.append(A._ratio(sites[0]['occupancy']));u.append(F.from_float(sites[0]['uiso']))
    else:raise ValueError('Typed authenticated parent field source required')
    if (species!=atomic['source_species']or occ!=[A._ratio(v)for v in atomic['source_occupancy']]
        or u!=[A._ratio(v)for v in atomic['source_uiso']]or len(species)!=n):
        raise ValueError('Atomic fields differ from authenticated source frame')

def compile_invariant_query(root,*,parent_frame,atomic_owner,atomic_model,metric_owner,metric_model,group_type):
    """Read real owner-bound models. No raw legacy mode dictionary is accepted."""
    frame=read(root,parent_frame)
    atomic=owned_artifact(root,atomic_owner,atomic_model,result_schema=ATOMIC_RESULT)
    metric=owned_artifact(root,metric_owner,metric_model,result_schema=METRIC_RESULT)
    _identity(atomic,A.SCHEMA);_identity(metric,M.SCHEMA);an,ad,ap=_basis(atomic,atomic=True);mn,md,mp=_basis(metric,atomic=False)
    if (atomic['parent_frame_content_sha256']!=C.digest(frame)or metric['parent_frame_content_sha256']!=C.digest(frame)
        or atomic['source_refs']['parent_frame']!=parent_frame or metric['source_refs']['parent_frame']!=parent_frame
        or atomic['hypothesis_identity']!=metric['hypothesis_identity']
        or atomic['child_operations']!=metric['child_operations']or atomic['parent_operations']!=metric['parent_operations']
        or atomic['lattice_rows']!=metric['lattice_rows']):raise ValueError('Atomic/metric parent context differs')
    pops,_=C.operations(atomic['parent_operations']);A._literal_lattice(frame['lattice'],pops)
    if atomic['source_positions']!=C.plain([C.mod(C.vec(x))for x in frame['positions']])or atomic['lattice_rows']!=frame['lattice']:
        raise ValueError('Source atoms/lattice differ from authenticated frame')
    _source_fields(root,atomic,frame)
    lattice=tuple(tuple(F.from_float(float(v))for v in row)for row in frame['lattice'])
    g0=C.inv(C.mm(lattice,C.transpose(lattice)))
    if [[F(x)for x in row]for row in metric['baseline_reciprocal_metric_exact']]!=[list(row)for row in g0]or metric['baseline_reciprocal_metric']!=np.asarray(g0,float).tolist():
        raise ValueError('Metric baseline differs from authenticated frame')
    raw=read(root,atomic['source_refs']['hypothesis']);hypotheses=[r['hypothesis']for r in raw['rows']if r['hypothesis']['identity']==atomic['hypothesis_identity']]
    if len(hypotheses)!=1:raise ValueError('Unique original hypothesis proof required')
    h=hypotheses[0]
    B._checked(h)
    if h['operations']!=atomic['child_operations']or h['parent_frame_sha256']!=parent_frame['sha256']:
        raise ValueError('Operation proof differs')
    typed=read(root,group_type)
    if typed.get('schema')!='radar-four-operation-hypothesis-types/v1'or typed.get('success')is not True or typed.get('observed_labels_used')is not False or typed.get('atomic_positions_passed')is not False or typed.get('spglib_version')!='2.8.0':
        raise ValueError('Operation-only group type proof required')
    matches=[r for r in typed['rows']if r['hypothesis_identity']==h['identity']]
    if len(matches)!=1 or matches[0]['operation_sha256']!=h['operations_sha256']or matches[0]['parent_frame']!=parent_frame:
        raise ValueError('Type is bound to different operations')
    ops=B._checked(h);args=matches[0]['arguments']
    if (args['rotations']!=[[[int(x)for x in row]for row in r]for r,t in ops]
        or args['translations']!=[[float(x)for x in t]for r,t in ops]
        or args['lattice']!=frame['lattice']or args['symprec']!=1e-7):raise ValueError('Actual type API arguments differ')
    sg=matches[0]['type']['number'];C.group_key((sg,1,1))
    chart=dict(source_parent_sha256=frame['source_sha256'],parent_primitive_basis=h['parent_primitive_basis'],
        subgroup=dict(number=sg,basis_rows=h['basis_rows'],origin=h['origin'],operations=h['operations']))
    cert=C.certify_primitive_index(chart,frame,parent_frame_sha256=parent_frame['sha256'])
    if cert['status']!='certified'or list(cert['index'])!=metric['primitive_index']:
        raise ValueError('Exact primitive certificate differs')
    static=dict(parent_frame_sha256=parent_frame['sha256'],parent_frame_content_sha256=C.digest(frame),
        chart=chart,atomic={k:atomic[k]for k in ['source_positions','source_species','source_occupancy','source_uiso','lattice_rows','exact_combined_basis','normalized_basis','normalized_basis_units','coordinate_units','parent_dimensions','child_dimensions']},
        metric={k:metric[k]for k in ['baseline_reciprocal_metric_exact','exact_combined_basis','normalized_basis','normalized_basis_units','coordinate_units','parent_dimensions','child_dimensions']})
    metadata=dict(schema=SCHEMA,parent_frame=parent_frame,atomic_model=atomic_model,metric_model=metric_model,
        source_owners=dict(atomic=atomic_owner,metric=metric_owner),group_type_proof=group_type,
        group_type_authority='operation-only spglib '+typed['spglib_version'],chart=chart,
        static_definition=static,coordinate_kind='unnamed_invariant_displacement_and_metric',
        dimensions=dict(atomic=ad,atomic_parent=ap,atomic_child_only=ad-ap,metric=md,metric_parent=mp,metric_child_only=md-mp),
        fine_chart_truth='unknown',numeric_features_admitted=False,native_qualified=False,training_admitted=False)
    return C.Candidate(C.digest(metadata),C.freeze(metadata),cert,(sg,*cert['index']),C.digest(static))

def extend_inventory_queries(inventory,queries):
    """Return a new inventory; leave sampled-source provenance and priors intact."""
    if type(inventory)is not C.Inventory:raise TypeError('Existing typed inventory required')
    if not isinstance(queries,(list,tuple))or not 1<=len(queries)<=3:raise ValueError('One to three bounded queries required')
    candidates={c.identity:c for c in inventory.candidates}
    for c in queries:
        if (type(c)is not C.Candidate or c.metadata.get('schema')!=SCHEMA
            or c.metadata.get('parent_frame',{}).get('sha256')!=inventory.parent_id
            or C.digest(c.metadata)!=c.identity or C.digest(c.metadata['static_definition'])!=c.static_descriptor_identity
            or c.metadata['fine_chart_truth']!='unknown' or any(c.metadata[k]is not False for k in ('numeric_features_admitted','native_qualified','training_admitted'))):
            raise ValueError('Verified untrained same-parent invariant query required')
        cert=C.plain(c.index_certificate);identity=cert.pop('identity',None)
        if (C.digest(cert)!=identity or cert.get('status')!='certified'
            or cert.get('parent_frame_sha256')!=inventory.parent_id
            or c.coarse_group!=(c.metadata['chart']['subgroup']['number'],*cert['index'])):
            raise ValueError('Query primitive-index certificate differs')
        if c.identity in candidates and candidates[c.identity]!=c:raise ValueError('Conflicting query identity')
        candidates[c.identity]=c
    ordered=tuple(candidates[k]for k in sorted(candidates));groups={}
    for i,c in enumerate(ordered):
        if c.coarse_group is not None:groups.setdefault(c.coarse_group,[]).append(i)
    return C.Inventory(inventory.parent_id,ordered,MappingProxyType({k:tuple(v)for k,v in sorted(groups.items())}),
        inventory.provenance,status='sampled_inventory_plus_authenticated_invariant_queries')
