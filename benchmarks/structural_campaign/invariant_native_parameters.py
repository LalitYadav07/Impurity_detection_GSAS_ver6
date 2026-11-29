"""Pure source-bound invariant-coordinate updates to an admitted native snapshot.

No GPX, native setup, reflection generation, or training is performed here.
The caller authenticates owner/file refs and creates the source-basis admission
record from the original model listed by the closed mapping INPUTS. The
original mapping artifact is never modified. A snapshot is not
historical native byte parity merely because its intended fields agree.
"""
from __future__ import annotations
import copy,re,math
from numbers import Real
from types import MappingProxyType
import numpy as np
from gpx_recipe.source_seitz import state_digest
from . import parent_candidate_contract as C

SCHEMA='radar-invariant-native-parameters/v1'
_FIXED=re.compile(r'[0-9]+::(?:d?A[xyz]:[0-9]+|A[0-5]|Afrac:[0-9]+|AUiso:[0-9]+|Vol)\Z')
_TOKEN=object()

def fixed_parameters(parameters):
    return {k:v for k,v in parameters.items()if not _FIXED.fullmatch(k)}

def _source_fields(value,shape,name):
    raw=np.asarray(value,dtype=object)
    if raw.shape!=shape:raise ValueError('Exact source '+name+' shape required')
    out=[]
    for v in raw.flat:
        if isinstance(v,str):out.append(float(C.q(v)))
        else:out.append(float(_scalar(v)))
    return np.asarray(out,np.float64).reshape(shape)

def _array(value,shape,name):
    a=np.asarray(value)
    if a.dtype.kind not in 'iuf'or a.dtype.kind=='b' or a.shape!=shape:raise ValueError('Real typed '+name+' required')
    a=np.array(a,dtype=np.float64,copy=True)
    if not np.isfinite(a).all():raise ValueError('Finite '+name+' required')
    a.setflags(write=False);return a

def tensor(a):
    return np.array([[a[0],a[3]/2,a[4]/2],[a[3]/2,a[1],a[5]/2],[a[4]/2,a[5]/2,a[2]]],np.float64)

def coefficients(a):return np.array([a[0,0],a[1,1],a[2,2],2*a[0,1],2*a[0,2],2*a[1,2]],np.float64)

def _scalar(value):
    if isinstance(value,(bool,np.bool_))or not isinstance(value,Real)or not math.isfinite(float(value)):raise ValueError('Finite real native parameter required')
    return value

def _effective(parameters,pfx,n):
    xyz=np.array([[_scalar(parameters[pfx+'A'+k+':'+str(i)])+_scalar(parameters.get(pfx+'dA'+k+':'+str(i),0.))for k in 'xyz']for i in range(n)],np.float64)
    a=np.array([_scalar(parameters[pfx+'A'+str(i)])for i in range(6)],np.float64)
    return xyz,a

def _metric(a):
    g=tensor(a)
    if not np.isfinite(g).all()or np.min(np.linalg.eigvalsh(g))<=0:raise ValueError('Positive reciprocal metric required')
    return g

def native_volume(a):
    """Same positive-metric NumPy operation order as pinned GSAS calc_V."""
    return float(1./np.sqrt(np.linalg.det(_metric(np.asarray(a,np.float64)))))

class Binding:
    """Internal immutable admitted snapshot; create through prepare()."""
    def __init__(self,record,parameters,arrays,*,token=None):
        if token is not _TOKEN:raise TypeError('Use prepare for source admission')
        self._record=C.freeze(record);self._parameters=copy.deepcopy(parameters)
        self._arrays=arrays;self._digest=state_digest((record,self._parameters,arrays))
    @property
    def identity(self):self.check();return self._digest
    @property
    def record(self):self.check();return self._record
    def check(self):
        if any(v.flags.writeable for v in self._arrays.values())or state_digest((C.plain(self._record),self._parameters,self._arrays))!=self._digest:raise ValueError('Admitted snapshot changed')
        return self._digest

def prepare(*,query,mapping,source_basis_rows,effective_fields,parameters,phase_id,
            source_refs,expected_fixed_sha256,atomic_abs_A,metric_abs):
    """Bind already owner-verified query/map and a fresh zero-native snapshot.

    effective_fields are the actual GetAtomFXU sum and native A, distinct from
    intended state.npz. The caller must prove their source/roundtrip identity.
    """
    if type(phase_id)is not int or not 0<=phase_id<100:raise ValueError('Explicit phase ID required')
    if type(mapping.get('native_phase_id'))is not int or phase_id!=mapping['native_phase_id']:raise ValueError('Phase identity differs from admitted source snapshot')
    if not isinstance(parameters,dict)or not 1<=len(parameters)<=20000 or any(type(k)is not str for k in parameters):raise ValueError('Bounded parameter dictionary required')
    C._sha(expected_fixed_sha256)
    if state_digest(parameters)!=mapping['parameter_snapshot_sha256']:raise ValueError('Parameter snapshot differs from source admission')
    if state_digest(fixed_parameters(parameters))!=expected_fixed_sha256:raise ValueError('Native fixed-parameter identity differs')
    if C.digest(query['metadata'])!=query['identity']or mapping['query_identity']!=query['identity']:raise ValueError('Query/mapping identity differs')
    md=query['metadata']
    if md['schema']!='radar-invariant-coordinate-candidate/v1'or md['native_qualified']or md['training_admitted']or mapping['native_qualified']or mapping['training_admitted']:raise ValueError('Research-only invariant contract required')
    if mapping.get('query_reference_role')!='CURRENT'or mapping.get('source_baseline_is_query_zero')is not False:raise ValueError('Explicit selected CURRENT reference required')
    static=md['static_definition'];at=static['atomic'];met=static['metric'];n=mapping['sites'];pn=len(at['source_positions']);d=at['child_dimensions'];m=met['child_dimensions']
    if not 1<=n<=512 or not 1<=pn<=8 or not 0<=d<=24 or not 1<=m<=6:raise ValueError('Bounded retained-cell scope required')
    if at['normalized_basis_units']!='parent_fractional_displacement_per_angstrom'or met['normalized_basis_units']!='reciprocal_angstrom_squared_per_dimensionless_coordinate':raise ValueError('Explicit physical coordinate units required')
    if md['dimensions']['atomic']!=d or md['dimensions']['metric']!=m:raise ValueError('Complete coordinate dimensions differ')
    basis=C.mat(source_basis_rows);proven_basis=C.mat(mapping['source_basis_rows'])
    model_ref=C._ref(mapping['source_model_ref'])
    if basis!=proven_basis or source_refs.get('source_model')!=model_ref:raise ValueError('Basis is not the authenticated source transform')
    basis_binding=dict(basis_rows=C.plain(proven_basis),source_model_ref=model_ref)
    if C.digest(basis_binding)!=mapping['source_basis_sha256']:raise ValueError('Source transform certificate changed')
    si=np.asarray(C.inv(C.transpose(proven_basis)),np.float64)
    ids=np.asarray(mapping['parent_indices'])
    if ids.dtype.kind not in 'iu'or ids.shape!=(n,)or np.any(ids<0)or np.any(ids>=pn)or set(ids.tolist())!=set(range(pn)):raise ValueError('Complete exact source-site map required')
    b=_array(at['normalized_basis'],(3*pn,d),'atomic basis').reshape(pn,3,d)
    mb=_array(met['normalized_basis'],(6,m),'metric basis')
    lifted=np.einsum('ij,ajk->aik',si,b[ids]);mt=np.stack([coefficients(si@tensor(c)@si.T)for c in mb.T],axis=1)
    xyz=_array(effective_fields['positions'],(n,3),'effective positions');a=_array(effective_fields['native_a'],(6,),'effective A');_metric(a)
    occ=_array(effective_fields['occupancy'],(n,),'occupancy');u=_array(effective_fields['uiso'],(n,),'Uiso')
    if np.any(occ<=0)or np.any(occ>1)or np.any(u<0):raise ValueError('Positive fixed occupancy and nonnegative Uiso required')
    if not np.array_equal(occ,_source_fields(mapping['source_occupancy'],(n,),'occupancy'))or not np.array_equal(u,_source_fields(mapping['source_uiso'],(n,),'Uiso')):raise ValueError('Mapped scattering fields differ')
    pfx=str(phase_id)+'::';px,pa=_effective(parameters,pfx,n)
    volume=_scalar(parameters[pfx+'Vol'])
    if volume<=0 or not math.isclose(float(volume),float(1/np.sqrt(np.linalg.det(tensor(a)))),rel_tol=1e-12,abs_tol=0.):raise ValueError('Native volume/metric inconsistent')
    if not np.array_equal(px,xyz)or not np.array_equal(pa,a):raise ValueError('Actual effective snapshot fields differ')
    for i in range(n):
        ix=str(i)
        if parameters[pfx+'Atype:'+ix]!=mapping['native_species'][i]or _scalar(parameters[pfx+'Amul:'+ix])!=1 or parameters[pfx+'AI/A:'+ix]!='I':raise ValueError('Native species/multiplicity/ADP convention differs')
        if _scalar(parameters[pfx+'Afrac:'+ix])!=occ[i]or _scalar(parameters[pfx+'AUiso:'+ix])!=u[i]:raise ValueError('Native fixed atomic field differs')
        if any(parameters.get(pfx+k+':'+ix,0.)!=0 for k in ['AU11','AU22','AU33','AU12','AU13','AU23']):raise ValueError('Mixed/anisotropic branch is not admitted')
    bounds_a=_array(atomic_abs_A,(d,),'atomic coordinate bounds');bounds_m=_array(metric_abs,(m,),'metric coordinate bounds')
    if np.any(bounds_a<0)or np.any(bounds_a>1)or np.any(bounds_m<0)or np.any(bounds_m>.1):raise ValueError('Explicit bounded coordinate box required')
    if not isinstance(source_refs,dict)or not source_refs:raise ValueError('Authenticated source references required')
    refs={k:C._ref(v)for k,v in source_refs.items()}
    record=dict(schema=SCHEMA,query_identity=query['identity'],mapping_reference_identity=mapping['query_reference_state_identity'],phase_id=phase_id,sites=n,atomic_dimensions=d,metric_dimensions=m,atomic_parent_dimensions=at['parent_dimensions'],metric_parent_dimensions=met['parent_dimensions'],source_refs=refs,source_basis_sha256=mapping['source_basis_sha256'],source_basis_rows=C.plain(proven_basis),expected_fixed_sha256=expected_fixed_sha256,atomic_units='reference_RMS_angstrom',metric_units=met['coordinate_units'],native_qualified=False,training_admitted=False,historical_dictionary_parity_claimed=False)
    aa={k:_array(v,np.asarray(v).shape,k)for k,v in dict(xyz=xyz,a=a,occupancy=occ,uiso=u,atomic_lift=lifted,metric_lift=mt,atomic_bounds=bounds_a,metric_bounds=bounds_m).items()}
    return Binding(record,parameters,aa,token=_TOKEN)

def evaluate(binding,delta_atomic_A,delta_metric):
    if type(binding)is not Binding:raise TypeError('Admitted Binding required')
    binding.check();r=binding._record;a=binding._arrays;pfx=str(r['phase_id'])+'::';n=r['sites']
    qa=_array(delta_atomic_A,(r['atomic_dimensions'],),'atomic coordinates');qm=_array(delta_metric,(r['metric_dimensions'],),'metric coordinates')
    if np.any(abs(qa)>a['atomic_bounds'])or np.any(abs(qm)>a['metric_bounds']):raise ValueError('Coordinate outside declared box')
    out=copy.deepcopy(binding._parameters);zero=not np.any(qa)and not np.any(qm)
    desired=a['xyz']+np.einsum('aij,j->ai',a['atomic_lift'],qa);desired_a=a['a']+a['metric_lift']@qm
    if not zero:
        if np.any(qa):
            delta=np.einsum('aij,j->ai',a['atomic_lift'],qa)
            for i in range(n):
                for j,k in enumerate('xyz'):
                    key=pfx+'dA'+k+':'+str(i);out[key]=float(out.get(key,0.))+float(delta[i,j])
        if np.any(qm):
            g=_metric(desired_a)
            for i in range(6):out[pfx+'A'+str(i)]=float(desired_a[i])
            out[pfx+'Vol']=native_volume(desired_a)
    actual,actual_a=_effective(out,pfx,n);_metric(actual_a)
    error=float(np.max(abs(actual-desired)))
    if error>1e-10 or not np.array_equal(actual_a,desired_a):raise ValueError('Effective update exceeds original field budget')
    allowed={pfx+'dA'+k+':'+str(i)for i in range(n)for k in 'xyz'}|{pfx+'A'+str(i)for i in range(6)}|{pfx+'Vol'}
    changed=sorted(k for k in set(out)|set(binding._parameters)if k not in out or k not in binding._parameters or state_digest(out[k])!=state_digest(binding._parameters[k]))
    if any(k not in allowed for k in changed)or state_digest(fixed_parameters(out))!=r['expected_fixed_sha256']:raise ValueError('Unexpected non-state parameter change')
    if zero and state_digest(out)!=state_digest(binding._parameters):raise ValueError('Zero increment changed snapshot')
    binding.check()
    return dict(schema=SCHEMA,parameters=out,intended_fields=dict(positions=desired,native_a=desired_a),effective_fields=dict(positions=actual,native_a=actual_a,occupancy=a['occupancy'].copy(),uiso=a['uiso'].copy()),changed_keys=changed,zero_byte_identity=zero,position_rounding_max=error,binding_identity=binding.identity,native_qualified=False,training_admitted=False)
