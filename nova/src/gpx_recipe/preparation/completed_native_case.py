"""Bounded, immutable inputs for a two-state fixed-cell PXC replay.

The public file reader accepts successful closed owners only. Exceptional
completed cases from a failed job require a separately reviewed owner adapter;
there is deliberately no ``allow_failed`` switch here. A caller-supplied policy
must additionally confirm the exact owner and complete reference roster.
"""
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
import hashlib
import io
import json
import zipfile
import numpy as np

SCHEMA = 'radar-completed-native-case/v1'
MAX_BYTES = 256 * 1024**2
FIELD_KEYS = {'hkl','dspacing','reciprocal_metric','form_factors','site_elements',
              'multiplicities','occupancies','uiso','uij','fp','fpp'}
_TOKEN = object()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def signature(a):
    return dict(dtype=a.dtype.str,shape=list(a.shape),sha256=hashlib.sha256(a.tobytes()).hexdigest())


def numeric_archive(raw, keys):
    """Reject unknown, duplicate, oversized and pickled arrays before decoding."""
    if not isinstance(raw,bytes) or len(raw)>MAX_BYTES:raise ValueError('Archive byte cap')
    with zipfile.ZipFile(io.BytesIO(raw))as z:
        names=z.namelist()
        if len(names)!=len(set(names))or set(names)!={k+'.npy'for k in keys}or sum(x.file_size for x in z.infolist())>MAX_BYTES:
            raise ValueError('Exact bounded numeric inventory required')
        for item in z.infolist():
            if item.flag_bits&1 or item.compress_type not in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED):raise ValueError('Unsupported archive member')
            with z.open(item)as f:
                read={(1,0):np.lib.format.read_array_header_1_0,(2,0):np.lib.format.read_array_header_2_0}.get(np.lib.format.read_magic(f))
                if read is None:raise ValueError('Unsupported NPY version')
                shape,order,dtype=read(f,max_header_size=16384)
                if order or dtype not in (np.dtype('<f8'),np.dtype('<i8'),np.dtype('|b1'))or len(shape)>3 or any(type(n)is not int or not 0<=n<=2_000_000 for n in shape):raise ValueError('Numeric C-order header required')
                size=int(np.prod(shape,dtype=object))*dtype.itemsize
                if size>MAX_BYTES or f.tell()+size!=item.file_size:raise ValueError('NPY payload size differs')
    with np.load(io.BytesIO(raw),allow_pickle=False)as z:
        return MappingProxyType({k:immutable(z[k])for k in sorted(keys)})


def immutable(value):
    if np.ma.isMaskedArray(value):raise ValueError('Unmasked numeric arrays required')
    a=np.asarray(value)
    if a.dtype not in (np.dtype('<f8'),np.dtype('<i8'),np.dtype('|b1'))or not np.isfinite(a).all():raise ValueError('Finite numeric array required')
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)


def reference(ref):
    if type(ref)is not dict or set(ref)!={'path','bytes','sha256'}or type(ref['bytes'])is not int or not 0<=ref['bytes']<=MAX_BYTES:raise ValueError('Bounded exact reference required')
    if type(ref['path'])is not str or '\\'in ref['path']or PurePosixPath(ref['path']).is_absolute()or any(x in ('','.','..')for x in ref['path'].split('/')):raise ValueError('Confined path required')
    if type(ref['sha256'])is not str or len(ref['sha256'])!=64 or set(ref['sha256'])-set('0123456789abcdef'):raise ValueError('Content hash required')
    return ref


def _read(root,ref):
    reference(ref);p=root/ref['path']
    if p.is_symlink()or not p.resolve(strict=True).is_relative_to(root):raise ValueError('Reference escaped root')
    raw=p.read_bytes()
    if len(raw)!=ref['bytes']or hashlib.sha256(raw).hexdigest()!=ref['sha256']:raise ValueError('Owned bytes changed')
    return raw


def _policy(check,owner,refs):
    if not callable(check):raise ValueError('Explicit owner/reference policy required')
    proof=check(owner,refs)
    expected=dict(schema='radar-exact-owner-roster-proof/v1',owner_sha256=digest(owner),references_sha256=digest(refs))
    if proof!=expected:raise ValueError('Owner policy did not prove the exact reference roster')


def successful_owner(root,owner,refs,owner_check):
    """Check the complete owner independently of the extra caller policy."""
    if type(owner)is not dict or set(owner)!={'plan','intent','completion','result'}:raise ValueError('Exact owner quartet required')
    p,i,c,r=(json.loads(_read(root,owner[k]))for k in ('plan','intent','completion','result'))
    if (c.get('execution_status')!='succeeded'or c.get('scientific_success')is not True or type(c.get('exit_code'))is not int or c['exit_code']!=0
        or c.get('interrupted')is not False or c.get('lingering_processes')!=[]or c.get('error')is not None or c.get('result_error')is not None
        or r.get('scientific_success')is not True or r.get('plan_sha256')!=owner['plan']['sha256']
        or digest(i['spec'])!=i.get('spec_sha256')or i['spec_sha256']!=c.get('spec_sha256')
        or(i['task_id'],i['token'])!=(c.get('task_id'),c.get('token'))):raise ValueError('Closed successful owner required')
    cmd=i['spec']['command']
    for flag,value in [('--plan-sha256',owner['plan']['sha256'])]:
        if cmd.count(flag)!=1 or cmd[cmd.index(flag)+1]!=value:raise ValueError('Intent plan hash differs')
    if cmd.count('--plan')!=1 or not cmd[cmd.index('--plan')+1].endswith('/'+owner['plan']['path']):raise ValueError('Intent plan path differs')
    base=PurePosixPath(owner['completion']['path']).parent;pub=c['scientific_result']
    if dict(pub,path=str(base/pub['path']))!=owner['result']:raise ValueError('Result publication differs')
    output_base=PurePosixPath(owner['result']['path']).parent
    published={}
    for name,entry in r['outputs'].items():
        full=str(output_base/name)
        if entry.get('path',name)not in(name,full):raise ValueError('Output path differs')
        value=dict(entry,path=full);reference(value)
        if full in published:raise ValueError('Duplicate output path')
        published[full]=value
    for ref in refs.values():
        if published.get(ref['path'])!=ref:raise ValueError('Reference is not an exact owned output')
    _policy(owner_check,owner,refs)


class CompletedCase:
    """Immutable numeric case. Construction is through validation, not flags."""
    def __init__(self,arrays,metadata,owner_check,*,token=None):
        if token is not _TOKEN:raise TypeError('Use validate_case or read_completed_case')
        self.arrays=MappingProxyType({k:immutable(v)for k,v in arrays.items()})
        self.metadata=json.dumps(metadata,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        self.owner_check=owner_check
        self._identity=self._signature()
    def _signature(self):return digest(dict(metadata=self.metadata.decode(),arrays={k:signature(v)for k,v in self.arrays.items()}))
    def check(self):
        if self._identity!=self._signature()or any(x.flags.writeable for x in self.arrays.values()):raise ValueError('Immutable completed case changed')
        self.owner_check()
    @property
    def identity(self):self.check();return self._identity


def validate_case(*,fields,positions,native_a,native_f2,native_profiles,x,q,valid,background,
                  metric_arrays,metric_proof,window,bank,owner_check):
    """Pure validation after owner admission. Only positions may vary by state.

    No native context or profile is created. This API supports isotropic P1 PXC
    only; changing cells, occupancies, ADPs or profile parameters requires a new
    independently captured case. It never infers absent terms.
    """
    if not callable(owner_check):raise ValueError('Owner recheck callback required')
    owner_check()
    if set(fields)!=FIELD_KEYS|{'bab_a','bab_u','contract','species'}:raise ValueError('Complete PXC fields required')
    arrays={k:immutable(fields[k])for k in FIELD_KEYS}
    scalar={k:fields[k]for k in ('bab_a','bab_u','contract','species')}
    if arrays['site_elements'].ndim!=1 or arrays['hkl'].ndim!=2 or arrays['form_factors'].ndim!=2:raise ValueError('Reflection/site layouts required')
    n=len(arrays['site_elements']);nr=len(arrays['hkl'])
    if not 1<=n<=4096 or not 1<=nr<=2_000_000:raise ValueError('Site/reflection bound')
    shapes=dict(hkl=(nr,3),dspacing=(nr,),reciprocal_metric=(3,3),form_factors=(nr,arrays['form_factors'].shape[1]),site_elements=(n,),multiplicities=(n,),occupancies=(n,),uiso=(n,),uij=(n,6),fp=(n,),fpp=(n,))
    for key,shape in shapes.items():
        if arrays[key].shape!=shape or arrays[key].dtype!=(np.int64 if key=='site_elements'else np.float64):raise ValueError('Fixed field shape/dtype differs: '+key)
    for key,value in dict(positions=positions,native_a=native_a,native_f2=native_f2,native_profiles=native_profiles,x=x,q=q,valid=valid,background=background).items():arrays[key]=immutable(value)
    if sum(a.nbytes for a in arrays.values())>MAX_BYTES:raise ValueError('Completed case numeric byte cap')
    nx=len(arrays['x']);lo,hi=window['indices']
    if (arrays['positions'].shape!=(2,n,3)or arrays['native_a'].shape!=(6,)or arrays['native_f2'].shape!=(2,nr)
        or arrays['native_profiles'].shape!=(2,nx)or any(arrays[k].shape!=(nx,)for k in ('q','valid','background'))
        or any(arrays[k].dtype!=np.float64 for k in ('positions','native_a','native_f2','native_profiles','x','q','background'))
        or arrays['valid'].dtype!=bool or np.any(arrays['native_f2']<0)):raise ValueError('Two finite fixed-cell states and full curves required')
    if (type(lo)is not int or type(hi)is not int or not 0<=lo<hi<=nx or window['raw_bins']!=nx
        or window['calculation_bins']!=hi-lo or window['range_widened']is not False or window['full_axis_retained']is not True
        or not np.all(np.diff(arrays['x'])>0)):raise ValueError('Native support window required')
    expected=np.zeros(nx,bool);expected[lo:hi]=True
    if not np.array_equal(arrays['valid'],expected)or np.any(arrays['native_profiles'][:,~expected]):raise ValueError('Native validity/profile support differs')
    if np.any(arrays['multiplicities']!=1.)or np.any(arrays['uij']!=0.):raise ValueError('Only isotropic expanded unit-P1 sites supported')
    if type(scalar['species'])not in (list,tuple)or len(scalar['species'])!=n or any(type(s)is not str or not s for s in scalar['species']):raise ValueError('Exact species order required')
    from .p1_batched_structure_factors import NATIVE_FUNCTION_SHA256
    contract=scalar['contract']
    if (type(contract)is not dict or set(contract)!={'histogram_type','space_group','inversion','spherical_harmonics_empty','native_function_sha256','operations','source_binding_sha256'}
        or contract['histogram_type']!='PXC'or contract['space_group']!='P 1'or contract['inversion']is not False
        or contract['spherical_harmonics_empty']is not True or contract['native_function_sha256']!=NATIVE_FUNCTION_SHA256
        or contract['operations']!=[dict(rotation=[[1,0,0],[0,1,0],[0,0,1]],translation=[0,0,0])]
        or type(contract['source_binding_sha256'])is not str or len(contract['source_binding_sha256'])!=64
        or set(contract['source_binding_sha256'])-set('0123456789abcdef')):raise ValueError('Explicit fixed P1 PXC contract required')
    if any(isinstance(scalar[k],bool)or not isinstance(scalar[k],(float,np.float64))or not np.isfinite(scalar[k])for k in ('bab_a','bab_u')):raise ValueError('Finite native scalar fields required')
    a=arrays['native_a'];canonical=np.array([[a[0],a[3]/2,a[4]/2],[a[3]/2,a[1],a[5]/2],[a[4]/2,a[5]/2,a[2]]],np.float64)
    if (set(metric_arrays)!={'canonical_metric','native_metric','expected_native_metric'}
        or metric_proof.get('exact_native_conversion')is not True or metric_proof.get('tolerance_used')is not False
        or metric_proof.get('conversion')!='pinned GSAS A2cell -> cell2A -> A2Gmat'
        or not np.array_equal(metric_arrays['canonical_metric'],canonical)
        or not np.array_equal(metric_arrays['native_metric'],arrays['reciprocal_metric'])
        or not np.array_equal(metric_arrays['expected_native_metric'],arrays['reciprocal_metric'])):raise ValueError('Exact captured native metric proof required')
    if set(bank)!={'directory','complete_sha256','binding'}:raise ValueError('Complete native bank binding required')
    metadata=dict(schema=SCHEMA,scalar=scalar,metric_proof=metric_proof,window=window,bank=bank)
    case=CompletedCase(arrays,metadata,owner_check,token=_TOKEN);case.check();return case


def read_completed_case(root,owner,roster,owner_check):
    """Load the fixed public roster after exact successful-owner admission.

    Expected roster: fields0/1, arrays0/1, state0/1, return0/1, curve0/1,
    metric, metric_arrays, bank_complete and case_record. Every item must be an
    exact output of this owner. The callback is extra policy, never a bypass.
    """
    root=Path(root).resolve(strict=True)
    expected={name+str(i)for name in ('fields','arrays','state','return','curve')for i in (0,1)}|{'metric','metric_arrays','bank_complete','case_record'}
    if set(roster)!=expected:raise ValueError('Exact complete two-state roster required')
    for ref in roster.values():reference(ref)
    if sum(ref['bytes']for ref in roster.values())>MAX_BYTES:raise ValueError('Complete reference roster byte cap')
    successful_owner(root,owner,roster,owner_check)
    raw=lambda key:_read(root,roster[key]);doc=lambda key:json.loads(raw(key))
    decoded=0
    for key in expected:
        if key.startswith(('arrays','state','return','curve'))or key=='metric_arrays':
            with zipfile.ZipFile(io.BytesIO(raw(key)))as z:decoded+=sum(item.file_size for item in z.infolist())
            if decoded>MAX_BYTES:raise ValueError('Complete decompressed case byte cap')
    case_record=doc('case_record');complete=doc('bank_complete');metric_proof=doc('metric')
    if (case_record.get('native_exports_verified')is not True or case_record.get('bank_complete')!=roster['bank_complete']or complete.get('complete')is not True
        or case_record.get('preparation')!=complete['binding']['preparation']or len(case_record.get('states',[]))!=2):raise ValueError('Complete native case/bank required')
    fields=[];states=[];returns=[];curves=[]
    for i in (0,1):
        meta=doc('fields'+str(i));f=numeric_archive(raw('arrays'+str(i)),FIELD_KEYS)
        if (meta.get('schema')!='radar-native-PXC-context-fields/v1'or meta.get('native_effective_fields_verified')is not True
            or meta.get('array_reference')!=roster['arrays'+str(i)]or meta.get('raw_return_reference')!=roster['return'+str(i)]
            or case_record['fields'][('zero','current')[i]]!=roster['fields'+str(i)]
            or meta.get('array_signatures')!={k:signature(v)for k,v in f.items()}
            or set(meta['scalar_fields'])!={'bab_a','bab_u','contract','species'}or meta['metric_roundtrip']!=metric_proof):raise ValueError('Owned native field metadata differs')
        fields.append(dict(f,**meta['scalar_fields']))
        states.append(numeric_archive(raw('state'+str(i)),{'positions','native_a','occupancy','uiso'}))
        returns.append(numeric_archive(raw('return'+str(i)),{'native_f2','native_phase','native_positions'}))
        curves.append(numeric_archive(raw('curve'+str(i)),{'x','q','valid','calculated','background','intensity','weight','x_mask','intensity_mask','weight_mask','calculated_mask','background_mask'}))
        if not np.array_equal(f['occupancies'],states[i]['occupancy'])or not np.array_equal(f['uiso'],states[i]['uiso']):raise ValueError('State occupancy/ADP differs')
        if {k:signature(v)['sha256']for k,v in states[i].items()}!=case_record['states'][i]['canonical_array_sha256']:raise ValueError('State differs from completed-case proof')
        delta=returns[i]['native_positions']-states[i]['positions']
        if not np.array_equal(delta,np.rint(delta)):raise ValueError('Native positions differ beyond integer images')
    if any(signature(fields[0][k])!=signature(fields[1][k])for k in FIELD_KEYS)or fields[0]['contract']!=fields[1]['contract']or fields[0]['species']!=fields[1]['species']or fields[0]['bab_a']!=fields[1]['bab_a']or fields[0]['bab_u']!=fields[1]['bab_u']:raise ValueError('Fixed fields differ across states')
    if not np.array_equal(states[0]['native_a'],states[1]['native_a']):raise ValueError('Changing cell is unsupported')
    if any(not np.array_equal(curves[0][k],curves[1][k])for k in ('x','q','valid','background')):raise ValueError('Changing profile/support is unsupported')
    def recheck():successful_owner(root,owner,roster,owner_check)
    return validate_case(fields=fields[0],positions=np.stack([s['positions']for s in states]),native_a=states[0]['native_a'],
        native_f2=np.stack([s['native_f2']for s in returns]),native_profiles=np.stack([c['calculated']for c in curves]),
        x=curves[0]['x'],q=curves[0]['q'],valid=curves[0]['valid'],background=curves[0]['background'],
        metric_arrays=numeric_archive(raw('metric_arrays'),{'canonical_metric','native_metric','expected_native_metric'}),metric_proof=metric_proof,
        window=case_record['active_window'],bank=dict(directory=str((root/roster['bank_complete']['path']).parent),complete_sha256=roster['bank_complete']['sha256'],binding=complete['binding']),owner_check=recheck)
