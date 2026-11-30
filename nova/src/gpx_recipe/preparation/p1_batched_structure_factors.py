"""Research-only batched P1 nuclear PXC structure factors.

Uses the four squared powder components in the pinned GSAS-II algorithm,
including anomalous and thermal terms. No native or experimental equivalence
is claimed by this module; its exporter and native comparisons are separate.
Only atomic positions may change within one prepared context.
"""
from dataclasses import dataclass
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import numpy as np

SCHEMA='radar-P1-batched-PXC-structure-factors/research-v1'
NATIVE_FUNCTION_SHA256='3bb98a0432d6c55e3f5fb7675ec0ad27d977c63b2f0640829e9ece2a6cd32854'
WORKSPACE_BYTES=256*1024**2
OUTPUT_BYTES=256*1024**2
MAX_WORKERS=32


def _array(value,shape,name,*,integer=False):
    if np.ma.isMaskedArray(value):raise ValueError('Unmasked '+name+' required')
    a=np.asarray(value)
    if a.shape!=shape or (a.dtype!=np.int64 if integer else a.dtype!=np.float64) or not np.isfinite(a).all():
        raise ValueError('Exact shape and dtype required: '+name)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)


def _scalar(value,name):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,(float,np.float64)) or not np.isfinite(value):
        raise ValueError('Finite float64 scalar required: '+name)
    return float(value)


def _digest(arrays,metadata):
    h=hashlib.sha256(json.dumps(metadata,sort_keys=True,separators=(',',':')).encode())
    for name,a in arrays:
        h.update(name.encode());h.update(str((a.dtype.str,a.shape)).encode());h.update(a.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Context:
    hkl:np.ndarray
    sq:np.ndarray
    metric:np.ndarray
    factors:np.ndarray
    site_elements:np.ndarray
    weights:np.ndarray
    uiso:np.ndarray
    bij:np.ndarray
    fp:np.ndarray
    fpp:np.ndarray
    bab_a:float
    bab_u:float
    identity:str
    source_binding_sha256:str
    metadata_json:bytes


def _check(context):
    if not isinstance(context,Context):raise TypeError('Prepared P1 context required')
    if not isinstance(context.metadata_json,bytes) or len(context.metadata_json)>65536:
        raise ValueError('Immutable bounded context metadata required')
    metadata=json.loads(context.metadata_json)
    if (metadata['schema']!=SCHEMA or metadata['bab_a']!=context.bab_a
            or metadata['bab_u']!=context.bab_u
            or metadata['contract']['source_binding_sha256']!=context.source_binding_sha256):
        raise ValueError('Prepared context metadata changed')
    arrays=[(name,getattr(context,name))for name in
            ('hkl','sq','metric','factors','site_elements','weights','uiso','bij','fp','fpp')]
    for name,value in arrays:
        if (not isinstance(value,np.ndarray) or np.ma.isMaskedArray(value) or value.flags.writeable
                or value.dtype!=(np.int64 if name=='site_elements' else np.float64)):
            raise ValueError('Immutable prepared numeric arrays required')
    if _digest(arrays,metadata)!=context.identity:
        raise ValueError('Prepared context numeric identity changed')


def prepare(*,hkl,dspacing,reciprocal_metric,form_factors,site_elements,
            multiplicities,occupancies,uiso,uij,fp,fpp,bab_a,bab_u,contract):
    """Freeze complete native-derived P1 inputs; never invent missing terms."""
    if (not isinstance(contract,dict) or contract.get('histogram_type')!='PXC'
            or contract.get('space_group')!='P 1' or contract.get('inversion')is not False
            or contract.get('spherical_harmonics_empty')is not True
            or contract.get('native_function_sha256')!=NATIVE_FUNCTION_SHA256
            or contract.get('operations')!=[{'rotation':[[1,0,0],[0,1,0],[0,0,1]],'translation':[0,0,0]}]):
        raise ValueError('Explicit pinned P1 nuclear PXC scope required')
    binding=contract.get('source_binding_sha256')
    if not isinstance(binding,str) or len(binding)!=64 or set(binding)-set('0123456789abcdef'):
        raise ValueError('Source binding digest required')
    hshape=np.asarray(hkl).shape;ishape=np.asarray(site_elements).shape;fshape=np.asarray(form_factors).shape
    if len(hshape)!=2 or hshape[1]!=3 or len(ishape)!=1 or len(fshape)!=2 or fshape[0]!=hshape[0]:
        raise ValueError('Complete reflection, site and element array shapes required')
    nr=hshape[0];na=ishape[0];ne=fshape[1]
    if not 1<=nr<=2_000_000 or not 1<=na<=4096 or not 1<=ne<=128:
        raise ValueError('Finite reflection/site/element bounds required')
    h=_array(hkl,(nr,3),'HKL');d=_array(dspacing,(nr,),'d spacings')
    g=_array(reciprocal_metric,(3,3),'reciprocal metric')
    ff=_array(form_factors,(nr,ne),'native form-factor table')
    ix=_array(site_elements,(na,),'site-element indices',integer=True)
    mult=_array(multiplicities,(na,),'multiplicities');occ=_array(occupancies,(na,),'occupancies')
    ui=_array(uiso,(na,),'isotropic ADPs');uj=_array(uij,(na,6),'anisotropic ADPs')
    ar=_array(fp,(na,),'anomalous real factors');ai=_array(fpp,(na,),'anomalous imaginary factors')
    a=_scalar(bab_a,'BabA');b=_scalar(bab_u,'BabU')
    if (not np.array_equal(g,g.T) or np.linalg.eigvalsh(g).min()<=0 or np.any(d<=0)
            or np.any(ix<0) or np.any(ix>=ne) or np.any(mult!=1.) or np.any(occ<0) or np.any(occ>1) or b<0
            or np.any(h!=np.rint(h)) or np.any(np.all(h==0,axis=1))):
        raise ValueError('Valid fixed P1 metric, sites and scattering terms required')
    expected=np.einsum('hi,ij,hj->h',h,g,h)
    if not np.allclose(1/d**2,expected,rtol=2e-12,atol=1e-14):
        raise ValueError('Native reflection d spacings do not match the fixed metric')
    sq=1/(2*d)**2
    # Native GetAtomFXU replaces zero occupancies by 1e-8.
    weights=mult*np.where(occ,occ,1e-8)
    tensor=np.empty((na,3,3),dtype=np.float64)
    tensor[:,0,0]=uj[:,0];tensor[:,1,1]=uj[:,1];tensor[:,2,2]=uj[:,2]
    tensor[:,0,1]=tensor[:,1,0]=uj[:,3]
    tensor[:,0,2]=tensor[:,2,0]=uj[:,4]
    tensor[:,1,2]=tensor[:,2,1]=uj[:,5]
    ast=np.sqrt(np.diag(g));bij=(2*np.pi**2)*np.multiply.outer(ast,ast)*tensor
    sq=_array(sq,(nr,),'SQ');weights=_array(weights,(na,),'effective site weights')
    bij=_array(bij,(na,3,3),'native anisotropic exponent tensor')
    metadata=dict(schema=SCHEMA,bab_a=a,bab_u=b,contract=contract)
    identity=_digest([('hkl',h),('sq',sq),('metric',g),('factors',ff),('site_elements',ix),
        ('weights',weights),('uiso',ui),('bij',bij),('fp',ar),('fpp',ai)],
        metadata)
    return Context(h,sq,g,ff,ix,weights,ui,bij,ar,ai,a,b,identity,binding,
                   json.dumps(metadata,sort_keys=True,separators=(',',':')).encode())


def _evaluate_block(context,xyz,start,stop,f2,angle):
    """Unchanged per-reflection arithmetic, writing one disjoint output slice."""
    twopi=2*np.pi;twopisq=2*np.pi**2
    h=context.hkl[start:stop]
    sq_factor=4*context.sq[start:stop]*twopisq
    iso=-sq_factor[:,None]*context.uiso[None,:]
    ani=-np.einsum('hi,aij,hj->ha',h,context.bij,h,optimize=False)
    # np.where(exp(x),...) in native code evaluates an unused overflowing
    # branch. Select its input first, preserving every returned value.
    thermal=np.exp(np.where(iso<1.,iso,0.))*np.exp(np.where(ani<1.,ani,0.))
    thermal*=context.weights[None,:]
    ff=context.factors[start:stop][:,context.site_elements]
    bab=context.bab_a*np.exp(-context.bab_u*sq_factor)
    real=(ff+context.fp[None,:]-bab[:,None])*thermal
    imag=context.fpp[None,:]*thermal
    phase=twopi*np.einsum('hi,sai->sha',h,xyz,optimize=False)
    cosine=np.cos(phase);sine=np.sin(phase)
    ac=(real[None,:,:]*cosine).sum(-1)
    ai=-(imag[None,:,:]*sine).sum(-1)
    bc=(real[None,:,:]*sine).sum(-1)
    bi=(imag[None,:,:]*cosine).sum(-1)
    f2[:,start:stop]=(ac**2+ai**2)+(bc**2+bi**2)
    angle[:,start:stop]=np.rad2deg(np.arctan2(bc,ac))


def _parallel_blocks(context,xyz,f2,angle,block,workers,error_policy):
    """Keep at most ``workers`` futures, including after a worker failure."""
    starts=iter(range(0,len(context.hkl),block))
    def calculate(start):
        # NumPy error settings are local to the executing thread/context.
        with np.errstate(**error_policy):
            return _evaluate_block(context,xyz,start,min(start+block,len(context.hkl)),f2,angle)
    def submit(pool,start):
        return pool.submit(calculate,start)
    pool=ThreadPoolExecutor(max_workers=workers,thread_name_prefix='p1-reflections')
    pending=set()
    try:
        for _ in range(workers):
            start=next(starts,None)
            if start is not None:pending.add(submit(pool,start))
        while pending:
            done,pending=wait(pending,return_when=FIRST_COMPLETED)
            # Observe all completed results before scheduling any replacement.
            # An exception thus never starts another block from this batch.
            for future in done:future.result()
            for _ in done:
                start=next(starts,None)
                if start is not None:pending.add(submit(pool,start))
    finally:
        for future in pending:future.cancel()
        pool.shutdown(wait=True,cancel_futures=True)


def evaluate(context,positions,*,chunk_size=1024,workspace_bytes=WORKSPACE_BYTES,workers=1):
    """Return independent-state F² and phase arrays, without native mutation.

    ``workers`` is an explicit allocation supplied by the caller; no machine
    size is inferred. The total temporary-workspace allowance is divided
    between workers. Input/context storage and bounded result arrays are
    separate from that allowance, as on the serial path. The caller must not
    mutate positions during evaluation or oversubscribe its CPU allocation.
    Only disjoint reflection slices run concurrently; each slice retains the
    serial arithmetic and atom summation order. The default remains serial.
    The caller's NumPy error policy is preserved; callback/log policies are
    rejected for concurrent execution because their objects may not be safe
    to invoke from multiple threads.
    """
    _check(context)
    na=len(context.site_elements);nr=len(context.hkl)
    if np.ma.isMaskedArray(positions):raise ValueError('Unmasked positions required')
    xyz=np.asarray(positions)
    if (xyz.dtype!=np.float64 or xyz.ndim!=3 or xyz.shape[1:]!=(na,3)
            or not 1<=len(xyz)<=32 or not np.isfinite(xyz).all()
            or type(chunk_size)is not int or not 1<=chunk_size<=65536
            or type(workspace_bytes)is not int or not 1<=workspace_bytes<=2*1024**3
            or type(workers)is not int or not 1<=workers<=MAX_WORKERS):
        raise ValueError('Bounded finite float64 position batch required')
    ns=len(xyz)
    if ns*nr*16>OUTPUT_BYTES:raise ValueError('Output byte bound exceeded')
    # Conservative allowance for coefficient, phase, trigonometric and product
    # temporaries. No full reflection-by-atom-by-state tensor is allocated.
    allocated_workers=min(workers,nr)
    per_worker=workspace_bytes//allocated_workers
    block=min(chunk_size,nr,per_worker//(20*8*na*(ns+1)))
    if block<1:raise ValueError('Workspace is too small for one reflection')
    active_workers=min(allocated_workers,(nr+block-1)//block)
    error_policy=np.geterr()
    if active_workers>1 and any(mode in ('call','log')for mode in error_policy.values()):
        raise ValueError('Concurrent NumPy callback/log error policies are unsupported')
    f2=np.empty((ns,nr),np.float64);angle=np.empty_like(f2)
    if active_workers==1:
        for start in range(0,nr,block):
            _evaluate_block(context,xyz,start,min(start+block,nr),f2,angle)
    else:
        _parallel_blocks(context,xyz,f2,angle,block,active_workers,error_policy)
    if not np.isfinite(f2).all() or not np.isfinite(angle).all():
        raise ValueError('Nonfinite structure factors')
    _check(context)
    result=dict(f2=f2,phase_degrees=angle,context_identity=context.identity,
                states=ns,reflections=nr,chunk_size=block,native_calls=0,
                native_equivalence_qualified=False,schema=SCHEMA)
    if workers!=1:
        result['execution']=dict(requested_workers=workers,active_workers=active_workers,
                                 workspace_bytes=workspace_bytes,per_worker_workspace_bytes=per_worker)
    return result
