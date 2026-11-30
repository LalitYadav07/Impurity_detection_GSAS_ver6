"""Guarded, profile-only batching of the original native CW peak routine.

No global wrapper is replaced. Callers retain the original scalar/window
calculation and every reflection side effect, then supply original ordered
peak records. Only getFCJVoigt3's first return (raw float32 Df) is reproduced.
Its integral is required by ComputeFobsSqCW and is deliberately NOT exposed
or approximated here. Fobs, derivatives, refinement, multiprocessing and phase
partials require their original paths. This module is not automatically used.

CW units remain degrees for position/grid, centidegrees^2 for sigma,
centidegrees for gamma and dimensionless (S+H)/L. No unit conversion occurs.
"""
from dataclasses import dataclass
import ctypes
import hashlib
import inspect
import os
from pathlib import Path
import threading
import numpy as np

from .native_peak_batch import _load, _stamp, BatchUnavailable, MAXIMUM_BYTES, DEFAULT_FLOATING
from ..preparation.kernel_runtime import floating_state

WRAPPER_SHA256 = '263ea0a0e0a337dd89c74de570f924a23d35648c05f9f90c3e8f334c9e698c82'
DRIVER_SHA256 = 'caa9e0aac821043004b54a2382008b2c0d04abb97ac8b057d57be6044880944d'
BINARY_SHA256 = '895abf0b70909dcd4c280e01effb54e9e245d2e4ded739365841598bbf781241'
SCOPE = dict(calculated_profile=True, observed_F2=False, derivatives=False,
             refinement=False, multiprocessing=False, phase_partials=False)
MIN_SIGMA = MIN_GAMMA = .001
MIN_SHL = .002


def _check_scalar_promotion():
    """Require the original NumPy expression to match C's double product.

    This checks the active arithmetic policy, not a NumPy version label. It
    never changes that policy or casts the original production expression.
    """
    height=np.float64(2.3)
    raw=np.array([.1,-2.,0.,.33333334],dtype=np.float32)
    actual=height*raw
    expected=np.multiply(height,raw,dtype=np.dtype('float64'))
    if actual.dtype!=np.dtype('float64')or actual.tobytes()!=expected.tobytes():
        raise BatchUnavailable('CW scalar promotion differs from the original double product; retain the original native path')


def _hash_function(fn):
    try:return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
    except (OSError,TypeError):return None


def _array(value,shape,dtype,name):
    if type(value)is not np.ndarray or value.dtype!=dtype or value.shape!=shape or not value.flags.c_contiguous:
        raise BatchUnavailable('Exact contiguous '+name+' required')
    if not np.isfinite(value).all():raise BatchUnavailable('Finite '+name+' required')
    return np.frombuffer(value.tobytes(),dtype=value.dtype).reshape(shape)


def _identity(arrays):
    h=hashlib.sha256()
    for a in arrays:
        h.update(str((a.dtype.str,a.shape)).encode());h.update(a.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class CWRecords:
    """Owned order-preserving records; IDs are (reflection ordinal, line 0/1)."""
    parameters: np.ndarray
    heights: np.ndarray
    bounds: np.ndarray
    row_ids: np.ndarray
    identity: str


def prepare_records(parameters,heights,bounds,row_ids):
    """Preserve original pos/sig/gam/shl and Ka1/Ka2 order, including zero heights."""
    if type(heights)is not np.ndarray or heights.ndim!=1:
        raise BatchUnavailable('Explicit peak heights required')
    n=len(heights)
    if n>MAXIMUM_BYTES//80:raise BatchUnavailable('CW record count exceeds bound')
    p=_array(parameters,(n,4),np.dtype('float64'),'CW parameters')
    h=_array(heights,(n,),np.dtype('float64'),'peak heights')
    b=_array(bounds,(n,2),np.dtype('int64'),'window bounds')
    ids=_array(row_ids,(n,2),np.dtype('int64'),'original reflection/line IDs')
    # These are the exact floors applied by the pinned getPowderProfile
    # driver. Reject unsupported records; never silently clamp user inputs.
    if np.any(p[:,1]<MIN_SIGMA)or np.any(p[:,2]<MIN_GAMMA)or np.any(p[:,3]<MIN_SHL):
        raise BatchUnavailable('CW records are below original driver width floors')
    if (np.any(b[:,0]<0)or np.any(b[:,1]-b[:,0]<2)or np.any(b[:,1]-b[:,0]>np.iinfo(np.int32).max)
            or np.any(ids[:,0]<0)or np.any((ids[:,1]<0)|(ids[:,1]>1))
            or len({tuple(x)for x in ids})!=n
            or any(tuple(ids[i])>=tuple(ids[i+1])for i in range(n-1))):
        raise BatchUnavailable('Original distinct ordered CW records and supported windows required')
    # C's generic seven-pointer ABI consumes four float32 scalars after dx.
    # CW must pass position twice: float64 subtraction origin, then float32
    # Fortran ttheta. TOF uses its own unchanged parameter interpretation.
    packed=np.empty((n,5),np.float64);packed[:,0]=p[:,0];packed[:,1:]=p
    with np.errstate(over='ignore'):
        if not np.isfinite(packed[:,1:].astype(np.float32)).all():raise BatchUnavailable('CW inputs exceed native float32 range')
    packed=np.frombuffer(packed.tobytes(),np.float64).reshape(n,5)
    return CWRecords(packed,h,b,ids,_identity((packed,h,b,ids)))


def _bind_native(math):
    powder=math.G2pwd;compiled=powder.pyd;kernel=compiled.pypsvfcjo
    if (_hash_function(powder.getFCJVoigt3)!=WRAPPER_SHA256 or _hash_function(math.getPowderProfile)!=DRIVER_SHA256
            or type(kernel).__name__!='fortran'):
        raise BatchUnavailable('Unreviewed CW native wrapper/driver')
    path=Path(compiled.__file__).resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest()!=BINARY_SHA256:raise BatchUnavailable('Unreviewed CW Fortran binary')
    native=ctypes.CDLL(str(path));fn=native.pypsvfcjo_
    capsule=ctypes.pythonapi.PyCapsule_GetPointer
    capsule.argtypes=[ctypes.py_object,ctypes.c_char_p];capsule.restype=ctypes.c_void_p
    address=ctypes.cast(fn,ctypes.c_void_p).value
    if not address or address!=capsule(kernel._cpointer,None):raise BatchUnavailable('CW native symbol differs from wrapper capsule')
    return powder,compiled,kernel,path,native,address


class NativeCWPeakBatch:
    """One owned process, pinned ABI; no runtime build or scientific fallback."""
    def __init__(self,math):
        if threading.current_thread()is not threading.main_thread()or floating_state()!=DEFAULT_FLOATING:
            raise BatchUnavailable('CW batching needs owned main-thread arithmetic')
        _check_scalar_promotion()
        self.math=math;self.driver=math.getPowderProfile
        self.powder,self.compiled,self.kernel,self.native_path,self.native_library,self.address=_bind_native(math)
        self.wrapper=self.powder.getFCJVoigt3;self.native_stamp=_stamp(self.native_path)
        self.library,self.receipt,self.helper_path=_load();self.helper_stamp=_stamp(self.helper_path)
        self.function=self.library.native_peak_sum
        f64=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        f32=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
        i64=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
        self.function.argtypes=[ctypes.c_void_p,ctypes.c_ssize_t,ctypes.c_ssize_t,f64,f64,f64,i64,
            ctypes.c_ssize_t,f32,f32,f64,ctypes.POINTER(ctypes.c_ssize_t)]
        self.function.restype=ctypes.c_int
        self.pid=os.getpid();self.calls=0;self.rows=0;self.points=0;self._lock=threading.Lock()

    def _check(self):
        _check_scalar_promotion()
        if (self.pid!=os.getpid()or threading.current_thread()is not threading.main_thread()
                or floating_state()!=DEFAULT_FLOATING or self.math.getPowderProfile is not self.driver
                or self.math.G2pwd is not self.powder or self.powder.pyd is not self.compiled
                or self.powder.getFCJVoigt3 is not self.wrapper or self.compiled.pypsvfcjo is not self.kernel
                or _stamp(self.native_path)!=self.native_stamp or _stamp(self.helper_path)!=self.helper_stamp):
            raise BatchUnavailable('CW ownership/source/arithmetic changed')

    def render(self,records,axis,*,scope,initial=None,maximum_bytes=MAXIMUM_BYTES):
        """Add peaks in original order to a copy of the supplied accumulator.

        On BatchUnavailable the caller retains its original scalar/native path.
        This does not reconstruct normalization or replace any native function.
        """
        self._check()
        if (type(scope)is not dict or set(scope)!=set(SCOPE)
                or any(scope[k]is not v for k,v in SCOPE.items())):
            raise BatchUnavailable('Only unmodified calculated-profile scope is supported')
        if type(records)is not CWRecords or type(records.heights)is not np.ndarray or records.heights.ndim!=1:
            raise BatchUnavailable('Owned CW records required')
        n=len(records.heights)
        if (type(axis)is not np.ndarray or axis.ndim!=1 or axis.dtype!=np.dtype('float64')
                or not axis.flags.c_contiguous or type(maximum_bytes)is not int
                or not 0<maximum_bytes<=MAXIMUM_BYTES or n>maximum_bytes//80
                or 3*axis.nbytes>maximum_bytes):
            raise BatchUnavailable('Explicit bounded CW grid required')
        for a,shape,dtype in ((records.parameters,(n,5),np.dtype('float64')),
                (records.heights,(n,),np.dtype('float64')),(records.bounds,(n,2),np.dtype('int64')),
                (records.row_ids,(n,2),np.dtype('int64'))):
            if type(a)is not np.ndarray or a.shape!=shape or a.dtype!=dtype or not a.flags.c_contiguous or a.flags.writeable or not np.isfinite(a).all():
                raise BatchUnavailable('Immutable typed complete CW records required')
        lengths=records.bounds[:,1]-records.bounds[:,0]
        if (np.any(records.bounds[:,0]<0)or np.any(lengths<2)or np.any(lengths>np.iinfo(np.int32).max)
                or np.any(records.row_ids[:,0]<0)or np.any((records.row_ids[:,1]<0)|(records.row_ids[:,1]>1))
                or len({tuple(v)for v in records.row_ids})!=n
                or any(tuple(records.row_ids[i])>=tuple(records.row_ids[i+1])for i in range(n-1))):
            raise BatchUnavailable('Original CW row/window order changed')
        maximum=max(2,int(np.max(lengths,initial=0)))
        # Refuse the entire workspace before copying the grid/accumulator or
        # making identity/cast temporaries. Include owned records, two copied
        # grids plus grid validation, float32 casts and reusable peak scratch.
        required=sum(a.nbytes for a in (records.parameters,records.heights,records.bounds,records.row_ids))+3*axis.nbytes+16*n+8*maximum
        if required>maximum_bytes:raise BatchUnavailable('CW batch exceeds workspace')
        if (records.identity!=_identity((records.parameters,records.heights,records.bounds,records.row_ids))
                or not np.array_equal(records.parameters[:,0].view(np.uint64),records.parameters[:,1].view(np.uint64))):
            raise BatchUnavailable('Owned CW record identity/position mapping changed')
        if (np.any(records.parameters[:,2]<MIN_SIGMA)or np.any(records.parameters[:,3]<MIN_GAMMA)
                or np.any(records.parameters[:,4]<MIN_SHL)):
            raise BatchUnavailable('CW records are below original driver width floors')
        with np.errstate(over='ignore'):
            if not np.isfinite(records.parameters[:,1:].astype(np.float32)).all():
                raise BatchUnavailable('Native CW parameter range changed')
        x=_array(axis,axis.shape,np.dtype('float64'),'CW axis')
        if len(x)<2 or np.any(np.diff(x)<=0)or np.any(records.bounds[:,1]>len(x)):
            raise BatchUnavailable('Ordered CW grid/window required')
        signal=np.zeros(len(x),np.float64)if initial is None else _array(initial,(len(x),),np.dtype('float64'),'initial accumulator').copy()
        if not self._lock.acquire(blocking=False):raise BatchUnavailable('Another CW batch owns this instance')
        try:
            offsets=np.empty(maximum,np.float32);values=np.empty(maximum,np.float32);points=ctypes.c_ssize_t()
            self._check()
            code=self.function(self.address,len(records.heights),len(x),x,records.parameters,records.heights,
                records.bounds,maximum,offsets,values,signal,ctypes.byref(points))
            self._check()
            if code:raise BatchUnavailable('Native CW batch refused inputs: '+str(code))
            if not np.isfinite(signal).all():raise ValueError('Native CW profile produced nonfinite values')
            self.calls+=1;self.rows+=len(records.heights);self.points+=points.value
            return signal
        finally:self._lock.release()

    def diagnostics(self):
        return dict(method='Original installed pypsvfcjo through unchanged native_peak_sum ABI',
            calls=self.calls,logical_peaks=self.rows,native_points=self.points,
            wrapper_sha256=WRAPPER_SHA256,binary_sha256=BINARY_SHA256,
            normalization_returned=False,original_reflection_order_preserved=True,
            profile_only=True,production_enabled=False)


def for_profile(math):
    try:return NativeCWPeakBatch(math)
    except (BatchUnavailable,OSError,AttributeError,TypeError,ctypes.ArgumentError):return None
