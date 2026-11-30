"""Owned raw CW windows from an already-required native capture.

This helper never calculates a peak or estimates its normalization. It sums
the original float32 window bytes in the original reflection order using the
installed, source-qualified native_peak_group_sum helper. It is private
in-process state, not an import format for prepared user arrays.
"""
import ctypes
import threading

import numpy as np

from ...live.native_peak_batch import BatchUnavailable, MAXIMUM_BYTES

_PERMIT = object()


def _owned(raw, dtype, shape):
    return np.frombuffer(raw, dtype=dtype).reshape(shape)


class CWRawCapture:
    """Collect original getFCJVoigt3 results; seal only after its hook exits."""
    def __init__(self, batch, axis, *, maximum_bytes=MAXIMUM_BYTES):
        batch._check()
        if (type(maximum_bytes) is not int or not 0 < maximum_bytes <= MAXIMUM_BYTES
                or type(axis) is not np.ndarray or axis.dtype != np.dtype('float64')
                or axis.ndim != 1 or not axis.flags.c_contiguous or len(axis) < 2
                or 32*axis.nbytes > maximum_bytes):
            raise BatchUnavailable('Bounded original CW grid required')
        if not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0):
            raise BatchUnavailable('Ordered original CW grid required')
        self.batch = batch
        self.maximum_bytes = maximum_bytes
        self.axis = _owned(axis.tobytes(), np.float64, axis.shape)
        self.rows = []
        self.raw_bytes = 0
        self.sealed = False

    def append(self, ordinal, parameters, raw, low, high, remaining, original):
        # The outer hook temporarily replaces the wrapper, so batch._check()
        # is valid before/after capture, but must not run inside this callback.
        if (self.sealed or original is not self.batch.wrapper or type(ordinal) is not int
                or ordinal < 0 or (self.rows and ordinal <= self.rows[-1][0])
                or type(low) is not int or type(high) is not int
                or not 0 <= low < high <= len(self.axis) or high-low < 2
                or type(raw) is not np.ndarray or raw.dtype != np.dtype('float32')
                or raw.shape != (high-low,) or not raw.flags.c_contiguous
                or type(parameters) is not np.ndarray or parameters.dtype != np.dtype('float64')
                or parameters.shape != (4,) or not np.isfinite(parameters).all()
                or type(remaining) is not int or remaining < 0):
            raise BatchUnavailable('Original ordered CW capture records required')
        # Include source/copy/join overlap, record packing, temporary validation
        # masks, output and input buffers before allocating another raw copy.
        required = 3*(self.raw_bytes+raw.nbytes)+192*(len(self.rows)+1)+32*self.axis.nbytes
        if required > min(remaining, self.maximum_bytes):
            raise BatchUnavailable('Complete raw CW capture exceeds workspace')
        if not np.isfinite(raw).all():
            raise BatchUnavailable('Finite original CW windows required')
        self.rows.append((ordinal, low, high, raw.tobytes()))
        self.raw_bytes += raw.nbytes

    def seal(self):
        self.batch._check()
        if self.sealed or not self.rows:
            raise BatchUnavailable('A complete nonempty CW capture is required')
        self.sealed = True
        result = CWRawWindowSum(self, _permit=_PERMIT)
        self.rows.clear()
        return result


class CWRawWindowSum:
    def __init__(self, capture, *, _permit=None):
        if _permit is not _PERMIT:
            raise TypeError('Only an owned native CW capture can create raw windows')
        self.batch = capture.batch
        self.maximum_bytes = capture.maximum_bytes
        self.axis = capture.axis
        rows = capture.rows
        n = len(rows)
        self._ordinals = _owned(np.asarray([r[0] for r in rows], np.int64).tobytes(), np.int64, (n,))
        self._bounds = _owned(np.asarray([[r[1],r[2]] for r in rows], np.int64).tobytes(), np.int64, (n,2))
        self._mapping = _owned(np.arange(n, dtype=np.int64).tobytes(), np.int64, (n,))
        pointers = np.cumsum([0]+[r[2]-r[1] for r in rows], dtype=np.int64)
        self._pointers = _owned(pointers.tobytes(), np.int64, (n+1,))
        self._raw = _owned(b''.join(r[3] for r in rows), np.float32, (int(pointers[-1]),))
        self._arrays = (self.axis,self._ordinals,self._bounds,self._mapping,self._pointers,self._raw)
        self._identities = tuple((id(a),a.shape,a.dtype.str,a.strides,a.base) for a in self._arrays)
        self._maximum_bytes = capture.maximum_bytes
        self._lock = threading.Lock()
        self.function = self.batch.library.native_peak_group_sum
        f64=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        f32=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
        i64=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
        self.function.argtypes=[ctypes.c_ssize_t]*3+[f64,i64,i64,i64,ctypes.c_ssize_t,f32,f64]
        self.function.restype=ctypes.c_int
        self.products = 0
        self.check()

    @property
    def numeric_bytes(self):
        return sum(a.nbytes for a in self._arrays)

    @property
    def ordinals(self):
        self.check()
        return self._ordinals

    def check(self):
        self.batch._check()
        if self.maximum_bytes != self._maximum_bytes:
            raise BatchUnavailable('Owned CW window budget changed')
        arrays=(self.axis,self._ordinals,self._bounds,self._mapping,self._pointers,self._raw)
        for a,(identity,shape,dtype,strides,base) in zip(arrays,self._identities):
            if (id(a)!=identity or a.shape!=shape or a.dtype.str!=dtype or a.strides!=strides
                    or a.base is not base or a.flags.writeable or not a.flags.c_contiguous):
                raise BatchUnavailable('Owned CW window storage changed')
        if self.batch.library.native_peak_group_sum is not self.function:
            raise BatchUnavailable('CW sum helper changed')

    def render(self, heights):
        self.check()
        n = len(self._ordinals)
        if (type(heights) is not np.ndarray or heights.dtype != np.dtype('float64')
                or heights.shape != (n,) or not heights.flags.c_contiguous
                or self.numeric_bytes+24*n+24*len(self.axis)>self.maximum_bytes):
            raise BatchUnavailable('Bounded original CW preproduct heights required')
        if not np.isfinite(heights).all():
            raise BatchUnavailable('Finite original CW heights required')
        if not self._lock.acquire(blocking=False):
            raise BatchUnavailable('Another CW sum owns this captured window set')
        try:
            # Immutable snapshot avoids a caller changing heights during the C
            # call; multiplication factor*F2 happened before this method.
            h=_owned(heights.tobytes(),np.float64,(n,))
            result=np.zeros(len(self.axis),np.float64)
            code=self.function(n,n,len(result),h,self._bounds,self._mapping,
                self._pointers,len(self._raw),self._raw,result)
            self.check()
            if code:
                raise BatchUnavailable('Original CW sum helper refused input: '+str(code))
            if not np.isfinite(result).all():
                raise ValueError('Original CW sum produced a nonfinite profile')
            self.products += 1
            return result
        finally:
            self._lock.release()
