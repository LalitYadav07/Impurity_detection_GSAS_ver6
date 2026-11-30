"""Bounded exact native-float32 window storage, separate from legacy caches.

The writer consumes each returned native array once. Payload hashing is
streamed; readers map it read-only and preserve native reflection/add order.
This is storage machinery, not source or diffraction-physics admission.
"""
from pathlib import Path
import hashlib,json,os,threading,shutil
import numpy as np

SCHEMA='radar-exact-native-float32-window-store/v1'
MAX_BYTES=3_543_348_019
HASH_CHUNK=2*1024**2
BATCH_OUTPUT_BYTES=256*1024**2

def document(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(v):return hashlib.sha256(document(v)).hexdigest()
def file_hash(path,chunk_bytes=HASH_CHUNK):
    if type(chunk_bytes)is not int or not 1<=chunk_bytes<=8*1024**2:raise ValueError('Bounded hash chunk required')
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        while True:
            b=f.read(chunk_bytes)
            if not b:break
            h.update(b)
    return h.hexdigest()
def ref(p):return dict(path=p.name,bytes=p.stat().st_size,sha256=file_hash(p))
def put(p,v):
    raw=document(v)+b'\n'
    if len(raw)>128*1024:raise ValueError('Bounded cache receipt exceeded')
    with Path(p).open('xb')as f:f.write(raw)
def owned_path(root,name):
    p=Path(name)
    if p.name!=name or name in ('','.','..'):raise ValueError('Simple owned filename required')
    p=root/name
    if p.is_symlink()or not p.is_file():raise ValueError('Regular owned cache file required')
    return p
def layout_arrays(layout,hkl,nx,maximum_bytes):
    rows=np.asarray(layout);hk=np.asarray(hkl)
    if (type(nx)is not int or not 3<=nx<=2_000_000 or type(maximum_bytes)is not int or not 1<=maximum_bytes<=MAX_BYTES
        or np.ma.isMaskedArray(layout)or np.ma.isMaskedArray(hkl)or rows.dtype!=np.int64
        or rows.ndim!=2 or rows.shape[1]!=3 or not 1<=len(rows)<=2_000_000
        or hk.dtype!=np.float64 or hk.ndim!=2 or hk.shape[1]!=3 or not len(rows)<=len(hk)<=2_000_000
        or not np.isfinite(hk).all()):raise ValueError('Bounded complete native layout required')
    if (np.any(rows[:,0]<0)or np.any(rows[:,0]>=len(hk))or np.any(np.diff(rows[:,0])<=0)
        or np.any(rows[:,1]<0)or np.any(rows[:,1]>=rows[:,2])or np.any(rows[:,2]>nx)):
        raise ValueError('Native reflection/window order changed')
    offsets=[0]
    for _,begin,end in rows:offsets.append(offsets[-1]+4*(int(end)-int(begin)))
    # Include four NPY headers, the complete receipt, and small byte bookkeeping.
    total=offsets[-1]+rows.nbytes+hk.nbytes+8*len(rows)+8*len(offsets)+4096
    if total>maximum_bytes:raise ValueError('Exact cache exceeds declared byte cap')
    return rows.copy(),hk.copy(),np.asarray(offsets,np.int64),total

class NativeWindowWriter:
    def __init__(self,directory,*,layout,hkl,nx,binding,owner_check,maximum_bytes=MAX_BYTES):
        if not callable(owner_check)or not isinstance(binding,dict)or not binding:raise ValueError('Explicit source binding and owner check required')
        if len(document(binding))>32*1024:raise ValueError('Bounded source binding required')
        self.rows,self.hkl,self.offsets,self.estimated_bytes=layout_arrays(layout,hkl,nx,maximum_bytes)
        self.binding=json.loads(document(binding));self.binding_sha256=digest(binding);self.owner_check=owner_check
        self.pid=os.getpid();self.thread=threading.get_ident();self.root=Path(directory);self.root.mkdir(exist_ok=False)
        self.nx=nx;self.maximum_bytes=maximum_bytes;self.factors=np.empty(len(self.rows),np.float64)
        self.count=0;self.fd=None;self.failed=False;self.finished=False;self.abort_errors=[];self.payload=self.root/'native-float32.bin'
        self.owner_check();put(self.root/'STARTED.json',dict(schema=SCHEMA,binding=self.binding,native_dtype='<f4',planned_payload_bytes=int(self.offsets[-1]),maximum_bytes=maximum_bytes,maximum_bytes_scope='payload and index arrays; receipts separately bounded128KiB each',complete=False))
    def check(self):
        if self.pid!=os.getpid()or self.thread!=threading.get_ident()or self.failed or self.finished or digest(self.binding)!=self.binding_sha256:
            raise ValueError('Writer ownership/state changed')
    def append(self,index,begin,end,factor,raw):
        self.check()
        try:
            if (self.count>=len(self.rows)or(type(index),type(begin),type(end))!=(int,int,int)
                or [index,begin,end]!=self.rows[self.count].tolist()or type(factor)is not np.float64 or not np.isfinite(factor)
                or not isinstance(raw,np.ndarray)or np.ma.isMaskedArray(raw)or raw.dtype.str!='<f4'
                or raw.shape!=(end-begin,)or not raw.flags.c_contiguous or not np.isfinite(raw).all()):
                raise ValueError('Actual native dtype/order/window differs; no large allocation admitted')
            if self.fd is None:
                if shutil.disk_usage(self.root).free<int(self.offsets[-1])+32*1024**2:raise ValueError('Insufficient disk for bounded cache and receipts')
                self.owner_check();self.fd=os.open(self.payload,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
                os.ftruncate(self.fd,int(self.offsets[-1]))
            view=memoryview(raw).cast('B');offset=int(self.offsets[self.count]);written=0
            while written<len(view):
                n=os.pwrite(self.fd,view[written:],offset+written)
                if n<=0:raise OSError('Incomplete direct native write')
                written+=n
            self.factors[self.count]=factor;self.count+=1
        except BaseException as error:
            self.abort(type(error).__name__+': '+str(error));raise
    def abort(self,reason):
        if self.finished:return
        if self.fd is not None:
            try:os.fsync(self.fd)
            except BaseException as error:self.abort_errors.append('fsync: '+str(error))
            finally:
                try:os.close(self.fd)
                except BaseException as error:self.abort_errors.append('close: '+str(error))
                self.fd=None
        self.failed=True
        if not (self.root/'INCOMPLETE.json').exists():
            try:put(self.root/'INCOMPLETE.json',dict(schema=SCHEMA,complete=False,binding_sha256=self.binding_sha256,completed_windows=self.count,written_bytes=int(self.offsets[self.count]),reason=str(reason)[:512],cleanup_errors=self.abort_errors))
            except BaseException as error:self.abort_errors.append('incomplete receipt: '+str(error))
    def finish(self):
        self.check()
        try:
            if self.count!=len(self.rows)or self.fd is None:raise ValueError('Incomplete native capture cannot publish')
            self.owner_check();os.fsync(self.fd);os.close(self.fd);self.fd=None
            for name,array in [('windows',self.rows),('hkl',self.hkl),('factors',self.factors),('offsets',self.offsets)]:
                with (self.root/(name+'.npy')).open('xb')as f:np.save(f,array,allow_pickle=False)
            files={name:ref(self.root/name)for name in ['native-float32.bin','windows.npy','hkl.npy','factors.npy','offsets.npy']}
            total=sum(v['bytes']for v in files.values())
            complete=dict(schema=SCHEMA,complete=True,binding=self.binding,binding_sha256=self.binding_sha256,native_dtype='<f4',nx=self.nx,reflection_count=len(self.hkl),window_count=len(self.rows),payload_bytes=int(self.offsets[-1]),total_file_bytes=total,maximum_bytes=self.maximum_bytes,maximum_bytes_scope='payload and index arrays; receipts separately bounded128KiB each',files=files)
            if total+len(document(complete))+1>self.maximum_bytes:raise ValueError('Published cache exceeds exact byte cap')
            self.owner_check();put(self.root/'COMPLETE.json',complete)
            for name in files:os.chmod(self.root/name,0o400)
            os.chmod(self.root/'COMPLETE.json',0o400);self.finished=True
            return dict(complete=ref(self.root/'COMPLETE.json'),payload_bytes=complete['payload_bytes'],total_file_bytes=total)
        except BaseException as error:self.abort(type(error).__name__+': '+str(error));raise
    def __enter__(self):return self
    def __exit__(self,*error):
        if not self.finished:self.abort('scope exited without complete capture')

class NativeWindowReader:
    def __init__(self,directory,*,expected_complete_sha256,binding,owner_check):
        self.root=Path(directory);self.owner_check=owner_check;self.pid=os.getpid();self.thread=threading.get_ident();self.closed=False
        if not callable(owner_check):raise ValueError('Original source/owner callback required')
        p=owned_path(self.root,'COMPLETE.json')
        if p.stat().st_size>64*1024 or file_hash(p)!=expected_complete_sha256:raise ValueError('Bound complete receipt changed')
        self.record=json.loads(p.read_bytes())
        r=self.record
        if (r['schema']!=SCHEMA or r['complete']is not True or r['native_dtype']!='<f4'
            or r['binding']!=binding or r['binding_sha256']!=digest(binding)
            or type(r['maximum_bytes'])is not int or not 1<=r['maximum_bytes']<=MAX_BYTES
            or set(r['files'])!={'native-float32.bin','windows.npy','hkl.npy','factors.npy','offsets.npy'}):raise ValueError('Exact source/cache contract differs')
        self.expected=expected_complete_sha256;self.record_sha=digest(r);self.maps=[]
        self.check()
        try:
            self.rows=np.load(owned_path(self.root,'windows.npy'),mmap_mode='r',allow_pickle=False);self.maps.append(self.rows)
            self.hkl=np.load(owned_path(self.root,'hkl.npy'),mmap_mode='r',allow_pickle=False);self.maps.append(self.hkl)
            self.factors=np.load(owned_path(self.root,'factors.npy'),mmap_mode='r',allow_pickle=False);self.maps.append(self.factors)
            self.offsets=np.load(owned_path(self.root,'offsets.npy'),mmap_mode='r',allow_pickle=False);self.maps.append(self.offsets)
            _,_,expected_offsets,_=layout_arrays(self.rows,self.hkl,r['nx'],r['maximum_bytes'])
            if (self.factors.dtype!=np.float64 or self.factors.shape!=(len(self.rows),)or not np.isfinite(self.factors).all()
                or self.offsets.dtype!=np.int64 or not np.array_equal(self.offsets,expected_offsets)
                or int(self.offsets[-1])!=r['payload_bytes']or len(self.rows)!=r['window_count']or len(self.hkl)!=r['reflection_count']):
                raise ValueError('Cache layout/offsets/counts changed')
            self.payload=np.memmap(owned_path(self.root,'native-float32.bin'),mode='r',dtype=np.uint8);self.maps.append(self.payload)
        except BaseException:self.close();raise
    def check(self):
        if self.closed or self.pid!=os.getpid()or self.thread!=threading.get_ident()or digest(self.record)!=self.record_sha:raise ValueError('Reader owner/state changed')
        self.owner_check()
        if file_hash(owned_path(self.root,'COMPLETE.json'))!=self.expected:raise ValueError('Complete receipt changed')
        total=0
        for name,r in self.record['files'].items():
            p=owned_path(self.root,name)
            if r['path']!=name or p.stat().st_size!=r['bytes']or file_hash(p)!=r['sha256']:raise ValueError('Immutable native payload changed')
            total+=r['bytes']
        if total!=self.record['total_file_bytes']or total>self.record['maximum_bytes']:raise ValueError('Cache byte total changed')
    def signal(self,f2,hkl,*,binding):
        self.check();f2=np.asarray(f2)
        if (binding!=self.record['binding']or f2.dtype!=np.float64 or f2.shape!=(self.record['reflection_count'],)
            or not np.isfinite(f2).all()or np.any(f2<0)or not np.array_equal(hkl,self.hkl)):
            raise ValueError('Source binding/native F2/HKL order differs')
        result=np.zeros(self.record['nx'],np.float64)
        for n,(index,begin,end)in enumerate(self.rows):
            raw=self.payload[int(self.offsets[n]):int(self.offsets[n+1])].view('<f4')
            # Pin the captured NumPy-2 float64 multiplication semantics.
            # NumPy-1 value-based scalar promotion can otherwise round this
            # product to float32, unlike the batched array operation below.
            result[begin:end]+=np.multiply(self.factors[n]*f2[index],raw,dtype=np.float64)
        self.check();return result
    def signals(self,f2,hkl,*,binding):
        """Assemble up to32 states with one pair of complete integrity scans.

        Reflections retain their original addition order in every state. The
        two native multiplications remain separate float64 operations; only
        independent states are broadcast. A native peak array is read once per
        reflection, with no full dense reflection-by-pattern allocation.
        """
        self.check()
        if (np.ma.isMaskedArray(f2)or np.ma.isMaskedArray(hkl)
            or not isinstance(f2,np.ndarray)or f2.dtype!=np.float64 or f2.ndim!=2
            or not 1<=len(f2)<=32 or f2.shape[1]!=self.record['reflection_count']
            or not np.isfinite(f2).all()or np.any(f2<0)
            or binding!=self.record['binding']or not np.array_equal(hkl,self.hkl)):
            raise ValueError('Bounded source-bound native F2 batch and HKL required')
        shape=(len(f2),self.record['nx'])
        if shape[0]*shape[1]*8>BATCH_OUTPUT_BYTES:
            raise ValueError('Batched response output byte cap exceeded')
        result=np.zeros(shape,np.float64)
        for n,(index,begin,end)in enumerate(self.rows):
            raw=self.payload[int(self.offsets[n]):int(self.offsets[n+1])].view('<f4')
            coefficients=self.factors[n]*f2[:,index]
            result[:,begin:end]+=np.multiply(coefficients[:,None],raw[None,:],dtype=np.float64)
        if not np.isfinite(result).all():raise ValueError('Nonfinite batched response')
        self.check();return result
    def close(self):
        for value in getattr(self,'maps',[]):
            if getattr(value,'_mmap',None)is not None:value._mmap.close()
        self.maps=[];self.closed=True
    def __enter__(self):return self
    def __exit__(self,*error):self.close()
