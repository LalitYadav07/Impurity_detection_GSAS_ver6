"""Three bounded NPY payloads with durable per-batch commit receipts.

Only complete receipts admit rows. A pending write can be inspected, never
silently promoted. Later continuation needs a separately authorized owner;
this module never recomputes a row or rewrites an old owner's files.
"""
from pathlib import Path
import hashlib,io,json,os,shutil,threading
import numpy as np

SCHEMA='radar-pre-global-row-store/v1'
SPECS={'pooled':('<f4',(64,256)),'support':('|b1',(256,)),'amplitude':('<f4',(3,))}
MAX_BYTES=4*1024**3


def blob(value):return(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def digest(value):return hashlib.sha256(blob(value)).hexdigest()
def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        for b in iter(lambda:f.read(2*1024**2),b''):h.update(b)
    return h.hexdigest()

def atomic(path,value,*,replace=False):
    path=Path(path);temporary=path.with_name('.'+path.name+'.'+str(os.getpid())+'.tmp')
    if path.exists()and not replace:raise ValueError('Committed receipt cannot be overwritten')
    with temporary.open('xb')as f:f.write(blob(value));f.flush();os.fsync(f.fileno())
    os.replace(temporary,path)
    fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

def stage_return(path,arrays):
    """Durably retain one returned batch before its ancillary checks/commit."""
    path=Path(path);temporary=path.with_name('.'+path.name+'.tmp')
    with temporary.open('wb')as f:
        np.savez(f,**arrays);f.flush();os.fsync(f.fileno())
    os.replace(temporary,path)
    fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

def header(dtype,shape):
    stream=io.BytesIO();np.lib.format.write_array_header_1_0(stream,dict(descr=np.lib.format.dtype_to_descr(np.dtype(dtype)),fortran_order=False,shape=shape));return stream.getvalue()

def layouts(rows):
    if type(rows)is not int or not 1<=rows<=50000:raise ValueError('Bounded positive row count required')
    result={}
    for name,(dtype,tail)in SPECS.items():
        shape=(rows,)+tail;head=header(dtype,shape);row_bytes=int(np.prod(tail))*np.dtype(dtype).itemsize
        result[name]=dict(filename=name+'.npy',dtype=dtype,shape=list(shape),offset=len(head),row_bytes=row_bytes,bytes=len(head)+rows*row_bytes,header_sha256=hashlib.sha256(head).hexdigest())
    return result

def verify_layout(root,spec):
    p=Path(root)/spec['filename']
    if p.is_symlink()or not p.is_file()or p.stat().st_size!=spec['bytes']:raise ValueError('Payload size/path differs')
    with p.open('rb')as f:
        raw=f.read(spec['offset']);f.seek(0);version=np.lib.format.read_magic(f)
        if version!=(1,0):raise ValueError('Exact NPY version required')
        shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
    if (shape!=tuple(spec['shape'])or fortran or dtype.str!=spec['dtype']or hashlib.sha256(raw).hexdigest()!=spec['header_sha256']):raise ValueError('Payload header differs')
    return p

def read_rows(root,layout,start,stop):
    if type(start)is not int or type(stop)is not int or not 0<=start<stop<=layout['pooled']['shape'][0]or stop-start>32:raise ValueError('Bounded row range required')
    result={}
    for name,spec in layout.items():
        p=verify_layout(root,spec);count=(stop-start)*spec['row_bytes'];offset=spec['offset']+start*spec['row_bytes']
        with p.open('rb')as f:f.seek(offset);raw=f.read(count)
        if len(raw)!=count:raise ValueError('Incomplete committed payload')
        result[name]=np.frombuffer(raw,dtype=spec['dtype']).reshape((stop-start,)+tuple(spec['shape'][1:])).copy()
    return result

def inspect(root,binding):
    root=Path(root);start=json.loads((root/'STARTED.json').read_bytes())
    if start['schema']!=SCHEMA or start['binding']!=binding or start['binding_sha256']!=digest(binding):raise ValueError('Store source binding differs')
    layout=layouts(start['rows'])
    if layout!=start['layout']:raise ValueError('Store layout differs')
    for spec in layout.values():verify_layout(root,spec)
    stop=0;records=[]
    for i,p in enumerate(sorted(root.glob('batch-*.json'))):
        record=json.loads(p.read_bytes())
        if p.name!=f'batch-{i:06d}.json'or record['batch']!=i or record['start']!=stop or record['binding_sha256']!=digest(binding):raise ValueError('Committed batch order/binding differs')
        arrays=read_rows(root,layout,record['start'],record['stop'])
        if {k:hashlib.sha256(v.tobytes()).hexdigest()for k,v in arrays.items()}!=record['payload_sha256']:raise ValueError('Committed row bytes changed')
        stop=record['stop'];records.append(record)
    pending=None
    if(root/'PENDING.json').exists():
        q=json.loads((root/'PENDING.json').read_bytes())
        if q['binding_sha256']!=digest(binding):raise ValueError('Pending source binding differs')
        if q['start']==stop:
            arrays=read_rows(root,layout,q['start'],q['stop'])
            pending=dict(start=q['start'],stop=q['stop'],payload_matches={k:hashlib.sha256(v.tobytes()).hexdigest()for k,v in arrays.items()}==q['payload_sha256'],admitted=False)
        elif not records or q!=records[-1]:raise ValueError('Unexpected pending range')
    complete=(root/'COMPLETE.json').exists()
    if complete:
        record=json.loads((root/'COMPLETE.json').read_bytes())
        if (record['schema']!=SCHEMA or record['complete']is not True or record['rows']!=start['rows']
                or record['binding']!=binding or record['layout']!=layout or stop!=start['rows']
                or record['batches']!=len(records) or pending is not None):
            raise ValueError('Complete store metadata differs')
        for name,spec in layout.items():
            if record['files'][name]!=dict(path=spec['filename'],bytes=spec['bytes'],sha256=file_hash(root/spec['filename'])):
                raise ValueError('Complete payload digest differs')
    return dict(rows=start['rows'],committed_rows=stop,committed_batches=len(records),layout=layout,pending=pending,complete=complete)

class RowStore:
    def __init__(self,root,rows,binding,owner_check,maximum_bytes=MAX_BYTES):
        if not callable(owner_check)or not isinstance(binding,dict)or not binding:raise ValueError('Source binding and owner check required')
        self.layout=layouts(rows)
        if type(maximum_bytes)is not int or not 1<=maximum_bytes<=MAX_BYTES or sum(x['bytes']for x in self.layout.values())+32*1024**2>maximum_bytes:raise ValueError('Declared complete-store byte cap exceeded')
        self.root=Path(root);self.root.mkdir(exist_ok=False);self.binding=json.loads(blob(binding));self.binding_sha=digest(binding);self.rows=rows;self.stop=0;self.batch=0;self.finished=False;self.fds={};self.pid=os.getpid();self.thread=threading.get_ident();self.owner_check=owner_check
        try:
            owner_check()
            required=sum(x['bytes']for x in self.layout.values())+32*1024**2
            available=shutil.disk_usage(self.root).free
            if available<required:raise ValueError('Insufficient free space')
            atomic(self.root/'STARTED.json',dict(schema=SCHEMA,rows=rows,binding=self.binding,binding_sha256=self.binding_sha,layout=self.layout,required_workspace_bytes=required,free_bytes_at_start=available))
            for name,spec in self.layout.items():
                p=self.root/spec['filename'];head=header(spec['dtype'],tuple(spec['shape']))
                with p.open('xb')as f:f.write(head);f.truncate(spec['bytes']);f.flush();os.fsync(f.fileno())
                self.fds[name]=os.open(p,os.O_RDWR)
        except BaseException:
            self.close(suppress=True)
            raise
    def check(self):
        if self.finished or self.pid!=os.getpid()or self.thread!=threading.get_ident()or digest(self.binding)!=self.binding_sha:raise ValueError('Live writer owner/state changed')
        self.owner_check()
    def append(self,start,arrays):
        self.check()
        if type(start)is not int or start!=self.stop or set(arrays)!=set(SPECS):raise ValueError('Exact next row and three arrays required')
        count=len(arrays['pooled']);stop=start+count
        if not 1<=count<=32 or stop>self.rows:raise ValueError('Bounded complete batch required')
        for name,(dtype,tail)in SPECS.items():
            a=arrays[name]
            if not isinstance(a,np.ndarray)or a.dtype.str!=dtype or a.shape!=(count,)+tail or not a.flags.c_contiguous or not np.isfinite(a).all():raise ValueError('Exact finite contiguous storage array required')
        if not arrays['support'].any(1).all()or np.any(arrays['pooled'][~np.broadcast_to(arrays['support'][:,None,:],arrays['pooled'].shape)]):raise ValueError('Unsupported token payload must be zero')
        record=dict(batch=self.batch,start=start,stop=stop,binding_sha256=self.binding_sha,payload_sha256={k:hashlib.sha256(v.tobytes()).hexdigest()for k,v in arrays.items()})
        atomic(self.root/'PENDING.json',record,replace=True)
        for name,a in arrays.items():
            raw=memoryview(a).cast('B');offset=self.layout[name]['offset']+start*self.layout[name]['row_bytes'];written=0
            while written<len(raw):
                n=os.pwrite(self.fds[name],raw[written:],offset+written)
                if n<=0:raise OSError('Incomplete row write')
                written+=n
            os.fsync(self.fds[name])
        restored=read_rows(self.root,self.layout,start,stop)
        if {k:hashlib.sha256(v.tobytes()).hexdigest()for k,v in restored.items()}!=record['payload_sha256']:raise ValueError('Immediate payload readback differs')
        atomic(self.root/f'batch-{self.batch:06d}.json',record)
        self.stop=stop;self.batch+=1
        atomic(self.root/'PROGRESS.json',dict(committed_rows=self.stop,committed_batches=self.batch,complete=False),replace=True)
        return record
    def copy_committed_prefix(self,source):
        """Copy proved committed rows only; caller must admit the old owner."""
        self.check()
        if self.stop!=0:raise ValueError('Prefix copy requires a fresh destination')
        source=Path(source)
        if source.resolve()==self.root.resolve():raise ValueError('Old owner must remain separate')
        proof=inspect(source,self.binding)
        atomic(self.root/'COPIED-PREFIX.json',dict(source=str(source),source_started_sha256=file_hash(source/'STARTED.json'),
            committed_rows=proof['committed_rows'],committed_batches=proof['committed_batches'],pending_not_copied=proof['pending']))
        for i in range(proof['committed_batches']):
            record=json.loads((source/f'batch-{i:06d}.json').read_bytes())
            self.append(record['start'],read_rows(source,proof['layout'],record['start'],record['stop']))
        return proof['committed_rows']
    def finish(self):
        self.check()
        if self.stop!=self.rows:raise ValueError('Incomplete store cannot complete')
        self.close()
        proof=inspect(self.root,self.binding)
        if proof['committed_rows']!=self.rows or proof['pending']is not None:raise ValueError('Complete receipt sequence required')
        files={name:dict(path=spec['filename'],bytes=spec['bytes'],sha256=file_hash(self.root/spec['filename']))for name,spec in self.layout.items()}
        self.owner_check();record=dict(schema=SCHEMA,complete=True,rows=self.rows,binding=self.binding,binding_sha256=self.binding_sha,layout=self.layout,files=files,batches=self.batch)
        atomic(self.root/'COMPLETE.json',record);self.finished=True;return record
    def close(self,*,suppress=False):
        error=None
        for fd in tuple(self.fds.values()):
            try:os.fsync(fd)
            except OSError as e:error=error or e
            finally:
                try:os.close(fd)
                except OSError as e:error=error or e
        self.fds={}
        if error is not None and not suppress:raise error
    def __enter__(self):return self
    def __exit__(self,kind,error,tb):
        self.close(suppress=error is not None)
        if not self.finished:
            try:atomic(self.root/'INCOMPLETE.json',dict(complete=False,committed_rows=self.stop,committed_batches=self.batch,reason=str(error)[:500]if error else'scope exited without finish'))
            except OSError:
                if error is None:raise
