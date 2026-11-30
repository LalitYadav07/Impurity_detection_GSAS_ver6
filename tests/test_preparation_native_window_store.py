import hashlib,json,os,tracemalloc
from pathlib import Path
import numpy as np
import pytest
from gpx_recipe.preparation import native_window_store as s

BINDING={'source_owner':'kept-original','canonical_context':'exact-A-grid-and-support'}
def values():
    layout=np.array([[0,0,4],[2,2,7],[3,1,3]],np.int64);hkl=np.arange(12,dtype=float).reshape(4,3)
    raw=[np.array([.2,-.01,.8,.2],np.float32),np.array([.6,.2,.4,.8,.1],np.float32),np.array([.3,.7],np.float32)]
    factors=[np.float64(.25),np.float64(2.),np.float64(-.5)]
    return layout,hkl,raw,factors
def create(path):
    layout,hkl,raw,factors=values()
    with s.NativeWindowWriter(path,layout=layout,hkl=hkl,nx=8,binding=BINDING,owner_check=lambda:None,maximum_bytes=16384)as w:
        for row,kernel,factor in zip(layout,raw,factors):w.append(*map(int,row),factor,kernel)
        receipt=w.finish()
    return receipt,layout,hkl,raw,factors

def test_native_order_and_types_are_bitwise_explicit_float64_arithmetic(tmp_path):
    receipt,layout,hkl,raw,factors=create(tmp_path/'cache');f2=np.array([2.,.1,7.,4.])
    expected=np.zeros(8)
    for (i,b,e),f,k in zip(layout,factors,raw):expected[b:e]+=np.multiply(f*f2[i],k,dtype=np.float64)
    with s.NativeWindowReader(tmp_path/'cache',expected_complete_sha256=receipt['complete']['sha256'],binding=BINDING,owner_check=lambda:None)as r:
        actual=r.signal(f2,hkl,binding=BINDING)
        assert actual.dtype==np.float64 and actual.tobytes()==expected.tobytes()
        assert not r.payload.flags.writeable

def test_wrong_dtype_aborts_before_large_file_allocation(tmp_path):
    layout,hkl,raw,factors=values();w=s.NativeWindowWriter(tmp_path/'cache',layout=layout,hkl=hkl,nx=8,binding=BINDING,owner_check=lambda:None,maximum_bytes=16384)
    with pytest.raises(ValueError,match='dtype'):w.append(0,0,4,factors[0],raw[0].astype(np.float64))
    assert not w.payload.exists()and not(w.root/'COMPLETE.json').exists()
    assert json.loads((w.root/'INCOMPLETE.json').read_text())['written_bytes']==0

@pytest.mark.parametrize('change',['index','begin','end','factor','noncontiguous','masked'])
def test_changed_native_window_is_not_accepted(tmp_path,change):
    layout,hkl,raw,factors=values();args=[0,0,4,factors[0],raw[0]]
    if change=='index':args[0]=1
    if change=='begin':args[1]=1
    if change=='end':args[2]=5
    if change=='factor':args[3]=float(args[3])
    if change=='noncontiguous':args[4]=np.arange(8,dtype=np.float32)[::2]
    if change=='masked':args[4]=np.ma.array(args[4])
    with s.NativeWindowWriter(tmp_path/'cache',layout=layout,hkl=hkl,nx=8,binding=BINDING,owner_check=lambda:None,maximum_bytes=16384)as w:
        with pytest.raises(ValueError):w.append(*args)
    assert not(w.root/'COMPLETE.json').exists()

def test_incomplete_prefix_kept_and_cannot_be_loaded(tmp_path):
    layout,hkl,raw,factors=values()
    with s.NativeWindowWriter(tmp_path/'cache',layout=layout,hkl=hkl,nx=8,binding=BINDING,owner_check=lambda:None,maximum_bytes=16384)as w:
        w.append(0,0,4,factors[0],raw[0])
        with pytest.raises(ValueError,match='Incomplete'):w.finish()
    assert (w.root/'native-float32.bin').exists()
    assert json.loads((w.root/'INCOMPLETE.json').read_text())['completed_windows']==1
    assert not(w.root/'COMPLETE.json').exists()

def test_cap_rejects_before_creating_directory(tmp_path):
    layout,hkl,_,_=values()
    with pytest.raises(ValueError,match='byte cap'):
        s.NativeWindowWriter(tmp_path/'cache',layout=layout,hkl=hkl,nx=8,binding=BINDING,owner_check=lambda:None,maximum_bytes=1024)
    assert not(tmp_path/'cache').exists()

def test_payload_binding_hkl_and_owner_checks(tmp_path):
    receipt,_,hkl,_,_=create(tmp_path/'cache');closed=[False]
    def owner():
        if closed[0]:raise ValueError('owner changed')
    with pytest.raises(ValueError,match='contract'):
        s.NativeWindowReader(tmp_path/'cache',expected_complete_sha256=receipt['complete']['sha256'],binding={},owner_check=owner)
    with s.NativeWindowReader(tmp_path/'cache',expected_complete_sha256=receipt['complete']['sha256'],binding=BINDING,owner_check=owner)as r:
        with pytest.raises(ValueError,match='binding'):r.signal(np.ones(4),hkl,binding={})
        with pytest.raises(ValueError,match='HKL'):r.signal(np.ones(4),hkl[::-1],binding=BINDING)
        closed[0]=True
        with pytest.raises(ValueError,match='owner'):r.signal(np.ones(4),hkl,binding=BINDING)

def test_mutated_payload_is_rejected(tmp_path):
    receipt,_,_,_,_=create(tmp_path/'cache');p=tmp_path/'cache/native-float32.bin';os.chmod(p,0o600)
    with p.open('r+b')as f:f.write(b'wrong')
    with pytest.raises(ValueError,match='payload'):
        s.NativeWindowReader(tmp_path/'cache',expected_complete_sha256=receipt['complete']['sha256'],binding=BINDING,owner_check=lambda:None)

def test_offset_mutation_rejected_even_with_resealed_metadata(tmp_path):
    receipt,_,_,_,_=create(tmp_path/'cache');root=tmp_path/'cache';p=root/'offsets.npy';os.chmod(p,0o600)
    offsets=np.load(p);offsets[1]+=4;np.save(p,offsets)
    complete=root/'COMPLETE.json';os.chmod(complete,0o600);d=json.loads(complete.read_bytes());d['files'][p.name]=s.ref(p);complete.write_bytes(s.document(d)+b'\n')
    with pytest.raises(ValueError,match='offsets'):
        s.NativeWindowReader(root,expected_complete_sha256=s.file_hash(complete),binding=BINDING,owner_check=lambda:None)

def test_no_full_payload_copy_and_memmap_lifecycle(tmp_path,monkeypatch):
    class NoCopy(np.ndarray):
        def tobytes(self,*args,**kwargs):raise AssertionError('full native copy')
    raw=np.ones(1_000_000,np.float32).view(NoCopy);layout=np.array([[0,0,len(raw)]],np.int64);hkl=np.zeros((1,3))
    w=s.NativeWindowWriter(tmp_path/'cache',layout=layout,hkl=hkl,nx=len(raw),binding=BINDING,owner_check=lambda:None,maximum_bytes=8*1024**2)
    tracemalloc.start();w.append(0,0,len(raw),np.float64(1),raw);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    assert peak<2*1024**2  # finite-check boolean scratch allowed, no second4MB kernel.
    receipt=w.finish();original=Path.read_bytes
    def guarded(p):
        if p.name=='native-float32.bin':raise AssertionError('unbounded payload read')
        return original(p)
    monkeypatch.setattr(Path,'read_bytes',guarded)
    r=s.NativeWindowReader(w.root,expected_complete_sha256=receipt['complete']['sha256'],binding=BINDING,owner_check=lambda:None)
    maps=[v._mmap for v in r.maps];r.close();assert all(m.closed for m in maps)
    with pytest.raises(ValueError,match='state'):r.check()

def test_hash_chunks_and_symlink_rejection(tmp_path):
    p=tmp_path/'data';p.write_bytes(b'abcdef'*200)
    assert s.file_hash(p,7)==hashlib.sha256(p.read_bytes()).hexdigest()
    (tmp_path/'link').symlink_to(p)
    with pytest.raises(ValueError,match='Regular'):s.owned_path(tmp_path,'link')

def test_abort_fsync_failure_closes_descriptor_and_keeps_original_error(tmp_path,monkeypatch):
    layout,hkl,raw,factors=values();w=s.NativeWindowWriter(tmp_path/'cache',layout=layout,hkl=hkl,nx=8,binding=BINDING,owner_check=lambda:None,maximum_bytes=16384)
    w.append(0,0,4,factors[0],raw[0]);fd=w.fd
    def fail(fd):raise OSError('disk sync failed')
    monkeypatch.setattr(os,'fsync',fail)
    with pytest.raises(ValueError,match='dtype'):w.append(2,2,7,factors[1],raw[1].astype(np.float64))
    assert w.fd is None and w.failed and w.abort_errors
    with pytest.raises(OSError):os.fstat(fd)

def test_batched_signals_are_bitwise_single_native_order(tmp_path):
    receipt,_,hkl,_,_=create(tmp_path/'cache')
    rng=np.random.default_rng(20261129)
    f2=np.exp2(rng.uniform(-950,900,size=(32,4)))
    f2[0]=0.;f2[1]=[2.,.1,7.,4.]
    f2[2]=[np.nextafter(0.,1.),1.,np.finfo(float).tiny,0.]
    before=f2.tobytes()
    with s.NativeWindowReader(tmp_path/'cache',expected_complete_sha256=receipt['complete']['sha256'],binding=BINDING,owner_check=lambda:None)as r:
        expected=np.stack([r.signal(row,hkl,binding=BINDING)for row in f2])
        actual=r.signals(f2,hkl,binding=BINDING)
        assert actual.dtype==np.float64 and actual.shape==(32,8)
        assert actual.tobytes()==expected.tobytes()
        assert f2.tobytes()==before
        one=r.signals(f2[1:2],hkl,binding=BINDING)
        assert one[0].tobytes()==expected[1].tobytes()

def test_batch_scans_complete_cache_before_and_after_once(tmp_path):
    receipt,_,hkl,_,_=create(tmp_path/'cache');calls=[]
    with s.NativeWindowReader(tmp_path/'cache',expected_complete_sha256=receipt['complete']['sha256'],binding=BINDING,owner_check=lambda:calls.append(1))as r:
        calls.clear();r.signals(np.ones((32,4)),hkl,binding=BINDING)
        assert len(calls)==2

@pytest.mark.parametrize('change',['dtype','rank','empty','too_many','negative','nan','masked','masked_hkl','hkl','binding','output_cap'])
def test_batch_rejects_unqualified_inputs(tmp_path,monkeypatch,change):
    receipt,_,hkl,_,_=create(tmp_path/'cache');f2=np.ones((2,4));binding=BINDING
    if change=='dtype':f2=f2.astype(np.float32)
    elif change=='rank':f2=f2[0]
    elif change=='empty':f2=np.ones((0,4))
    elif change=='too_many':f2=np.ones((33,4))
    elif change=='negative':f2[0,0]=-1
    elif change=='nan':f2[0,0]=np.nan
    elif change=='masked':f2=np.ma.array(f2)
    elif change=='masked_hkl':hkl=np.ma.array(hkl)
    elif change=='hkl':hkl=hkl[::-1]
    elif change=='binding':binding={}
    else:monkeypatch.setattr(s,'BATCH_OUTPUT_BYTES',127)
    with s.NativeWindowReader(tmp_path/'cache',expected_complete_sha256=receipt['complete']['sha256'],binding=BINDING,owner_check=lambda:None)as r:
        with pytest.raises(ValueError):r.signals(f2,hkl,binding=binding)

def test_batch_detects_source_change_before_return(tmp_path):
    receipt,_,hkl,_,_=create(tmp_path/'cache');calls=[];armed=[False]
    def owner():
        if armed[0]:
            calls.append(1)
            if len(calls)==2:raise ValueError('source changed after assembly')
    with s.NativeWindowReader(tmp_path/'cache',expected_complete_sha256=receipt['complete']['sha256'],binding=BINDING,owner_check=owner)as r:
        armed[0]=True
        with pytest.raises(ValueError,match='source changed'):r.signals(np.ones((2,4)),hkl,binding=BINDING)
