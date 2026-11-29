import json,os
import numpy as np
import pytest
from benchmarks.structural_campaign import hierarchical_token_store as S

BINDING={'source':'synthetic-only','rows':4}

def arrays(n=2,value=1):
    return dict(pooled=np.full((n,64,256),value,np.float32),support=np.ones((n,256),bool),amplitude=np.full((n,3),.5,np.float32))

def create(path):return S.RowStore(path,4,BINDING,lambda:None,maximum_bytes=40*1024**2)

def test_complete_roundtrip(tmp_path):
    with create(tmp_path/'store')as w:
        w.append(0,arrays());w.append(2,arrays(value=2));record=w.finish()
    proof=S.inspect(tmp_path/'store',BINDING)
    assert proof['complete']and proof['committed_rows']==4
    saved=np.load(tmp_path/'store/pooled.npy',allow_pickle=False)
    assert saved.dtype==np.float32 and saved.shape==(4,64,256)
    assert np.array_equal(saved[:2],arrays()['pooled'])and np.array_equal(saved[2:],arrays(value=2)['pooled'])

def test_partial_can_copy_committed_prefix_without_recompute(tmp_path):
    with create(tmp_path/'old')as w:w.append(0,arrays())
    with create(tmp_path/'new')as w:
        assert w.copy_committed_prefix(tmp_path/'old')==2
        w.append(2,arrays(value=3));w.finish()
    assert S.inspect(tmp_path/'old',BINDING)['committed_rows']==2
    assert S.inspect(tmp_path/'new',BINDING)['complete']
    assert json.loads((tmp_path/'new/COPIED-PREFIX.json').read_text())['pending_not_copied']is None

@pytest.mark.parametrize('damage',['dtype','shape','order','nonfinite','unsupported'])
def test_bad_append_rejected(tmp_path,damage):
    with create(tmp_path/'store')as w:
        a=arrays();start=0
        if damage=='dtype':a['pooled']=a['pooled'].astype(np.float64)
        if damage=='shape':a['amplitude']=np.zeros((2,4),np.float32)
        if damage=='order':start=1
        if damage=='nonfinite':a['pooled'][0,0,0]=np.nan
        if damage=='unsupported':a['support'][:,0]=False
        with pytest.raises(ValueError):w.append(start,a)
        assert w.stop==0

def test_committed_tamper_rejected(tmp_path):
    with create(tmp_path/'store')as w:w.append(0,arrays())
    spec=S.layouts(4)['pooled']
    with(tmp_path/'store/pooled.npy').open('r+b')as f:f.seek(spec['offset']);f.write(b'xxxx')
    with pytest.raises(ValueError,match='changed'):S.inspect(tmp_path/'store',BINDING)

def test_missing_commit_not_inferred_from_full_payload(tmp_path):
    with create(tmp_path/'store')as w:w.append(0,arrays())
    (tmp_path/'store/batch-000000.json').unlink()
    proof=S.inspect(tmp_path/'store',BINDING)
    assert proof['committed_rows']==0 and proof['pending']['payload_matches']and not proof['pending']['admitted']

def test_binding_tamper_rejected(tmp_path):
    with create(tmp_path/'store')as w:w.append(0,arrays())
    with pytest.raises(ValueError,match='binding'):S.inspect(tmp_path/'store',{'source':'changed'})

def test_incomplete_finish_rejected(tmp_path):
    with create(tmp_path/'store')as w:
        w.append(0,arrays())
        with pytest.raises(ValueError):w.finish()

def test_size_cap_before_allocation(tmp_path):
    with pytest.raises(ValueError,match='cap'):S.RowStore(tmp_path/'bad',4,BINDING,lambda:None,maximum_bytes=1)
    assert not(tmp_path/'bad').exists()

def test_owner_changed_rejected(tmp_path,monkeypatch):
    with create(tmp_path/'store')as w:
        monkeypatch.setattr(S.os,'getpid',lambda:w.pid+1)
        with pytest.raises(ValueError,match='owner'):w.append(0,arrays())

def test_complete_metadata_tamper_rejected(tmp_path):
    with create(tmp_path/'store')as w:w.append(0,arrays());w.append(2,arrays());w.finish()
    p=tmp_path/'store/COMPLETE.json';x=json.loads(p.read_text());x['rows']=3;p.write_text(json.dumps(x))
    with pytest.raises(ValueError,match='metadata'):S.inspect(tmp_path/'store',BINDING)

def test_staged_return_survives_failed_validation(tmp_path):
    a=arrays();a['pooled'][0,0,0]=np.nan
    S.stage_return(tmp_path/'RETURN.npz',a)
    with create(tmp_path/'store')as w:
        with pytest.raises(ValueError):w.append(0,a)
    with np.load(tmp_path/'RETURN.npz',allow_pickle=False)as z:
        assert np.array_equal(z['pooled'],a['pooled'],equal_nan=True)

def test_failure_before_commit_retains_pending_not_admitted(tmp_path,monkeypatch):
    with create(tmp_path/'store')as w:
        real=S.atomic
        def fault(path,value,**kw):
            if path.name=='batch-000000.json':raise OSError('synthetic receipt failure')
            return real(path,value,**kw)
        monkeypatch.setattr(S,'atomic',fault)
        with pytest.raises(OSError):w.append(0,arrays())
    proof=S.inspect(tmp_path/'store',BINDING)
    assert proof['committed_rows']==0 and proof['pending']['payload_matches']

def test_small_complete_pilot_can_copy_to_larger_rowset(tmp_path):
    with S.RowStore(tmp_path/'pilot',2,BINDING,lambda:None,40*1024**2)as w:w.append(0,arrays());w.finish()
    with create(tmp_path/'full')as w:
        assert w.copy_committed_prefix(tmp_path/'pilot')==2
        w.append(2,arrays());w.finish()
    assert S.inspect(tmp_path/'pilot',BINDING)['complete']

def test_close_failure_does_not_hide_original_error(tmp_path,monkeypatch):
    w=create(tmp_path/'store');real=S.os.fsync
    with pytest.raises(RuntimeError,match='original'):
        with w:
            def bad(fd):
                if fd in w.fds.values():raise OSError('synthetic fsync')
                return real(fd)
            monkeypatch.setattr(S.os,'fsync',bad)
            raise RuntimeError('original')
    assert not w.fds
