from concurrent.futures import ThreadPoolExecutor
import threading
import numpy as np
import pytest
from gpx_recipe.preparation import p1_batched_structure_factors as m
from test_preparation_p1_batched_structure_factors import fixture


def larger():
    data,x=fixture()
    for key in ('hkl','dspacing','form_factors'):
        data[key]=np.concatenate([data[key]]*17,axis=0)
    return m.prepare(**data),x


@pytest.mark.parametrize('workers',[2,4])
@pytest.mark.parametrize('chunk_size',[1,7,1024])
def test_parallel_f2_and_phase_bitwise_match_serial(workers,chunk_size):
    context,x=larger();before=x.tobytes()
    serial=m.evaluate(context,x,chunk_size=chunk_size)
    parallel=m.evaluate(context,x,chunk_size=chunk_size,workers=workers)
    for key in ('f2','phase_degrees'):
        assert serial[key].dtype==parallel[key].dtype
        assert serial[key].tobytes()==parallel[key].tobytes()
    assert x.tobytes()==before
    assert parallel['execution']['active_workers']<=workers


def test_divided_workspace_changes_blocks_without_changing_results():
    context,x=larger();cost=20*8*len(context.site_elements)*(len(x)+1)
    serial=m.evaluate(context,x,chunk_size=100,workspace_bytes=cost*16)
    parallel=m.evaluate(context,x,chunk_size=100,workspace_bytes=cost*16,workers=4)
    assert parallel['chunk_size']==4 and serial['chunk_size']==16
    assert parallel['execution']['per_worker_workspace_bytes']*4<=cost*16
    assert serial['f2'].tobytes()==parallel['f2'].tobytes()
    assert serial['phase_degrees'].tobytes()==parallel['phase_degrees'].tobytes()


def test_mixed_native_terms_and_random_reflections_match_bitwise():
    data,_=fixture();rng=np.random.default_rng(317)
    h=rng.integers(-5,6,size=(77,3)).astype(np.float64)
    h[np.all(h==0,axis=1),0]=1.
    d=1/np.sqrt(np.einsum('hi,ij,hj->h',h,data['reciprocal_metric'],h))
    data.update(hkl=h,dspacing=d,form_factors=rng.uniform(.1,9.,size=(77,2)),
                occupancies=np.array([0.,.7]),uiso=np.array([.003,-.02]))
    context=m.prepare(**data);x=rng.uniform(-1,2,size=(4,2,3))
    outputs=[m.evaluate(context,x,workers=n,chunk_size=19,workspace_bytes=60000)for n in(1,2,4)]
    for out in outputs[1:]:
        for key in ('f2','phase_degrees'):assert out[key].tobytes()==outputs[0][key].tobytes()


def test_default_serial_does_not_create_pool_or_add_metadata(monkeypatch):
    context,x=larger()
    def forbidden(*a,**k):raise AssertionError('Unexpected executor')
    monkeypatch.setattr(m,'ThreadPoolExecutor',forbidden)
    result=m.evaluate(context,x)
    assert 'execution'not in result


@pytest.mark.parametrize('workers',[0,-1,33,True,1.0,None])
def test_invalid_worker_bound_precedes_executor(monkeypatch,workers):
    context,x=larger()
    def forbidden(*a,**k):raise AssertionError('Unexpected executor')
    monkeypatch.setattr(m,'ThreadPoolExecutor',forbidden)
    with pytest.raises(ValueError):m.evaluate(context,x,workers=workers)


def test_insufficient_per_worker_workspace_precedes_allocation(monkeypatch):
    context,x=larger();cost=20*8*len(context.site_elements)*(len(x)+1)
    def forbidden(*a,**k):raise AssertionError('Unexpected allocation')
    monkeypatch.setattr(m,'ThreadPoolExecutor',forbidden)
    monkeypatch.setattr(m.np,'empty',forbidden)
    with pytest.raises(ValueError,match='Workspace'):m.evaluate(context,x,workers=4,workspace_bytes=4*cost-1)


def test_bounded_pending_futures_and_disjoint_complete_slices(monkeypatch):
    context,x=larger();lock=threading.Lock();pending=peak=0;spans=[]
    class Tracked(ThreadPoolExecutor):
        def submit(self,*a,**k):
            nonlocal pending,peak
            with lock:pending+=1;peak=max(peak,pending)
            future=super().submit(*a,**k)
            def finished(_):
                nonlocal pending
                with lock:pending-=1
            future.add_done_callback(finished)
            return future
    original=m._evaluate_block
    def record(c,xyz,start,stop,*outputs):
        with lock:spans.append((start,stop))
        return original(c,xyz,start,stop,*outputs)
    monkeypatch.setattr(m,'ThreadPoolExecutor',Tracked);monkeypatch.setattr(m,'_evaluate_block',record)
    m.evaluate(context,x,workers=4,chunk_size=1)
    assert peak<=4 and pending==0
    assert sorted(spans)==[(i,i+1)for i in range(len(context.hkl))]


def test_worker_failure_joins_running_threads_and_starts_no_suffix(monkeypatch):
    context,x=larger();entered=threading.Event();release=threading.Event();lock=threading.Lock()
    active=0;starts=[];errors=[];original=m._evaluate_block
    def fail(c,xyz,start,stop,*outputs):
        nonlocal active
        with lock:active+=1;starts.append(start)
        try:
            if start==0:entered.set();raise RuntimeError('synthetic block failure')
            assert release.wait(3)
            return original(c,xyz,start,stop,*outputs)
        finally:
            with lock:active-=1
    def run():
        try:m.evaluate(context,x,workers=4,chunk_size=1)
        except BaseException as e:errors.append(e)
    monkeypatch.setattr(m,'_evaluate_block',fail)
    thread=threading.Thread(target=run);thread.start()
    assert entered.wait(3);release.set();thread.join(3)
    assert not thread.is_alive()and active==0
    assert len(errors)==1 and str(errors[0])=='synthetic block failure'
    assert set(starts)<=set(range(4))


def test_output_cap_rejected_before_executor(monkeypatch):
    context,x=larger()
    monkeypatch.setattr(m,'OUTPUT_BYTES',1)
    with pytest.raises(ValueError,match='Output'):m.evaluate(context,x,workers=4)


def test_more_granted_workers_than_one_reflection_uses_serial(monkeypatch):
    data,x=fixture()
    for key in ('hkl','dspacing','form_factors'):data[key]=data[key][:1]
    def forbidden(*a,**k):raise AssertionError('Unexpected executor')
    monkeypatch.setattr(m,'ThreadPoolExecutor',forbidden)
    result=m.evaluate(m.prepare(**data),x,workers=32)
    assert result['execution']['active_workers']==1


def test_parallel_preserves_raise_ignore_and_caller_error_policy(monkeypatch):
    context,x=larger();original=m._evaluate_block;seen=[];lock=threading.Lock();active=0
    def overflow(*args):
        nonlocal active
        with lock:active+=1;seen.append(np.geterr().copy())
        try:
            np.exp(np.array([1000.]))
            return original(*args)
        finally:
            with lock:active-=1
    monkeypatch.setattr(m,'_evaluate_block',overflow)
    before=np.geterr().copy()
    with np.errstate(over='raise'):
        with pytest.raises(FloatingPointError):m.evaluate(context,x,workers=4,chunk_size=7)
        assert active==0 and all(p['over']=='raise'for p in seen)
        assert np.geterr()['over']=='raise'
    seen.clear()
    with np.errstate(over='ignore'):
        m.evaluate(context,x,workers=4,chunk_size=7)
        assert active==0 and all(p['over']=='ignore'for p in seen)
        assert np.geterr()['over']=='ignore'
    assert np.geterr()==before


@pytest.mark.parametrize('mode',['call','log'])
def test_parallel_rejects_custom_error_handlers_before_pool(monkeypatch,mode):
    context,x=larger()
    def forbidden(*a,**k):raise AssertionError('Unexpected executor')
    monkeypatch.setattr(m,'ThreadPoolExecutor',forbidden)
    with np.errstate(over=mode):
        with pytest.raises(ValueError,match='callback/log'):m.evaluate(context,x,workers=4,chunk_size=7)
