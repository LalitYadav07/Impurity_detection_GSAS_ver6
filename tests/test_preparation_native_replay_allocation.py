import numpy as np
import pytest
from gpx_recipe.preparation import completed_native_case as C,native_case_replay as R
from benchmarks.structural_campaign.benchmark_native_case_replay import synthetic_values


@pytest.mark.parametrize('slots,quota,affinity,expected',[
    (None,None,128,1),(1,None,4,1),(2,None,4,2),(4,None,4,4),
    (4,'200000 100000',4,2),(4,'50000 100000',4,1),(4,None,2,2),
])
def test_replay_caps_workers_to_real_allocation(monkeypatch,tmp_path,slots,quota,affinity,expected):
    cgroup=tmp_path/'cgroup';cgroup.mkdir()
    if quota is not None:(cgroup/'cpu.max').write_text(quota)
    env={}if slots is None else {'GALAXY_SLOTS':str(slots)}
    real=R.resources.allocation;calls=[]
    monkeypatch.setattr(R.resources,'affinity_limit',lambda:affinity)
    def allocation(*,requested,maximum_workers):
        assert requested==maximum_workers==4
        return real(requested,environ=env,cgroup=cgroup,maximum_workers=maximum_workers)
    monkeypatch.setattr(R.resources,'allocation',allocation)
    original=R.sf.evaluate
    def evaluate(*args,**kwargs):calls.append(kwargs['workers']);return original(*args,**kwargs)
    monkeypatch.setattr(R.sf,'evaluate',evaluate)
    result=R.replay(C.validate_case(**synthetic_values(tmp_path)),tmp_path/'output')
    assert result['passed']and calls==[expected]
    assert result['execution']['selected_workers']==expected
    assert result['execution']['active_workers']<=expected


@pytest.mark.parametrize('failure',[ValueError('insufficient allocated memory'),OSError('allocation unavailable')])
def test_unavailable_allocation_falls_back_to_serial(monkeypatch,tmp_path,failure):
    def allocation(**kwargs):raise failure
    monkeypatch.setattr(R.resources,'allocation',allocation)
    result=R.replay(C.validate_case(**synthetic_values(tmp_path)),tmp_path/'output')
    assert result['passed']
    assert result['execution']['selected_workers']==result['execution']['active_workers']==1
    assert result['execution']['allocation']['allocation_source']=='serial_fallback'
    assert str(failure)in result['execution']['allocation']['allocation_error']


def test_too_small_memory_uses_existing_policy_then_serial(monkeypatch,tmp_path):
    real=R.resources.allocation
    monkeypatch.setattr(R.resources,'allocation',lambda **kwargs:real(**kwargs,environ={'GALAXY_SLOTS':'4','GALAXY_MEMORY_MB':'1024'},cgroup=tmp_path/'missing'))
    result=R.replay(C.validate_case(**synthetic_values(tmp_path)),tmp_path/'output')
    assert result['passed']and result['execution']['selected_workers']==1
    assert '1536'in result['execution']['allocation']['allocation_error']


@pytest.mark.parametrize('mode',['call','log'])
def test_callback_policy_keeps_replay_serial(monkeypatch,tmp_path,mode):
    monkeypatch.setattr(R.resources,'allocation',lambda **kwargs:dict(workers=4,requested_workers=4))
    with np.errstate(over=mode):
        result=R.replay(C.validate_case(**synthetic_values(tmp_path)),tmp_path/'output')
    assert result['passed']and result['execution']['selected_workers']==1
    assert result['execution']['allocation']['serial_fallback_reason']=='numpy_callback_or_log_policy'
