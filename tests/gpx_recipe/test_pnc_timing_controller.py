"""Pure controller tests. Fake children run no native science or subprocess."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import pnc_timing_controller as c
from pnc_timing_driver import roster,write_json


def plan():
    return dict(schema='radar-PNC-timing-execution/v1',execution_authorized=False,
        raw_commit=c.RAW_COMMIT,raw_proof_sha256=c.RAW_PROOF_SHA,
        limits=copy.deepcopy(c.LIMITS),cases=roster(),source_manifest_sha256='0'*64)


def test_held_plan_and_exact_counts():
    value=plan();assert c.validate_plan(value)is value
    with pytest.raises(ValueError,match='released'):c.validate_plan(value,execute=True)
    value['execution_authorized']=True;assert c.validate_plan(value,execute=True)is value


@pytest.mark.parametrize('change',['resource','roster','proof','bool','digest'])
def test_inconsistent_plan_fails(change):
    value=plan()
    if change=='resource':value['limits']['profiles']=513
    elif change=='roster':value['cases'][0]['expected']['profiles']+=1
    elif change=='proof':value['raw_proof_sha256']='1'*64
    elif change=='bool':value['execution_authorized']=1
    else:value['source_manifest_sha256']='no'
    with pytest.raises(ValueError):c.validate_plan(value)


def test_exact_raw_saved_proof_is_metadata_only():
    path=Path(__file__).with_name('controls')/'pnc-timing-raw-proof.json'
    assert c.verify_raw_proof(path)['source']==c.RAW_COMMIT


def test_cli_child_argument_order(monkeypatch):
    seen=[];monkeypatch.setattr(c,'child',lambda *a:seen.append(a))
    c.main(['--child','plan','output','3','raw','120.0'])
    assert seen==[('plan','output',3,'raw',120.0)]


@pytest.mark.parametrize('failure_at',[None,3])
def test_fifteen_children_sequential_no_retry_and500_reserved(tmp_path,monkeypatch,failure_at):
    value=plan();value['execution_authorized']=True;p=tmp_path/'plan.json';write_json(p,value)
    seen=[];finished=[]
    monkeypatch.setattr(c,'runtime_preflight',lambda *a:{'native_profile_calls':0})
    monkeypatch.setattr(c,'saved_summary',lambda *a:finished.append(True))
    class Process:
        pid=999999
        def __init__(self,args,**kwargs):
            assert not any(x.returncode is None for x in seen)
            self.args=args;self.returncode=1 if failure_at==len(seen)+1 else 0;seen.append(self)
            out=Path(args[4]);out.mkdir()
            repeat=int(args[5]);variant=args[6]
            allocation=sum(r['expected']['total_profiles'] for r in roster()
                           if r['repeat']==repeat and r['variant']==variant)
            write_json(out/'CHILD.json',dict(state='passed',completed_profiles=allocation))
        def poll(self):return self.returncode
    monkeypatch.setattr(c.subprocess,'Popen',Process)
    if failure_at:
        with pytest.raises(RuntimeError,match='no retry'):c.run(p,tmp_path/'out')
        assert len(seen)==failure_at and not finished
    else:
        c.run(p,tmp_path/'out');assert len(seen)==15 and finished==[True]
    result=json.loads((tmp_path/'out/RESULT.json').read_text())
    assert result['reserved_profiles']<=500
    if not failure_at:
        assert result['state']=='passed' and result['reserved_profiles']==500
        assert result['scientific_calls_expected']['raw_sums']==200


def test_console_retention_is_explicit_prefix_with_full_hash(tmp_path):
    old=tmp_path/'in';new=tmp_path/'out';old.write_bytes(b'0123456789')
    result=c.log_receipt(old,new,4)
    assert new.read_bytes()==b'0123' and result['bytes']==10
    assert result['retained_bytes']==4 and result['truncated_console_only']


def test_process_group_termination_is_owned_and_bounded(monkeypatch):
    signals=[]
    monkeypatch.setattr(c.os,'killpg',lambda pid,sig:signals.append((pid,sig)))
    class Process:
        pid=123
        def poll(self):return None
        def wait(self,timeout):
            if len(signals)==1:raise c.subprocess.TimeoutExpired('fake',timeout)
            return -9
    c.terminate_owned(Process())
    assert [x[1] for x in signals]==[c.signal.SIGTERM,c.signal.SIGKILL]


def test_timing_workflow_is_separate_bounded_manual_only():
    import yaml
    root=Path(__file__).resolve().parents[2]
    doc=yaml.safe_load((root/'.github/workflows/pxc-native-control.yaml').read_text())
    trigger=doc.get('on',doc.get(True));assert set(trigger)=={'workflow_dispatch'}
    steps=doc['jobs']['public-pnc']['steps']
    old=next(s for s in steps if s.get('name')=='Verify metadata then run one bounded public native test')
    new=next(s for s in steps if s.get('name')=='Run one released matched PNC timing plan')
    assert old['if']=="${{ inputs.case_type != 'timing' }}" and '210s docker' in old['run']
    assert new['if']=="${{ inputs.case_type == 'timing' }}" and new['timeout-minutes']==5
    for fragment in ['270s docker','--cpus=1','--memory=8g','--memory-swap=8g',
                     '--network=none','--read-only','--runtime=runc','--cap-drop=ALL',
                     'pnc_timing_controller.py --run','pnc-timing-plan.json',
                     'pnc-timing-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}']:
        assert fragment in new['run']
    assert 'docker push' not in new['run'] and 'audit/' not in new['run']
    assert 'test_pnc_timing_retention.py' in new['run'] and 'len(c)==77' in new['run']


def test_plan_manifest_source_binding_and_hold_are_exact():
    root=Path(__file__).resolve().parents[2]
    tests=Path(__file__).resolve().parent
    value=json.loads((tests/'controls/pnc-timing-plan.json').read_text())
    assert type(value['execution_authorized'])is bool
    c.validate_plan(value)
    assert c.source_preflight(value,tests,root/'nova/src/gpx_recipe')['shared_dependencies']==458


@pytest.mark.parametrize('variant',['native','records','raw'])
def test_actual_child_seam_with_three_fresh_synthetic_contexts(tmp_path,monkeypatch,variant):
    import test_pnc_timing_driver as fixtures
    from gpx_recipe.preparation import structural_examples as examples
    from gpx_recipe.structural_live.optimization import native_pnc_forward as raw
    import numpy as np
    value=plan();value['execution_authorized']=True;p=tmp_path/'plan.json';write_json(p,value)
    made=[]
    def factory(path):
        item=fixtures.fixture(path);made.append(item[0]);return item
    monkeypatch.setattr(c,'runtime_preflight',lambda *args:{'native_profile_calls':0})
    monkeypatch.setattr(c,'prepare_fixture',factory)
    monkeypatch.setattr(c,'load_records',lambda *args:NS(for_source=fixtures.fake_factory('records')))
    monkeypatch.setattr(raw,'for_source',fixtures.fake_factory('raw'))
    monkeypatch.setattr(examples,'geometry_labels',lambda *args:np.array([63,63],np.int32))
    c.child(p,tmp_path/'out',1,variant,240)
    result=json.loads((tmp_path/'out/CHILD.json').read_text())
    assert result['state']=='passed' and len(result['cases'])==3
    assert len({id(x) for x in made})==3 and all('native' not in x.__dict__ for x in made)
    assert result['completed_profiles']==sum(r['expected']['total_profiles'] for r in roster()
        if r['repeat']==1 and r['variant']==variant)
    assert not any('scratch' in p.name for p in (tmp_path/'out').rglob('*'))
