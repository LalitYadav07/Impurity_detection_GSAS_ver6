"""Pure contracts for the explicit future native gate; no native execution."""
from pathlib import Path
from types import SimpleNamespace as NS
import importlib
import json
import sys

import numpy as np
import pytest

import pnc_production_contract as c
from pnc_qualification_support import Evidence


def test_case_budget_has47profiles78SF_and32sums():
    assert sum(x['profile'] for x in c.STAGES.values())==47
    assert sum(x['structure_factor'] for x in c.STAGES.values())==78
    assert sum(x['raw_sum'] for x in c.STAGES.values())==32
    assert all(x['batch']==0 for x in c.STAGES.values())
    assert c.MAXIMA['profile']==64 and c.MAXIMA['structure_factor']==96


def test_imports_are_native_free():
    before=set(sys.modules)
    importlib.import_module('pnc_production_native');importlib.import_module('pnc_production_preflight')
    assert not any(x.startswith('GSASII') for x in set(sys.modules)-before)


def test_exact32_points_and31_admission_subset():
    seen=[];source=NS(mode_dimensions=2,cell_dimensions=3,radii=np.ones(5),check=lambda row:seen.append(row.copy()))
    rows=c.points(source)
    assert rows.shape==(32,5) and len(seen)==32 and rows[-1,0]==.03
    assert np.count_nonzero(rows[:,1:])==0 and len(rows[:31])==31


def test_return_saved_before_later_error(tmp_path):
    n=[]
    source=NS(native=lambda p:n.append(1)or np.arange(5.,dtype=np.float64))
    e=Evidence(tmp_path/'evidence');old,call,count=c.retained_native(source,e)
    value=call(np.zeros(5));assert count==[1] and len(n)==1
    with pytest.raises(AssertionError):e.compare('bad',value,value+1)
    with np.load(tmp_path/'evidence/native_return_001.npz',allow_pickle=False)as saved:
        np.testing.assert_array_equal(saved['signal'],value)


def test_raw_profile_components_and_masks_retained_before_mutation(tmp_path):
    e=Evidence(tmp_path/'evidence');capture=c.ProfileReturns(e)
    y=np.ma.array([1.,2.],mask=[False,True]);b=np.array([.1,.2])
    capture('profile',None,(y,b));y[:]=99;b[:]=88
    with np.load(tmp_path/'evidence/native_profile_return_001.npz',allow_pickle=False)as saved:
        np.testing.assert_array_equal(saved['calculated'],[1.,2.])
        np.testing.assert_array_equal(saved['calculated_mask'],[False,True])
        np.testing.assert_array_equal(saved['background'],[.1,.2])


def test_stage_count_mismatch_is_not_success():
    before=dict(entered={k:0 for k in c.STAGES['fresh_public_fixture']},returned={k:0 for k in c.STAGES['fresh_public_fixture']})
    calls=NS(snapshot=lambda:dict(entered=dict(before['entered']),returned=dict(before['returned'])))
    with pytest.raises(AssertionError,match='stage count'):c.check_stage(calls,before,'fresh_public_fixture')


def test_raw_sum_bounds_fail_before_counted_call(tmp_path):
    def raw():pass
    calls=c.ProductionCalls(tmp_path,{'raw_sum':raw})
    frame=NS(f_code=raw.__code__,f_locals={'self':NS(_ordinals=np.zeros(4097),_raw=np.zeros(10))})
    with pytest.raises(RuntimeError,match='cap'):calls.event(frame,'call',None)
    assert calls.entered['raw_sum']==0


def test_real_entry_calls_exact_run_once_without_native(monkeypatch,tmp_path):
    import pnc_production_native as module
    from contextlib import nullcontext
    calls=[];monkeypatch.setenv('PNC_QUALIFICATION_OUTPUT',str(tmp_path/'out'))
    monkeypatch.setattr(module,'run',lambda *a:calls.append(a))
    monkeypatch.setattr(module,'native_time_budget',lambda:nullcontext())
    module.test_real_installed_bulk_PNC_policy(tmp_path,monkeypatch)
    assert len(calls)==1 and calls[0][0]==tmp_path/'out'


def test_body_timer_restores_previous_handler_without_native(monkeypatch):
    timer=[];handler=[]
    monkeypatch.setattr(c.signal,'getitimer',lambda which:(0.,0.))
    monkeypatch.setattr(c.signal,'getsignal',lambda which:'old')
    monkeypatch.setattr(c.signal,'signal',lambda which,value:handler.append(value))
    monkeypatch.setattr(c.signal,'setitimer',lambda which,value:timer.append(value))
    with c.native_time_budget():pass
    assert timer==[180,0] and callable(handler[0]) and handler[-1]=='old'


def test_source_manifest_matches_source_without_loading_native():
    from pnc_production_preflight import verify_sources
    from gpx_recipe.symmetry.compiler import package_signature
    root=Path(__file__).resolve().parents[2]
    path=Path(__file__).with_name('controls')/'pnc-production-source-manifest.json'
    manifest=json.loads(path.read_text())
    assert verify_sources(manifest,Path(__file__).parent,root/'nova/src/gpx_recipe')==len(manifest['files'])
    assert manifest['scientific_signature']==package_signature()


def test_final_output_cap_covers_receipt_and_rejects_links(tmp_path):
    link=tmp_path/'link';link.symlink_to('/dev/null')
    with pytest.raises(ValueError,match='symlink'):c.bound_output(tmp_path)
    link.unlink()
    large=tmp_path/'RESULT.json'
    with large.open('wb')as stream:stream.truncate(32*1024**2+1)
    with pytest.raises(ValueError,match='retention cap'):c.bound_output(tmp_path)
    large.unlink()
    for i in range(512):(tmp_path/str(i)).write_text('x')
    assert c.bound_output(tmp_path)['files']==512
    (tmp_path/'RESULT.json').write_text('{}')
    with pytest.raises(ValueError,match='retention cap'):c.bound_output(tmp_path)
