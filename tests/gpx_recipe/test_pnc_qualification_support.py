"""Pure qualification-harness tests; never construct a GSAS-II context."""
import ast
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

import pnc_qualification_support as q


def test_raw_comparison_arrays_are_retained_before_rejection(tmp_path):
    out = q.Evidence(tmp_path/'evidence')
    with pytest.raises(AssertionError):
        out.compare('mismatch', np.array([1.]), np.array([2.]))
    with np.load(out.root/'mismatch.npz', allow_pickle=False) as a:
        assert a['actual'].tolist() == [1.] and a['expected'].tolist() == [2.]
    assert json.loads((out.root/'FILES.json').read_text())['mismatch']['bytes'] > 0


@pytest.mark.parametrize('actual', [np.array([np.nan]), np.array([np.inf]), np.array([1.], np.float32)])
def test_nonfinite_or_dtype_mismatch_is_preserved_then_fails(tmp_path, actual):
    out = q.Evidence(tmp_path/'evidence')
    with pytest.raises(AssertionError):
        out.compare('bad', actual, np.array([1.], np.float64))
    assert (out.root/'bad.npz').is_file()


def test_signed_zero_is_not_silently_accepted(tmp_path):
    with pytest.raises(AssertionError):
        q.Evidence(tmp_path/'e').compare('zeros', np.array([-0.]), np.array([0.]))


def test_object_and_duplicate_evidence_are_rejected(tmp_path):
    out = q.Evidence(tmp_path/'e')
    with pytest.raises(ValueError): out.arrays('bad', value=np.array([{}], object))
    out.arrays('good', value=np.array([1.]))
    with pytest.raises(ValueError): out.arrays('good', value=np.array([1.]))


def test_output_cap_precedes_allocation(tmp_path, monkeypatch):
    out = q.Evidence(tmp_path/'e'); monkeypatch.setattr(q, 'MAX_OUTPUT_BYTES', 65537)
    monkeypatch.setattr(np, 'savez', lambda *a, **k: pytest.fail('cap must reject before save'))
    with pytest.raises(ValueError): out.arrays('oversize', value=np.arange(4.))


def test_none_returning_sf_count_is_retained(tmp_path):
    def sf(): return None
    calls = q.Calls(tmp_path, {'structure_factor': sf})
    with calls.stage('one_sf'): sf()
    assert calls.entered == calls.returned == {'structure_factor': 1}
    assert json.loads((tmp_path/'COUNTS.json').read_text())['stages'][0]['name'] == 'one_sf'


def test_call_cap_stops_before_function_body(tmp_path):
    bodies = []
    def sf(): bodies.append(1)
    calls = q.Calls(tmp_path, {'structure_factor': sf}, {'structure_factor': 0})
    with pytest.raises(RuntimeError, match='before entry'):
        with calls.stage('bounded'): sf()
    assert bodies == [] and calls.entered['structure_factor'] == 1
    assert (tmp_path/'COUNTS.json').is_file()


def test_batch_rows_counted_and_bounded_before_kernel(tmp_path):
    bodies = []
    def batch(records): bodies.append(1); return np.zeros(3)
    calls = q.Calls(tmp_path, {'batch': batch}, {'batch': 2, 'batch_kernel_rows': 3})
    with calls.stage('first'): batch(NS(heights=np.zeros(2)))
    assert calls.batch_kernel_rows == 2
    with pytest.raises(RuntimeError, match='before entry'):
        with calls.stage('second'): batch(NS(heights=np.zeros(2)))
    assert bodies == [1] and calls.batch_kernel_rows_entered == 4


def test_fixed_points_include_three_repeated_cells_and_singleton():
    s = NS(radii=np.ones(5), mode_dimensions=2, cell_dimensions=3, check=lambda p: p)
    p = q.points_for(s)
    values, counts = np.unique(p[:, 2:], axis=0, return_counts=True)
    assert sorted(counts.tolist()) == [1, 2, 2, 2]
    assert p.shape == (7, 5) and np.count_nonzero(p[:, 0]) == 3


@pytest.mark.parametrize('nm,nc', [(0, 3), (2, 0)])
def test_fixture_must_retain_mode_and_cell_freedom(nm, nc):
    with pytest.raises(ValueError): q.points_for(NS(radii=np.ones(nm+nc), mode_dimensions=nm, cell_dimensions=nc))


def test_real_test_import_is_data_and_native_free(monkeypatch):
    original = __import__
    def guarded(name, *args, **kwargs):
        if name == 'GSASII' or name.startswith('GSASII.'):
            pytest.fail('native import during pure harness import')
        return original(name, *args, **kwargs)
    monkeypatch.setattr('builtins.__import__', guarded)
    sys.modules.pop('pnc_native_qualification', None)
    module = importlib.import_module('pnc_native_qualification')
    assert 'Type:PNC' in module.INSTRUMENT and 'Er1 Er' in module.PARENT


def test_native_test_is_explicit_not_default_collected():
    path = Path(__file__).with_name('pnc_native_qualification.py')
    assert not path.name.startswith('test_')
    tree = ast.parse(path.read_text())
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert 'test_real_PNC_render_native_public_fixture' in names
    assert 'DoNoFit' not in path.read_text() and 'importorskip' not in path.read_text()


def test_failed_count_gate_cannot_discard_renderer_bypass_diagnostics(tmp_path):
    evidence=q.Evidence(tmp_path/'e')
    diagnostic=dict(captures=1,hits=0,bypasses={'incomplete native capture':1})
    value=dict(q=np.arange(1.,4.),curves=np.zeros((7,3)),background=np.zeros(3),
        labels=np.ones((7,2),np.int32),renderer=diagnostic,native_checks=2,
        original_only=False,regenerated=0,timing_seconds={'forward_curves':.1})
    engine=NS(diagnostics=lambda:diagnostic)
    with pytest.raises(AssertionError):
        q.save_rendered(evidence,value,np.zeros((7,2)),engine)
        assert diagnostic['hits']==3
    saved=json.loads((evidence.root/'RENDERER.json').read_text())
    assert saved['engine']==diagnostic and saved['renderer']==diagnostic
    assert (evidence.root/'rendered.npz').is_file()


def test_scalar_wrapper_returns_split_noop_completed_and_failed(tmp_path):
    def peak(xdata,mode='normal'):
        if mode=='fail':raise ValueError('test failure')
        return (np.ones(len(xdata),np.float32),1.) if len(xdata)>1 else (0.,1.)
    calls=q.Calls(tmp_path,{'scalar_peak':peak})
    with calls.stage('short'):peak(np.ones(1))
    with calls.stage('long'):peak(np.ones(3))
    with pytest.raises(ValueError):
        with calls.stage('failed'):peak(np.ones(3),'fail')
    assert calls.scalar_returns==dict(completed_long_window=1,literal_short_noop=1,unknown_or_failed=1)


def test_sf_snapshot_copies_hit_boundaries_and_enforces_count_bound(tmp_path):
    def hit():pass
    def driver():pass
    evidence=q.Evidence(tmp_path/'e');refs=np.zeros((2,12));refs[:,4]=[1.,2.];refs[:,9]=[3.,4.]
    parent=NS(f_code=hit.__code__,f_locals={'entry':{'ref':{'RefList':refs.copy()+10}},'live':refs})
    frame=NS(f_back=parent,f_locals={'refDict':{'RefList':refs},'G':np.eye(3),'parmDict':{'0::A0':1.,'0::dAx:0':.01,'label':'ignored'}})
    observer=q.SFReturns(evidence,hit_code=hit.__code__,driver_code=driver.__code__,stage=lambda:'unit',maximum=1)
    observer('structure_factor',frame,None);refs[:]=99.
    with np.load(evidence.root/'sf_001.npz',allow_pickle=False)as data:
        np.testing.assert_array_equal(data['reflections'][:,9],[3.,4.])
        np.testing.assert_array_equal(data['live_pre_profile_d'],[1.,2.])
        np.testing.assert_array_equal(data['cached_post_profile_d'],[11.,12.])
    assert observer.records[0]['parameter_keys']==['0::A0','0::dAx:0']
    with pytest.raises(ValueError,match='count'):observer('structure_factor',frame,None)
