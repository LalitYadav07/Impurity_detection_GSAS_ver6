"""Pure tests of the explicit raw-window qualification controls."""
import ast
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pnc_raw_qualification_support import RawCalls


def test_raw_harness_import_has_no_native_dependencies(monkeypatch):
    import sys
    before=set(sys.modules)
    importlib.import_module('pnc_raw_window_qualification')
    assert not any(name.startswith('GSASII') for name in set(sys.modules)-before)


def test_raw_harness_targets_sum_corruption_and_counts():
    text=Path(__file__).with_name('pnc_raw_window_qualification.py').read_text()
    ast.parse(text)
    assert "patch.setattr(CWRawWindowSum, 'render', corrupt)" in text
    assert "patch.setattr(bad.batch, 'render', corrupt)" not in text
    assert 'profile=6, structure_factor=9, batch=0,raw_sum=6)' in text
    assert "calls.entered['batch']==0" in text
    assert "calls.entered['raw_sum']==7" in text
    assert 'SFReturns(evidence' in text


def test_raw_counters_are_distinct_and_work_caps_precede_execution(tmp_path):
    def raw():pass
    calls=RawCalls(tmp_path,{'raw_sum':raw})
    frame=SimpleNamespace(f_code=raw.__code__,f_locals={'self':SimpleNamespace(_ordinals=np.zeros(2),_raw=np.zeros(6))})
    calls.event(frame,'call',None);calls.event(frame,'return',np.zeros(3))
    out=calls.snapshot()
    assert out['entered']==out['returned']=={'raw_sum':1}
    assert out['raw_sum_rows_entered']==out['raw_sum_rows_completed']==2
    assert out['raw_sum_points_completed']==6 and out['completed_fortran_peak_calls']==0
    frame.f_locals['self']._ordinals=np.zeros(2049)
    with pytest.raises(RuntimeError,match='cap'):calls.event(frame,'call',None)
    assert calls.entered['raw_sum']==1


def test_old_peak_batch_is_forbidden_in_raw_qualification(tmp_path):
    def old():pass
    calls=RawCalls(tmp_path,{'batch':old})
    frame=SimpleNamespace(f_code=old.__code__,f_locals={})
    with pytest.raises(RuntimeError,match='cap'):calls.event(frame,'call',None)


def test_registered_raw_selector_uses_complete_hash_bound_source_manifest():
    import hashlib,json
    from pnc_raw_qualification_support import RAW_MAXIMA
    root=Path(__file__).resolve().parents[2]
    workflow=(root/'.github/workflows/pxc-native-control.yaml').read_text()
    assert 'options: [diagnostic, full, raw, timing]' in workflow
    assert 'raw) test_file=pnc_raw_window_qualification.py; body_seconds=180;' in workflow
    assert 'if [ "$PNC_TEST_CASE" = raw ]; then manifest=/qualification/tests/controls/pnc-raw-source-manifest.json; fi' in workflow
    assert '210s docker' in workflow and '--memory=8g' in workflow and '--cpus=1' in workflow
    manifest=json.loads(Path(__file__).with_name('controls').joinpath('pnc-raw-source-manifest.json').read_text())
    for name,expected in manifest['files'].items():
        raw=(root/name).read_bytes()
        assert len(raw)==expected['bytes'] and hashlib.sha256(raw).hexdigest()==expected['sha256'],name
    assert RAW_MAXIMA==dict(profile=64,structure_factor=96,scalar_peak=8192,batch=0,
        batch_kernel_rows=0,raw_sum=16,raw_sum_rows=2048,raw_sum_points=2_000_000)
