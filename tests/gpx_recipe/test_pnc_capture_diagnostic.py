"""Pure checks of the explicit fresh two-point diagnostic, no native imports."""
import ast
import importlib
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

import pnc_capture_diagnostic as d


def test_two_new_amplitudes_share_exact_zero_cell():
    seen=[];source=NS(radii=np.ones(5),check=lambda p:seen.append(p.copy()))
    points=d.new_points(source)
    np.testing.assert_array_equal(points,[[.02,0,0,0,0],[.03,0,0,0,0]])
    assert len(seen)==2


def test_diagnostic_import_does_not_import_native(monkeypatch):
    original=__import__
    def guarded(name,*args,**kwargs):
        if name=='GSASII' or name.startswith('GSASII.'):
            pytest.fail('native import during source-only test')
        return original(name,*args,**kwargs)
    monkeypatch.setattr('builtins.__import__',guarded)
    importlib.reload(d)


def test_diagnostic_uses_fresh_fixture_and_real_renderer_without_old_artifacts():
    source=Path(d.__file__).read_text();tree=ast.parse(source)
    assert 'source,originals=fixture(' in source
    assert 'examples.render_native(source,points,kind=' in source
    assert 'check_indices=set()' in source and 'scientific_qualification=False' in source
    assert 'prior_points' not in source and 'zipfile' not in source
    assert sum(isinstance(n,ast.FunctionDef) and n.name.startswith('test_') for n in tree.body)==1
