"""Automatic PNC dispatch policy; synthetic points, no native calculation."""
from types import SimpleNamespace as NS
import numpy as np
import pytest

from gpx_recipe.structural_live.optimization import native_pnc_forward as p
from test_native_pnc_forward import source


@pytest.mark.parametrize('count,admitted',[(2,False),(31,False),(32,True),(33,True)])
def test_automatic_threshold_is_conservative(monkeypatch,count,admitted):
    made=[]
    monkeypatch.setattr(p,'NativePNCForward',lambda source,cells:made.append(cells)or object())
    rows=np.zeros((count,2));rows[:,0]=np.linspace(0,.03,count);original=rows.copy()
    result=p.for_source(NS(radii=np.ones(2),mode_dimensions=1),rows)
    assert (result is not None)==admitted and bool(made)==admitted
    np.testing.assert_array_equal(rows,original)


def test_only_exact_eligible_cell_groups_enter_cache(monkeypatch):
    made=[];monkeypatch.setattr(p,'NativePNCForward',lambda source,cells:made.append(cells)or object())
    rows=np.zeros((64,2));rows[:31,1]=0.;rows[31:,1]=np.nextafter(0.,1.)
    p.for_source(NS(radii=np.ones(2),mode_dimensions=1),rows)
    assert made==[{rows[31,1:].tobytes()}]


def test_eligible_groups_preserve_mask_and_observation_guards(source):
    s,b=source;s.fast.native.histo_phases[0]['bank']['Data'][0]=np.ma.array(np.arange(1.,6.),mask=[1,0,0,0,0])
    assert p.for_source(s,np.zeros((32,2)))is None
    assert s.full_calls==0 and b.library.native_peak_group_sum.calls==0
