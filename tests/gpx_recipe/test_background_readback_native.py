"""Actual pinned GSAS-II background configuration and flag readback."""
from pathlib import Path

import numpy as np
import pytest

G = pytest.importorskip('GSASII.GSASIIscriptable')
from scripts.gsas_main_phase_refiner import GSASMainPhaseRefiner


def test_native_fixed_points_and_refine_flag_survive_roundtrip(tmp_path):
    inst=Path(__file__).resolve().parents[2]/'nova/src/radar_pd_nova/data/powgen_calibrations/2025_Jan_HighRes_60HzB3_CWL2p665.instprm'
    path=tmp_path/'background.gpx'
    project=G.G2Project(newgpx=str(path))
    phase=project.add_phase(phasename='Synthetic',cell=[4.7,5.6,6.8,79,93,104])
    phase.add_atom(.37,.29,.19,'O','O1')
    hist=project.add_simulated_powder_histogram('Synthetic background',str(inst),10,100,Npoints=1000,phases=[phase])
    x=np.asarray(hist.getdata('x'))
    hist.data['data'][1][1]=50 + x*.001 + 30*np.exp(-((x-x.mean())/(.02*np.ptp(x)))**2)
    refiner=GSASMainPhaseRefiner.__new__(GSASMainPhaseRefiner)
    refiner.histogram=hist
    refiner.instrument_type='TOF'
    refiner._configure_background(background_config={'mode':'auto_fixed_points','type':'chebyschev-1','terms':6})
    refiner._enable_background_refinement()
    project.save()
    background=G.G2Project(gpxfile=str(path)).histogram(hist.name).getHistEntryValue(['Background'])
    assert background[0][0]=='chebyschev-1' and background[0][2]==6 and background[0][1]
    assert len(background[1]['FixedPoints'])>10
