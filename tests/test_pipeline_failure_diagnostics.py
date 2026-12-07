"""Exercise concrete scientific failure evidence through the NDIP result."""
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
for path in (ROOT/'scripts',ROOT/'nova'/'src',ROOT):
    if str(path) not in sys.path:sys.path.insert(0,str(path))

from ndip_diagnostics import PipelineDiagnosticError, pipeline_failure_text
import lattice_nudger
import ndip_runner


def test_broken_lattice_pool_stops_discovery_instead_of_returning_zero_candidates(tmp_path,monkeypatch):
    class Executor:
        def __init__(self,**kwargs):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def submit(self,*args):
            future=Future();future.set_exception(BrokenProcessPool('worker process disappeared'));return future
    monkeypatch.setattr(lattice_nudger.concurrent.futures,'ProcessPoolExecutor',Executor)
    nudger=lattice_nudger.LatticeNudger.__new__(lattice_nudger.LatticeNudger)
    nudger._resolve_outer_workers=lambda _:2
    with pytest.raises(PipelineDiagnosticError) as caught:
        nudger.optimize_many(['candidate-a','candidate-b'],np.array([1.,2.]),np.array([1.,2.]),out_cif_dir=str(tmp_path))
    assert caught.value.diagnostic['code']=='lattice_worker_pool_stopped'
    assert '2 candidates' in str(caught.value) and 'did not finish' in str(caught.value)
    assert 'available memory' in caught.value.diagnostic['action']
    assert caught.value.diagnostic['action'] in pipeline_failure_text(caught.value)


def test_phase_manager_retains_and_clears_the_exact_cif_import_reason(tmp_path,monkeypatch):
    import gsas_core_infrastructure as core
    manager=core.GSASProjectManager(str(tmp_path));manager.project=object()
    def fail(*args,**kwargs):raise ValueError('O1: raw occupancy 1.1311 is outside 0..1.001')
    monkeypatch.setattr(core,'add_verified_phase',fail)
    assert not manager.add_phase_from_cif('bad.cif')
    assert manager.last_phase_error=='O1: raw occupancy 1.1311 is outside 0..1.001'
    monkeypatch.setattr(core,'add_verified_phase',lambda *args,**kwargs:object())
    assert manager.add_phase_from_cif('good.cif') and manager.last_phase_error==''


def test_cached_nudging_does_not_swallow_a_stopped_pool(tmp_path,monkeypatch):
    import gsas_complete_pipeline_nomain as pipeline
    error=PipelineDiagnosticError(code='lattice_worker_pool_stopped',stage='lattice_nudge',
        message='workers stopped',action='check the job log')
    class Nudger:
        def __init__(self,*args,**kwargs):pass
        def optimize_many(self,*args,**kwargs):raise error
    monkeypatch.setattr(lattice_nudger,'LatticeNudger',Nudger)
    owner=pipeline.UnifiedPipeline.__new__(pipeline.UnifiedPipeline);owner.db_loader=None;owner.emitter=None
    settings=dict(wavelength=1.54,two_theta_range=(5,160),reps=2,samples=2,frac_window=.01,angle_window_deg=1)
    with pytest.raises(PipelineDiagnosticError) as caught:
        owner._run_stage4_nudge_with_cache(phase_ids=['one'],nudge_cache={},Q=np.array([1.,2.]),
            residual_Q=np.array([1.,2.]),s4_cfg=settings,models_refined_dir=str(tmp_path),
            pass_ix=1,attempt_label='initial',xray_doublet_cfg={},progress_base=0,progress_step=1)
    assert caught.value is error


@pytest.mark.parametrize('code,stage,message,action',[
    ('main_phase_cif_import','main_phase','Could not import main-phase CIF LK99.cif: O1: raw occupancy 1.1311 is outside 0..1.001','Review the reported CIF field or select a corrected CIF.'),
    ('lattice_worker_pool_stopped','lattice_nudge','Lattice-nudging workers stopped unexpectedly; impurity discovery did not finish.','Inspect the Galaxy job log and available memory.'),
])
def test_worker_failure_reaches_result_and_visible_report(tmp_path,monkeypatch,code,stage,message,action):
    import ndip_catalog_bundle
    monkeypatch.setattr(ndip_catalog_bundle,'require_runtime_catalog',lambda *args,**kwargs:None)
    worker=tmp_path/'failing-worker.py'
    worker.write_text('from ndip_diagnostics import PipelineDiagnosticError,publish_pipeline_diagnostic\n'
        +f'e=PipelineDiagnosticError(code={code!r},stage={stage!r},message={message!r},action={action!r})\n'
        +'publish_pipeline_diagnostic(e)\nraise SystemExit(1)\n')
    monkeypatch.setattr(ndip_runner,'_pipeline_command',lambda *_:[sys.executable,str(worker)])
    config=tmp_path/'config.yaml';data=tmp_path/'scan.xye';data.write_text('10 100 10\n11 120 11\n')
    assert ndip_runner.main(['configure','--mode','full','--radiation','xray','--instrument-mode','cw',
                             '--allowed-elements','Fe,O','--output',str(config)])==0
    portal=tmp_path/'output';work=tmp_path/'work'
    assert ndip_runner.main(['analyze','--config',str(config),'--data',str(data),'--instrument-preset','xray_lab_cuka',
        '--db-root',str(tmp_path/'database_xray'),'--work-dir',str(work),'--output-dir',str(portal),'--no-archive'])==1
    state=json.loads((portal/'state.json').read_text());result=json.loads((portal/'summary.json').read_text())
    assert state['status']==result['status']=='failed' and state['stages'][stage]['status']=='failed'
    assert message in state['errors'][-1]['message'] and action in state['errors'][-1]['message']
    assert state['errors'][-1]['code']==code
    assert message in result['errors'][-1]['message'] and action in (portal/'report.html').read_text()
    assert result['scientific_status']!='checks_passed'


def test_invalid_or_unrecognized_failure_document_is_ignored(tmp_path):
    path=tmp_path/'diagnostic.json'
    path.write_text(json.dumps({'schema':'radar-pd-pipeline-diagnostic/v1','code':[],
                                'stage':'main_phase','message':'a','action':'b'}))
    assert ndip_runner._read_pipeline_diagnostic(path) is None
