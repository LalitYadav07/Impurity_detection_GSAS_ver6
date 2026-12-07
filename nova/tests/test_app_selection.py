import asyncio
import hashlib
import threading
from pathlib import Path
from types import SimpleNamespace
import pytest

from radar_pd_nova.app import RadarPdNovaApp, _run_display_name
from radar_pd_nova.galaxy_service import GSASII_INTERACTIVE_TOOL_ID
from radar_pd_nova.models import (
    AnalysisConfig,
    AnalysisMode,
    InputSelection,
    RunRecord,
    RunStatus,
    ResultStatus,
    UtilityActionRecord,
    selected_run_uid,
)


def test_powgen_sample_selection_invalidates_preflight_and_is_exact():
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(powgen_preflight_ready=True, powgen_processing_scope="selected",
                   powgen_processing_sample_ids=["00123", "B", "00123"],
                   powgen_preflight_details=[{"label":"Bank analyses","value":"53"}],
                   powgen_preflight_checked="Old successful check")
    app.server = SimpleNamespace(state=state)
    app._powgen_processing_changed()
    assert state.powgen_preflight_ready is False
    assert state.powgen_preflight_details == []
    assert state.powgen_preflight_checked == "Not checked"
    assert state.powgen_message == state.powgen_preflight_message
    assert app._powgen_processing_ids() == ("00123", "B")
    state.powgen_processing_scope = "all"
    assert app._powgen_processing_ids() is None


def test_live_selection_edit_keeps_active_monitor_status():
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(powgen_monitoring=True,
                   powgen_message="64 completed; watching for new scans.")
    app.server = SimpleNamespace(state=state)
    app._powgen_processing_changed()
    assert state.powgen_message == "64 completed; watching for new scans."
    assert not state.powgen_preflight_ready


def test_live_results_keep_monitor_provenance_when_new_experiment_is_entered():
    from radar_pd_nova.powgen_controller import PowgenExperimentSettings
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(powgen_ipts="32378", live_beamline="PG3", powgen_source_subfolder="shared/autoreduce",
        history_datasets=[{"id":"old-config","name":"Silicon settings"},
                          {"id":"old-library","name":"Silicon library"}],
        powgen_scientific_rows=[{"run_number":64304}], powgen_monitoring=False)
    app.server = SimpleNamespace(state=state)
    app._powgen_controller = SimpleNamespace(settings=PowgenExperimentSettings(
        ipts="IPTS-32378",history_id="history",configuration_dataset_id="old-config",
        wavelength_angstrom="",database_dataset_id="old-library"))
    app._sync_powgen_dashboard_provenance()
    assert state.powgen_dashboard_title == "POWGEN · IPTS-32378"
    assert state.powgen_dashboard_instrument == "PG3"
    assert not state.powgen_dashboard_scope_changed


    state.powgen_ipts = "38845"
    state.powgen_configuration_label = "Alloy settings"
    state.powgen_database_label = "Alloy library"
    app._powgen_ipts_changed()
    assert state.powgen_dashboard_title == "POWGEN · IPTS-32378"
    assert state.powgen_dashboard_configuration == "Silicon settings"
    assert state.powgen_dashboard_library == "Silicon library"
    assert state.powgen_dashboard_scope_changed
    assert state.powgen_scientific_rows == [{"run_number":64304}]
    state.powgen_ipts = "IPTS-32378"
    state.powgen_source_subfolder = "shared/older-cycle"
    app._powgen_processing_changed()
    assert state.powgen_dashboard_scope_changed
    state.powgen_source_subfolder = "shared/autoreduce"
    app._powgen_processing_changed()
    assert not state.powgen_dashboard_scope_changed


@pytest.mark.parametrize("name,display", [
    ("IPTS-28749_HB2A_EXP853_SCAN0033_026e0158107c7bbc", "HB-2A · IPTS-28749 · Exp 853 · Scan 33"),
    ("IPTS-38000_PG3_63764", "POWGEN · IPTS-38000 · Run 63764"),
    ("IPTS-34537_NOM_208518_BANK2_f7539ed36c037c34", "NOMAD · IPTS-34537 · Run 208518"),
    ("Custom sample result", "Custom sample result"),
])
def test_generated_live_run_names_have_readable_headings(name, display):
    assert _run_display_name(name) == display


def test_nomad_source_and_wavelength_labels_follow_the_selected_reduction_family():
    app=RadarPdNovaApp();state=app.server.state
    state.live_beamline='NOM';app._live_beamline_changed()
    state.powgen_ipts='21886';app._powgen_ipts_changed()
    state.powgen_source_subfolder='shared/autoNOM_example/GSAS'
    app._powgen_source_changed()
    assert state.powgen_source_directory=='/SNS/NOM/IPTS-21886/shared/autoNOM_example/GSAS'
    app._sync_powgen_dashboard_provenance()
    assert state.powgen_dashboard_wavelength=='Broadband neutron TOF'


@pytest.mark.parametrize('field,value', [
    ('powgen_source_subfolder', 'shared/autoNOM/GSAS'),
    ('powgen_ipts', 'IPTS-54321'), ('nomad_physical_bank', 3),
    ('nomad_profile_bank', 2), ('powgen_instrument_path', '/profiles/replacement.instprm'),
    ('powgen_instrument_dataset_id', 'replacement-profile'),
    ('snap_product_family', 'replacement-reduction'),
])
@pytest.mark.parametrize('beamline', ['NOM', 'SNAP'])
def test_supplied_profile_review_does_not_carry_to_another_source_context(field, value, beamline):
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(live_beamline=beamline, powgen_ipts='IPTS-12345',
        powgen_source_subfolder='shared/autoreduce', snap_product_family='',
        nomad_physical_bank=2, nomad_profile_bank=1,
        powgen_instrument_source='upload', powgen_instrument_path='/profiles/old.instprm',
        powgen_instrument_dataset_id='', nomad_profile_acknowledged=False)
    app.server = SimpleNamespace(state=state)
    app._nomad_profile_context_changed()
    state.nomad_profile_acknowledged = True
    state.powgen_ipts = '12345'
    app._nomad_profile_context_changed()
    assert state.nomad_profile_acknowledged, 'Equivalent IPTS formatting keeps the same reviewed context'
    setattr(state, field, value)
    app._nomad_profile_context_changed()
    assert not state.nomad_profile_acknowledged


def test_live_beamline_switch_clears_incompatible_inputs_and_results():
    app = RadarPdNovaApp()
    state = app.server.state
    state.powgen_processing_sample_ids = ['old-sample']
    state.powgen_instrument_dataset_id = 'old-profile'
    state.powgen_configuration_dataset_id = 'old-config'
    state.powgen_selected_scan = {'run_id':'PG3_42'}
    state.powgen_dashboard_metrics = [{'value':'99'}]
    state.powgen_scientific_rows = [{'run_id':'PG3_42'}]
    old_request = app._powgen_sample_request = object()
    state.live_beamline = 'NOM'
    app._live_beamline_changed()
    state.flush()
    assert state.live_beamline_label == 'NOMAD'
    assert len(state.powgen_bank_options) == 6
    assert state.powgen_source_subfolder == 'shared/autoreduce/multi_banks/GSAS'
    assert state.powgen_instrument_source == 'computer'
    assert not any(option['value']=='automatic' for option in state.powgen_instrument_source_options)
    assert not state.powgen_instrument_dataset_id and not state.powgen_configuration_dataset_id
    assert not state.powgen_processing_sample_ids and not state.powgen_processing_banks
    assert not state.powgen_selected_scan and not state.powgen_dashboard_metrics
    assert not state.powgen_scientific_rows and not state.nomad_profile_acknowledged
    assert app._powgen_sample_request is not old_request
    state.live_beamline = 'PG3'
    app._live_beamline_changed()
    assert state.powgen_instrument_source == 'automatic' and state.powgen_bank_scope == 'all'


def test_switching_draft_beamline_preserves_stopped_watch(monkeypatch):
    from radar_pd_nova.powgen_controller import PowgenExperimentSettings
    app = RadarPdNovaApp()
    state = app.server.state
    state.powgen_ipts = '32378'
    state.powgen_scientific_rows = [{'run_id': 'PG3_42'}]
    state.powgen_results_refresh_available = True
    state.experiment_result_view = 'webmon'
    controller = SimpleNamespace(settings=PowgenExperimentSettings(
        ipts='IPTS-32378', history_id='history', configuration_dataset_id='old-config',
        wavelength_angstrom=''))
    app._powgen_controller = controller
    monkeypatch.setattr(app, '_sync_powgen_rows', lambda **_: pytest.fail('draft switch rebuilt the watch'))
    monkeypatch.setattr(app, '_init_scan_interpretation', lambda: pytest.fail('draft switch erased watch interpretation'))
    monkeypatch.setattr(app, 'webmon_pause_stream', lambda: pytest.fail('draft switch paused watch acquisition'))

    state.live_beamline = 'NOM'
    app._live_beamline_changed()

    assert app._powgen_controller is controller
    assert state.powgen_scientific_rows == [{'run_id': 'PG3_42'}]
    assert state.experiment_result_view == 'webmon'
    assert state.powgen_dashboard_title == 'POWGEN · IPTS-32378'
    assert state.powgen_dashboard_scope_changed
    assert state.powgen_ipts == ''
    assert state.powgen_instrument_dataset_id == ''
    asyncio.run(app.start_powgen_monitoring())
    assert app._powgen_controller is controller
    assert 'Clear workspace' in state.error_message


def test_live_beamline_cannot_change_while_monitoring():
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(powgen_monitoring=True, live_beamline='NOM')
    app.server = SimpleNamespace(state=state)
    app._powgen_controller = SimpleNamespace(settings=SimpleNamespace(instrument='PG3'))
    app._live_beamline_changed()
    assert state.live_beamline == 'PG3' and 'Stop monitoring' in state.notice


def test_stale_nomad_preflight_cannot_restore_notices_into_powgen(tmp_path,monkeypatch):
    from dataclasses import replace
    from radar_pd_nova.live_beamlines import BEAMLINES
    app = RadarPdNovaApp()
    state = app.server.state
    state.live_beamline = 'NOM'
    app._live_beamline_changed()
    profile = tmp_path/'manual.instprm';profile.write_text('# user profile\n')
    state.powgen_ipts = '1'
    app._powgen_ipts_changed()
    state.powgen_configuration_dataset_id = 'config'
    state.live_configuration_source = 'history'
    state.powgen_instrument_path = str(profile)
    state.nomad_physical_bank = 5
    app.service = SimpleNamespace(load_configuration_dataset=lambda _: AnalysisConfig(radiation='neutron',instrument_mode='tof',sample_elements=['Si']))
    started, release = threading.Event(), threading.Event()
    def preflight(*args,**kwargs):
        started.set();assert release.wait(5)
        return {'ready':True,'quality_notices':['Old NOMAD notice'],'available_banks':[5]}
    monkeypatch.setitem(BEAMLINES,'NOM',replace(BEAMLINES['NOM'],preflight=preflight))
    async def check():
        task = asyncio.create_task(app.check_powgen_experiment())
        assert await asyncio.to_thread(started.wait,5), state.powgen_preflight_message
        state.live_beamline = 'PG3'
        app._live_beamline_changed()
        release.set()
        assert not await task
        assert not state.nomad_quality_notices and not state.powgen_preflight_ready
        assert state.live_beamline_label == 'POWGEN'
    asyncio.run(check())


def test_powgen_sample_discovery_discards_old_ipts_and_preserves_same_ipts_selection(monkeypatch):
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(powgen_ipts="35915", powgen_monitoring=False, powgen_sample_loading=False,
        powgen_processing_sample_ids=["A"], powgen_discovered_sample_options=[])
    app.server = SimpleNamespace(state=state)
    app._powgen_form_ipts = "IPTS-35915"
    started, release = threading.Event(), threading.Event()
    def discover(ipts, index, **kwargs):
        started.set()
        assert release.wait(5)
        return {"options":[{"value":"A","title":"A — Copper (1 scans)"}],"scan_count":1,"unidentified_count":0}
    monkeypatch.setattr("radar_pd_nova.app.discover_powgen_samples", discover)
    async def check():
        task = asyncio.create_task(app.refresh_powgen_samples())
        assert await asyncio.to_thread(started.wait, 5)
        assert state.powgen_sample_loading is True
        state.powgen_ipts = "IPTS-35915"
        app._powgen_ipts_changed()
        assert state.powgen_processing_sample_ids == ["A"]
        state.powgen_ipts = "IPTS-99999"
        app._powgen_ipts_changed()
        release.set()
        await task
        assert state.powgen_discovered_sample_options == []
        assert state.powgen_processing_sample_ids == []
        assert state.powgen_sample_loading is False
    asyncio.run(check())


def test_powgen_sample_discovery_populates_dropdown_and_unknown_count(monkeypatch):
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(powgen_ipts="35915", powgen_monitoring=False, powgen_sample_loading=False)
    app.server = SimpleNamespace(state=state)
    monkeypatch.setattr("radar_pd_nova.app.discover_powgen_samples", lambda *args, **kwargs: {
        "options":[{"value":"123","title":"123 — Copper (2 scans)"}],"scan_count":3,"unidentified_count":1})
    asyncio.run(app.refresh_powgen_samples())
    assert state.powgen_discovered_sample_options[0]["value"] == "123"
    assert state.powgen_sample_discovery_ipts == "IPTS-35915"
    assert "1 scans have no readable sample ID" in state.powgen_sample_message
    assert state.powgen_sample_loading is False


def test_ui_inventory_request_returns_before_discovery_and_keeps_uploads_available(monkeypatch):
    app=RadarPdNovaApp();state=app.server.state;state.powgen_ipts='1'
    entered,release=threading.Event(),threading.Event()
    def discover(*args,**kwargs):
        entered.set();assert release.wait(5)
        return {'options':[],'scan_count':1,'unidentified_count':1}
    monkeypatch.setattr('radar_pd_nova.app.discover_powgen_samples',discover)
    async def check():
        assert app.request_powgen_sample_refresh('1') is None
        assert await asyncio.to_thread(entered.wait,2)
        try:
            assert state.powgen_sample_loading
            assert app._powgen_sample_tasks
            state.notice='Another UI action completed while discovery was running'
            assert 'Another UI action' in state.notice
        finally:
            tasks=list(app._powgen_sample_tasks);release.set();await asyncio.gather(*tasks)
        await asyncio.sleep(0)
        assert not app._powgen_sample_tasks and not state.powgen_sample_loading
    asyncio.run(check())


def test_sample_discovery_progress_updates_ui_and_ignores_a_previous_experiment(monkeypatch):
    app=RadarPdNovaApp()
    state=app.server.state
    state.powgen_ipts='1'
    entered,release=threading.Event(),threading.Event()
    def discover(ipts,index,*,progress):
        progress(1,100)
        entered.set()
        assert release.wait(5)
        progress(100,100)
        return {'options':[],'scan_count':100,'unidentified_count':100}
    monkeypatch.setattr('radar_pd_nova.app.discover_powgen_samples',discover)
    async def check():
        task=asyncio.create_task(app.refresh_powgen_samples())
        try:
            assert await asyncio.to_thread(entered.wait,2)
            await asyncio.sleep(0)
            assert '1 of 100' in state.powgen_sample_message
            state.powgen_ipts='2'
            app._powgen_ipts_changed()
        finally:
            release.set()
            await task
        assert '100 of 100' not in state.powgen_sample_message
        assert state.powgen_discovered_sample_options==[]
    asyncio.run(check())


def test_refresh_after_typing_an_ipts_survives_the_queued_change_callback(monkeypatch):
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(powgen_ipts="35915", powgen_monitoring=False, powgen_sample_loading=False)
    app.server = SimpleNamespace(state=state)
    app._powgen_form_ipts = "IPTS-1"
    started, release = threading.Event(), threading.Event()

    def discover(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return {"options": [{"value": "A", "title": "A — real sample"}], "scan_count": 1, "unidentified_count": 0}

    monkeypatch.setattr("radar_pd_nova.app.discover_powgen_samples", discover)

    async def check():
        task = asyncio.create_task(app.refresh_powgen_samples())
        assert await asyncio.to_thread(started.wait, 5)
        app._powgen_ipts_changed()  # delayed input event after Refresh/blur
        release.set()
        await task
        assert state.powgen_discovered_sample_options[0]["value"] == "A"
        assert state.powgen_sample_discovery_ipts == "IPTS-35915"

    asyncio.run(check())


def test_sample_refresh_uses_the_visible_ipts_when_the_model_update_is_delayed(monkeypatch):
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(powgen_ipts="", powgen_monitoring=False, powgen_sample_loading=False)
    app.server = SimpleNamespace(state=state)

    def discover(ipts, index, **kwargs):
        assert ipts == "IPTS-35915"
        return {"options": [{"value": "A", "title": "A — real sample"}], "scan_count": 1, "unidentified_count": 0}

    monkeypatch.setattr("radar_pd_nova.app.discover_powgen_samples", discover)
    asyncio.run(app.refresh_powgen_samples("35915"))
    assert state.powgen_ipts == "35915"
    assert state.powgen_sample_discovery_ipts == "IPTS-35915"
    assert state.powgen_discovered_sample_options[0]["value"] == "A"


def test_selected_run_uid_accepts_vuetify_payload_shapes() -> None:
    assert selected_run_uid(["job-1"]) == "job-1"
    assert selected_run_uid({"value": ["job-2"]}) == "job-2"
    assert selected_run_uid([{"uid": "job-3"}]) == "job-3"
    assert selected_run_uid({"item": {"raw": {"uid": "job-4"}}}) == "job-4"
    assert selected_run_uid([]) == ""


def test_workflow_mode_change_collapses_previous_run_history() -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(history_panels=["history"], run_search="PG3_63802")
    app.server = SimpleNamespace(state=state)

    app._workflow_mode_changed()

    assert state.history_panels == []
    assert state.run_search == ""
    assert state.flush_count == 1


def test_form_edit_clears_stale_validation_error_and_rotates_submission() -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(
        busy=False,
        error_message="old validation error",
        form_revision=4,
        submission_token="old-token",
    )
    app.server = SimpleNamespace(state=state)

    app._submission_form_changed()

    assert state.error_message == ""
    assert state.form_revision == 5
    assert state.submission_token != "old-token"


def test_valid_configuration_save_clears_previous_validation_error() -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(error_message="old validation error", notice="")
    app.server = SimpleNamespace(state=state)
    app.service = SimpleNamespace(save_configuration=lambda _config: object())
    app._configuration = lambda _payload=None: AnalysisConfig(sample_elements=["Fe"])  # type: ignore[method-assign]
    app._register_utility = lambda _action: None  # type: ignore[method-assign]
    app.refresh_history = lambda: None  # type: ignore[method-assign]
    app._schedule_utility = lambda coroutine, _name: asyncio.run(coroutine)  # type: ignore[method-assign]

    app.save_current_configuration({})

    assert state.error_message == ""
    assert state.notice == "Reusable configuration saved to Galaxy History."
    assert state.flush_count >= 2


def test_loading_results_publishes_only_the_final_plot_figure(monkeypatch, tmp_path: Path) -> None:
    app = RadarPdNovaApp()
    state = app.server.state
    state.workspace_view = "monitor"
    state.file_search = "summary"
    state.show_technical_files = True
    app.service = SimpleNamespace(result_payload=lambda _record: {"summary": {}})
    app._powgen_controller = None

    class _Widget:
        def __init__(self) -> None:
            self.updates: list[object] = []

        def update(self, figure: object) -> None:
            self.updates.append(figure)

    primary = _Widget()
    gallery = _Widget()
    app._primary_plot_widget = primary
    app._plot_widget = gallery
    expected_figure = object()
    plot_path = str(tmp_path / "best.plotdata.json")
    view = {
        "mode": "full",
        "review_status": "",
        "metrics": [],
        "warnings": [],
        "phases": [],
        "phase_total": "-",
        "tables": [],
        "plots": [{"name": "Best refinement", "path": plot_path, "category": "Best refinement"}],
        "primary_plot_path": plot_path,
        "file_groups": [],
        "checkpoints": [],
        "rapid_stages": {
            "coarse_search": [],
            "lattice_nudge": [],
            "pattern_scoring": [],
            "final_refinement": [],
        },
        "top_refinements": [],
        "full_progression": [],
        "full_models": [],
    }
    monkeypatch.setattr(
        "radar_pd_nova.app.build_result_view",
        lambda *_args, **_kwargs: SimpleNamespace(to_state=lambda: view),
    )
    monkeypatch.setattr(
        "radar_pd_nova.app.load_plot_with_fallback",
        lambda _options, path: (path, {}, expected_figure),
    )
    record = RunRecord(
        uid="completed-with-plot",
        name="completed with plot",
        mode=AnalysisMode.FULL,
        history_id="history-1",
        status=RunStatus.OK,
        output_dir=str(tmp_path),
    )
    app.records = {record.uid: record}

    app._load_results(record)

    assert primary.updates == [expected_figure]
    assert gallery.updates == [expected_figure]
    assert state.file_search == ""
    assert state.show_technical_files is False


class _State(SimpleNamespace):
    def __init__(self, **values):
        defaults = {"result_owner_uid": "", "result_preview": False}
        defaults.update(values)
        super().__init__(**defaults)

    def flush(self) -> None:
        self.flush_count = getattr(self, "flush_count", 0) + 1


def _app_with_record(record: RunRecord) -> tuple[RadarPdNovaApp, _State]:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(
        run_selection=[],
        selected_run_uid="",
        selected_run_name="",
        selected_run_status="",
        selected_run_stage="",
        selected_run_progress=0,
        selected_run_message="",
        selected_run_console="",
        selected_run_loading=False,
        result_explorer_available=False,
        viewed_configuration="",
        active_page="runs",
        error_message="",
        notice="",
    )
    app.server = SimpleNamespace(state=state)
    app.records = {record.uid: record}
    app._opening_run_uid = None
    return app, state


def test_run_rows_disambiguate_repeated_scans_with_eastern_time_and_job_id() -> None:
    record = RunRecord(
        uid="job-2a64efc6f78b0ea3",
        galaxy_job_id="2a64efc6f78b0ea3",
        name="IPTS-37876_PG3_63798",
        mode=AnalysisMode.FULL,
        history_id="history-1",
        status=RunStatus.OK,
        created_utc="2026-08-25T21:14:18Z",
    )
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(run_rows=[])
    app.server = SimpleNamespace(state=state)
    app.records = {record.uid: record}

    app._sync_runs()

    assert state.run_rows[0]["created_display"] == "2026-08-25 17:14 EDT"
    assert state.run_rows[0]["job_short"] == "2a64efc6"


def test_selecting_completed_run_opens_results() -> None:
    record = RunRecord(
        uid="completed-1",
        name="completed run",
        mode=AnalysisMode.RAPID,
        history_id="history-1",
        status=RunStatus.OK,
    )
    app, state = _app_with_record(record)
    opened: list[str] = []
    app._open_record_results = lambda selected: opened.append(selected.uid)

    app._run_selection_changed([record.uid])

    assert state.selected_run_uid == record.uid
    assert state.result_explorer_available is False
    assert opened == [record.uid]


def test_result_explorer_is_available_only_with_a_complete_archive() -> None:
    record = RunRecord(
        uid="completed-archive",
        name="completed run with archive",
        mode=AnalysisMode.FULL,
        history_id="history-1",
        status=RunStatus.OK,
        output_dataset_ids={"results_archive": "archive-hda"},
    )
    app, state = _app_with_record(record)
    app._open_record_results = lambda selected: None

    app._run_selection_changed([record.uid])

    assert state.result_explorer_available is True


def test_selecting_another_run_clears_stale_gsasii_status() -> None:
    record = RunRecord(
        uid="completed-next",
        name="completed next run",
        mode=AnalysisMode.FULL,
        history_id="history-1",
        status=RunStatus.OK,
    )
    app, state = _app_with_record(record)
    state.selected_run_uid = "completed-previous"
    state.gsasii_launch_url = "/interactivetool/old"
    state.gsasii_session_status = "error"
    state.gsasii_status_message = "Galaxy did not publish a GPX collection for this run."

    app._select_record(record)

    assert state.gsasii_launch_url == ""
    assert state.gsasii_session_status == ""
    assert state.gsasii_status_message == ""


def test_selecting_active_run_keeps_run_monitor_visible() -> None:
    record = RunRecord(
        uid="running-1",
        name="running run",
        mode=AnalysisMode.FULL,
        history_id="history-1",
        status=RunStatus.RUNNING,
        stage="Lattice nudging",
        progress=42,
    )
    app, state = _app_with_record(record)
    opened: list[str] = []
    app._open_record_results = lambda selected: opened.append(selected.uid)

    app._run_selection_changed([record.uid])

    assert state.active_page == "runs"
    assert state.selected_run_stage == "Lattice nudging"
    assert state.selected_run_progress == 42
    assert state.workspace_view == "monitor"
    assert state.setup_collapsed is True
    assert [item["value"] for item in state.workspace_options] == ["monitor", "results", "plots", "files", "refinement"]
    assert opened == []


def test_monitor_timeline_uses_mode_specific_stages() -> None:
    rapid = RunRecord(
        uid="rapid-stage",
        name="rapid",
        mode=AnalysisMode.RAPID,
        history_id="history-1",
        status=RunStatus.RUNNING,
        stage="Pattern scoring",
        progress=70,
    )
    full = rapid.model_copy(update={"uid": "full-stage", "mode": AnalysisMode.FULL, "stage": "Refinement pass 2"})

    rapid_rows = RadarPdNovaApp._monitor_stage_rows(rapid)
    full_rows = RadarPdNovaApp._monitor_stage_rows(full)

    assert rapid_rows[3] == {"name": "Pattern scoring", "state": "active"}
    assert full_rows[3] == {"name": "Refinement passes", "state": "active"}


@pytest.mark.parametrize("status, stage, progress", [
    (RunStatus.QUEUED, "Preparing inputs or scheduling", 0),
    (RunStatus.QUEUED, "Waiting for compute", 3),
    (RunStatus.RUNNING, "Running on NDIP; stage details pending", 0),
    (RunStatus.RUNNING, "Starting RADAR-PD", 8),
    (RunStatus.ERROR, "Stopped", 100),
    (RunStatus.CANCELLED, "Stopped", 100),
])
def test_unobserved_stages_do_not_claim_scientific_progress(status, stage, progress):
    record = RunRecord(uid="pending", name="pending", mode=AnalysisMode.FULL,
        history_id="history-1", status=status, stage=stage, progress=progress)
    app, state = _app_with_record(record)
    app._select_record(record)
    assert not state.selected_run_progress_known
    assert all(row["state"] == "pending" for row in app._monitor_stage_rows(record))


def test_finished_job_marks_stages_complete_even_without_console():
    record = RunRecord(uid="done", name="done", mode=AnalysisMode.FULL,
        history_id="history-1", status=RunStatus.OK, result_status=ResultStatus.READY,
        stage="Results ready", progress=100)
    app, state = _app_with_record(record)
    app._select_record(record)
    assert state.selected_run_progress_known
    assert all(row["state"] == "complete" for row in app._monitor_stage_rows(record))


def test_new_run_hides_previous_scientific_values_even_if_header_already_changed():
    record = RunRecord(uid="negative", name="different measurement", mode=AnalysisMode.FULL,
                       history_id="history-1", status=RunStatus.RUNNING)
    app, state = _app_with_record(record)
    # submit_run sets the header UID before calling _select_record. The loaded
    # result's own identity must still invalidate the old positive values.
    state.selected_run_uid = record.uid
    state.result_owner_uid = "positive"
    state.result_metrics = [{"label": "Best Rwp", "value": "1.612%"}]
    state.phase_rows = [{"phase": "old positive", "weight_percent": 100}]
    state.result_warnings = ["old warning"]
    state.gsasii_launch_url = "/old-result-desktop"
    state.gsasii_session_status = "ready"
    app._select_record(record)
    assert state.result_owner_uid == ""
    assert not state.result_metrics and not state.phase_rows and not state.result_warnings
    assert not state.gsasii_launch_url and not state.gsasii_session_status


def test_server_completion_does_not_mark_uncollected_results_complete():
    record = RunRecord(uid="finished", name="new run", mode=AnalysisMode.FULL,
                       history_id="history-1", status=RunStatus.OK, stage="Results ready")
    app, state = _app_with_record(record)
    app._select_record(record)
    assert state.selected_run_stage == "Analysis complete; loading results"
    assert state.selected_result_status == "Loading"
    assert state.selected_run_progress == 100
    assert app._monitor_stage_rows(record)[-1] == {"name": "Result collection", "state": "active"}
    assert all(row["state"] == "complete" for row in app._monitor_stage_rows(record)[:-1])


def test_late_load_for_a_different_run_cannot_replace_visible_results():
    app = RadarPdNovaApp()
    state = app.server.state
    state.selected_run_uid = "current"
    state.result_owner_uid = "current"
    state.phase_rows = [{"phase": "current model"}]
    app.service = SimpleNamespace(result_payload=lambda _record: pytest.fail("Foreign load must be rejected"))
    old = RunRecord(uid="old", name="old", mode=AnalysisMode.FULL, history_id="history-1")
    app._load_results(old)
    assert state.result_owner_uid == "current"
    assert state.phase_rows == [{"phase": "current model"}]


def test_async_monitor_publishes_updates_on_the_event_loop(tmp_path) -> None:
    record = RunRecord(
        uid="monitor-1",
        name="monitored run",
        mode=AnalysisMode.RAPID,
        history_id="history-1",
        status=RunStatus.QUEUED,
        stage="Waiting for compute",
        progress=3,
    )

    class _Service:
        refresh_count = 0

        def refresh(self, current: RunRecord) -> RunRecord:
            self.refresh_count += 1
            if self.refresh_count == 1:
                current.status = RunStatus.RUNNING
                current.stage = "Pattern scoring"
                current.progress = 72
            else:
                current.status = RunStatus.OK
                current.stage = "Results ready"
                current.progress = 100
            return current

        def collect_results(self, current: RunRecord) -> RunRecord:
            current.output_dir = str(tmp_path / "run")
            current.message = "Results loaded"
            return current

    app = RadarPdNovaApp()
    app.service = _Service()
    app.records = {record.uid: record}
    app._monitored_uids = {record.uid}
    updates: list[tuple[RunStatus, str, int, str]] = []
    def capture(current):
        app.records[current.uid] = current
        updates.append((current.status, current.stage, current.progress, current.message))
    app._monitor_update = capture

    asyncio.run(app._monitor_record(record, poll_seconds=0))

    assert updates == [
        (RunStatus.RUNNING, "Pattern scoring", 72, ""),
        (RunStatus.OK, "Results ready", 100, ""),
        (RunStatus.OK, "Results ready", 100, "Results loaded"),
    ]
    assert record.uid not in app._monitored_uids


def test_history_search_preserves_selected_sibling_labels() -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    selected_data = {
        "id": "data-id",
        "name": "RADAR-PD diffraction data | pattern.dat",
        "display_name": "pattern.dat · data-id",
        "role": "diffraction",
        "generated": False,
    }
    state = _State(
        history_datasets=[selected_data],
        history_show_all=False,
        history_data_id="data-id",
        history_instrument_id="",
        history_main_cif_id="",
        history_database_id="",
        history_configuration_id="",
        library_builder_cif_ids=[],
    )
    app.server = SimpleNamespace(state=state)
    instrument = {
        "id": "instrument-id",
        "name": "RADAR-PD instrument profile | profile.instprm",
        "display_name": "profile.instprm · instrument-id",
        "role": "instrument",
        "generated": False,
    }

    app._apply_history_page([instrument], append=False)

    assert [item["id"] for item in state.history_data_datasets] == ["data-id"]
    assert [item["id"] for item in state.history_instrument_datasets] == ["instrument-id"]


@pytest.mark.parametrize('show_all',[False,True])
def test_live_snapshot_outputs_never_enter_input_selectors(show_all):
    from radar_pd_nova.galaxy_service import GalaxyService
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(history_datasets=[],history_show_all=show_all,history_data_id='',
        history_instrument_id='',history_main_cif_id='',history_database_id='',
        history_configuration_id='',library_builder_cif_ids=[])
    app.server = SimpleNamespace(state=state)
    names = ['RADAR-PD live snapshot response cache','RADAR-PD live snapshot result bundle',
             'RADAR-PD RADAR-PD live packet '+'a'*24+' | request-packet.zip',
             'RADAR-PD portable custom library | Fe_O.zip']
    items = [GalaxyService._history_dataset_item(dict(id=str(i),name=name,extension='zip',state='ok'))
             for i,name in enumerate(names)]
    app._apply_history_page(items,append=False)
    assert [item['name'] for item in state.history_archive_datasets] == [names[-1]]
    assert state.history_data_datasets == state.history_instrument_datasets == state.history_cif_datasets == []
    assert [item['id'] for item in state.history_datasets] == ['3']


def test_history_refresh_keeps_reusable_configurations_visible_after_large_upload() -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    newest = [
        {
            "id": f"cif-{index}",
            "name": f"candidate-{index}.cif",
            "display_name": f"candidate-{index}.cif",
            "role": "cif",
            "generated": False,
        }
        for index in range(100)
    ]
    configuration = {
        "id": "config-id",
        "name": "RADAR-PD configuration | run_radar_pd_config.yaml",
        "display_name": "run_radar_pd_config.yaml",
        "role": "configuration",
        "generated": True,
    }
    library = {
        "id": "library-id",
        "name": "Fe_Al custom library.zip",
        "display_name": "Fe_Al custom library",
        "role": "candidate_library",
        "generated": False,
    }
    portable_library = {**library, "id": "portable-library-id",
                        "name": "RADAR-PD portable custom library | Fe_V.zip"}

    class _Service:
        def search_history_datasets(self, *, query: str, **_kwargs):
            if not query or query == ".cif":
                return newest
            return [item for item in [configuration, library, portable_library]
                    if query.lower() in item["name"].lower()]

    state = _State(
        history_search="",
        history_offset=0,
        history_datasets=[],
        history_show_all=False,
        history_data_id="",
        history_instrument_id="",
        history_main_cif_id="",
        history_database_id="",
        history_configuration_id="",
        powgen_configuration_dataset_id="",
        powgen_main_cif_dataset_id="",
        library_builder_cif_ids=[],
        error_message="",
        notice="",
    )
    app.server = SimpleNamespace(state=state)
    app.service = _Service()

    app.refresh_history()

    assert [item["id"] for item in state.history_configuration_datasets] == ["config-id"]
    assert [item["id"] for item in state.history_archive_datasets] == ["library-id", "portable-library-id"]
    assert state.history_has_more is True
    assert state.flush_count == 1


@pytest.mark.parametrize("show_all", [False, True])
def test_history_refresh_finds_older_named_archives_and_configurations(show_all) -> None:
    from radar_pd_nova.galaxy_service import GalaxyService

    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    newest = [
        {
            "id": f"cache-{index}",
            "name": f"RADAR-PD live snapshot response cache | response-{index}.json",
            "extension": "json",
        }
        for index in range(100)
    ]
    older = [
        {"id": "named-library", "name": "er2o3-acceptance.zip", "extension": "zip"},
        {
            "id": "named-yaml",
            "name": "RADAR-PD configuration | er2o3-live-acceptance.yaml",
            "extension": "yaml",
        },
        {
            "id": "named-yml",
            "name": "RADAR-PD configuration | er2o3-live-acceptance.yml",
            "extension": "yml",
        },
        {
            "id": "portable-library",
            "name": "RADAR-PD portable custom library | Fe_O.zip",
            "extension": "zip",
        },
        {
            "id": "internal-packet",
            "name": "RADAR-PD RADAR-PD live packet " + "a" * 24 + " | request-packet.zip",
            "extension": "zip",
        },
        {
            "id": "internal-cif-bundle",
            "name": "RADAR-PD CIF source bundle | inputs_cif_sources.zip",
            "extension": "zip",
        },
    ]
    rows = [GalaxyService._history_dataset_item(row) for row in newest + older]

    class _Service:
        def search_history_datasets(self, *, query, limit, offset, include_generated):
            assert include_generated is True
            matching = [row for row in rows if query.lower() in row["name"].lower()]
            return matching[offset : offset + limit]

    state = _State(
        history_search="",
        history_offset=100,
        history_datasets=[],
        history_show_all=show_all,
        history_data_id="",
        history_instrument_id="",
        history_main_cif_id="",
        history_database_id="",
        history_configuration_id="",
        library_builder_cif_ids=[],
        error_message="",
        notice="",
    )
    app.server = SimpleNamespace(state=state)
    app.service = _Service()

    app.refresh_history()

    assert {item["id"] for item in state.history_archive_datasets} == {
        "named-library", "portable-library"
    }
    assert {item["id"] for item in state.history_configuration_datasets} == {
        "named-yaml", "named-yml"
    }
    assert len(state.history_datasets) == 4
    assert state.history_offset == 0
    assert state.history_has_more is True
    assert state.error_message == ""
    assert state.flush_count == 1


def test_use_configuration_restores_durable_galaxy_inputs_and_full_mode() -> None:
    inputs = InputSelection(
        source="upload",
        instrument_source="upload",
        data_path="/transient/pattern.gsa",
        data_dataset_id="data-id",
        instrument_path="/transient/profile.instprm",
        instrument_dataset_id="instrument-id",
        main_cif_path="/transient/main.cif",
        main_cif_dataset_id="main-id",
        database_archive_path="/transient/library.zip",
        database_dataset_id="library-id",
    )
    record = RunRecord(
        uid="reusable-full-run",
        name="FeVAl full run",
        mode=AnalysisMode.FULL,
        history_id="history-1",
        status=RunStatus.OK,
        config=AnalysisConfig(mode=AnalysisMode.FULL, sample_elements=["Fe", "V", "Al"]),
        inputs=inputs,
    )
    app, state = _app_with_record(record)
    state.selected_run_uid = record.uid
    state.input_source = "upload"
    state.instrument_source = "upload"
    state.main_cif_source = "upload"
    state.database_source = "archive"
    state.library_archive_source = "computer"
    state.data_path = "/stale/data.gsa"
    state.instrument_path = "/stale/profile.instprm"
    state.main_cif_path = "/stale/main.cif"
    state.database_archive_path = "/stale/library.zip"
    state.history_datasets = []
    state.history_show_all = False
    state.history_data_id = ""
    state.history_instrument_id = ""
    state.history_main_cif_id = ""
    state.history_database_id = ""
    state.history_configuration_id = ""
    state.powgen_configuration_dataset_id = ""
    state.powgen_database_dataset_id = ""
    state.powgen_main_cif_dataset_id = ""
    state.library_builder_cif_ids = []

    items = {
        "data-id": {
            "id": "data-id",
            "name": "RADAR-PD diffraction data | pattern.gsa",
            "display_name": "pattern.gsa · data-id",
            "role": "diffraction",
            "generated": True,
        },
        "instrument-id": {
            "id": "instrument-id",
            "name": "RADAR-PD instrument profile | profile.instprm",
            "display_name": "profile.instprm · instrument-id",
            "role": "instrument",
            "generated": True,
        },
        "main-id": {
            "id": "main-id",
            "name": "RADAR-PD main phase | main.cif",
            "display_name": "main.cif · main-id",
            "role": "cif",
            "generated": True,
        },
        "library-id": {
            "id": "library-id",
            "name": "RADAR-PD portable custom library | FeVAl.zip",
            "display_name": "FeVAl candidate library · library-id",
            "role": "candidate_library",
            "generated": False,
        },
    }
    app.service = SimpleNamespace(history_dataset_item=lambda dataset_id: items[dataset_id])

    app.use_selected_configuration()

    assert state.analysis_mode == "full"
    assert state.input_source == "galaxy"
    assert state.instrument_source == "galaxy"
    assert state.main_cif_source == "galaxy"
    assert state.database_source == "archive"
    assert state.library_archive_source == "galaxy"
    assert state.data_path == ""
    assert state.instrument_path == ""
    assert state.main_cif_path == ""
    assert state.database_archive_path == ""
    assert state.history_data_id == "data-id"
    assert state.history_instrument_id == "instrument-id"
    assert state.history_main_cif_id == "main-id"
    assert state.history_database_id == "library-id"
    assert state.history_data_datasets[0]["display_name"] == "pattern.gsa · data-id"
    assert state.history_instrument_datasets[0]["display_name"] == "profile.instprm · instrument-id"
    assert state.history_cif_datasets[0]["display_name"] == "main.cif · main-id"
    assert state.history_archive_datasets[0]["display_name"] == "FeVAl candidate library · library-id"
    assert "durable Galaxy inputs" in state.notice
    assert state.active_page == "setup"


def test_xray_mode_clears_neutron_only_setup_and_restores_options() -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(
        radiation="xray",
        instrument_mode="tof",
        input_source="ipts_browser",
        instrument_source="ipts",
        main_cif_source="ipts",
        use_facility_workspace=True,
        magnetic_precheck=True,
        use_builtin_cuka=True,
        busy=False,
        notice="",
    )
    app.server = SimpleNamespace(state=state)

    app._radiation_changed("xray")

    assert [item["value"] for item in state.instrument_mode_options] == ["auto", "cw"]
    assert [item["value"] for item in state.source_options] == ["upload", "galaxy"]
    assert [item["value"] for item in state.instrument_source_options] == ["upload", "galaxy"]
    assert [item["value"] for item in state.main_cif_source_options] == ["none", "upload", "galaxy"]
    assert state.instrument_mode == "auto"
    assert state.input_source == "upload"
    assert state.instrument_source == "upload"
    assert state.main_cif_source == "none"
    assert state.use_facility_workspace is False
    assert state.magnetic_precheck is False

    app._radiation_changed("neutron")

    assert [item["value"] for item in state.instrument_mode_options] == ["auto", "cw", "tof"]
    assert "ipts_browser" in [item["value"] for item in state.source_options]
    assert state.use_builtin_cuka is False


def test_radiation_change_clears_measurement_specific_restored_inputs() -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(
        radiation="xray",
        last_radiation="neutron",
        instrument_mode="auto",
        input_source="galaxy",
        instrument_source="galaxy",
        main_cif_source="galaxy",
        database_source="archive",
        library_archive_source="galaxy",
        data_path="pattern.gsa",
        history_data_id="neutron-pattern-id",
        remote_data_uri="gxfiles://pattern",
        facility_data_path="/SNS/PG3/pattern.gsa",
        facility_data_relative_path="shared/pattern.gsa",
        event_file_path="events.nxs",
        instrument_path="powgen.instprm",
        history_instrument_id="neutron-profile-id",
        remote_instrument_uri="gxfiles://profile",
        facility_instrument_path="/SNS/PG3/profile.instprm",
        facility_instrument_relative_path="shared/profile.instprm",
        database_archive_path="neutron-library.zip",
        history_database_id="neutron-library-id",
        history_main_cif_id="main-phase-id",
        use_facility_workspace=False,
        magnetic_precheck=False,
        use_builtin_cuka=False,
        busy=False,
        notice="",
    )
    app.server = SimpleNamespace(state=state)

    app._radiation_changed("xray")

    assert state.input_source == "galaxy"
    assert state.history_data_id == ""
    assert state.instrument_source == "upload"
    assert state.history_instrument_id == ""
    assert state.instrument_path == ""
    assert state.database_source == "builtin"
    assert state.history_database_id == ""
    assert state.database_archive_path == ""
    assert state.main_cif_source == "galaxy"
    assert state.history_main_cif_id == "main-phase-id"
    assert state.last_radiation == "xray"
    assert "Reselect the diffraction pattern" in state.notice


def test_applying_saved_configuration_preserves_compatible_inputs() -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(
        radiation="neutron",
        analysis_mode="rapid",
        instrument_mode="tof",
        input_source="galaxy",
        instrument_source="galaxy",
        main_cif_source="galaxy",
        database_source="archive",
        library_archive_source="galaxy",
        history_data_id="data-id",
        history_instrument_id="instrument-id",
        history_main_cif_id="main-id",
        history_database_id="library-id",
        use_facility_workspace=False,
        magnetic_precheck=False,
        busy=False,
        notice="",
        run_name="old name",
    )
    app.server = SimpleNamespace(state=state)
    config = AnalysisConfig(
        mode=AnalysisMode.FULL,
        radiation="xray",
        instrument_mode="cw",
        sample_elements=["Fe", "O"],
    )

    app._apply_configuration(config)

    assert state.analysis_mode == "full"
    assert state.radiation == "xray"
    assert state.instrument_mode == "cw"
    assert [item["value"] for item in state.instrument_mode_options] == ["auto", "cw"]
    assert [item["value"] for item in state.source_options] == ["upload", "galaxy"]
    assert state.input_source == "galaxy"
    assert state.instrument_source == "galaxy"
    assert state.main_cif_source == "galaxy"
    assert state.database_source == "archive"
    assert state.library_archive_source == "galaxy"
    assert state.history_data_id == "data-id"
    assert state.history_instrument_id == "instrument-id"
    assert state.history_main_cif_id == "main-id"
    assert state.history_database_id == "library-id"
    assert state.run_name == ""


def test_powgen_configuration_preview_shows_summary_and_exact_yaml() -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    config = AnalysisConfig(
        mode=AnalysisMode.FULL,
        sample_elements=["Fe", "Al", "V"],
        environment_elements=["V"],
        instrument_mode="tof",
        limits=(10000, 80000),
    )
    state = _State(
        powgen_configuration_dataset_id="",
        powgen_configuration_summary=[],
        powgen_configuration_yaml="",
        powgen_configuration_error="",
        powgen_configuration_title="",
        powgen_configuration_label="",
        history_configuration_datasets=[
            {"id": "config-id", "display_name": "FeVAl full configuration"}
        ],
    )
    app.server = SimpleNamespace(state=state)

    app._set_powgen_configuration_preview("config-id", config)

    assert state.powgen_configuration_label == "FeVAl full configuration"
    assert state.powgen_configuration_summary[0] == {"label": "Mode", "value": "Full"}
    assert "sample_elements:" in state.powgen_configuration_yaml
    assert "- Fe" in state.powgen_configuration_yaml
    assert "instrument_mode: tof" in state.powgen_configuration_yaml
    assert "created_utc" not in state.powgen_configuration_yaml


def test_saved_tof_configuration_warns_before_hb2a_use() -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(live_beamline='HB2A', history_configuration_datasets=[])
    app.server = SimpleNamespace(state=state)
    app._set_powgen_configuration_preview('ages-config', AnalysisConfig(
        radiation='neutron', instrument_mode='tof', sample_elements=['Er'], limits=(10000, 80000)))
    assert 'HB-2A needs neutron cw settings' in state.powgen_configuration_error
    assert state.powgen_configuration_summary


def test_standard_configuration_preview_shows_summary_and_exact_yaml() -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    config = AnalysisConfig(
        mode=AnalysisMode.RAPID,
        radiation="xray",
        instrument_mode="cw",
        sample_elements=["Fe", "O"],
        full_profile="quick",
    )
    state = _State(
        history_configuration_id="",
        history_configuration_summary=[],
        history_configuration_yaml="",
        history_configuration_error="",
        history_configuration_title="",
    )
    app.server = SimpleNamespace(state=state)

    app._set_history_configuration_preview("config-id", config)

    assert state.history_configuration_id == "config-id"
    assert state.history_configuration_title == "Rapid configuration details"
    assert state.history_configuration_summary[0] == {"label": "Mode", "value": "Rapid"}
    assert {"label": "Measurement", "value": "X-ray / CW"} in state.history_configuration_summary
    assert "sample_elements:" in state.history_configuration_yaml
    assert "- Fe" in state.history_configuration_yaml
    assert "created_utc" not in state.history_configuration_yaml


def test_powgen_completed_scan_projects_scientific_summary_into_dashboard() -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(
        powgen_rows=[],
        powgen_scientific_rows=[],
        powgen_all_scientific_rows=[],
        powgen_sample_options=[],
        powgen_selected_samples=[],
        powgen_selected_phase_labels=[],
        powgen_x_axis="run_number",
        powgen_selected_run_id="",
    )
    app.server = SimpleNamespace(state=state)
    completed_run = SimpleNamespace(
        run_number=63802,
        source_path="/SNS/PG3/IPTS-37876/shared/autoreduce/PG3_63802.gsa",
        galaxy_result_ids=["result-1"],
        scientific_summary={
            "rwp": 8.25,
            "elapsed_seconds": 31.0,
            "analysis_mode": "full",
            "phases": [
                {
                    "phase": "Al Fe2 V",
                    "space_group": "F m -3 m (225)",
                    "weight_percent": 100.0,
                }
            ],
        },
        scan_metadata={
            "sample_id": "118400",
            "sample_name": "Fe2VAl Base Alloy",
            "temperature": {"value": 193.657, "unit": "K", "source": "NeXus"},
        },
        error="",
        galaxy_job_id="job-1",
    )
    app._powgen_controller = SimpleNamespace(
        state=SimpleNamespace(
            submitted={},
            failed={},
            completed={"PG3_63802": completed_run},
            discovered={},
        ),
        settings=SimpleNamespace(max_active_jobs=5),
        records={},
        source_directory=Path("/SNS/PG3/IPTS-37876/shared/autoreduce"),
    )
    app._powgen_phase_widget = None
    app._powgen_quality_widget = None
    app._powgen_heatmap_widget = None
    app._update_powgen_dashboard_figures = lambda rows: None  # type: ignore[method-assign]

    app._sync_powgen_rows()

    assert state.powgen_rows[0]["status"] == "Completed"
    assert state.powgen_dashboard_metrics[0]["value"] == "1"
    phase = state.powgen_scientific_rows[0]["phases"][0]
    assert phase["phase"] == "AlFe2V"
    assert phase["label"] == "AlFe2V (SG Fm-3m (225))"
    assert "1 with unknown or incomplete" in state.powgen_convergence_notice
    # A finished server job can still be waiting for its first artifact read.
    # Keep that distinction visible without changing its scientific job state.
    completed_run.scientific_summary = {}
    app._sync_powgen_rows()
    assert state.powgen_rows[0]["status"] == "Loading results"
    assert "No new refinement is needed" in state.powgen_rows[0]["detail"]
    assert not state.powgen_scientific_rows
    assert state.powgen_convergence_notice == ""


def test_powgen_axis_toggle_replaces_scan_map_with_temperature_tiles() -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    rows = [
        {
            "run_id": "PG3_10",
            "run_number": 10,
            "rwp": 8.0,
            "metadata": {"temperature": {"value": 4.0, "unit": "K"}},
            "phases": [{"label": "Trace phase", "weight_percent": 3.0}],
        },
        {
            "run_id": "PG3_11",
            "run_number": 11,
            "rwp": 9.0,
            "metadata": {"temperature": {"value": 300.0, "unit": "K"}},
            "phases": [{"label": "Trace phase", "weight_percent": 6.0}],
        },
    ]
    state = _State(
        powgen_x_axis="run_number",
        powgen_x_axis_options=[
            {"title": "Scan number", "value": "run_number"},
            {"title": "Sample temperature (K)", "value": "temperature"},
        ],
        powgen_scientific_rows=rows,
        powgen_selected_phase_labels=["Trace phase"],
    )
    app.server = SimpleNamespace(state=state)

    class _Widget:
        def __init__(self) -> None:
            self.updates: list[object] = []

        def update(self, figure: object) -> None:
            self.updates.append(figure)

    app._powgen_phase_widget = _Widget()
    app._powgen_quality_widget = _Widget()
    app._powgen_heatmap_widget = _Widget()

    app.update_powgen_dashboard_axis("temperature")

    assert state.powgen_x_axis == "temperature"
    temperature_map = app._powgen_heatmap_widget.updates[-1]
    assert temperature_map.layout.xaxis.type == "linear"
    assert list(temperature_map.data[0].x) == [4.0, 300.0]
    assert temperature_map.data[0].type == "scatter"

    app.update_powgen_dashboard_axis("run_number")

    scan_map = app._powgen_heatmap_widget.updates[-1]
    assert scan_map.layout.xaxis.type == "category"
    assert list(scan_map.data[0].x) == ["10", "11"]
    assert state.flush_count == 2


def test_open_powgen_completed_scan_rehydrates_restored_galaxy_record() -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    restored = RunRecord(
        uid="job-1",
        galaxy_job_id="job-1",
        name="IPTS-37876_PG3_63802",
        mode=AnalysisMode.FULL,
        history_id="history-1",
        status=RunStatus.QUEUED,
        stage="Recovering Galaxy job",
    )
    refreshed = restored.model_copy(deep=True)
    refreshed.status = RunStatus.OK
    refreshed.analysis_status = RunStatus.OK
    refreshed.output_dataset_ids = {
        "summary": "summary-hda",
        "results_archive": "archive-hda",
    }
    state = _State(powgen_selected_run_id="PG3_63802", error_message="")
    app.server = SimpleNamespace(state=state)
    app.service = SimpleNamespace(refresh=lambda record: refreshed)
    controller = SimpleNamespace(
        records={"PG3_63802": restored},
        state=SimpleNamespace(completed={"PG3_63802": SimpleNamespace()}),
    )
    app._powgen_controller = controller
    app.records = {}
    selected: list[RunRecord] = []
    opened: list[RunRecord] = []
    app._select_record = selected.append  # type: ignore[method-assign]
    app._open_record_results = opened.append  # type: ignore[method-assign]

    app.open_powgen_selected_run()

    assert controller.records["PG3_63802"] is refreshed
    assert app.records["job-1"] is refreshed
    assert selected == [refreshed]
    assert opened == [refreshed]
    assert state.error_message == ""


def test_run_configuration_prefers_published_resolved_yaml(tmp_path: Path) -> None:
    output = tmp_path / "result"
    output.mkdir()
    resolved = output / "resolved_config.yaml"
    resolved.write_text(
        "$schema: radar-pd-config/v1\ncreated_utc: 2026-08-24T04:21:26Z\nanalysis:\n  mode: full\n",
        encoding="utf-8",
    )
    record = RunRecord(
        uid="run-with-resolved-config",
        name="resolved run",
        mode=AnalysisMode.FULL,
        history_id="history-1",
        status=RunStatus.OK,
        output_dir=str(output),
        config=AnalysisConfig(sample_elements=["Fe"], mode=AnalysisMode.RAPID),
    )

    rendered = RadarPdNovaApp._record_configuration_yaml(record)

    assert "created_utc: 2026-08-24T04:21:26Z" in rendered
    assert "mode: full" in rendered
    assert "mode: rapid" not in rendered


def test_run_provenance_carries_configuration_and_library_names_forward() -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(
        application_version="v0.3.79",
        history_datasets=[
            {"id": "config-id", "display_name": "FeVAl full configuration"},
            {"id": "library-id", "display_name": "FeVAl candidate family"},
        ],
    )
    app.server = SimpleNamespace(state=state)
    app._dataset_label_cache = {}
    record = RunRecord(
        uid="provenance-run",
        name="provenance run",
        mode=AnalysisMode.FULL,
        history_id="history-1",
        status=RunStatus.OK,
        input_dataset_ids={"configuration": "config-id"},
        config=AnalysisConfig(
            sample_elements=["Fe", "V", "Al"],
            mode=AnalysisMode.FULL,
            instrument_mode="tof",
        ),
        inputs=InputSelection(
            source="upload",
            data_path="pattern.gsa",
            instrument_path="profile.instprm",
            database_dataset_id="library-id",
        ),
    )

    provenance = {item["label"]: item["value"] for item in app._run_provenance(record)}

    assert provenance["Saved configuration"] == "FeVAl full configuration"
    assert provenance["Analysis profile"] == "Full / Neutron / TOF"
    assert provenance["Candidate library"] == "FeVAl candidate family"


def test_phantom_checkpoint_is_not_exposed_as_gsasii_action(tmp_path: Path) -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    record = RunRecord(
        uid="job-with-phantom-gpx",
        name="old result",
        mode=AnalysisMode.FULL,
        history_id="history-1",
        status=RunStatus.OK,
    )
    app.records = {record.uid: record}
    rows = [
        {
            "id": "checkpoint-0",
            "path": "",
            "local_available": False,
            "handoff_available": True,
            "galaxy_element_name": "02_Main_phase_anchor",
        }
    ]

    assert app._launchable_checkpoint_rows(record, rows) == []


def test_real_galaxy_checkpoint_collection_enables_gsasii_action() -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    record = RunRecord(
        uid="job-with-real-gpx",
        name="new result",
        mode=AnalysisMode.FULL,
        history_id="history-1",
        status=RunStatus.OK,
        output_dataset_ids={"gpx_projects": "gpx-collection"},
    )
    app.records = {record.uid: record}
    rows = [{"id": "checkpoint-0", "path": "", "local_available": False}]

    launchable = app._launchable_checkpoint_rows(record, rows)

    assert record.output_dataset_ids["gpx_projects"] == "gpx-collection"
    assert launchable[0]["handoff_available"] is True
    assert launchable[0]["local_available"] is False


def test_archived_local_gpx_enables_action_without_collection(tmp_path: Path) -> None:
    project = tmp_path / "accepted.gpx"
    project.write_bytes(b"GPX")
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    record = RunRecord(
        uid="job-with-local-gpx",
        name="archived result",
        mode=AnalysisMode.FULL,
        history_id="history-1",
        status=RunStatus.OK,
    )
    app.records = {record.uid: record}

    launchable = app._launchable_checkpoint_rows(
        record,
        [{"id": "checkpoint-0", "path": str(project), "local_available": True}],
    )

    assert launchable[0]["local_available"] is True


def test_powgen_main_cif_can_be_reused_from_galaxy_history() -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(
        powgen_main_cif_source="galaxy",
        powgen_main_cif_dataset_id="cif-dataset-1",
        powgen_main_cif_path="",
    )
    app.server = SimpleNamespace(state=state)

    assert app._resolve_powgen_main_cif_id() == "cif-dataset-1"


def test_powgen_main_cif_upload_is_saved_and_selected(tmp_path) -> None:
    cif_path = tmp_path / "known_phase.cif"
    cif_path.write_text("data_known_phase\n", encoding="utf-8")
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(
        powgen_main_cif_source="computer",
        powgen_main_cif_dataset_id="",
        powgen_main_cif_path=str(cif_path),
        notice="",
    )
    app.server = SimpleNamespace(state=state)
    uploads: list[tuple[Path, str]] = []

    class _Service:
        def upload_document(self, path: Path, *, label: str) -> str:
            uploads.append((path, label))
            return "uploaded-cif-1"

    app.service = _Service()
    app.refresh_history = lambda: None

    assert app._resolve_powgen_main_cif_id() == "uploaded-cif-1"
    assert uploads == [(cif_path, "POWGEN main phase CIF")]
    assert state.powgen_main_cif_source == "galaxy"
    assert state.powgen_main_cif_dataset_id == "uploaded-cif-1"
    assert "known_phase.cif" in state.notice


def test_powgen_instrument_profile_can_be_reused_from_galaxy_history() -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(
        powgen_instrument_source="galaxy",
        powgen_instrument_dataset_id="instrument-dataset-1",
        powgen_instrument_path="",
    )
    app.server = SimpleNamespace(state=state)

    assert app._resolve_powgen_instrument_profile_id() == "instrument-dataset-1"


def test_powgen_instrument_profile_upload_is_saved_and_selected(tmp_path) -> None:
    profile_path = tmp_path / "2011A_bank2.instprm"
    profile_path.write_text("# GSAS-II profile\n", encoding="utf-8")
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(
        powgen_instrument_source="computer",
        powgen_instrument_dataset_id="",
        powgen_instrument_path=str(profile_path),
        powgen_instrument_label="",
        notice="",
    )
    app.server = SimpleNamespace(state=state)
    uploads: list[tuple[Path, str]] = []

    class _Service:
        def upload_document(self, path: Path, *, label: str) -> str:
            uploads.append((path, label))
            return "uploaded-instrument-1"

    app.service = _Service()
    app.refresh_history = lambda: None

    assert app._resolve_powgen_instrument_profile_id() == "uploaded-instrument-1"
    assert uploads == [(profile_path, "POWGEN instrument profile")]
    assert state.powgen_instrument_source == "galaxy"
    assert state.powgen_instrument_dataset_id == "uploaded-instrument-1"
    assert state.powgen_instrument_label == "2011A_bank2.instprm"
    assert "2011A_bank2.instprm" in state.notice


def test_powgen_preflight_passes_uploaded_instrument_profile_to_resolution(
    tmp_path, monkeypatch
) -> None:
    profile_path = tmp_path / "2011A_bank2.instprm"
    profile_path.write_text("# GSAS-II profile\n", encoding="utf-8")
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(
        powgen_preflight_status="idle",
        powgen_preflight_ready=False,
        powgen_preflight_checked="Not checked",
        powgen_preflight_message="",
        powgen_preflight_details=[],
        powgen_profile_error="",
        powgen_ipts="IPTS-12000",
        powgen_configuration_dataset_id="config-hda",
        powgen_backfill_mode="latest_5",
        powgen_instrument_source="computer",
        powgen_instrument_path=str(profile_path),
        powgen_instrument_dataset_id="",
        powgen_instrument_label="",
        powgen_main_cif_source="none",
        powgen_main_cif_path="",
        powgen_main_cif_dataset_id="",
        powgen_wavelength="1.5",
        powgen_source_directory="",
        powgen_database_dataset_id="",
        powgen_configuration_label="",
        powgen_database_label="",
        powgen_backfill_options=[{"title": "Latest 5", "value": "latest_5"}],
        history_configuration_datasets=[{"id": "config-hda", "display_name": "Legacy config"}],
        history_archive_datasets=[],
        history_cif_datasets=[],
        history_instrument_datasets=[],
        application_version="v0.3.91",
        powgen_message="",
        error_message="",
    )
    app.server = SimpleNamespace(state=state)
    config = AnalysisConfig(mode=AnalysisMode.RAPID, sample_elements=["Fe", "V", "Al"])
    app.service = SimpleNamespace(load_configuration_dataset=lambda _dataset_id: config,
                                  galaxy_url="https://local.invalid", history_id="local-history")
    app._set_powgen_configuration_preview = lambda *_args: None
    captured: dict[str, object] = {}

    def fake_preflight(ipts, **kwargs):
        captured.update({"ipts": ipts, **kwargs})
        return {
            "ready": True,
            "source_directory": "/SNS/PG3/IPTS-12000/shared/autoreduce",
            "scan_count": 1,
            "first_run": "PG3_10000",
            "latest_run": "PG3_10000",
            "latest_file": "PG3_10000.gsa",
            "latest_start_time": "2026-01-01T00:00:00Z",
            "sample_display": "Legacy sample",
            "metadata_resolution": [{"run_number":10000, "status":"resolved", "sample_id":"legacy-sample"}],
            "temperature_display": "300 K",
            "detected_wavelength": "1.5",
            "selected_wavelength": "1.5",
            "wavelength_source": "Detected from NeXus metadata",
            "profile_filename": "2011A_bank2.instprm",
            "profile_source": "User-supplied GSAS-II profile",
            "profile_error": "",
            "message": "Ready",
        }

    monkeypatch.setattr("radar_pd_nova.app.preflight_powgen_experiment", fake_preflight)
    monkeypatch.setattr("radar_pd_nova.app.discover_powgen_samples", lambda *args, **kwargs: {"metadata_resolution": [], "metadata_notices": []})

    assert asyncio.run(app.check_powgen_experiment()) is True, state.powgen_preflight_message
    assert captured["instrument_profile_name"] == "2011A_bank2.instprm"
    assert state.powgen_instrument_label == "2011A_bank2.instprm"
    assert state.powgen_preflight_ready is True
    profile_row = next(
        row for row in state.powgen_preflight_details if row["label"] == "Instrument profile"
    )
    assert profile_row["value"] == "2011A_bank2.instprm - User-supplied GSAS-II profile"


def test_integrated_library_builder_bundles_reusable_history_cifs(tmp_path) -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(
        library_builder_cif_ids=["cif-1", "cif-2"],
        library_builder_local_paths=[],
        library_builder_name="Y Fe Si candidates",
        library_builder_mode="mini",
        library_builder_active=False,
        library_builder_status="idle",
        library_builder_progress=0,
        library_builder_built_count=0,
        library_builder_skipped_count=0,
        library_builder_message="",
        radiation="neutron",
        database_source="custom_mini",
        error_message="",
    )
    app.server = SimpleNamespace(state=state)
    downloaded: list[str] = []
    uploads: list[tuple[str, str, str]] = []
    submitted: list[dict[str, object]] = []

    class _Service:
        def _dataset_metadata(self, dataset_id: str):
            return {"name": f"{dataset_id}.cif"}

        def _download_dataset(self, dataset_id: str, destination: Path) -> None:
            downloaded.append(dataset_id)
            destination.write_text(
                "\n".join(
                    (
                        f"data_{dataset_id}",
                        "_cell_length_a 2.86",
                        "_cell_length_b 2.86",
                        "_cell_length_c 2.86",
                        "_cell_angle_alpha 90",
                        "_cell_angle_beta 90",
                        "_cell_angle_gamma 90",
                    )
                ),
                encoding="utf-8",
            )

        def _upload_one(self, key: str, path: str, label: str):
            uploads.append((key, path, label))
            return key, "bundle-1"

    app.service = _Service()

    async def _submit(**kwargs):
        submitted.append(kwargs)
        return UtilityActionRecord(
            uid="utility-1",
            tool_id=str(kwargs["tool_id"]),
            name=str(kwargs["name"]),
            status=RunStatus.OK,
        )

    app._submit_utility_action = _submit  # type: ignore[method-assign]
    app._schedule_utility = lambda coroutine, _name: asyncio.run(coroutine)  # type: ignore[method-assign]

    app.build_candidate_library()

    assert downloaded == ["cif-1", "cif-2"]
    assert len(uploads) == 1
    assert submitted[0]["inputs"] == {
        "cif_archive": {"dataset_id": "bundle-1"},
        "library_name": "Y Fe Si candidates",
        "library_mode": "mini",
        "radiation": "neutron",
        "overwrite": "",
    }
    assert state.library_builder_active is False


def test_integrated_library_builder_uploads_one_bundle_for_many_local_cifs(tmp_path) -> None:
    cif = b"""data_Fe
_cell_length_a 2.86
_cell_length_b 2.86
_cell_length_c 2.86
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
"""
    paths = []
    for index in range(3):
        path = tmp_path / f"Fe_{index}.cif"
        path.write_bytes(cif + f"# {index}\n".encode())
        paths.append(str(path))
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(
        library_builder_cif_ids=[],
        library_builder_local_paths=paths,
        library_builder_name="Fe candidates",
        library_builder_mode="mini",
        library_builder_active=False,
        library_builder_status="idle",
        library_builder_progress=0,
        library_builder_built_count=0,
        library_builder_skipped_count=0,
        library_builder_failure_rows=[],
        library_builder_message="",
        radiation="neutron",
        database_source="custom_augmented",
        error_message="",
    )
    app.server = SimpleNamespace(state=state)
    uploads: list[tuple[str, str, str]] = []
    submitted: list[dict[str, object]] = []

    class _Service:
        def _upload_one(self, key: str, path: str, label: str):
            uploads.append((key, path, label))
            return key, "bundle-1"

    app.service = _Service()

    async def _submit(**kwargs):
        submitted.append(kwargs)
        return UtilityActionRecord(uid="utility-2", tool_id=str(kwargs["tool_id"]), name=str(kwargs["name"]), status=RunStatus.OK)

    app._submit_utility_action = _submit  # type: ignore[method-assign]
    app._schedule_utility = lambda coroutine, _name: asyncio.run(coroutine)  # type: ignore[method-assign]

    app.build_candidate_library()

    assert len(uploads) == 1
    assert uploads[0][0] == "library_cif_bundle"
    assert submitted[0]["inputs"] == {
        "cif_archive": {"dataset_id": "bundle-1"},
        "library_name": "Fe candidates",
        "library_mode": "augmented",
        "radiation": "neutron",
        "overwrite": "",
    }


def test_selected_checkpoint_starts_native_gsasii_session() -> None:
    record = RunRecord(
        uid="run-with-gpx",
        name="completed run",
        mode=AnalysisMode.FULL,
        history_id="history",
        status=RunStatus.OK,
        output_dataset_ids={"gpx_projects": "gpx-collection"},
    )
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(
        selected_run_uid=record.uid,
        selected_checkpoint="checkpoint-0",
        checkpoint_rows=[
            {
                "id": "checkpoint-0",
                "path": "",
                "galaxy_element_name": "Accepted_model_after_pass_2.gpx",
                "published_sha256": hashlib.sha256(b'published GPX').hexdigest(),
            }
        ],
        gsasii_launch_url="",
        gsasii_session_status="",
        notice="",
        error_message="",
    )
    app.server = SimpleNamespace(state=state)
    app.records = {record.uid: record}
    app.service = SimpleNamespace(
        collection_elements=lambda collection_id: [
            {"id": "accepted-gpx", "name": "Accepted_model_after_pass_2.gpx"}
        ],
        _download_dataset=lambda _id, path, **_kwargs: path.write_bytes(b'published GPX'),
    )
    submitted: list[dict[str, object]] = []

    async def _submit(**kwargs):
        submitted.append(kwargs)
        return UtilityActionRecord(
            uid="gsasii-action",
            tool_id=str(kwargs["tool_id"]),
            name=str(kwargs["name"]),
            status=RunStatus.RUNNING,
        )

    app._submit_utility_action = _submit  # type: ignore[method-assign]
    app._schedule_utility = lambda coroutine, _name: asyncio.run(coroutine)  # type: ignore[method-assign]

    app.open_selected_checkpoint_in_gsasii()

    assert state.gsasii_session_status == "starting"
    assert submitted[0]["tool_id"] == GSASII_INTERACTIVE_TOOL_ID
    assert submitted[0]["inputs"] == {
        "project_source|source_kind": "single",
        "project_source|gpx_project": {"dataset_id": "accepted-gpx"},
    }


def test_selected_checkpoint_does_not_substitute_when_galaxy_omits_element_view() -> None:
    record = RunRecord(
        uid="run-with-gpx-shell",
        name="IPTS-37876_PG3_63802",
        mode=AnalysisMode.FULL,
        history_id="history",
        status=RunStatus.OK,
        output_dataset_ids={"gpx_projects": "gpx-collection"},
    )
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(
        selected_run_uid=record.uid,
        selected_checkpoint="checkpoint-0",
        checkpoint_rows=[
            {
                "id": "checkpoint-0",
                "name": "Seq final main polished (GPX)",
                "path": "",
                "galaxy_element_name": "02_Main_phase_anchor",
                "published_sha256": hashlib.sha256(b'published GPX').hexdigest(),
            }
        ],
        gsasii_launch_url="",
        gsasii_session_status="",
        notice="",
        error_message="stale error",
    )
    app.server = SimpleNamespace(state=state)
    app.records = {record.uid: record}
    app.service = SimpleNamespace(collection_elements=lambda collection_id: [])
    submitted: list[dict[str, object]] = []

    async def _submit(**kwargs):
        submitted.append(kwargs)
        return UtilityActionRecord(
            uid="gsasii-action",
            tool_id=str(kwargs["tool_id"]),
            name=str(kwargs["name"]),
            status=RunStatus.RUNNING,
        )

    app._submit_utility_action = _submit  # type: ignore[method-assign]
    app._schedule_utility = lambda coroutine, _name: asyncio.run(coroutine)  # type: ignore[method-assign]

    app.open_selected_checkpoint_in_gsasii()

    assert state.gsasii_session_status == "error"
    assert "could not be matched" in state.error_message
    assert submitted == []


def test_selected_checkpoint_recovers_collection_id_from_job_outputs() -> None:
    record = RunRecord(
        uid="recovered-run-without-gpx-id",
        galaxy_job_id="analysis-job",
        name="IPTS-37876_PG3_63802",
        mode=AnalysisMode.FULL,
        history_id="history",
        status=RunStatus.OK,
        output_dataset_ids={},
    )
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(
        selected_run_uid=record.uid,
        selected_checkpoint="checkpoint-0",
        checkpoint_rows=[
            {
                "id": "checkpoint-0",
                "name": "Seq final main polished (GPX)",
                "path": "",
                "galaxy_element_name": "02_Main_phase_anchor",
                "published_sha256": hashlib.sha256(b'published GPX').hexdigest(),
            }
        ],
        gsasii_launch_url="",
        gsasii_session_status="",
        notice="",
        error_message="",
    )
    app.server = SimpleNamespace(state=state)
    app.records = {record.uid: record}
    requested_jobs: list[str] = []
    app.service = SimpleNamespace(
        job_output_ids=lambda job_id: requested_jobs.append(job_id)
        or {"gpx_projects": "recovered-gpx-collection"},
        collection_elements=lambda collection_id: [
            {"id": "main-anchor-gpx", "name": "02_Main_phase_anchor"}
        ],
        _download_dataset=lambda _id, path, **_kwargs: path.write_bytes(b'published GPX'),
    )
    submitted: list[dict[str, object]] = []

    async def _submit(**kwargs):
        submitted.append(kwargs)
        return UtilityActionRecord(
            uid="gsasii-action",
            tool_id=str(kwargs["tool_id"]),
            name=str(kwargs["name"]),
            status=RunStatus.RUNNING,
        )

    app._submit_utility_action = _submit  # type: ignore[method-assign]
    app._schedule_utility = lambda coroutine, _name: asyncio.run(coroutine)  # type: ignore[method-assign]

    app.open_selected_checkpoint_in_gsasii()

    assert requested_jobs == ["analysis-job"]
    assert record.output_dataset_ids["gpx_projects"] == "recovered-gpx-collection"
    assert state.gsasii_session_status == "starting"
    assert submitted[0]["inputs"] == {
        "project_source|source_kind": "single",
        "project_source|gpx_project": {"dataset_id": "main-anchor-gpx"},
    }


def test_monitor_checkpoint_is_published_before_native_gsasii_launch(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "Seq_final_main_polished.gpx"
    checkpoint_path.write_bytes(b"GSAS-II project")
    record = RunRecord(
        uid="monitor-run-with-archive-gpx",
        galaxy_job_id="monitor-job",
        name="IPTS-37876_PG3_63802",
        mode=AnalysisMode.FULL,
        history_id="history",
        status=RunStatus.OK,
        output_dataset_ids={},
    )
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(
        selected_run_uid=record.uid,
        selected_checkpoint="checkpoint-0",
        checkpoint_rows=[
            {
                "id": "checkpoint-0",
                "name": "Seq final main polished (GPX)",
                "path": str(checkpoint_path),
                "galaxy_element_name": "Seq_final_main_polished",
            }
        ],
        gsasii_launch_url="",
        gsasii_session_status="",
        notice="",
        error_message="stale error",
    )
    app.server = SimpleNamespace(state=state)
    app.records = {record.uid: record}
    uploads: list[tuple[Path, str]] = []
    app.service = SimpleNamespace(
        job_output_ids=lambda _job_id: {},
        upload_document=lambda path, *, label: uploads.append((Path(path), label)) or "uploaded-gpx",
    )
    submitted: list[dict[str, object]] = []

    async def _submit(**kwargs):
        submitted.append(kwargs)
        return UtilityActionRecord(
            uid="gsasii-action",
            tool_id=str(kwargs["tool_id"]),
            name=str(kwargs["name"]),
            status=RunStatus.RUNNING,
        )

    app._submit_utility_action = _submit  # type: ignore[method-assign]
    app._schedule_utility = lambda coroutine, _name: asyncio.run(coroutine)  # type: ignore[method-assign]

    app.open_selected_checkpoint_in_gsasii()

    assert uploads == [(checkpoint_path, "GSAS-II checkpoint IPTS-37876_PG3_63802")]
    assert state.error_message == ""
    assert submitted[0]["inputs"] == {
        "project_source|source_kind": "single",
        "project_source|gpx_project": {"dataset_id": "uploaded-gpx"},
    }

    state.gsasii_session_status = ""
    app.open_selected_checkpoint_in_gsasii()

    assert len(uploads) == 1
    assert len(submitted) == 2


def test_monitor_checkpoint_reports_missing_archive_gpx() -> None:
    record = RunRecord(
        uid="monitor-run-without-gpx",
        galaxy_job_id="monitor-job",
        name="IPTS-37876_PG3_63802",
        mode=AnalysisMode.FULL,
        history_id="history",
        status=RunStatus.OK,
        output_dataset_ids={},
    )
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(
        selected_run_uid=record.uid,
        selected_checkpoint="checkpoint-0",
        checkpoint_rows=[{"id": "checkpoint-0", "path": ""}],
        gsasii_launch_url="",
        gsasii_session_status="",
        notice="",
        error_message="",
    )
    app.server = SimpleNamespace(state=state)
    app.records = {record.uid: record}
    app.service = SimpleNamespace(job_output_ids=lambda _job_id: {})
    app._schedule_utility = lambda coroutine, _name: asyncio.run(coroutine)  # type: ignore[method-assign]

    app.open_selected_checkpoint_in_gsasii()

    assert state.gsasii_session_status == "error"
    assert "neither a published Galaxy GPX nor an available GPX checkpoint" in state.error_message


def test_checkpoint_alias_does_not_guess_published_anchor() -> None:
    record = RunRecord(
        uid="run-with-renamed-gpx",
        name="completed run",
        mode=AnalysisMode.FULL,
        history_id="history",
        status=RunStatus.OK,
        output_dataset_ids={"gpx_projects": "gpx-collection"},
    )
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(
        selected_run_uid=record.uid,
        selected_checkpoint="checkpoint-0",
        checkpoint_rows=[
            {
                "id": "checkpoint-0",
                "name": "Seq final main polished (GPX)",
                "path": "",
                "galaxy_element_name": "",
            }
        ],
        gsasii_launch_url="",
        gsasii_session_status="",
        notice="",
        error_message="",
    )
    app.server = SimpleNamespace(state=state)
    app.records = {record.uid: record}
    app.service = SimpleNamespace(
        collection_elements=lambda collection_id: [
            {"id": "main-anchor-gpx", "name": "02_Main_phase_anchor"},
            {"id": "pass-1-gpx", "name": "Accepted_model_after_pass_1"},
        ]
    )
    submitted: list[dict[str, object]] = []

    async def _submit(**kwargs):
        submitted.append(kwargs)
        return UtilityActionRecord(
            uid="gsasii-action",
            tool_id=str(kwargs["tool_id"]),
            name=str(kwargs["name"]),
            status=RunStatus.RUNNING,
        )

    app._submit_utility_action = _submit  # type: ignore[method-assign]
    app._schedule_utility = lambda coroutine, _name: asyncio.run(coroutine)  # type: ignore[method-assign]

    app.open_selected_checkpoint_in_gsasii()

    assert not submitted
    assert state.gsasii_session_status == "error"


@pytest.mark.parametrize('kind', ['hash_mismatch', 'missing_hash', 'ambiguous', 'lookup_failure'])
def test_checkpoint_handoff_stops_when_publication_identity_cannot_be_verified(kind) -> None:
    record = RunRecord(uid='r',name='run',mode=AnalysisMode.FULL,history_id='h',
                       status=RunStatus.OK,output_dataset_ids={'gpx_projects':'collection'})
    row = {'id':'checkpoint-0','galaxy_element_name':'selected',
           'published_sha256':hashlib.sha256(b'expected').hexdigest()}
    if kind=='missing_hash':row['published_sha256']=''
    def elements(_):
        if kind=='lookup_failure':raise OSError('connection unavailable')
        result=[{'id':'one','name':'selected.gpx'}]
        if kind=='ambiguous':result.append({'id':'two','name':'selected'})
        return result
    app=RadarPdNovaApp.__new__(RadarPdNovaApp)
    app.server=SimpleNamespace(state=_State(checkpoint_rows=[row]))
    app._result_actions_ready=lambda *_:True
    app.service=SimpleNamespace(collection_elements=elements,
        _download_dataset=lambda _id,path,**_kwargs:path.write_bytes(b'wrong'))
    with pytest.raises((ValueError,RuntimeError)):
        asyncio.run(app._selected_checkpoint_element(record,'checkpoint-0'))


def test_checkpoint_selection_changed_during_verification_does_not_launch_old_gpx():
    record=RunRecord(uid='r',name='run',mode=AnalysisMode.FULL,history_id='h',
                     status=RunStatus.OK,output_dataset_ids={'gpx_projects':'collection'})
    state=_State(selected_run_uid='r',selected_checkpoint='first',checkpoint_rows=[],
                 gsasii_session_status='',gsasii_launch_url='',error_message='',notice='')
    app=RadarPdNovaApp.__new__(RadarPdNovaApp);app.server=SimpleNamespace(state=state);app.records={'r':record}
    app._result_actions_ready=lambda *_:True
    async def verify(*_args):
        state.selected_checkpoint='second'
        return {'id':'first-gpx','name':'first.gpx'}
    submitted=[]
    async def submit(**kwargs):submitted.append(kwargs)
    app._selected_checkpoint_element=verify;app._submit_utility_action=submit
    app._schedule_utility=lambda coroutine,_name:asyncio.run(coroutine)
    app.open_selected_checkpoint_in_gsasii()
    assert not submitted and state.gsasii_session_status==''
    assert 'selection changed' in state.notice


def test_facility_instrument_dropdown_payload_is_normalized() -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(facility_instrument={"title": "HB2A", "value": "HB2A"}, facility_ipts="old")
    app.server = SimpleNamespace(state=state)
    seen: list[str] = []
    app.facility = SimpleNamespace(
        list_ipts=lambda instrument: seen.append(instrument) or [{"title": "IPTS-1", "value": "IPTS-1"}]
    )

    app._facility_instrument_changed(state.facility_instrument)

    assert state.facility_instrument == "HB2A"
    assert state.facility_ipts == ""
    assert state.facility_ipts_options == [{"title": "IPTS-1", "value": "IPTS-1"}]
    assert seen == ["HB2A"]


def test_facility_ipts_dropdown_payload_is_normalized_before_refresh() -> None:
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(facility_ipts="{'title': 'IPTS-38548', 'value': 'IPTS-38548'}")
    app.server = SimpleNamespace(state=state)
    refreshed: list[str] = []
    app.refresh_facility_browser = lambda **_: refreshed.append(state.facility_ipts)

    app._facility_ipts_changed(state.facility_ipts)

    assert state.facility_ipts == "IPTS-38548"
    assert refreshed == ["IPTS-38548"]


def test_selected_value_normalizes_serialized_option_payloads() -> None:
    assert RadarPdNovaApp._selected_value("{'title': 'HB2A', 'value': 'HB2A'}") == "HB2A"
    assert RadarPdNovaApp._selected_value('[{"title": "IPTS-1", "value": "IPTS-1"}]') == "IPTS-1"


@pytest.mark.parametrize('field,value',[
    ('powgen_wavelength','0.8'),
    ('powgen_include_ramps',True),
    ('powgen_include_background',True),
    ('powgen_processing_sample_ids',['different-sample']),
])
def test_powgen_preflight_runs_off_thread_and_discards_changed_selection(monkeypatch,field,value):
    app = RadarPdNovaApp.__new__(RadarPdNovaApp)
    state = _State(powgen_ipts="IPTS-2767", powgen_configuration_dataset_id="config-hda",
                   powgen_backfill_mode="all", powgen_instrument_source="automatic",
                   powgen_main_cif_source="none", powgen_wavelength="",
                   powgen_preflight_ready=False)
    app.server = SimpleNamespace(state=state)
    app.service = SimpleNamespace(load_configuration_dataset=lambda _: AnalysisConfig(sample_elements=["Al","Mg","O"]))
    app._set_powgen_configuration_preview = lambda *_: None
    started, release = threading.Event(), threading.Event()
    def inspect(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return {"ready":True}
    monkeypatch.setattr("radar_pd_nova.app.preflight_powgen_experiment", inspect)
    monkeypatch.setattr("radar_pd_nova.app.discover_powgen_samples", lambda *args, **kwargs: {"metadata_resolution": [], "metadata_notices": []})
    async def check():
        task = asyncio.create_task(app.check_powgen_experiment())
        assert await asyncio.to_thread(started.wait, 5)
        assert state.powgen_preflight_status == "checking"
        assert await app.check_powgen_experiment() is False
        setattr(state,field,value)
        release.set()
        assert await task is False
        assert state.powgen_preflight_ready is False
        assert "Inputs changed" in state.powgen_preflight_message
    asyncio.run(check())
