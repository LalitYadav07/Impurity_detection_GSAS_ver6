"""RADAR-PD interactive NOVA/Trame application."""

from __future__ import annotations

from .experiment_lookup import ExperimentNotFound, require_manual_experiment
from .source_folders import list_source_folders
from .phase_model_labels import lattice_display_rows

import ast
import asyncio
import json
import csv
import io
import os
import re
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, replace
from copy import deepcopy
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from dateutil.tz import tzstr
from nova.trame import ThemedApp
from trame.app import get_server
from trame.widgets import client, html, plotly, vuetify3 as vuetify
import yaml

from .feedback_ui import FeedbackMixin
from .configuration import config_from_contract, load_configuration
from .run_timing import run_elapsed_label
from .result_loading import ResultLoadTrace, measure
from .result_transfers import ResultTransfers
from .setup_forms import configuration_from_form, configuration_form_values, CONFIG_FORM_FIELDS
from .setup_ui import SetupEditorMixin
from .live_setup import LiveSetupMixin, _StagingCancelled
from .live_restore import LiveRestoreMixin
from .live_settings_review import LiveSettingsReviewMixin
from .live_assistant_controller import LiveAssistantMixin
from .live_run_selection import run_exclusions_control, run_review_summary
from .library_setup import (
    LIBRARY_FIELDS,
    LibraryDraft,
    LibraryManifestReadError,
    library_manifest_phase_count,
    read_library_manifest,
)
from .library_review import LibraryReviewMixin, library_build_outcome, library_review_signature
from .post_analysis_ui import PostAnalysisMixin
from .unet_transition_ui import UnetTransitionMixin
from .refinement_controller import RefinementMixin
from .symmetry_controller import SymmetryMixin
from .refinement_ui import refinement_dashboard
from .battery_controller import BatteryMixin
from .workspace_navigation import WorkspaceNavigationMixin
from .planning_handoff import PlanningHandoffMixin
from .planning_controller import PlanningMixin
from .planning_ui import planning_dashboard, planning_handoff_dialog, planning_css
from .battery_ui import battery_dashboard
from .preparation_controller import PreparationMixin
from .preparation_ui import preparation_dashboard
from .checkpoints import CoalescedCheckpoint
from .post_analysis import PostAnalysisSettings
from .facility import FacilityBrowser, FacilityPathError, WatchRecipe
from .galaxy_service import (
    COMPARE_SERIES_TOOL_ID,
    GPX_HANDOFF_TOOL_ID,
    GSASII_INTERACTIVE_TOOL_ID,
    LIBRARY_BUILDER_TOOL_ID,
    RESULT_EXPLORER_TOOL_ID,
    SNS_RESOLVER_TOOL_ID,
    GalaxyService,
    SubmissionDeferred,
    SubmissionReceiptPending,
    stage_progress_is_known,
)
from .models import (
    AnalysisConfig,
    AnalysisMode,
    InputSelection,
    InputSource,
    ResultStatus,
    RunRecord,
    RunStatus,
    SubmissionSnapshot,
    UtilityActionRecord,
    selected_run_uid,
)
from .powgen_controller import (
    PowgenExperimentSettings,
    PowgenWatchController,
    preflight_powgen_experiment,
    discover_powgen_samples,
)
from .powgen_samples import PowgenSampleIndex
from .live_beamlines import beamline_adapter, BEAMLINES
from .scan_conditions import qualified_metadata, condition_display
from .results import (
    build_result_view,
    complete_experiment_space_groups,
    experiment_axis_options,
    experiment_convergence_notice,
    experiment_fit_diagnostics,
    experiment_fit_quality_figure,
    experiment_phase_labels,
    experiment_phase_fraction_figure,
    experiment_phase_heatmap_figure,
    experiment_sample_identity,
    figure_for_payload,
    load_plot_with_fallback,
    phase_fraction_rows,
    read_plot_payload,
    read_table,
    run_status_badge,
)
from .uploads import CifSourceArchiveError, NamedFileUpload, build_cif_source_archive


_EASTERN_TIME = tzstr("EST5EDT,M3.2.0/2,M11.1.0/2")


def _run_display_name(name: str) -> str:
    """Give generated Live run IDs a readable heading without losing the ID."""

    match = re.match(
        r"^IPTS-(\d+)_(PG3|NOM|SNAP|HB2A)_(?:EXP(\d+)_SCAN0*(\d+)|0*(\d+))(?=_|$)",
        str(name or ""),
    )
    if not match:
        return str(name or "")
    ipts, instrument, experiment, scan, run = match.groups()
    beamline = {"PG3": "POWGEN", "NOM": "NOMAD", "HB2A": "HB-2A", "SNAP": "SNAP"}[instrument]
    identity = f"Exp {int(experiment)} · Scan {int(scan)}" if experiment else f"Run {int(run)}"
    return f"{beamline} · IPTS-{ipts} · {identity}"


def _format_eastern_time(value: Any, format_string: str = "%Y-%m-%d %H:%M:%S %Z") -> str:
    """Format an ISO timestamp or datetime explicitly in US Eastern time."""

    if isinstance(value, datetime):
        timestamp = value
    else:
        text = str(value or "").strip()
        if not text:
            return "Not reported"
        # NeXus timestamps may carry nanoseconds while Python datetime accepts
        # at most microseconds. Preserve the offset and trim only extra digits.
        text = re.sub(r"(\.\d{6})\d+(?=(?:Z|[+-]\d{2}:?\d{2})?$)", r"\1", text)
        try:
            timestamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return text
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(_EASTERN_TIME).strftime(format_string)


def _application_version() -> str:
    """Read the source version shipped in this NOVA image."""
    override = os.environ.get("RADAR_PD_NOVA_VERSION", "").strip()
    if override:
        return override
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    try:
        match = re.search(
            r'^version\s*=\s*["\']([^"\']+)["\']',
            pyproject.read_text(encoding="utf-8"),
            flags=re.MULTILINE,
        )
    except OSError:
        match = None
    if match:return match.group(1)
    try:
        from importlib.metadata import version
        return version('radar-pd-nova')
    except ImportError:
        return "unknown"


_SUBMISSION_FIELDS = (
    "library_review",
    "analysis_mode", "radiation", "instrument_mode", "input_source", "instrument_source", "data_path", "instrument_path",
    "main_cif_path", "database_archive_path", "main_cif_source", "database_source", "library_archive_source", "event_file_path",
    "use_builtin_cuka", "ipts_instrument", "ipts", "run_number", "bank", "sample_elements",
    "environment_elements", "run_name", "fit_start", "fit_end", "ignore_regions", "reference_masks_enabled",
    "reference_mask_presets", "reference_window_mode", "reference_fixed_half_width", "reference_fwhm_factor",
    "reference_fractional_d_tolerance", "reference_zero_tolerance", "reference_min_half_width",
    "reference_max_half_width", "include_cu_kbeta", "background_mode", "background_type",
    "background_terms", "main_prenudge", "main_shadow_filter", "cleanup_enabled", "refine_u_iso",
    "refine_positions", "light_calibration_enabled", "tof_profile_mode", "tof_profile_terms", "magnetic_precheck", "magnetic_q_max",
    "magnetic_denominators", "full_profile",
    "full_max_passes", "full_min_phase_percent", "full_top_n_ml", "full_nudge_candidates", "full_nudge_samples",
    "full_nudge_representatives", "full_compare_candidates", "full_compare_cycles",
    "full_cell_length_tolerance_pct", "full_cell_angle_tolerance_deg", "full_rwp_improvement_threshold",
    "full_final_joint_cell_cycles",
    "full_dedup_threshold", "full_score_q_max", "full_pearson_cell_min_r",
    "full_lattice_tiebreak_score_tol", "full_candidate_pruning", "full_knee_min_points_hist",
    "full_knee_min_relative_span", "full_knee_keep_if_no_knee", "full_knee_keep_at_most",
    "excluded_space_groups",
    "post_analysis",
    "scan_interpretation",
    "rapid_phases_per_hypothesis", "rapid_stage_output_limit", "rapid_gsas_validation_limit",
    "rapid_parallel_workers", "rapid_show_family_variants", "rapid_final_polish_enabled", "history_data_id",
    "history_instrument_id", "history_main_cif_id", "history_database_id",
    "remote_source", "remote_data_uri", "remote_instrument_uri", "remote_main_cif_uri",
    "use_facility_workspace", "facility_site", "facility_instrument", "facility_ipts",
    "facility_working_directory", "facility_data_path", "facility_data_relative_path",
    "facility_instrument_path", "facility_instrument_relative_path", "facility_main_cif_path",
    "facility_main_cif_relative_path", "publish_results_to_ipts", "facility_output_subfolder",
    "submission_token", "form_revision",
)


# Galaxy's upload and tool-submission endpoints become unreliable when a NOVA
# session opens a full five-scan batch simultaneously. Keep five analysis slots
# available, but feed them through two bounded submission lanes.
_POWGEN_SUBMISSION_CONCURRENCY = max(
    1,
    min(2, int(os.getenv("RADAR_PD_POWGEN_SUBMISSION_CONCURRENCY", "2"))),
)

_POWGEN_BACKFILL_LIMITS: dict[str, int | None] = {
    "new_only": 0,
    "latest_1": 1,
    "latest_5": 5,
    "latest_20": 20,
    "all": None,
}

_GENERAL_SOURCE_OPTIONS = [
    {"title": "Upload from this computer", "value": "upload"},
    {"title": "Choose from Galaxy History", "value": "galaxy"},
    {"title": "Browse an SNS/HFIR experiment folder", "value": "ipts_browser"},
]
_XRAY_SOURCE_OPTIONS = _GENERAL_SOURCE_OPTIONS[:2]
_GENERAL_INSTRUMENT_SOURCE_OPTIONS = [
    {"title": "Upload from this computer", "value": "upload"},
    {"title": "Choose from Galaxy History", "value": "galaxy"},
    {"title": "Choose from the experiment folder", "value": "ipts"},
]
_XRAY_INSTRUMENT_SOURCE_OPTIONS = _GENERAL_INSTRUMENT_SOURCE_OPTIONS[:2]
_GENERAL_MAIN_CIF_SOURCE_OPTIONS = [
    {"title": "No supplied main phase", "value": "none"},
    {"title": "Upload CIF from this computer", "value": "upload"},
    {"title": "Choose CIF from Galaxy History", "value": "galaxy"},
    {"title": "Choose CIF from the experiment folder", "value": "ipts"},
]
_XRAY_MAIN_CIF_SOURCE_OPTIONS = _GENERAL_MAIN_CIF_SOURCE_OPTIONS[:3]
_NEUTRON_GEOMETRY_OPTIONS = [
    {"title": "Auto detect", "value": "auto"},
    {"title": "Constant wavelength", "value": "cw"},
    {"title": "Time of flight", "value": "tof"},
]
_XRAY_GEOMETRY_OPTIONS = _NEUTRON_GEOMETRY_OPTIONS[:2]


def _powgen_bank_number(run: Any) -> int | None:
    return getattr(run, "bank", None) or (getattr(run, "scan_metadata", None) or {}).get("source_bank")


def _powgen_scan_label(run: Any) -> str:
    if getattr(run,'instrument',None)=='HB2A':
        return f'Exp {run.experiment_number} · Scan {run.run_number}'
    bank = _powgen_bank_number(run)
    return f"{run.run_number} · Bank {bank}" if bank else str(run.run_number)


def _powgen_queue_sort_key(row: dict[str, Any]) -> tuple:
    """Keep active work visible even when a large historical backlog is newer."""
    priority={"Running":0,"Loading results":0,"Queued":1,"Submitted":1,"Failed":2,
              "Waiting to retry":3,"Retry queued":3,"Waiting for slot":3,
              "Waiting for complete data":4,"Input changed":4,"Discovered":5,"Completed":6}
    return (priority.get(row['status'],4),-(row.get('experiment_number') or 0),-row['run_number'])


def _powgen_activity_summary(value: Any) -> str:
    """Bound the queue preview without interpreting or discarding its full text."""
    text = " ".join(str(value or "").split())
    return text if len(text) <= 180 else text[:177].rstrip() + "..."


def _powgen_submission_error_summary(value: Any) -> str:
    """Return a concise, non-HTML explanation for a watcher submission error."""

    text = str(value or "").strip()
    lowered = text.lower()
    if "503" in lowered or "service temporarily unavailable" in lowered:
        return "NDIP/Galaxy was temporarily unavailable (HTTP 503)."
    if "galaxy was restarted" in lowered or "killed when galaxy was restarted" in lowered:
        return "Galaxy restarted while the scan inputs were being submitted."
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return "The submission service did not accept the scan."
    return text if len(text) <= 180 else f"{text[:177].rstrip()}..."


def _powgen_retry_time(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        retry_at = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=timezone.utc)
    return retry_at.astimezone(timezone.utc)


from .webmon.ui import WebmonMixin


SESSION_NAVIGATION_TIMEOUT = 2.0
SESSION_CLOSED_VIEW = (
    '<main role="status" style="max-width:40rem;margin:12vh auto;padding:2rem;font-family:system-ui">'
    '<h1>Connection closed</h1>'
    '<p>The interactive connection is closed. Return to Galaxy to view your History.</p>'
    '<a href="/">Return to Galaxy</a></main>'
)


class RadarPdNovaApp(WorkspaceNavigationMixin, PlanningHandoffMixin, PreparationMixin, PlanningMixin, FeedbackMixin, WebmonMixin, BatteryMixin, UnetTransitionMixin, LiveAssistantMixin, LiveSettingsReviewMixin, LiveRestoreMixin, LiveSetupMixin, LibraryReviewMixin, SetupEditorMixin, PostAnalysisMixin, RefinementMixin, SymmetryMixin, ThemedApp):
    """Interactive orchestration and results workspace backed by Galaxy."""

    def __init__(self) -> None:
        self.server = get_server(None, client_type="vue3")
        super().__init__(server=self.server)
        self.service = GalaxyService()
        self._init_feedback()
        self.facility = FacilityBrowser(facility="SNS")
        self.records: dict[str, RunRecord] = {}
        self.utility_actions: dict[str, UtilityActionRecord] = {}
        self._monitored_uids: set[str] = set()
        self._monitor_tasks: set[asyncio.Task[None]] = set()
        self._submission_tasks: set[asyncio.Task[None]] = set()
        self._utility_tasks: set[asyncio.Task[None]] = set()
        self._pending_submission_tokens: set[str] = set()
        self._history_search_task: asyncio.Task[None] | None = None
        self._powgen_controller: PowgenWatchController | None = None
        self._powgen_controller_configuration = None
        self._powgen_resume_owner = None
        self._powgen_monitor_task: asyncio.Task[None] | None = None
        self._powgen_stopped_refresh_task: asyncio.Task[None] | None = None
        self._powgen_wake_event = asyncio.Event()
        self._powgen_settings_signature: tuple[str, ...] | None = None
        self._powgen_sample_indexes: dict[str, PowgenSampleIndex] = {}
        self._opening_run_uid: str | None = None
        self._result_context = object()
        self._result_preview_sources: dict[str, tuple] = {}
        self._result_publications: dict[tuple, tuple[threading.Lock, dict[str, Any]]] = {}
        self._plot_widget: Any | None = None
        self._primary_plot_widget: Any | None = None
        self._powgen_phase_widget: Any | None = None
        self._powgen_heatmap_widget: Any | None = None
        self._powgen_quality_widget: Any | None = None
        self._published_checkpoint_ids: dict[tuple[str, str], str] = {}
        self._dataset_label_cache: dict[str, str] = {}
        self._auto_opened_uids: set[str] = set()
        self._run_visibility_cutoff: datetime | None = None
        self._initialize_state()
        self._active_live_beamline = self.server.state.live_beamline or 'PG3'
        self._init_webmon()
        self.server.state.change("run_selection")(self._run_selection_changed)
        self.server.state.change(*_SUBMISSION_FIELDS[:-2])(self._submission_form_changed)
        self.server.state.change("workflow_mode")(self._workflow_mode_changed)
        self.server.state.change('database_source','library_archive_source','history_database_id','database_archive_path')(lambda **_:self._invalidate_library_review('single'))
        self.server.state.change('live_database_source','live_library_archive_source','powgen_database_dataset_id','live_database_archive_path')(lambda **_:self._invalidate_library_review('live'))
        self.server.state.change("radiation")(self._radiation_changed)
        self.server.state.change("facility_site")(self._facility_site_changed)
        self.server.state.change("facility_instrument")(self._facility_instrument_changed)
        self.server.state.change("facility_ipts")(self._facility_ipts_changed)
        self.server.state.change("powgen_ipts")(self._powgen_ipts_changed)
        self.server.state.change("live_beamline")(self._live_beamline_changed)
        # Registered after the two resets above, so the listing is not cleared by them.
        self.server.state.change("live_beamline", "powgen_ipts")(self._queue_setup_folder_listing)
        self.server.state.change("nomad_physical_bank")(self._powgen_processing_changed)
        self.server.state.change("snap_product_family")(self._snap_product_changed)
        self.server.state.change('snap_temperature_channel','snap_temperature_unit','snap_temperature_reviewed',
            'snap_condition_window_reviewed')(self._powgen_processing_changed)
        self.server.state.change('snap_temperature_channel','snap_temperature_unit')(self._snap_condition_choice_changed)
        self.server.state.change('live_beamline','powgen_ipts','powgen_source_subfolder','snap_product_family',
            'powgen_processing_scope','powgen_processing_sample_ids')(self._snap_condition_context_changed)
        self.server.state.change("nomad_profile_bank", "nomad_profile_acknowledged", "nomad_allow_exploratory")(self._powgen_processing_changed)
        self.server.state.change('live_beamline', 'powgen_ipts', 'powgen_source_subfolder',
            'snap_product_family', 'nomad_physical_bank', 'nomad_profile_bank',
            'powgen_instrument_source', 'powgen_instrument_path',
            'powgen_instrument_dataset_id')(self._nomad_profile_context_changed)
        self.server.state.change('hb2a_normalization','hb2a_profile_acknowledged','hb2a_temperature_channel','hb2a_temperature_unit','hb2a_condition_reviewed','hb2a_collimator_override','hb2a_allow_stopped')(self._powgen_processing_changed)
        self.server.state.change('hb2a_normalization')(self._hb2a_normalization_changed)
        self.server.state.change('hb2a_magnetic_field_channel','hb2a_magnetic_field_unit','hb2a_magnetic_field_reviewed','hb2a_pressure_channel','hb2a_pressure_unit','hb2a_pressure_reviewed')(self._powgen_processing_changed)
        self.server.state.change("powgen_source_subfolder")(self._powgen_source_changed)
        self.server.state.change("powgen_processing_scope", "powgen_processing_sample_ids", "powgen_bank_scope", "powgen_processing_banks", "powgen_wavelength", "powgen_backfill_mode", "powgen_excluded_runs", "powgen_include_background", "powgen_include_ramps")(self._powgen_processing_changed)
        self.server.state.change("remote_source")(self._remote_source_changed)
        self.create_ui()
        self.server.controller.on_server_ready.add(self._recover_runs)

    def _initialize_state(self) -> None:
        state = self.server.state
        state.trame__title = "RADAR-PD Interactive"
        state.application_version = f"v{_application_version()}"
        state.active_page = "setup"
        state.setup_collapsed = False
        # Vuetify expansion groups reconcile numeric panel values reliably
        # across Trame state flushes. Semantic string values can be replaced by
        # positional values in the browser, leaving a clicked panel stuck shut.
        state.setup_panels = [0, 2]
        state.workflow_mode = "single"
        state.workflow_options = [
            {"title": "Single pattern", "value": "single", "icon": "mdi-file-chart-outline"},
            {"title": "Live", "value": "powgen", "icon": "mdi-access-point"},
        ]
        state.workspace_view = "monitor"
        state.workspace_options = [
            {"title": "Run Monitor", "value": "monitor", "icon": "mdi-progress-clock"},
            {"title": "Rapid Results", "value": "results", "icon": "mdi-chart-line"},
            {"title": "Run File Browser", "value": "files", "icon": "mdi-folder-outline"},
        ]
        state.run_search = ""
        state.history_panels = []
        state.cancel_dialog = False
        state.clear_workspace_dialog = False
        state.workspace_clearing = False
        state.end_session_dialog = False
        state.session_closing = False
        state.session_exit_ready = False
        state.session_save_message = "Saving recovery state."
        # The pinned client sets this key when the connection closes. Register
        # it before mounting so its reactive callback already exists.
        state.trame_error_report_msg = ""
        state.trame__template_error = SESSION_CLOSED_VIEW
        state.trame__template_error_reconnect = (
            '<div v-if="session_exit_ready">' + SESSION_CLOSED_VIEW + '</div>'
            '<template v-else><trame-reconnect :message="trame_error_report_msg" />'
            '<a href="/" style="position:fixed;bottom:2rem;left:2rem;z-index:1001">Return to Galaxy</a></template>'
        )
        state.workspace_notice = ""
        state.workspace_notice_kind = "success"
        state.previous_runs_hidden = False
        state.connection_status = "Checking NDIP connection"
        state.connection_ok = False
        state.busy = False
        state.form_revision = 0
        state.submission_token = uuid.uuid4().hex
        state.notice = ""
        state.error_message = ""
        state.analysis_mode = "rapid"
        state.radiation = "neutron"
        state.last_radiation = "neutron"
        state.instrument_mode = "auto"
        state.instrument_mode_options = list(_NEUTRON_GEOMETRY_OPTIONS)
        state.input_source = "upload"
        state.instrument_source = "upload"
        state.data_path = ""
        state.instrument_path = ""
        state.main_cif_path = ""
        state.database_archive_path = ""
        state.config_import_path = ""
        state.main_cif_source = "none"
        state.database_source = "builtin"
        state.library_archive_source = "computer"
        state.event_file_path = ""
        state.use_builtin_cuka = False
        state.ipts_instrument = ""
        state.ipts = ""
        state.run_number = None
        state.bank = ""
        state.sample_elements = ""
        state.environment_elements = ""
        state.run_name = ""
        state.fit_start = None
        state.fit_end = None
        state.ignore_regions = ""
        state.reference_masks_enabled = False
        state.reference_mask_presets = []
        state.reference_window_mode = "auto"
        state.reference_fixed_half_width = None
        state.reference_fwhm_factor = 6.0
        state.reference_fractional_d_tolerance = 0.003
        state.reference_zero_tolerance = None
        state.reference_min_half_width = None
        state.reference_max_half_width = None
        state.include_cu_kbeta = False
        state.background_mode = "auto_fixed_points"
        state.background_type = "chebyschev-1"
        state.background_terms = 6
        state.main_prenudge = True
        state.main_shadow_filter = True
        state.cleanup_enabled = False
        state.refine_u_iso = False
        state.refine_positions = False
        state.light_calibration_enabled = False
        state.tof_profile_mode = "fixed"
        state.tof_profile_terms = ["X"]
        state.magnetic_precheck = False
        state.magnetic_q_max = 4.0
        state.magnetic_denominators = "2, 3, 4"
        state.full_profile = "balanced"
        state.full_max_passes = 2
        state.full_min_phase_percent = 0.5
        state.full_top_n_ml = 35
        state.full_nudge_candidates = 7
        state.full_nudge_samples = 5000
        state.full_nudge_representatives = 50
        state.full_compare_candidates = 2
        state.full_compare_cycles = 6
        state.full_final_joint_cell_cycles = 12
        state.full_cell_length_tolerance_pct = 1.0
        state.full_cell_angle_tolerance_deg = 3.0
        state.full_rwp_improvement_threshold = 0.06
        state.full_dedup_threshold = 0.95
        state.full_score_q_max = 8.0
        state.full_pearson_cell_min_r = 0.50
        state.full_lattice_tiebreak_score_tol = 0.0005
        state.full_candidate_pruning = True
        state.full_knee_min_points_hist = 5
        state.full_knee_min_relative_span = 0.03
        state.full_knee_keep_if_no_knee = 2
        state.full_knee_keep_at_most = 5
        state.excluded_space_groups = "1, 2"
        state.rapid_phases_per_hypothesis = 3
        state.rapid_stage_output_limit = 10
        state.rapid_gsas_validation_limit = 5
        state.rapid_parallel_workers = 4
        state.rapid_show_family_variants = True
        state.rapid_final_polish_enabled = False
        self._init_post_analysis()
        self._init_unet_transition_tracking()
        state.change("workspace_view", "experiment_result_view", "transition_evidence_mode")(self._optional_unet_view_changed)
        state.change("workspace_view", "experiment_result_view")(self._watch_transition_view_changed)
        self._init_refinement()
        self._init_symmetry()
        self._init_battery()
        self._init_preparation()
        self._init_planning()
        self._init_planning_handoff()
        state.history_datasets = []
        state.history_search = ""
        state.history_offset = 0
        state.history_has_more = False
        state.history_show_all = False
        state.history_data_datasets = []
        state.history_instrument_datasets = []
        state.history_cif_datasets = []
        state.history_archive_datasets = []
        state.history_configuration_datasets = []
        state.history_data_id = ""
        state.history_instrument_id = ""
        state.history_main_cif_id = ""
        state.history_database_id = ""
        state.history_configuration_id = ""
        state.history_configuration_title = "No reusable configuration selected"
        state.history_configuration_summary = []
        state.history_configuration_yaml = ""
        state.history_configuration_error = ""
        state.run_rows = []
        state.run_selection = []
        state.selected_run_uid = ""
        state.selected_run_name = "No run selected"
        state.selected_run_display_name = "No run selected"
        state.selected_run_status = "-"
        state.selected_run_badge = "-"
        state.selected_run_badge_color = "#fff0d4"
        state.selected_analysis_status = "-"
        state.selected_result_status = "-"
        state.selected_publication_status = "-"
        state.selected_publication_target = ""
        state.selected_publication_job_id = ""
        state.selected_publish_message = ""
        state.result_explorer_available = False
        state.gsasii_launch_url = ""
        state.gsasii_session_status = ""
        state.gsasii_status_message = ""
        state.selected_galaxy_job_id = "Pending"
        state.selected_run_stage = "-"
        state.selected_run_progress = 0
        state.selected_run_progress_known = False
        state.selected_run_message = ""
        state.selected_run_console = ""
        state.selected_run_loading = False
        state.selected_result_load_error = ''
        state.selected_result_load_message = ''
        state.selected_result_load_rows = []
        state.selected_result_load_elapsed = ''
        state.selected_run_elapsed = "-"
        state.monitor_stages = []
        state.summary_cards = []
        state.result_owner_uid = ""
        state.result_preview = False
        state.result_actions_pending = False
        state.result_readiness_message = ""
        state.result_metrics = []
        state.result_review_status = ""
        state.result_warnings = []
        state.phase_total = "-"
        state.viewed_run_mode = ""
        state.viewed_output_profile = ""
        state.viewed_run_name = ""
        state.viewed_configuration = ""
        state.run_provenance_rows = []
        state.phase_rows = []
        state.table_options = []
        state.selected_table = ""
        state.table_rows = []
        state.table_headers = []
        state.table_preview_notice = ""
        state.plot_options = []
        state.selected_plot = ""
        state.gallery_selected_plot = ""
        state.primary_plot_path = ""
        state.plot_groups = []
        state.artifact_options = []
        state.selected_artifact = ""
        state.file_groups = []
        state.gpx_rows = []
        state.checkpoint_rows = []
        state.selected_checkpoint = ""
        state.selected_hypothesis = None
        state.comparison_hypothesis = None
        state.solution_rows = []
        state.solution_headers = []
        state.rapid_stage = "final_refinement"
        state.rapid_coarse_rows = []
        state.rapid_nudge_rows = []
        state.rapid_pattern_rows = []
        state.rapid_final_rows = []
        state.top_refinements = []
        state.full_progression = []
        state.full_model_rows = []
        state.last_log = ""
        state.file_search = ""
        state.show_technical_files = False
        state.activity_rows = []
        state.comparison_run_uids = []
        state.library_builder_cif_ids = []
        state.library_builder_local_paths = []
        state.library_builder_file_rows = []
        state.library_builder_mode = "mini"
        state.library_builder_name = "my_phase_library"
        state.library_builder_active = False
        state.library_builder_status = "idle"
        state.library_builder_message = "Add one or more CIF structures to begin."
        state.library_builder_error = {}
        state.library_builder_progress = 0
        state.library_builder_built_count = 0
        state.library_builder_skipped_count = 0
        state.library_builder_failure_rows = []
        state.library_builder_requested_count = 0
        state.library_builder_duplicate_count = 0
        state.library_builder_duplicate_rows = []
        state.library_builder_generation = ""
        state.library_builder_partial_review = {}
        state.library_builder_previous_library = {}
        state.library_builder_decision_pending = False
        state.library_builder_decision_token = ""
        state.library_builder_failure_search = ""
        state.library_review = {}
        state.sample_models = None
        state.library_review_source = ''
        state.library_review_preview = {}
        state.library_review_loading = False
        state.library_review_message = ''
        state.library_review_filter = ''
        state.library_builder_allow_rounding = False
        state.library_builder_rounding_note = ''
        state.sns_resolution = {}
        state.use_facility_workspace = False
        state.facility_site = "SNS"
        state.facility_options = [
            {"title": "Spallation Neutron Source (SNS)", "value": "SNS"},
            {"title": "High Flux Isotope Reactor (HFIR)", "value": "HFIR"},
        ]
        state.facility_root = str(self.facility.root)
        state.facility_available = self.facility.available
        state.facility_instruments = self.facility.list_instruments()
        state.facility_ipts_options = []
        state.facility_instrument = ""
        state.facility_ipts = ""
        state.facility_working_directory = "."
        state.facility_working_subdirectory = ""
        state.facility_working_directories = []
        state.facility_working_readable = False
        state.facility_working_writable = False
        state.facility_data_directory = "."
        state.facility_data_subdirectory = ""
        state.facility_data_directories = []
        state.facility_data_files = []
        state.facility_data_path = ""
        state.facility_data_relative_path = ""
        state.facility_instrument_directory = "."
        state.facility_instrument_subdirectory = ""
        state.facility_instrument_directories = []
        state.facility_instrument_files = []
        state.facility_cif_directory = "."
        state.facility_cif_subdirectory = ""
        state.facility_cif_directories = []
        state.facility_cif_files = []
        state.facility_instrument_path = ""
        state.facility_instrument_relative_path = ""
        state.facility_main_cif_path = ""
        state.facility_main_cif_relative_path = ""
        state.publish_results_to_ipts = False
        state.facility_output_directory = "."
        state.facility_output_subdirectory = ""
        state.facility_output_directories = []
        state.facility_new_output_folder = "radar-pd-results"
        state.facility_output_subfolder = "radar-pd-results"
        state.facility_browser_message = ""
        state.remote_sources = []
        state.remote_source = ""
        state.remote_available = False
        state.remote_message = "Select Discover SNS sources to load file locations authorized for your NDIP account."
        state.remote_data_directory = ""
        state.remote_data_subdirectory = ""
        state.remote_data_directories = []
        state.remote_data_files = []
        state.remote_data_uri = ""
        state.remote_instrument_directory = ""
        state.remote_instrument_subdirectory = ""
        state.remote_instrument_directories = []
        state.remote_instrument_files = []
        state.remote_instrument_uri = ""
        state.remote_cif_directory = ""
        state.remote_cif_subdirectory = ""
        state.remote_cif_directories = []
        state.remote_cif_files = []
        state.remote_main_cif_uri = ""
        state.watch_enabled = False
        state.watch_patterns = "*.dat, *.xye, *.fxye, *.gsa, *.xrdml"
        state.watch_settle_seconds = 60
        state.watch_process_existing = False
        state.watch_max_attempts = 3
        state.watch_retry_delay_seconds = 120
        state.watch_recipe_message = ""
        state.powgen_monitoring = False
        state.powgen_retry_requested = False
        state.powgen_retry_busy = False
        state.powgen_failed_count = 0
        state.powgen_results_refresh_available = False
        state.powgen_results_refresh_busy = False
        state.live_beamline = "PG3"
        state.nomad_physical_bank = None
        state.snap_product_family = ""
        state.snap_product_family_options = []
        state.snap_condition_options = []
        state.snap_condition_scope_json = '{}'
        state.snap_temperature_channel = ''
        state.snap_temperature_unit = 'K'
        state.snap_temperature_reviewed = False
        state.snap_condition_window_reviewed = False
        self._snap_condition_choice = ('','K')
        state.live_beamline_label = "POWGEN"
        state.live_beamline_options = [{"title": adapter.name + (" (preview)" if adapter.preview else ""),
            "value": key} for key,adapter in BEAMLINES.items()]
        state.nomad_profile_bank = 1
        state.nomad_profile_acknowledged = False
        state.nomad_allow_exploratory = False
        state.nomad_quality_notices = []
        state.hb2a_normalization = 'time'
        state.hb2a_profile_acknowledged = False
        state.hb2a_temperature_channel = ''
        state.hb2a_temperature_unit = 'K'
        state.hb2a_condition_reviewed = False
        state.hb2a_channel_options = []
        state.hb2a_collimator_override = ''
        state.hb2a_allow_stopped = False
        for quantity,unit in [('magnetic_field','T'),('pressure','GPa')]:
            setattr(state,f'hb2a_{quantity}_channel','')
            setattr(state,f'hb2a_{quantity}_unit',unit)
            setattr(state,f'hb2a_{quantity}_reviewed',False)
        state.powgen_ipts = ""
        state.powgen_backfill_mode = "latest_5"
        state.powgen_backfill_options = [
            {"title": "Latest 5 existing scans, then new scans", "value": "latest_5"},
            {"title": "Latest scan only, then new scans", "value": "latest_1"},
            {"title": "Latest 20 existing scans, then new scans", "value": "latest_20"},
            {"title": "New scans only", "value": "new_only"},
            {"title": "All existing scans, then new scans", "value": "all"},
        ]
        state.powgen_source_subfolder = "shared/autoreduce"
        state.powgen_source_options = [{"title": "Current autoreduce folder", "value": "shared/autoreduce"}]
        state.powgen_bank_scope = "all"
        state.powgen_processing_banks = []
        state.powgen_bank_options = []
        state.powgen_wavelength = ""
        state.powgen_wavelength_options = [
            {"title": "Auto-detect separately for each run (recommended)", "value": ""},
            {"title": "Require 0.8 A for every selected run", "value": "0.8"},
            {"title": "Require 1.5 A for every selected run", "value": "1.5"},
            {"title": "Require 2.665 A for every selected run", "value": "2.665"},
        ]
        state.powgen_instrument_source = "automatic"
        state.powgen_instrument_source_options = [
            {"title": "Use the official cycle profile automatically", "value": "automatic"},
            {"title": "Upload a GSAS-II profile from this computer", "value": "computer"},
            {"title": "Choose a GSAS-II profile from Galaxy History", "value": "galaxy"},
        ]
        state.powgen_instrument_path = ""
        state.powgen_instrument_dataset_id = ""
        state.powgen_instrument_label = "Automatic POWGEN cycle profile"
        state.powgen_profile_error = ""
        state.powgen_configuration_dataset_id = ""
        state.powgen_configuration_title = "No reusable configuration selected"
        state.powgen_configuration_summary = []
        state.powgen_configuration_yaml = ""
        state.powgen_configuration_error = ""
        state.powgen_database_dataset_id = ""
        state.powgen_configuration_label = "Not selected"
        state.powgen_database_label = "Built-in MP/COD catalog"
        state.powgen_main_cif_source = "none"
        state.powgen_main_cif_path = ""
        state.powgen_main_cif_dataset_id = ""
        state.powgen_main_cif_source_options = [
            {"title": "No supplied main phase", "value": "none"},
            {"title": "Upload CIF from this computer", "value": "computer"},
            {"title": "Choose CIF from Galaxy History", "value": "galaxy"},
        ]
        state.powgen_source_directory = "/SNS/PG3/<IPTS>/shared/autoreduce"
        state.powgen_processing_scope = "all"
        state.powgen_processing_options = [
            {"title": "All samples", "value": "all"},
            {"title": "Only selected sample IDs", "value": "selected"},
        ]
        state.powgen_processing_sample_ids = []
        state.powgen_run_options = []
        state.powgen_metadata_resolution = []
        state.powgen_metadata_notices = []
        state.powgen_identity_review_rows = []
        state.powgen_identity_review_notices = []
        state.powgen_excluded_runs = []
        state.powgen_include_background = False
        state.powgen_include_ramps = False
        state.powgen_discovered_sample_options = []
        state.powgen_sample_discovery_ipts = ""
        state.powgen_sample_loading = False
        state.powgen_sample_message = "Enter an IPTS to discover its sample IDs and names."
        state.powgen_rows = []
        state.powgen_scientific_rows = []
        state.powgen_convergence_notice = ""
        state.powgen_lattice_parameter = "a"
        state.powgen_selected_lattice = []
        state.powgen_all_scientific_rows = []
        state.powgen_dashboard_metrics = []
        state.powgen_dashboard_title = "POWGEN · Live experiment"
        state.powgen_dashboard_instrument = "PG3"
        state.powgen_dashboard_configuration = "No monitor started"
        state.powgen_dashboard_library = "No monitor started"
        state.powgen_dashboard_wavelength = "Automatic per run"
        state.powgen_dashboard_scope_changed = False
        state.powgen_latest_phases = []
        state.powgen_latest_run_id = "-"
        state.powgen_scan_options = []
        state.powgen_selected_run_id = ""
        state.powgen_selected_scan = {}
        state.powgen_selected_quality_label = "Collecting baseline"
        state.powgen_selected_quality_color = "#eef2ef"
        state.powgen_selected_phases = []
        state.powgen_phase_options = []
        state.powgen_selected_phase_labels = []
        state.powgen_sample_options = []
        state.powgen_selected_samples = []
        state.powgen_x_axis = "run_number"
        state.powgen_x_axis_options = [{"title": "Scan number", "value": "run_number"}]
        state.powgen_tracked_phase_count = 0
        state.powgen_attention_count = 0
        state.powgen_dashboard_notice = "Completed scans will populate this experiment view."
        state.powgen_message = (
            "Select an IPTS, candidate structures and Live analysis settings. "
            "The wavelength is auto-detected unless you choose an override."
        )
        state.powgen_last_checked = "Not started"
        state.powgen_preflight_checked = "Not checked"
        state.powgen_next_check = "Not scheduled"
        state.powgen_preflight_status = "idle"
        state.powgen_preflight_ready = False
        state.powgen_preflight_message = "Check the experiment before starting monitoring."
        state.powgen_preflight_details = []
        state.powgen_preflight_errors = []
        state.powgen_preflight_error_page = 1
        state.powgen_poll_seconds = 15
        state.result_tab = "overview"
        state.mode_options = [
            {"title": "Rapid Hypothesis Mode", "value": "rapid"},
            {"title": "Full RADAR-PD", "value": "full"},
        ]
        state.source_options = list(_GENERAL_SOURCE_OPTIONS)
        state.instrument_source_options = list(_GENERAL_INSTRUMENT_SOURCE_OPTIONS)
        state.radiation_options = [
            {"title": "Neutron powder diffraction", "value": "neutron"},
            {"title": "X-ray powder diffraction", "value": "xray"},
        ]
        state.main_cif_source_options = list(_GENERAL_MAIN_CIF_SOURCE_OPTIONS)
        state.database_source_options = [
            {"title": "Built-in MP/COD catalog", "value": "builtin"},
            {"title": "Create a mini-library from my CIFs", "value": "custom_mini"},
            {"title": "Add my CIFs to the built-in MP/COD catalog", "value": "custom_augmented"},
            {"title": "Use an existing RADAR-PD library archive", "value": "archive"},
        ]
        state.library_archive_source_options = [
            {"title": "Upload archive from this computer", "value": "computer"},
            {"title": "Choose archive from Galaxy History", "value": "galaxy"},
        ]
        self._init_live_setup()
        self._init_live_restore()
        self._init_live_settings_review()
        self._init_library_reviews()
        self._init_live_assistant()
        self._single_reset_values = {
            field: deepcopy(getattr(state, field)) for field in CONFIG_FORM_FIELDS
        }
        self._live_reset_values = {
            field: deepcopy(getattr(state, field)) for field in (
                *("live_" + name for name in CONFIG_FORM_FIELDS),
                *("live_" + name for name in LIBRARY_FIELDS),
                "live_configuration_source", "live_post_analysis_selected",
            ) if hasattr(state, field)
        }

    def create_ui(self) -> None:
        self.set_theme("CompactTheme")
        with super().create_ui() as layout:
            layout.toolbar_title.set_text("RADAR-PD Interactive")
            # The pinned NOVA theme adds a generic EXIT button last. Replace it
            # with a session-specific action that explains the Galaxy job boundary.
            layout.actions.children.pop()
            with layout.actions:
                vuetify.VBtn("Contact developer", id="radar-contact-developer",
                    prepend_icon="mdi-message-text-outline", variant="text",
                    click="contact_open = true", disabled=("session_closing",))
                vuetify.VBtn(
                    "End session",
                    id="radar-end-session",
                    prepend_icon="mdi-logout",
                    color="white",
                    classes="mr-4 bg-secondary",
                    click=self.request_end_session,
                    loading=("session_closing",),
                    disabled=("session_closing",),
                )
            navigation_ack = self.server.trigger_name(self._acknowledge_session_navigation)
            self._leave_session_page = client.JSEval(exec=(
                "($event) => { window.location.replace('/'); "
                f"Promise.resolve(trigger('{navigation_ack}', [$event])).catch(() => {{}}); }}"
            )).exec
            self._scroll_workspace_top = client.JSEval(
                exec=("window.requestAnimationFrame(() => window.requestAnimationFrame(() => {"
                      " const scroller = window.document.querySelector('.v-card.overflow-y-auto') || window.document.scrollingElement;"
                      " if (scroller) scroller.scrollTop = 0;"
                      " }));")
            ).exec
            # Vue deliberately ignores <style> elements embedded in a component
            # template. Client.Style registers the sheet in the document head,
            # which keeps the two-pane layout intact after reactive updates.
            client.Style(self._css() + self._live_assistant_css() + planning_css())
            with layout.content:
                self._contact_ui()
                planning_handoff_dialog(self)
                with html.Div(classes="radar-app-shell"):
                    self._header()
                    with vuetify.VTabs(model_value=("['planning', 'preparation'].includes(workspace_view) ? workspace_view : 'analysis'",),
                                       update_modelValue=(self.select_primary_workspace, "[$event]"),
                                       color="#15543c", classes="radar-primary-tabs", mandatory=True):
                        vuetify.VTab("Analysis", value="analysis", prepend_icon="mdi-chart-line")
                        vuetify.VTab("Experiment Planner", value="planning", prepend_icon="mdi-flask-outline")
                        vuetify.VTab("Experiment preparation", value="preparation", id="radar-experiment-preparation", prepend_icon="mdi-database-clock-outline")
                    with html.Div(
                        classes=("(setup_collapsed || ['planning','preparation'].includes(workspace_view) ? 'radar-layout is-collapsed' : 'radar-layout') + (!['planning','preparation'].includes(workspace_view) && workflow_mode === 'powgen' && live_assistant_open && !powgen_monitoring ? ' is-guided-live' : '')",),
                    ):
                        html.Div(classes="radar-setup-scrim", v_show="!['planning','preparation'].includes(workspace_view) && !setup_collapsed && !(workflow_mode === 'powgen' && live_assistant_open && !powgen_monitoring)",
                                 click="setup_collapsed = true", raw_attrs=['aria-hidden="true"'])
                        with html.Aside(classes="radar-setup-rail", v_show="!setup_collapsed && !['planning','preparation'].includes(workspace_view)"):
                            vuetify.VBtn("Close setup", classes="radar-drawer-close mb-2",
                                         prepend_icon="mdi-close", variant="text", size="small",
                                         click="setup_collapsed = true")
                            self._setup_page()
                        with html.Main(classes="radar-workspace"):
                            with html.Div(v_show="!['planning','preparation'].includes(workspace_view)"):
                                self._live_assistant_ui()
                            with html.Div(v_show="['planning','preparation'].includes(workspace_view) || workflow_mode !== 'powgen' || !live_assistant_open || powgen_monitoring"):
                                self._workspace_page()
            return layout

    def _header(self) -> None:
        with html.Header(classes="radar-context-header"):
            vuetify.VBtn(
                v_if="!['planning','preparation'].includes(workspace_view)",
                icon=("setup_collapsed ? 'mdi-menu-open' : 'mdi-menu'",),
                title=("setup_collapsed ? 'Open setup' : 'Close setup'",),
                variant="text",
                size="small",
                click="setup_collapsed = !setup_collapsed",
            )
            with html.Div(classes="radar-context-title"):
                html.Div("{{ workspace_view === 'planning' ? 'Experiment Planner' : workspace_view === 'preparation' ? 'Experiment preparation' : workspace_view === 'experiment' ? 'Live experiment' : workspace_view === 'battery' ? 'Battery experiments' : 'Analysis workspace' }}", classes="radar-product-name")
            vuetify.VSpacer()
            vuetify.VChip(
                text=("application_version",),
                prepend_icon="mdi-source-branch",
                variant="outlined",
                size="small",
                title="Running RADAR-PD Interactive version",
            )
            vuetify.VChip(
                v_if="!['planning','preparation'].includes(workspace_view)",
                text=("connection_status",),
                color=("connection_ok ? '#dff2e8' : '#fff0d4'",),
                prepend_icon=("connection_ok ? 'mdi-cloud-check-outline' : 'mdi-cloud-alert-outline'",),
                variant="flat",
                size="small",
            )
            vuetify.VChip(
                v_if="!!selected_run_uid && !['experiment','preparation','planning'].includes(workspace_view)",
                text=("selected_run_display_name",),
                prepend_icon="mdi-flask-outline",
                variant="outlined",
                size="small",
                classes="radar-run-chip",
            )
            vuetify.VChip(
                v_if="!!selected_run_uid && !['experiment','preparation','planning'].includes(workspace_view)",
                text=("selected_run_badge",),
                color=("selected_run_badge_color",),
                variant="flat",
                size="small",
            )
            # Use a native anchor: Vuetify's VBtn drops target/rel in the pinned
            # runtime, which would navigate away and disconnect the workspace.
            with html.A(
                id="radar-user-guide",
                href="./user-guide/index.html",
                target="_blank",
                rel="noopener noreferrer",
                title="Open the screenshot guide in a new tab",
                classes="radar-guide-link",
            ):
                vuetify.VIcon("mdi-book-open-page-variant-outline", size="small")
                html.Span("User guide")
            vuetify.VBtn(
                "Battery experiments",
                v_if="!['planning','preparation'].includes(workspace_view)",
                prepend_icon="mdi-battery-charging-outline",
                variant="outlined",
                size="small",
                click=self.open_battery_workspace,
            )
            vuetify.VBtn(
                "Clear workspace",
                v_if="run_rows.length || rf_experiments.length || rf_jobs.length || !!powgen_ipts || !!selected_run_uid || !!prep_library || !!prep_reference || !!prep_parent_path || !!prep_profile_path",
                prepend_icon="mdi-broom",
                variant="text",
                size="small",
                click=self.request_clear_workspace,
            )
            with vuetify.VDialog(v_model="clear_workspace_dialog", max_width=560, persistent=True):
                with vuetify.VCard():
                    vuetify.VCardTitle("Clear this workspace")
                    vuetify.VCardText(
                        "Stop Live monitoring and queued/future refinement and preparation work, release loaded run and plot data, and reset the IPTS and preparation setup. Already-submitted Galaxy jobs continue. Saved results and refinement receipts remain in History. Prepared libraries are kept but deselected."
                    )
                    vuetify.VCardText(
                        "{{ session_save_message }} Please keep this session open.",
                        v_if="workspace_clearing",
                        role="status",
                    )
                    with vuetify.VCardActions():
                        vuetify.VSpacer()
                        vuetify.VBtn("Keep working", click="clear_workspace_dialog = false", variant="text",
                                     disabled=("workspace_clearing",))
                        vuetify.VBtn("Clear workspace", click=self.clear_workspace, color="primary",
                                     disabled=("workspace_clearing",), loading=("workspace_clearing",))
            with vuetify.VDialog(v_model="end_session_dialog", max_width=560, persistent=True):
                with vuetify.VCard():
                    vuetify.VCardTitle("End RADAR-PD session")
                    vuetify.VCardText(
                        "Release this interactive container and return to Galaxy. Live monitoring and queued/future refinement work stop. Already-submitted Galaxy jobs continue and their results remain in History."
                    )
                    html.Div("{{ session_save_message }} Submitted scientific jobs continue independently.",
                             v_if="session_closing && !session_exit_ready", classes="pa-4")
                    with html.Div(v_if="session_exit_ready", classes="pa-4", role="status"):
                        html.P("Recovery checkpoints saved. Returning to Galaxy…")
                        html.A("Return to Galaxy", href="/")
                    with vuetify.VCardActions():
                        vuetify.VSpacer()
                        vuetify.VBtn("Keep working", click="end_session_dialog = false", variant="text", disabled=("session_closing",))
                        vuetify.VBtn("End session", click=self.end_session, color="primary", loading=("session_closing",), disabled=("session_closing",))

    def request_clear_workspace(self, **_: Any) -> None:
        self.server.state.clear_workspace_dialog = True
        self.server.state.flush()

    def request_end_session(self, **_: Any) -> None:
        self.server.state.end_session_dialog = True
        self.server.state.flush()

    def _session_action_blocker(self) -> str:
        state = self.server.state
        if getattr(state, 'plan_busy', False):
            return "Wait for the planner calculation to finish, or cancel it in Experiment Planner."
        if getattr(state, 'session_closing', False):
            return "This session is saving its recovery state before closing."
        if getattr(state, 'workspace_clearing', False):
            return "This workspace is saving its recovery state before clearing."
        if (state.busy or state.live_launch_busy or self._pending_submission_tokens
                or getattr(self, "_powgen_submissions_in_flight", 0)):
            return "Wait for the current Galaxy submission to be acknowledged, then try again."
        if (state.rf_busy or state.rf_loading or state.rf_queue_running or state.selected_run_loading
                or getattr(self, "_refinement_approving", False)):
            return "Wait for the current recipe, result load, or refinement dispatch to finish, then try again."
        if getattr(state,'prep_busy',False):
            return "Wait for the current preparation operation to be acknowledged, then try again."
        return ""

    async def _stop_session_enrollment(self) -> None:
        component = None
        component_started = time.monotonic()

        def report(message, next_component=None):
            nonlocal component, component_started
            now = time.monotonic()
            if component is not None:
                self._session_timing('checkpoint_component_saved', component=component,
                                     elapsed_seconds=round(now - component_started, 3))
            component, component_started = next_component, now
            self.server.state.session_save_message = message
            self.server.state.flush()

        report("Saving experiment-preparation recovery state.", 'experiment_preparation')
        shutdown=getattr(self,'_preparation_shutdown',None)
        if callable(shutdown):await shutdown()
        report("Saving live-acquisition recovery state.", 'live_acquisition')
        await self.webmon_shutdown()
        report("Saving model-comparison results and pending work.", 'model_comparison')
        await self._pause_model_campaigns()
        report("Saving the scan-monitor recovery state.", 'scan_monitor')
        monitor_task = self._powgen_monitor_task
        was_draining_monitor = monitor_task is not None and not monitor_task.done()
        if self.server.state.powgen_monitoring:
            self.stop_powgen_monitoring()
        if monitor_task is not None and not monitor_task.done():
            # Background uploads own detached snapshots, but the final state
            # must reach History before this container or workspace is removed.
            await monitor_task
        if getattr(self, '_powgen_checkpoint_error', None):
            from .checkpoint_uploads import CheckpointUploadPending
            if was_draining_monitor and isinstance(self._powgen_checkpoint_error, CheckpointUploadPending):
                raise self._powgen_checkpoint_error
            controller = self._powgen_controller
            if controller is None:
                raise self._powgen_checkpoint_error
            await asyncio.to_thread(controller.persist_state)
            self._powgen_checkpoint_error = None
        workspace = getattr(self, "_refinement_workspace", None)
        if workspace is not None:
            report("Saving refinement recipes and their completed results.", 'refinement')
            pending_experiments = {
                recipe["experiment"] for recipe in workspace.state["recipes"].values()
                if recipe.get("armed")
            }
            pending_experiments.update(
                job["source"]["experiment"] for job in workspace.state["jobs"].values()
                if job.get("status") == "queued"
            )
            for experiment in pending_experiments:
                workspace.pause(experiment)
            # Persist completed receipts as well as any disarmed future recipe.
            # A cleared or closed container cannot rely on its local manifest.
            await asyncio.to_thread(workspace.checkpoint)
            checkpoint_task = self._refinement_checkpoint_task
            if checkpoint_task is not None and not checkpoint_task.done():
                await checkpoint_task
        report("Recovery checkpoints saved.")

    @staticmethod
    def _session_timing(event: str, **values: Any) -> None:
        # Emit only fixed stage labels and timings, never checkpoint contents,
        # dataset paths or credentials. Supervisor's exit timestamps then
        # separate durable saving/navigation from later Galaxy publication.
        print('[RADAR-PD SESSION] ' + json.dumps(dict(
            schema='radar-pd-session-timing/v1',
            utc=datetime.now(timezone.utc).isoformat(), event=event, **values)), flush=True)

    def _acknowledge_session_navigation(self, nonce: str) -> bool:
        event = getattr(self, "_session_navigation_ack", None)
        if (not isinstance(nonce, str) or nonce != getattr(self, "_session_navigation_nonce", None)
                or event is None or event.is_set()
                or not self.server.state.session_closing or not self.server.state.session_exit_ready):
            return False
        event.set()
        return True

    async def end_session(self, **_: Any) -> None:
        state = self.server.state
        if getattr(state, 'session_closing', False):
            return
        self._invalidate_powgen_resume()
        self._invalidate_live_restore()
        blocker = self._session_action_blocker()
        if blocker:
            state.end_session_dialog = False
            state.workspace_notice = blocker
            state.workspace_notice_kind = "warning"
            state.flush()
            return
        state.session_closing = True
        state.session_exit_ready = False
        state.flush()
        close_started = time.monotonic()
        self._session_timing('close_started')
        try:
            await self._stop_session_enrollment()
        except Exception as exc:
            self._session_timing('checkpoint_save_failed', error_type=type(exc).__name__,
                                 elapsed_seconds=round(time.monotonic() - close_started, 3))
            state.session_closing = False
            state.end_session_dialog = False
            state.workspace_notice = f"The session is still open because its recovery state could not be saved: {exc}"
            state.workspace_notice_kind = "warning"
            state.flush()
            return
        self._session_timing('checkpoints_saved', elapsed_seconds=round(time.monotonic() - close_started, 3))
        state.nova_kill_jobs_on_exit = False
        state.session_exit_ready = True
        state.flush()
        nonce = self._session_navigation_nonce = uuid.uuid4().hex
        event = self._session_navigation_ack = asyncio.Event()
        navigation_started = time.monotonic()
        try:
            self._leave_session_page(nonce)
            # A timer alone cannot prove the queued JS action reached the
            # browser. Its callback acknowledges after dispatching navigation.
            await asyncio.wait_for(event.wait(), timeout=SESSION_NAVIGATION_TIMEOUT)
            self._session_timing('navigation_acknowledged',
                                 elapsed_seconds=round(time.monotonic() - navigation_started, 3))
        except asyncio.TimeoutError:
            self._session_timing('navigation_timeout',
                                 elapsed_seconds=round(time.monotonic() - navigation_started, 3))
            pass  # The native Return to Galaxy link remains available.
        finally:
            self._session_navigation_nonce = None
            self._session_navigation_ack = None
            self._session_timing('exit_callback_started',
                                 elapsed_seconds=round(time.monotonic() - close_started, 3))
            await self.exit_callback()

    async def clear_workspace(self, **_: Any) -> None:
        """Release this session's run and plot memory while retaining Galaxy outputs."""

        state = self.server.state
        if getattr(state, "workspace_clearing", False):
            return
        self._invalidate_powgen_resume()
        self._invalidate_live_restore()
        blocker = self._session_action_blocker()
        if blocker:
            state.clear_workspace_dialog = False
            state.workspace_notice = blocker
            state.workspace_notice_kind = "warning"
            state.flush()
            return
        state.workspace_clearing = True
        state.flush()
        try:
            await self._stop_session_enrollment()
            await self._clear_preparation_workspace()
        except Exception as exc:
            state.workspace_clearing = False
            state.clear_workspace_dialog = False
            state.workspace_notice = f"The workspace was not cleared because recovery state could not be saved: {exc}"
            state.workspace_notice_kind = "warning"
            state.flush()
            return
        state.workspace_clearing = False

        for task in tuple(self._monitor_tasks | self._utility_tasks):
            if not task.done():
                task.cancel()
        self._monitor_tasks.clear()
        self._utility_tasks.clear()
        self._monitored_uids.clear()
        self._result_open_owner = None
        self._result_context = object()
        # A restored watch may leave every editable draft field at its default,
        # so form-change callbacks cannot be relied on to retire its WebMON data.
        # Recovery was saved above; only successful Clear discards this view.
        self._webmon_clear_scope()
        self._webmon_display_scope = None
        self._webmon_stream_scope = None
        state.webmon_runs = []
        state.webmon_latest = ""
        state.webmon_checked = "Not checked"
        state.webmon_connection = "Not connected"
        state.webmon_message = "Start or restore a saved Live watch, then refresh to select a stored or current WebMON scan."
        self._result_publications = {}
        self._result_preview_sources = {}
        self._opening_run_uid = None
        getattr(self, "_history_result_requests", {}).clear()
        getattr(self, "_history_result_request_options", {}).clear()
        # Active reads finish without touching the cleared workspace. Their
        # completion callbacks release the last retained transfer references.
        for uid, entry in tuple(getattr(self, "_history_result_downloads", {}).items()):
            self._prune_history_result_download(uid, entry)
        self.records.clear()
        self.utility_actions.clear()
        if hasattr(self, "_battery_inventory"):
            self._battery_context_changed()
            state.battery_ipts = ""
        self._auto_opened_uids.clear()
        self._published_checkpoint_ids.clear()
        self._dataset_label_cache.clear()
        self._powgen_sample_indexes.clear()
        self._run_visibility_cutoff = datetime.now(timezone.utc)

        state.workspace_view = "monitor"
        state.setup_collapsed = False
        state.run_rows = []
        state.run_selection = []
        state.run_search = ""
        state.history_panels = []
        state.comparison_run_uids = []
        state.previous_runs_hidden = True
        for name, value in {
            "selected_run_uid": "", "selected_run_name": "No run selected",
            "selected_run_display_name": "No run selected",
            "selected_run_status": "-", "selected_analysis_status": "-",
            "selected_result_status": "-", "selected_publication_status": "-",
            "selected_publication_target": "", "selected_publication_job_id": "",
            "selected_publish_message": "", "selected_galaxy_job_id": "Pending",
            "selected_run_stage": "-", "selected_run_progress": 0,
            "selected_run_progress_known": False,
            "selected_run_message": "", "selected_run_console": "",
            "selected_run_loading": False, "selected_result_load_error": "",
            "selected_result_load_message": "", "selected_run_elapsed": "-",
            "selected_result_load_rows": [], "selected_result_load_elapsed": "",
            "monitor_stages": [], "run_provenance_rows": [],
            "viewed_run_mode": "", "viewed_run_name": "",
            "viewed_configuration": "", "last_log": "",
            "result_explorer_available": False, "gsasii_launch_url": "",
            "gsasii_session_status": "", "gsasii_status_message": "",
        }.items():
            setattr(state, name, value)
        self._reset_result_state()
        self._post_analysis_scope_states.clear()
        self._post_analysis_scope = ""
        self._post_analysis_scope_owner = None
        self._post_analysis_scans = []
        self._post_analysis_result = {"views": []}
        state.post_analysis_panels = []
        state.post_analysis_observation_rows = []
        state.post_analysis_status = "Waiting for completed scans"
        self._init_transition_tracking()
        self._init_unet_transition_tracking()
        for task in tuple(self._refinement_tasks):
            if not task.done():
                task.cancel()
        if self._refinement_tasks:
            await asyncio.gather(*self._refinement_tasks, return_exceptions=True)
        self._refinement_tasks.clear()
        self._refinement_workspace = None
        self._refinement_refresh_task = None
        self._refinement_queue_task = None
        self._refinement_checkpoint_task = None
        self._refinement_checkpoint_dirty = False
        self._refinement_selection_token = ""
        self._refinement_view_cache = {}
        self._refinement_trend_cache = {}
        self._refinement_trend_cache_bytes = 0
        self._refinement_sha_cache.clear()
        for name, value in self._refinement_state_defaults().items():
            setattr(state, name, deepcopy(value))

        # A new IPTS must not inherit the previous profile, CIF library, sample
        # chemistry, or experiment-scoped configuration by accident.
        # Beamline switching preserves a displayed watch, so Clear must retire
        # its controller explicitly before invoking the draft reset callback.
        self._powgen_controller = None
        self._powgen_controller_configuration = None
        self._powgen_settings_signature = None
        state.powgen_ipts = ""
        self._active_live_beamline = None
        self._live_beamline_changed()
        for name, value in self._single_reset_values.items():
            setattr(state, name, deepcopy(value))
        for name, value in self._live_reset_values.items():
            setattr(state, name, deepcopy(value))
        state.live_saved_configuration_id = ""
        self._live_uploaded_assets.clear()
        self._live_saved_configurations.clear()
        self._library_action_contexts.clear()
        for context in ("single", "live"):
            draft = LibraryDraft(state, context)
            draft.library_builder_generation = ""
            draft.library_builder_partial_review = {}
            draft.library_builder_previous_library = {}
            draft.library_builder_decision_pending = False
            draft.library_builder_decision_token = ""
            draft.library_builder_failure_search = ""
            draft.library_builder_active = False
            draft.library_builder_status = "idle"
            draft.library_builder_progress = 0
            draft.library_builder_built_count = 0
            draft.library_builder_requested_count = 0
            draft.library_builder_skipped_count = 0
            draft.library_builder_failure_rows = []
            draft.library_builder_duplicate_count = 0
            draft.library_builder_duplicate_rows = []
        for name in ("data_path", "instrument_path", "main_cif_path", "database_archive_path",
                     "config_import_path", "sample_elements", "environment_elements", "run_name",
                     "history_data_id", "history_instrument_id", "history_main_cif_id",
                     "history_database_id", "history_configuration_id", "facility_ipts"):
            setattr(state, name, "")
        state.database_source = "builtin"
        state.main_cif_source = "none"
        state.error_message = ""
        state.notice = ""
        state.clear_workspace_dialog = False
        self._reset_model_view()
        self._reset_live_assistant()
        self._clear_live_restore_selection()
        state.workspace_notice = (
            "Workspace cleared. Galaxy jobs, saved results and refinement receipts remain in History. "
            "Prepared libraries are kept; choose one again to reuse it. "
            "Enter another IPTS or show earlier recent runs when needed."
        )
        state.workspace_notice_kind = "success"
        state.flush()

    def _facility_picker(
        self,
        *,
        title: str,
        directory_model: str,
        subdirectory_model: str,
        directory_items: str,
        file_model: str,
        file_items: str,
        open_action: Any,
        up_action: Any,
        select_action: Any,
        file_label: str,
    ) -> None:
        """Render one role-filtered, progressive IPTS shared-folder picker."""

        with html.Div(classes="radar-facility-picker"):
            html.Strong(title, classes="radar-facility-picker-title")
            with html.Div(classes="radar-facility-path-row"):
                vuetify.VTextField(
                    v_model=(directory_model,),
                    label="Current folder",
                    readonly=True,
                    density="compact",
                    variant="outlined",
                    hide_details=True,
                )
                vuetify.VBtn(
                    icon="mdi-arrow-up",
                    title="Go to parent folder",
                    click=up_action,
                    variant="outlined",
                    size="small",
                )
            with html.Div(classes="radar-facility-path-row mt-2"):
                vuetify.VSelect(
                    v_model=(subdirectory_model,),
                    items=(directory_items,),
                    item_title="title",
                    item_value="value",
                    label="Subfolder",
                    density="compact",
                    variant="outlined",
                    hide_details=True,
                    clearable=True,
                    no_data_text="No readable subfolders",
                )
                vuetify.VBtn(
                    icon="mdi-folder-open-outline",
                    title="Open selected folder",
                    click=open_action,
                    disabled=(f"!{subdirectory_model}",),
                    variant="outlined",
                    size="small",
                )
            vuetify.VSelect(
                v_model=(file_model,),
                items=(file_items,),
                item_title="title",
                item_value="value",
                label=file_label,
                density="compact",
                variant="outlined",
                clearable=True,
                no_data_text="No compatible files in this folder",
                update_modelValue=(select_action, "[$event]"),
                classes="mt-2",
            )

    def _facility_workspace_controls(self) -> None:
        """Render one lazy, IPTS-confined experiment working-folder browser."""

        with html.Div(
            v_show="input_source === 'ipts_browser' || instrument_source === 'ipts' || main_cif_source === 'ipts' || publish_results_to_ipts",
            classes="radar-facility-picker",
        ):
            html.Strong("Experiment working folder", classes="radar-facility-picker-title")
            html.P(
                "Select a neutron facility, a supported diffraction beamline, an IPTS, and the folder containing this analysis.",
                classes="radar-help-copy",
            )
            with html.Div(classes="radar-field-pair"):
                vuetify.VSelect(
                    label="Neutron facility",
                    v_model=("facility_site",),
                    items=("facility_options",),
                    item_title="title",
                    item_value="value",
                    density="compact",
                    variant="outlined",
                )
                vuetify.VSelect(
                    label="Diffraction beamline",
                    v_model=("facility_instrument",),
                    items=("facility_instruments",),
                    item_title="title",
                    item_value="value",
                    density="compact",
                    variant="outlined",
                    no_data_text="No supported diffraction beamlines are readable",
                )
            html.P(
                "Only powder and engineering diffraction beamlines supported by RADAR-PD are listed.",
                classes="radar-help-copy",
            )
            vuetify.VAlert(
                v_show="facility_site === 'SNS'",
                text=(
                    "POWGEN (PG3) live experiments use the dedicated POWGEN Live Experiment panel above. "
                    "This folder browser is for supported one-pattern neutron analyses."
                ),
                type="info",
                variant="tonal",
                density="compact",
                classes="mb-2",
            )
            vuetify.VCombobox(
                label="Experiment (IPTS)",
                v_model=("facility_ipts",),
                items=("facility_ipts_options",),
                item_title="title",
                item_value="value",
                density="compact",
                variant="outlined",
                hint="Select a recent IPTS or enter any IPTS number, for example IPTS-34537.",
                persistent_hint=True,
                no_data_text="Choose an instrument or enter an IPTS",
            )
            vuetify.VAlert(
                v_show="!facility_available",
                text=("'The ' + facility_site + ' filesystem is not mounted in this interactive session.'",),
                type="warning",
                variant="tonal",
                density="compact",
            )
            with html.Div(classes="radar-facility-path-row"):
                vuetify.VTextField(
                    v_model=("facility_working_directory",),
                    label="Current working folder",
                    readonly=True,
                    density="compact",
                    variant="outlined",
                    hide_details=True,
                )
                vuetify.VBtn(
                    icon="mdi-arrow-up",
                    title="Go to parent folder",
                    click=self.up_facility_working_directory,
                    disabled=("facility_working_directory === '.'",),
                    variant="outlined",
                    size="small",
                )
            with html.Div(classes="radar-facility-path-row mt-2"):
                vuetify.VSelect(
                    v_model=("facility_working_subdirectory",),
                    items=("facility_working_directories",),
                    item_title="title",
                    item_value="value",
                    label="Enter subfolder",
                    density="compact",
                    variant="outlined",
                    hide_details=True,
                    clearable=True,
                    no_data_text="No readable subfolders",
                    update_modelValue=(self.open_facility_working_directory, "[$event]"),
                )
            vuetify.VBtn(
                "Refresh folder",
                click=self.refresh_facility_browser,
                prepend_icon="mdi-refresh",
                variant="text",
                size="small",
                block=True,
            )
            vuetify.VAlert(
                v_show="!!facility_browser_message",
                text=("facility_browser_message",),
                type=("facility_working_readable ? 'info' : 'warning'",),
                variant="tonal",
                density="compact",
            )
            vuetify.VSwitch(
                v_model=("publish_results_to_ipts",),
                label="Export completed results into this working folder",
                hint="Galaxy History remains authoritative. NDIP exports the result archive under your authenticated facility identity.",
                persistent_hint=True,
                color="#15543c",
                density="compact",
                inset=True,
                disabled=("!facility_working_readable",),
            )
            vuetify.VAlert(
                v_show="publish_results_to_ipts",
                text="A uniquely named results ZIP will be written directly into the current working folder.",
                type="info",
                variant="tonal",
                density="compact",
            )

    def _remote_picker(
        self,
        *,
        title: str,
        directory_model: str,
        subdirectory_model: str,
        directory_items: str,
        file_model: str,
        file_items: str,
        open_action: Any,
        up_action: Any,
        select_action: Any,
        file_label: str,
    ) -> None:
        """Render a Galaxy-authorized remote-file picker."""

        with html.Div(classes="radar-facility-picker"):
            html.Strong(title, classes="radar-facility-picker-title")
            with html.Div(classes="radar-facility-path-row"):
                vuetify.VTextField(
                    v_model=(directory_model,),
                    label="Current remote folder",
                    readonly=True,
                    density="compact",
                    variant="outlined",
                    hide_details=True,
                )
                vuetify.VBtn(
                    icon="mdi-arrow-up",
                    title="Go to parent folder",
                    click=up_action,
                    variant="outlined",
                    size="small",
                )
            with html.Div(classes="radar-facility-path-row mt-2"):
                vuetify.VSelect(
                    v_model=(subdirectory_model,),
                    items=(directory_items,),
                    item_title="title",
                    item_value="value",
                    label="Subfolder",
                    density="compact",
                    variant="outlined",
                    hide_details=True,
                    clearable=True,
                    no_data_text="No readable subfolders",
                )
                vuetify.VBtn(
                    icon="mdi-folder-open-outline",
                    title="Open selected folder",
                    click=open_action,
                    disabled=(f"!{subdirectory_model}",),
                    variant="outlined",
                    size="small",
                )
            vuetify.VSelect(
                v_model=(file_model,),
                items=(file_items,),
                item_title="title",
                item_value="value",
                label=file_label,
                density="compact",
                variant="outlined",
                clearable=True,
                no_data_text="No compatible files in this folder",
                update_modelValue=(select_action, "[$event]"),
                classes="mt-2",
            )

    def _remote_source_controls(self) -> None:
        with html.Div(classes="radar-field-pair"):
            vuetify.VSelect(
                label="Authorized file source",
                v_model=("remote_source",),
                items=("remote_sources",),
                item_title="title",
                item_value="value",
                density="compact",
                variant="outlined",
                no_data_text="Discover sources first",
            )
            vuetify.VBtn(
                "Discover SNS sources",
                click=self.discover_remote_sources,
                prepend_icon="mdi-cloud-search-outline",
                variant="outlined",
                color="#15543c",
            )
        vuetify.VAlert(
            v_show="!!remote_message",
            text=("remote_message",),
            type=("remote_available ? 'info' : 'warning'",),
            variant="tonal",
            density="compact",
            classes="mb-2",
        )

    @contextmanager
    def _setup_section(
        self,
        number: int,
        title: str,
        value: int,
        status_expression: str,
        *,
        v_show: str | None = None,
        display_number: str | None = None,
        key_prefix: str = "setup",
    ) -> Any:
        panel_options: dict[str, Any] = {
            "value": (str(value),),
            "key": f"'{key_prefix}-{number}'",
            "id": f"radar-{key_prefix}-{number}",
            "classes": "radar-setup-panel",
        }
        if v_show:
            panel_options["v_show"] = v_show
        with vuetify.VExpansionPanel(**panel_options):
            with vuetify.VExpansionPanelTitle(classes="radar-setup-title"):
                if display_number:
                    html.Span(f"{{{{ {display_number} }}}}", classes="radar-step-number")
                else:
                    html.Span(str(number), classes="radar-step-number")
                html.Span(title, classes="radar-step-label")
                vuetify.VSpacer()
                vuetify.VIcon(
                    icon=(f"{status_expression} ? 'mdi-check-circle' : 'mdi-circle-outline'",),
                    color=(f"{status_expression} ? '#1f6b4b' : '#91a099'",),
                    size="small",
                )
            # Stateful controls must survive panel collapse. Vuetify otherwise
            # lazily unmounts expansion content, which recreates file inputs
            # and was the root of the sibling-reset/duplicate-upload defect.
            with vuetify.VExpansionPanelText(eager=True):
                yield

    @staticmethod
    def _live_fix_chip(label: str, condition: str, panel: int, target: str) -> None:
        vuetify.VBtn(
            label, v_if=condition, size="small", variant="tonal", color="#15543c",
            prepend_icon="mdi-arrow-right-circle-outline",
            click=(f"live_setup_panels = [{panel}]; $nextTick(() => {{"
                   f"const el = window.document.getElementById('{target}');"
                   "if (el?.tagName === 'DETAILS') el.open = true;"
                   "const rail = el?.closest('.radar-setup-rail');"
                   "if (el && rail) rail.scrollTop += el.getBoundingClientRect().top - rail.getBoundingClientRect().top - rail.clientHeight * .28;"
                   "el?.focus?.(); })"),
        )

    @staticmethod
    def _number_field(*children: Any, **kwargs: Any) -> Any:
        """Create a keyboard-editable numeric field without browser wheel stepping."""

        kwargs.setdefault("type", "text")
        kwargs.setdefault("inputmode", "decimal")
        return vuetify.VTextField(*children, **kwargs)

    def _setup_page(self) -> None:
        with html.Div(v_if="workflow_mode === 'powgen' && powgen_results_refresh_available",
                      classes="radar-watch-context mb-3", raw_attrs=['role="status"']):
            html.Div("DISPLAYED WATCH", classes="radar-micro-label")
            html.Strong("{{ powgen_dashboard_title }} · {{ powgen_monitoring ? 'Monitoring' : 'Stopped' }}")
            html.P("The setup below is a separate draft. Editing it does not change this watch, its saved results, or already-submitted Galaxy jobs.")
            with html.Div(classes="radar-watch-context-actions"):
                vuetify.VBtn("View watch", click=self.show_powgen_dashboard,
                             variant="outlined", size="small", prepend_icon="mdi-chart-timeline-variant")
                vuetify.VBtn("Clear workspace for new watch", click=self.request_clear_workspace,
                             variant="text", size="small", prepend_icon="mdi-source-fork")
        html.Div("NEW WATCH DRAFT", v_if="workflow_mode === 'powgen' && !powgen_results_refresh_available",
                 classes="radar-rail-kicker mb-2")
        vuetify.VBtn(text=("live_assistant_steps.some(step => step.confirmed) ? 'Resume guided Live setup' : 'Guided Live setup'",),
                      v_show="workflow_mode === 'powgen'", click=self.open_live_assistant,
                      prepend_icon="mdi-message-text-outline", disabled=("powgen_monitoring || live_launch_busy || live_library_builder_active",),
                      color="#15543c", variant="outlined", block=True, classes="mb-3")
        html.P("Guided answers and manual Live fields share this draft. Editing a field only reopens steps that depend on it.",
               v_if="workflow_mode === 'powgen' && live_assistant_steps.some(step => step.confirmed)",
               classes="radar-rail-help")
        html.Div("SETUP", classes="radar-rail-kicker")
        html.H2("Configure analysis", classes="radar-rail-heading")
        html.P("Work from top to bottom. Earlier choices control the options that follow.", classes="radar-rail-help")

        html.Div("WORKFLOW", classes="radar-rail-kicker mt-2 mb-1")
        with vuetify.VBtnToggle(
            v_model=("workflow_mode",),
            mandatory=True,
            divided=True,
            color="#15543c",
            classes="radar-workflow-toggle mb-3",
            disabled=("powgen_monitoring",),
        ):
            with vuetify.VBtn(
                v_for="item in workflow_options",
                key="item.value",
                value=("item.value",),
                size="small",
                click="history_panels = []; run_search = ''",
            ):
                vuetify.VIcon(icon=("item.icon",), size="small", classes="mr-1")
                html.Span("{{ item.title }}")

        with vuetify.VExpansionPanels(
            v_model=("history_panels",),
            multiple=True,
            variant="accordion",
            classes="radar-history-panel mb-3",
        ):
            with vuetify.VExpansionPanel(value="history"):
                with vuetify.VExpansionPanelTitle():
                    vuetify.VIcon("mdi-history", size="small", classes="mr-2")
                    html.Span("Open Previous Run")
                with vuetify.VExpansionPanelText():
                    vuetify.VTextField(
                        v_model=("run_search",),
                        label="Search runs",
                        prepend_inner_icon="mdi-magnify",
                        density="compact",
                        variant="outlined",
                        hide_details=True,
                        clearable=True,
                    )
                    with html.Div(classes="radar-run-list"):
                        with vuetify.VListItem(
                            v_for="run in run_rows.filter(item => !run_search || (item.name + ' ' + item.display_name + ' ' + item.mode + ' ' + item.status + ' ' + item.created_display + ' ' + item.job_id).toLowerCase().includes(run_search.toLowerCase()))",
                            key="run.uid",
                            click=(self._run_selection_changed, "[run.uid]"),
                            classes="radar-run-list-item",
                        ):
                            html.Div("{{ run.display_name }}", classes="radar-run-list-name", title=("run.name",))
                            html.Div("{{ run.mode }} / {{ run.status }} · {{ run.created_display }} · job {{ run.job_short }}", classes="radar-run-list-meta")
                            html.Div("{{ run.stage }}", classes="radar-run-list-stage")
                        html.Div("This workspace is clear. Saved runs remain in Galaxy History.",
                                 v_if="!run_rows.length && previous_runs_hidden", classes="radar-empty-compact")
                        html.Div("No RADAR-PD runs are in this Galaxy history.",
                                 v_if="!run_rows.length && !previous_runs_hidden", classes="radar-empty-compact")
                    vuetify.VBtn(
                        "Refresh from Galaxy",
                        click=self._recover_runs,
                        prepend_icon="mdi-refresh",
                        variant="text",
                        size="small",
                        block=True,
                        classes="mt-2",
                    )
                    vuetify.VBtn(
                        "Show earlier recent runs",
                        v_if="previous_runs_hidden",
                        click=self.restore_earlier_runs,
                        prepend_icon="mdi-history",
                        variant="text",
                        size="small",
                        block=True,
                    )
                    vuetify.VSelect(
                        label="Compare completed runs",
                        v_model=("comparison_run_uids",),
                        items=("run_rows.filter(item => item.status === 'Ok')",),
                        item_title="display_name",
                        item_value="uid",
                        multiple=True,
                        chips=True,
                        closable_chips=True,
                        density="compact",
                        variant="outlined",
                        hint="Select 2–50 runs for a Galaxy series comparison.",
                        persistent_hint=True,
                        classes="mt-3",
                    )
                    vuetify.VBtn(
                        "Compare selected series",
                        click=self.compare_selected_runs,
                        disabled=("comparison_run_uids.length < 2 || comparison_run_uids.length > 50",),
                        prepend_icon="mdi-chart-timeline-variant",
                        variant="outlined",
                        size="small",
                        block=True,
                    )

        self._live_restore_ui()
        self._live_settings_review_ui()
        vuetify.VSelect(
            v_show="workflow_mode === 'powgen'", label="Live beamline",
            v_model=("live_beamline",), items=("live_beamline_options",),
            item_title="title", item_value="value", disabled=("powgen_monitoring",),
            density="compact", variant="outlined",
            hint="Stop monitoring before changing the beamline. Each beamline uses its own reduced products and calibration rules.",
            persistent_hint=True,
        )
        vuetify.VAlert(
            v_show="workflow_mode === 'powgen' && (live_beamline === 'HB2A' || live_beamline === 'SNAP')",
            text=("live_beamline === 'HB2A' ? 'Preview support: exact published cycle profiles can be selected automatically. Other setups need a supplied profile. Review sample corrections; end-to-end NDIP validation remains pending.' : 'Preview support: supply a reviewed instrument profile. Quantitative calibration and end-to-end NDIP validation remain pending.'",),
            type="info", variant="tonal", density="compact", classes="mb-3",
        )
        with vuetify.VExpansionPanels(v_model=("live_setup_panels",), multiple=True, variant="accordion", v_show="workflow_mode === 'powgen'", classes="radar-setup-panels mb-3"):
            with self._setup_section(1, "Experiment", 0, "!!powgen_ipts", key_prefix="live-setup"):
                vuetify.VTextField(
                    id="radar-live-ipts",
                    label=("live_beamline_label + ' experiment (IPTS)'",),
                    v_model=("powgen_ipts",),
                    placeholder="IPTS-38000",
                    density="compact",
                    variant="outlined",
                    disabled=("powgen_monitoring || live_launch_busy",),
                    hint=("'Enter the IPTS that owns the ' + live_beamline_label + ' experiment.'",),
                    persistent_hint=True,
                    blur=(self.request_powgen_sample_refresh, "[powgen_ipts]"),
                )
                vuetify.VSelect(
                    label="Reduction data folder", v_model=("powgen_source_subfolder",),
                    items=("powgen_source_options",), item_title="title", item_value="value",
                    density="compact", variant="outlined", disabled=("powgen_monitoring || powgen_sample_loading",),
                    hint=("live_beamline === 'HB2A' ? 'Use individual reduced patterns from this IPTS. Summed scan ranges stay separate.' : live_beamline === 'PG3' ? 'Refresh sample IDs to see folder paths and candidate files. Choose one folder; reprocessed copies are not combined.' : 'Refresh sample IDs to see folder paths and candidate files. Choose one reduction folder. A candidate filename does not prove profile compatibility.'",),
                    persistent_hint=True,
                )
                vuetify.VSelect(v_show="live_beamline === 'HB2A'",label='Reduced-product normalization',v_model=('hb2a_normalization',),
                    items=([{'title':'Time · norm_time.dat','value':'time'}, {'title':'Monitor · autoreduced.dat','value':'monitor'},
                        {'title':'Legacy export — normalization needs review','value':'legacy'}],),item_title='title',item_value='value',
                    disabled=('powgen_monitoring || live_launch_busy',),density='compact',variant='outlined',
                    hint='Monitor normalization corrects by the measured beam monitor; time normalization uses counting time. Match the product used in your reference analysis and review monitor reliability. Variants and summed scans are not combined.',persistent_hint=True)
                vuetify.VBtn(
                    "{{ live_beamline === 'HB2A' ? 'Refresh sample labels' : 'Refresh sample IDs' }}",
                    click=(self.request_powgen_sample_refresh, "[powgen_ipts]"),
                    loading=("powgen_sample_loading",),
                    disabled=("powgen_monitoring || powgen_sample_loading || !powgen_ipts",),
                    prepend_icon="mdi-refresh", variant="outlined", block=True, classes="mb-2",
                )
                html.P("{{ powgen_sample_message }}", classes="radar-help-copy")
                vuetify.VSelect(
                    id="radar-live-samples",
                    label="Samples to process", v_model=("powgen_processing_scope",),
                    items=("powgen_processing_options",),
                    item_title="title", item_value="value", density="compact", variant="outlined",
                    disabled=("powgen_monitoring || powgen_sample_loading",),
                )
                vuetify.VAutocomplete(
                    v_show="powgen_processing_scope === 'selected'",
                    label=("live_beamline === 'HB2A' ? 'Experiment-scoped sample labels' : 'Sample IDs and names'",), v_model=("powgen_processing_sample_ids",),
                    items=("powgen_discovered_sample_options",), item_title="title", item_value="value",
                    item_props="props",
                    multiple=True, chips=True, closable_chips=True, clearable=True,
                    density="compact", variant="outlined",
                    disabled=("powgen_monitoring || powgen_sample_loading",),
                    no_data_text="No sample IDs found. Refresh sample IDs after entering the IPTS.",
                    hint=("live_beamline === 'HB2A' ? 'Labels are scoped to their SPICE experiment. Review titles when names are reused for different specimens.' : 'Reused names show recorded run-title examples in the menu; these labels do not confirm chemistry. Only source-verified matching IDs are processed. Multiple samples need model assignments below.'",),
                    persistent_hint=True,
                )
                vuetify.VSelect(
                    label="Scans to process when monitoring starts",
                    v_model=("powgen_backfill_mode",),
                    items=("powgen_backfill_options",),
                    item_title="title",
                    item_value="value",
                    density="compact",
                    variant="outlined",
                    disabled=("powgen_monitoring || live_launch_busy",),
                    hint="This limit applies after sample selection. Every later matching scan is still monitored.",
                    persistent_hint=True,
                )
                vuetify.VSwitch(
                    label="Include scans labeled background or empty", v_model=("powgen_include_background",),
                    disabled=("powgen_monitoring || live_launch_busy",), density="compact", hide_details=True,
                )
                vuetify.VSwitch(
                    label="Include scans labeled ramp or cooling", v_model=("powgen_include_ramps",),
                    disabled=("powgen_monitoring || live_launch_busy",), density="compact", hide_details=True,
                )
                run_exclusions_control(
                    label="Review titles / exclude runs or reduced products",
                    disabled="powgen_monitoring || live_launch_busy", closable_chips=True,
                    hint="Selected entries are excluded. Role hints use run titles only; unclassified scans stay included. Review titles before starting.",
                )
                vuetify.VSelect(
                    v_show="live_beamline === 'PG3'",
                    label="Diffraction banks to process", v_model=("powgen_bank_scope",),
                    items=([{"title": "All banks, separate analyses", "value": "all"},
                            {"title": "Only selected banks", "value": "selected"}],),
                    item_title="title", item_value="value", density="compact", variant="outlined",
                    disabled=("powgen_monitoring || live_launch_busy",),
                )
                vuetify.VSelect(
                    id="radar-live-banks",
                    v_show="live_beamline === 'PG3' && powgen_bank_scope === 'selected'", label="Bank selection",
                    v_model=("powgen_processing_banks",), items=("powgen_bank_options",),
                    item_title="title", item_value="value", multiple=True, chips=True,
                    density="compact", variant="outlined", disabled=("powgen_monitoring || live_launch_busy",),
                    hint="Check the experiment with All banks first to discover bank IDs. Each selected bank gets its own analysis.",
                    persistent_hint=True,
                )
                vuetify.VSelect(
                    id="radar-live-source-bank",
                    v_show="live_beamline === 'NOM' || live_beamline === 'SNAP'", label="Source bank / focused histogram to analyze",
                    v_model=("nomad_physical_bank",), items=("powgen_bank_options",),
                    item_title="title", item_value="value", density="compact", variant="outlined",
                    disabled=("powgen_monitoring || live_launch_busy",),
                    hint="Analyze one source histogram per watch. Bank numbers depend on the reduction: focused Bank 1 is not necessarily detector bank 1. Verify the matching profile and its Bank label.",
                    persistent_hint=True,
                )
                vuetify.VSelect(
                    v_show="live_beamline === 'SNAP'", label="SNAP grouping / export variant",
                    v_model=("snap_product_family",), items=("snap_product_family_options",),
                    item_title="title", item_value="value", density="compact", variant="outlined",
                    disabled=("powgen_monitoring || live_launch_busy",),
                    hint="Refresh after choosing a folder. Different masks, tags and re-reductions stay separate; a newer filename is not silently substituted.",
                    persistent_hint=True,
                )
                vuetify.VSelect(
                    v_show="live_beamline === 'PG3'",
                    label="POWGEN wavelength",
                    v_model=("powgen_wavelength",),
                    items=("powgen_wavelength_options",),
                    item_title="title",
                    item_value="value",
                    density="compact",
                    variant="outlined",
                    disabled=("powgen_monitoring || live_launch_busy",),
                    hint="Automatic detection uses each file’s recorded wavelength, frequency, calibration cycle and bank. An explicit wavelength must agree with every selected run.",
                    persistent_hint=True,
                )
                with html.Div(
                    v_show="live_beamline !== 'PG3' || !!powgen_profile_error || powgen_instrument_source !== 'automatic'",
                    classes="radar-soft-panel mb-2",
                ):
                    vuetify.VAlert(
                        v_show="!!powgen_profile_error",
                        text=("'Input check: ' + powgen_profile_error",),
                        type="warning",
                        variant="tonal",
                        density="compact",
                        classes="mb-2",
                    )
                    vuetify.VSelect(
                        id="radar-live-profile-source",
                        label=("live_beamline_label + ' instrument profile'",),
                        v_model=("powgen_instrument_source",),
                        items=("powgen_instrument_source_options",),
                        item_title="title",
                        item_value="value",
                        density="compact",
                        variant="outlined",
                        disabled=("powgen_monitoring || live_launch_busy",),
                        hint=("live_beamline === 'HB2A' ? 'Automatic selection requires an exact published date, Ge reflection and collimation match. Other setups need a reviewed CW .instprm. An efficiency vcorr file is not a peak-shape profile.' : live_beamline !== 'PG3' ? 'Supply a reviewed GSAS-II .instprm matching the exported histogram, state/grouping and calibration. Detector calibration HDF5 files and generated dummy profiles are not accepted peak-shape calibrations.' : 'Use the GSAS-II profile for the POWGEN experiment cycle; historical files may be under /SNS/PG3/run_cycle_<cycle>_CAL.'",),
                        persistent_hint=True,
                    )
                    with html.Fieldset(
                        disabled=("powgen_monitoring || live_launch_busy",), classes="radar-plain-fieldset",
                        v_show="powgen_instrument_source === 'computer'",
                        key="'powgen-instrument-upload-panel'",
                    ):
                        self._powgen_instrument_upload = NamedFileUpload(
                            "powgen_instrument_path",
                            label="GSAS-II instrument profile",
                            help_text="This file is saved to Galaxy History and reused for every monitored scan.",
                            extensions=[".instprm", ".prm", ".inst", ".ins"],
                            key="powgen-instrument-upload",
                        )
                    vuetify.VAutocomplete(
                        v_show="powgen_instrument_source === 'galaxy'",
                        label="Instrument profile from Galaxy History",
                        v_model=("powgen_instrument_dataset_id",),
                        items=("history_instrument_datasets",),
                        item_title="display_name",
                        item_value="id",
                        density="compact",
                        variant="outlined",
                        disabled=("powgen_monitoring || live_launch_busy",),
                        clearable=True,
                        no_data_text="No GSAS-II instrument profiles are in this Galaxy History",
                    )
                    vuetify.VBtn("Refresh History inputs",v_show="powgen_instrument_source === 'galaxy'",
                                 click=self.refresh_history,disabled=("powgen_monitoring || live_launch_busy",),
                                 variant="text",size="small",prepend_icon="mdi-refresh")
                self._live_beamline_review_controls()
            with self._setup_section(2, "Candidate structures", 1, "live_database_source === 'builtin' || (live_database_source === 'archive' && ((live_library_archive_source === 'galaxy' && !!powgen_database_dataset_id) || (live_library_archive_source === 'computer' && !!live_database_archive_path)))", key_prefix="live-setup"):
                self._candidate_library_controls("live")
                vuetify.VSelect(
                    label="Known/main phase (optional)",
                    v_model=("powgen_main_cif_source",),
                    items=("powgen_main_cif_source_options",),
                    item_title="title",
                    item_value="value",
                    density="compact",
                    variant="outlined",
                    disabled=("powgen_monitoring || live_launch_busy",),
                    hint="Supply the dominant structural phase when known. Put trace impurity CIFs in the candidate library instead.",
                    persistent_hint=True,
                )
                with html.Fieldset(
                    disabled=("powgen_monitoring || live_launch_busy",), classes="radar-plain-fieldset",
                    v_show="powgen_main_cif_source === 'computer'",
                    key="'powgen-main-cif-upload-panel'",
                ):
                    self._powgen_main_cif_upload = NamedFileUpload(
                        "powgen_main_cif_path",
                        label="Known/main-phase CIF",
                        help_text="The CIF will be saved to Galaxy History and reused for every monitored scan.",
                        extensions=[".cif"],
                        optional=True,
                        key="powgen-main-cif-upload",
                    )
                vuetify.VAutocomplete(
                    v_show="powgen_main_cif_source === 'galaxy'",
                    label="Main-phase CIF from Galaxy History",
                    v_model=("powgen_main_cif_dataset_id",),
                    items=("history_cif_datasets",),
                    item_title="display_name",
                    item_value="id",
                    density="compact",
                    variant="outlined",
                    disabled=("powgen_monitoring || live_launch_busy",),
                    clearable=True,
                    no_data_text="No CIF datasets are in this Galaxy History",
                )
                vuetify.VBtn("Refresh History inputs",v_show="powgen_main_cif_source === 'galaxy'",
                             click=self.refresh_history,disabled=("powgen_monitoring || live_launch_busy",),
                             variant="text",size="small",prepend_icon="mdi-refresh")
            with self._setup_section(3, "Analysis settings", 2, "live_configuration_source === 'history' ? !!powgen_configuration_dataset_id && !powgen_configuration_error : !!live_sample_elements", key_prefix="live-setup"):
                self._live_analysis_setup()
            with self._setup_section(4, "Review and start", 3, "powgen_preflight_ready", key_prefix="live-setup"):
                vuetify.VBtn(
                    "Check experiment and inputs",
                    id="radar-live-review-check",
                    click=self.check_powgen_experiment,
                    prepend_icon="mdi-clipboard-check-outline",
                    variant="outlined",
                    size="small",
                    block=True,
                    classes="mb-2",
                    disabled=(
                        "powgen_monitoring || !powgen_ipts || "
                        "live_launch_busy || live_library_builder_active || live_library_builder_decision_pending || powgen_sample_loading || powgen_preflight_status === 'checking'",
                    ),
                )
                vuetify.VAlert(
                    v_show="powgen_preflight_status !== 'idle'",
                    text=("powgen_preflight_message",),
                    type=("powgen_preflight_ready ? 'success' : powgen_preflight_status === 'checking' ? 'info' : 'warning'",),
                    variant="tonal",
                    density="compact",
                    classes="mb-2",
                )
                with html.Div(
                    v_if="powgen_preflight_details.length",
                    classes="radar-preflight-summary mb-2",
                ):
                    with html.Div(
                        v_for="item in powgen_preflight_details",
                        key="item.label",
                        classes="radar-preflight-row",
                    ):
                        html.Span("{{ item.label }}", classes="radar-preflight-label")
                        html.Span("{{ item.value }}", classes="radar-preflight-value")
                with html.Details(v_if="powgen_preflight_errors.length", classes="radar-soft-panel mb-2"):
                    html.Summary("All input-check issues ({{ powgen_preflight_errors.length }})")
                    with html.Ul():
                        html.Li("{{ issue }}", v_for="(issue, index) in powgen_preflight_errors.slice((powgen_preflight_error_page - 1) * 50, powgen_preflight_error_page * 50)", key="index")
                    vuetify.VPagination(v_if="powgen_preflight_errors.length > 50",
                                        v_model=("powgen_preflight_error_page",),
                                        length=("Math.ceil(powgen_preflight_errors.length / 50)",), density="compact")
                vuetify.VAlert(
                    v_show="powgen_metadata_notices.length > 0",
                    text=("powgen_metadata_notices.join('; ')",),
                    type="warning", variant="tonal", density="compact", classes="mb-2",
                )
                with html.Details(v_if="live_beamline === 'PG3' ? powgen_identity_review_rows.length : powgen_metadata_resolution.length", classes="radar-soft-panel mb-2"):
                    html.Summary("Sample identity checks and choices")
                    html.P("Resolved identities retain their recorded sources. Conflicting or unidentified runs remain unassigned and cannot enter sample-bound Live analysis. To analyze one individually, use Single pattern, choose Browse an SNS/HFIR experiment folder, and select its exact reduced file and matching profile. This does not establish that two runs contain the same physical sample.", classes="radar-help-copy")
                    html.P("The full source identity inventory is shown below, with unresolved runs first. Displayed excluded runs are not enrolled; the selected sample and input check still control which scans can be analyzed.", v_if="live_beamline === 'PG3'", classes="radar-help-copy")
                    html.P("{{ powgen_identity_review_notices.join('; ') }}", v_if="live_beamline === 'PG3' && powgen_identity_review_notices.length", classes="radar-help-copy")
                    with html.Div(v_for="row in (live_beamline === 'PG3' ? powgen_identity_review_rows : powgen_metadata_resolution).slice(0, 100)", key="row.run_id || row.run_number", classes="radar-preflight-row"):
                        html.Span("{{ row.run_id || ('Run ' + row.run_number) }} · {{ row.verification === 'catalog_preview' ? 'Catalog preview · ' : '' }}{{ row.status }} · {{ row.sample_display || row.sample_id || 'No verified sample ID' }}")
                        html.Span("{{ row.selection_note || '' }}", classes="radar-help-copy")
                        html.Span("{{ (row.actions || []).map(a => a.message).join('; ') }}", classes="radar-help-copy")
                        html.Span("{{ (row.sources || []).map(s => s.kind + ': ' + s.value + (s.path ? ' (' + s.path + (s.line ? ':' + s.line : '') + ')' : '')).join('; ') }}", classes="radar-help-copy")
                    html.P("Showing the first 100 identity checks; unresolved runs appear first. Sample filtering does not hide this source evidence.", v_if="live_beamline === 'PG3' && powgen_identity_review_rows.length > 100", classes="radar-help-copy")
                    html.P("Showing the first 100 checks; narrow the sample selection to review a smaller group.", v_if="live_beamline !== 'PG3' && powgen_metadata_resolution.length > 100", classes="radar-help-copy")
                with html.Details(v_show="powgen_configuration_summary.length > 0", classes="radar-soft-panel mb-2"):
                    html.Summary("Analysis settings in this check")
                    with html.Div(v_for="item in powgen_configuration_summary", key="item.label", classes="radar-preflight-row"):
                        html.Span("{{ item.label }}", classes="radar-preflight-label")
                        html.Span("{{ item.value }}", classes="radar-preflight-value")
                with html.Div(classes="radar-soft-panel mb-2"):
                    html.Div("READ-ONLY SOURCE", classes="radar-micro-label")
                    html.Code("{{ powgen_source_directory }}")
                    html.P(
                        "The initial scan limit applies to the selected samples. Every later matching completed reduced pattern is monitored. Up to five analyses stay active. RADAR-PD does not write into the IPTS.",
                        classes="radar-help-copy mb-0",
                    )
                vuetify.VAlert(
                    text="This live monitor runs only while this NOVA session is open. Use NDIP Ingress for permanent or unattended background triggering.",
                    type="info",
                    variant="tonal",
                    density="compact",
                    classes="mb-2",
                )
                vuetify.VSelect(v_show="live_test_bank_options.length > 1", label="Bank for the one-scan test", v_model=("live_test_bank",), items=("live_test_bank_options",), item_title="title", item_value="value", density="compact", variant="outlined", disabled=("powgen_monitoring || live_launch_busy",))
                vuetify.VBtn("Test latest scan", click=self.test_live_scan, prepend_icon="mdi-flask-outline", variant="outlined", size="small", block=True, classes="mb-2", disabled=("powgen_monitoring || !powgen_preflight_ready || live_launch_busy || live_library_builder_decision_pending",))
                html.P("The test submits one analysis for the latest matching scan and selected test bank. Continuous monitoring stays stopped.", classes="radar-help-copy")
                html.P("{{ live_test_message }}", v_show="!!live_test_message", classes="radar-help-copy")
                with html.Div(
                    v_if="!powgen_monitoring && (!powgen_preflight_ready || !!live_restored_checkpoint_id || live_library_builder_decision_pending)",
                    classes="radar-fix-list mb-3", raw_attrs=['aria-label="Steps needed before monitoring"'],
                ):
                    html.Div("NEXT STEPS", classes="radar-micro-label")
                    self._live_fix_chip("Enter an IPTS", "!powgen_ipts", 0, "radar-live-ipts")
                    self._live_fix_chip("Choose samples", "powgen_processing_scope === 'selected' && !powgen_processing_sample_ids.length", 0, "radar-live-samples")
                    self._live_fix_chip("Choose POWGEN banks", "live_beamline === 'PG3' && powgen_bank_scope === 'selected' && !powgen_processing_banks.length", 0, "radar-live-banks")
                    self._live_fix_chip("Choose a source bank", "['NOM','SNAP'].includes(live_beamline) && !nomad_physical_bank", 0, "radar-live-source-bank")
                    self._live_fix_chip("Supply a matching profile", "powgen_instrument_source === 'computer' && !powgen_instrument_path || powgen_instrument_source === 'galaxy' && !powgen_instrument_dataset_id", 0, "radar-live-profile-source")
                    self._live_fix_chip("Choose a candidate library", "live_database_source === 'archive' && (live_library_archive_source === 'computer' && !live_database_archive_path || live_library_archive_source === 'galaxy' && !powgen_database_dataset_id)", 1, "radar-live-setup-2")
                    self._live_fix_chip("Choose saved analysis settings", "live_configuration_source === 'history' && !powgen_configuration_dataset_id", 2, "radar-live-setup-3")
                    self._live_fix_chip("Enter sample elements", "live_configuration_source === 'inline' && !(live_sample_elements || '').replace(/[,\\s]+/g, '')", 2, "radar-live-sample-elements")
                    self._live_fix_chip("Review sample model assignments", "(powgen_processing_scope === 'selected' ? powgen_processing_sample_ids.length : powgen_discovered_sample_options.length) > 1", 2, "radar-live-model-assignments")
                    vuetify.VBtn("Refresh Galaxy inputs", v_if="powgen_instrument_source === 'galaxy' && !history_instrument_datasets.length || live_configuration_source === 'history' && !history_configuration_datasets.length",
                                 click=self.refresh_history, size="small", variant="tonal", color="#15543c", prepend_icon="mdi-refresh")
                    self._live_fix_chip("Finish the library decision", "live_library_builder_decision_pending", 1, "radar-live-setup-2")
                    self._live_fix_chip("Check experiment and inputs", "!!powgen_ipts && !powgen_preflight_ready && powgen_preflight_status !== 'checking'", 3, "radar-live-review-check")
                    vuetify.VBtn("Review or resume restored watch", v_if="!!live_restored_checkpoint_id",
                                 click=self.show_powgen_dashboard, size="small", variant="tonal", color="#15543c",
                                 prepend_icon="mdi-history")
                with html.Div(classes="radar-button-row"):
                    vuetify.VBtn(
                        "Start monitoring",
                        click=self.start_powgen_monitoring,
                        prepend_icon="mdi-play-circle-outline",
                        color="#15543c",
                        variant="flat",
                        size="small",
                        disabled=("powgen_monitoring || !powgen_preflight_ready || live_launch_busy || live_restore_busy || powgen_sample_loading || live_library_builder_decision_pending || !!live_restored_checkpoint_id",),
                        loading=("live_launch_busy",),
                    )
                    vuetify.VBtn(
                        "Resume existing watch",
                        click=self.resume_existing_powgen_monitoring,
                        v_if="live_library_builder_decision_pending && !live_restored_checkpoint_id && powgen_results_refresh_available && !live_restore_resume_blocked",
                        disabled=("powgen_monitoring || live_launch_busy || live_restore_busy",),
                        variant="outlined", size="small",
                    )
                    vuetify.VBtn(
                        "Stop",
                        click=self.stop_powgen_monitoring,
                        prepend_icon="mdi-stop-circle-outline",
                        color="#9b2c2c",
                        variant="outlined",
                        size="small",
                        disabled=("!powgen_monitoring",),
                    )
                    vuetify.VBtn(
                        "Refresh inputs",
                        click=self.refresh_history,
                        prepend_icon="mdi-refresh",
                        variant="text",
                        size="small",
                        disabled=("powgen_monitoring || live_launch_busy",),
                    )
                    vuetify.VBtn(
                        text=("powgen_monitoring ? 'Refresh now' : 'Refresh results'",),
                        click=self.refresh_powgen_monitor_now,
                        prepend_icon="mdi-refresh",
                        variant="text",
                        size="small",
                        disabled=("(!powgen_monitoring && !powgen_results_refresh_available) || live_launch_busy || powgen_results_refresh_busy",),
                        loading=("powgen_results_refresh_busy",),
                    )
                    vuetify.VBtn(
                        "Retry failed runs",
                        v_if="powgen_failed_count > 0",
                        click=self.retry_powgen_failed_runs,
                        prepend_icon="mdi-upload-refresh-outline",
                        variant="outlined", size="small",
                        disabled=("!powgen_monitoring || powgen_retry_busy || powgen_retry_requested",),
                        loading=("powgen_retry_busy",),
                    )
                html.P("Retry starts fresh analyses for eligible terminal errors; review existing outputs first because the earlier analysis may have run. Proven empty-upload failures are repaired separately. Earlier jobs and artifacts stay in History. No running, queued, successful or cancelled job is retried.",
                    v_if="powgen_failed_count > 0", classes="radar-help-copy")
                html.P("Start monitoring to enable Retry failed runs for this watch. Refresh results keeps monitoring stopped.",
                    v_if="powgen_failed_count > 0 && !powgen_monitoring", classes="radar-help-copy")
                html.P("While stopped, Refresh results reads existing jobs and observations without discovering or submitting scans. Monitoring stays stopped.",
                    v_if="!powgen_monitoring && powgen_results_refresh_available", classes="radar-help-copy")
                html.P("{{ live_restore_message }}", v_if="!!live_restored_checkpoint_id", classes="radar-help-copy")
                vuetify.VBtn(
                    "Open experiment dashboard",
                    v_show="powgen_rows.length",
                    click=self.show_powgen_dashboard,
                    prepend_icon="mdi-chart-timeline-variant",
                    variant="outlined",
                    size="small",
                    block=True,
                    classes="mt-2",
                )
                html.P("{{ powgen_message }}", classes="radar-help-copy mt-2 mb-1")
                html.Div("Inputs checked: {{ powgen_preflight_checked }}", classes="radar-run-list-meta")
                html.Div("Last status check: {{ powgen_last_checked }}", classes="radar-run-list-meta")
                html.Div("Next check: {{ powgen_next_check }}", classes="radar-run-list-meta")

        html.Div(
            "SINGLE-PATTERN ANALYSIS",
            classes="radar-rail-kicker mb-1",
            v_show="workflow_mode === 'single'",
        )
        with vuetify.VExpansionPanels(
            v_model=("setup_panels",),
            multiple=True,
            variant="accordion",
            classes="radar-setup-panels",
            v_show="workflow_mode === 'single'",
        ):
            with self._setup_section(1, "Measurement Type", 0, "!!radiation && !!instrument_mode"):
                vuetify.VSelect(
                    label="Radiation source",
                    v_model=("radiation",),
                    items=("radiation_options",),
                    item_title="title",
                    item_value="value",
                    density="compact",
                    variant="outlined",
                )
                vuetify.VSelect(
                    label="Pattern geometry",
                    v_model=("instrument_mode",),
                    items=("instrument_mode_options",),
                    item_title="title",
                    item_value="value",
                    density="compact",
                    variant="outlined",
                    hint="Auto detect is recommended unless the instrument requires an override.",
                    persistent_hint=True,
                )
            with self._setup_section(
                2,
                "Candidate Library",
                1,
                "database_source === 'builtin' || (database_source === 'archive' && ((library_archive_source === 'computer' && !!database_archive_path) || (library_archive_source === 'galaxy' && !!history_database_id)))",
            ):
                self._candidate_library_controls()
            instrument_ready = "((radiation === 'xray' && use_builtin_cuka) || (instrument_source === 'upload' && !!instrument_path) || (instrument_source === 'galaxy' && !!history_instrument_id) || (instrument_source === 'galaxy_remote' && !!remote_instrument_uri) || (instrument_source === 'ipts' && !!facility_instrument_path))"
            data_ready = f"((input_source === 'upload' && !!data_path) || (input_source === 'galaxy' && !!history_data_id) || (input_source === 'galaxy_remote' && !!remote_data_uri) || (input_source === 'ipts_browser' && !!facility_data_path)) && {instrument_ready} || (input_source === 'ipts_event' && !!event_file_path && !!bank) || (input_source === 'ipts_manual' && !!ipts_instrument && !!ipts && !!run_number && !!bank)"
            main_phase_ready = "((main_cif_source === 'upload' && !!main_cif_path) || (main_cif_source === 'galaxy' && !!history_main_cif_id) || (main_cif_source === 'galaxy_remote' && !!remote_main_cif_uri) || (main_cif_source === 'ipts' && !!facility_main_cif_path))"
            with self._setup_section(3, "Data Collection", 2, data_ready):
                vuetify.VSelect(
                    label="Where is the diffraction pattern?",
                    v_model=("input_source",),
                    items=("source_options",),
                    item_title="title",
                    item_value="value",
                    density="compact",
                    variant="outlined",
                    hint="Upload a file, reuse a Galaxy dataset, or browse an experiment folder available to your NDIP account.",
                    persistent_hint=True,
                )
                self._facility_workspace_controls()
                with html.Div(v_show="input_source === 'upload'", key="'radar-computer-inputs'"):
                    NamedFileUpload(
                        "data_path",
                        label="Diffraction data",
                        help_text="Required measurement pattern",
                        extensions=[
                            ".dat",
                            ".xye",
                            ".xy",
                            ".csv",
                            ".txt",
                            ".fxye",
                            ".gsa",
                            ".gsas",
                            ".gss",
                            ".xrdml",
                            ".xml",
                        ],
                        key="radar-diffraction-upload",
                    )
                with html.Div(v_show="input_source === 'galaxy'", key="'radar-history-inputs'"):
                    vuetify.VTextField(
                        label="Search Galaxy History",
                        v_model=("history_search",),
                        prepend_inner_icon="mdi-magnify",
                        density="compact",
                        variant="outlined",
                        clearable=True,
                        hint="Search is performed by Galaxy; the newest 100 relevant inputs load initially.",
                        persistent_hint=True,
                        update_modelValue=(self.search_history, "[$event]"),
                    )
                    vuetify.VSwitch(
                        v_model=("history_show_all",),
                        label="Include RADAR-PD input copies",
                        density="compact",
                        color="#15543c",
                        hint="Includes reusable diffraction inputs produced by earlier RADAR-PD runs; logs and result artifacts remain excluded.",
                        persistent_hint=True,
                        update_modelValue=(self.search_history, "[history_search]"),
                    )
                    vuetify.VAutocomplete(
                        label="Diffraction data from History",
                        v_model=("history_data_id",),
                        items=("history_data_datasets",),
                        item_title="display_name",
                        item_value="id",
                        density="compact",
                        variant="outlined",
                        no_data_text="No compatible diffraction datasets",
                        key="radar-history-diffraction",
                    )
                    vuetify.VBtn(
                        "Load more",
                        v_show="history_has_more",
                        click=self.load_more_history,
                        prepend_icon="mdi-chevron-down",
                        variant="text",
                        size="small",
                        block=True,
                    )
                with html.Div(v_show="input_source === 'galaxy_remote'", key="'radar-remote-inputs'"):
                    self._remote_source_controls()
                    self._remote_picker(
                        title="Diffraction data in the experiment filesystem",
                        directory_model="remote_data_directory",
                        subdirectory_model="remote_data_subdirectory",
                        directory_items="remote_data_directories",
                        file_model="remote_data_uri",
                        file_items="remote_data_files",
                        open_action=self.open_remote_data_directory,
                        up_action=self.up_remote_data_directory,
                        select_action=self.select_remote_data,
                        file_label="Measured powder pattern",
                    )
                with html.Div(v_show="input_source === 'ipts_browser'", key="'radar-facility-inputs'"):
                    vuetify.VSelect(
                        label="Diffraction data in working folder",
                        v_model=("facility_data_relative_path",),
                        items=("facility_data_files",),
                        item_title="title",
                        item_value="value",
                        density="compact",
                        variant="outlined",
                        clearable=True,
                        no_data_text="No compatible diffraction files in this folder",
                        update_modelValue=(self.select_facility_data, "[$event]"),
                    )
                vuetify.VSwitch(
                    v_show="radiation === 'xray' && instrument_mode !== 'tof' && (input_source === 'upload' || input_source === 'galaxy' || input_source === 'galaxy_remote' || input_source === 'ipts_browser')",
                    v_model=("use_builtin_cuka",),
                    label="Use built-in Cu K-alpha profile",
                    color="#15543c",
                    density="compact",
                    inset=True,
                )
                vuetify.VAlert(
                    v_show="radiation === 'xray' && use_builtin_cuka",
                    text="The packaged Cu K-alpha GSAS-II profile will be used; no instrument file is required.",
                    type="info",
                    variant="tonal",
                    density="compact",
                    classes="mb-2",
                )
                with html.Div(
                    v_show="(input_source === 'upload' || input_source === 'galaxy' || input_source === 'galaxy_remote' || input_source === 'ipts_browser') && !(radiation === 'xray' && use_builtin_cuka)",
                    key="'radar-independent-instrument-profile'",
                ):
                    vuetify.VSelect(
                        label="Where is the GSAS-II instrument profile?",
                        v_model=("instrument_source",),
                        items=("instrument_source_options",),
                        item_title="title",
                        item_value="value",
                        density="compact",
                        variant="outlined",
                        hint="This file can come from a different source than the diffraction pattern.",
                        persistent_hint=True,
                    )
                    with html.Div(v_show="instrument_source === 'upload'", key="'radar-independent-instrument-upload'"):
                        self._instrument_upload = NamedFileUpload(
                            "instrument_path",
                            label="GSAS-II instrument profile",
                            help_text="Instrument geometry and peak-profile parameters",
                            extensions=[".instprm", ".prm", ".inst", ".ins"],
                            key="radar-instrument-upload",
                        )
                    vuetify.VAutocomplete(
                        v_show="instrument_source === 'galaxy'",
                        label="Instrument profile from History",
                        v_model=("history_instrument_id",),
                        items=("history_instrument_datasets",),
                        item_title="display_name",
                        item_value="id",
                        density="compact",
                        variant="outlined",
                        no_data_text="No GSAS-II instrument profiles",
                        key="radar-history-instrument",
                    )
                    with html.Div(v_show="instrument_source === 'galaxy_remote'", key="'radar-remote-instrument'"):
                        with html.Div(v_show="input_source !== 'galaxy_remote'"):
                            self._remote_source_controls()
                        self._remote_picker(
                            title="Instrument profile in the experiment filesystem",
                            directory_model="remote_instrument_directory",
                            subdirectory_model="remote_instrument_subdirectory",
                            directory_items="remote_instrument_directories",
                            file_model="remote_instrument_uri",
                            file_items="remote_instrument_files",
                            open_action=self.open_remote_instrument_directory,
                            up_action=self.up_remote_instrument_directory,
                            select_action=self.select_remote_instrument,
                            file_label="GSAS-II instrument profile",
                        )
                    with html.Div(v_show="instrument_source === 'ipts'"):
                        vuetify.VSelect(
                            label="Instrument profile in working folder",
                            v_model=("facility_instrument_relative_path",),
                            items=("facility_instrument_files",),
                            item_title="title",
                            item_value="value",
                            density="compact",
                            variant="outlined",
                            clearable=True,
                            no_data_text="No compatible instrument profiles in this folder",
                            update_modelValue=(self.select_facility_instrument, "[$event]"),
                        )
                with html.Div(v_show="input_source === 'ipts_event'", key="'radar-event-inputs'"):
                    NamedFileUpload(
                        "event_file_path",
                        label="NeXus event file",
                        extensions=[".nxs", ".h5", ".hdf5"],
                        key="radar-event-upload",
                    )
                    vuetify.VTextField(label="Detector bank", v_model=("bank",), density="compact", variant="outlined", placeholder="bank1")
                with html.Div(v_show="input_source === 'ipts_manual'", key="'radar-ipts-inputs'"):
                    vuetify.VTextField(label="SNS instrument", v_model=("ipts_instrument",), density="compact", variant="outlined", placeholder="HB2A")
                    vuetify.VTextField(label="IPTS", v_model=("ipts",), density="compact", variant="outlined", placeholder="IPTS-12345")
                    with html.Div(classes="radar-field-pair"):
                        self._number_field(label="Run number", v_model=("run_number",), density="compact", variant="outlined")
                        vuetify.VTextField(label="Detector bank", v_model=("bank",), density="compact", variant="outlined")
                vuetify.VBtn(
                    "Resolve and verify SNS input",
                    v_show="input_source === 'ipts_event' || input_source === 'ipts_manual'",
                    click=self.resolve_sns_input,
                    prepend_icon="mdi-database-search-outline",
                    color="#15543c",
                    variant="outlined",
                    block=True,
                    classes="mb-2",
                )
                vuetify.VAlert(
                    v_show="sns_resolution && sns_resolution.status === 'ready'",
                    text=("'Resolved ' + sns_resolution.pattern + ' / ' + sns_resolution.profile + ' / bank ' + sns_resolution.bank",),
                    type="success",
                    variant="tonal",
                    density="compact",
                    classes="mb-2",
                )
                vuetify.VDivider(classes="my-3")
                vuetify.VSelect(
                    label="Do you have a known/main-phase CIF?",
                    v_model=("main_cif_source",),
                    items=("main_cif_source_options",),
                    item_title="title",
                    item_value="value",
                    density="compact",
                    variant="outlined",
                    hint="Optional dominant structural phase. Put trace impurity CIFs in the candidate library instead.",
                    persistent_hint=True,
                )
                with html.Div(v_show="main_cif_source === 'upload'", key="'radar-main-cif-upload-panel'"):
                    self._main_cif_upload = NamedFileUpload(
                        "main_cif_path",
                        label="Known/main-phase CIF",
                        help_text="Optional crystallographic model (.cif)",
                        extensions=[".cif"],
                        optional=True,
                        key="radar-main-cif-upload",
                    )
                with html.Div(
                    v_show="main_cif_source === 'ipts'",
                    key="'radar-independent-facility-cif'",
                ):
                    vuetify.VSelect(
                        label="Known/main-phase CIF in working folder",
                        v_model=("facility_main_cif_relative_path",),
                        items=("facility_cif_files",),
                        item_title="title",
                        item_value="value",
                        density="compact",
                        variant="outlined",
                        clearable=True,
                        no_data_text="No CIF files in this folder",
                        update_modelValue=(self.select_facility_main_cif, "[$event]"),
                    )
                vuetify.VAutocomplete(
                    v_show="main_cif_source === 'galaxy'",
                    label="Main-phase CIF from History",
                    v_model=("history_main_cif_id",),
                    items=("history_cif_datasets",),
                    item_title="display_name",
                    item_value="id",
                    clearable=True,
                    density="compact",
                    variant="outlined",
                    no_data_text="No CIF datasets are in this history",
                    key="'radar-history-main-cif'",
                )
                with html.Div(v_show="main_cif_source === 'galaxy_remote'", key="'radar-remote-main-cif'"):
                    with html.Div(v_show="input_source !== 'galaxy_remote' && instrument_source !== 'galaxy_remote'"):
                        self._remote_source_controls()
                    self._remote_picker(
                        title="Known-phase CIF in the experiment filesystem",
                        directory_model="remote_cif_directory",
                        subdirectory_model="remote_cif_subdirectory",
                        directory_items="remote_cif_directories",
                        file_model="remote_main_cif_uri",
                        file_items="remote_cif_files",
                        open_action=self.open_remote_cif_directory,
                        up_action=self.up_remote_cif_directory,
                        select_action=self.select_remote_main_cif,
                        file_label="Known/main-phase CIF",
                    )
                vuetify.VAlert(
                    text=(
                        "These files stay with this single-pattern session if you switch back. "
                        "A reusable configuration saves analysis settings only; Live mode uses the inputs "
                        "selected in its own panel."
                    ),
                    type="info",
                    variant="tonal",
                    density="compact",
                    classes="mt-3",
                )
                with vuetify.VExpansionPanels(
                    v_show="false",
                    variant="accordion",
                    classes="mt-3",
                ):
                    with vuetify.VExpansionPanel(title="IPTS results and folder automation"):
                        with vuetify.VExpansionPanelText():
                            vuetify.VSwitch(
                                v_model=("publish_results_to_ipts",),
                                label="Export completed results to this IPTS through NDIP",
                                hint="The export runs as a separate Galaxy job using your authenticated facility access.",
                                persistent_hint=True,
                                color="#15543c",
                                density="compact",
                                inset=True,
                            )
                            with html.Div(v_show="publish_results_to_ipts || watch_enabled"):
                                with html.Div(classes="radar-facility-path-row"):
                                    vuetify.VTextField(
                                        v_model=("facility_output_directory",),
                                        label="Results parent folder",
                                        readonly=True,
                                        density="compact",
                                        variant="outlined",
                                        hide_details=True,
                                    )
                                    vuetify.VBtn(
                                        icon="mdi-arrow-up",
                                        title="Go to parent folder",
                                        click=self.up_facility_output_directory,
                                        variant="outlined",
                                        size="small",
                                    )
                                with html.Div(classes="radar-facility-path-row mt-2"):
                                    vuetify.VSelect(
                                        v_model=("facility_output_subdirectory",),
                                        items=("facility_output_directories",),
                                        item_title="title",
                                        item_value="value",
                                        label="Open existing folder",
                                        density="compact",
                                        variant="outlined",
                                        hide_details=True,
                                        clearable=True,
                                    )
                                    vuetify.VBtn(
                                        icon="mdi-folder-open-outline",
                                        title="Open selected output folder",
                                        click=self.open_facility_output_directory,
                                        disabled=("!facility_output_subdirectory",),
                                        variant="outlined",
                                        size="small",
                                    )
                                with html.Div(classes="radar-facility-path-row mt-2"):
                                    vuetify.VTextField(
                                        v_model=("facility_new_output_folder",),
                                        label="Create results folder",
                                        density="compact",
                                        variant="outlined",
                                        hide_details=True,
                                    )
                                    vuetify.VBtn(
                                        icon="mdi-folder-plus-outline",
                                        title="Create and open folder",
                                        click=self.create_facility_output_directory,
                                        variant="outlined",
                                        size="small",
                                    )
                            vuetify.VSwitch(
                                v_model=("watch_enabled",),
                                label="Prepare this data folder for automatic processing",
                                color="#15543c",
                                density="compact",
                                inset=True,
                            )
                            with html.Div(v_show="watch_enabled"):
                                vuetify.VTextField(
                                    v_model=("watch_patterns",),
                                    label="New-file patterns",
                                    density="compact",
                                    variant="outlined",
                                    hint="Comma-separated filename patterns",
                                    persistent_hint=True,
                                )
                                self._number_field(
                                    v_model=("watch_settle_seconds",),
                                    label="Wait after last file change (seconds)",
                                    min=10,
                                    density="compact",
                                    variant="outlined",
                                )
                                vuetify.VSwitch(
                                    v_model=("watch_process_existing",),
                                    label="Include files already present",
                                    color="#15543c",
                                    density="compact",
                                    inset=True,
                                )
                                with html.Div(classes="radar-field-pair"):
                                    self._number_field(
                                        v_model=("watch_max_attempts",),
                                        label="Maximum attempts per file",
                                        min=1,
                                        max=10,
                                        density="compact",
                                        variant="outlined",
                                    )
                                    self._number_field(
                                        v_model=("watch_retry_delay_seconds",),
                                        label="Retry delay (seconds)",
                                        min=10,
                                        density="compact",
                                        variant="outlined",
                                    )
                                vuetify.VBtn(
                                    "Save watch recipe in source folder",
                                    click=self.save_watch_recipe,
                                    prepend_icon="mdi-content-save-cog-outline",
                                    color="#15543c",
                                    variant="outlined",
                                    block=True,
                                    disabled=("library_builder_decision_pending",),
                                )
                                vuetify.VAlert(
                                    v_show="!!watch_recipe_message",
                                    text=("watch_recipe_message",),
                                    type="info",
                                    variant="tonal",
                                    density="compact",
                                    classes="mt-2",
                                )
            with self._setup_section(4, "Chemistry Policy", 3, "!!sample_elements"):
                self._chemistry_controls()
            with self._setup_section(
                5,
                "Pattern Regions",
                4,
                "((fit_start == null || fit_start === '') && (fit_end == null || fit_end === '')) || ((fit_start != null && fit_start !== '') && (fit_end != null && fit_end !== ''))",
            ):
                self._regions_controls()
            with self._setup_section(6, "Background Correction", 5, "!!background_mode && !!background_type && background_terms > 0"):
                self._background_controls()
            with self._setup_section(
                7,
                "Magnetic Ordering Precheck",
                6,
                "true",
                v_show="radiation === 'neutron'",
            ):
                vuetify.VAlert(
                    v_show=f"!({main_phase_ready}) || radiation !== 'neutron'",
                    text="Available when a neutron run includes a known main-phase CIF.",
                    type="info",
                    variant="tonal",
                    density="compact",
                )
                vuetify.VSwitch(
                    v_show=f"({main_phase_ready}) && radiation === 'neutron'",
                    v_model=("magnetic_precheck",),
                    label="Check residual peaks for commensurate magnetic indexing",
                    color="#15543c",
                    density="compact",
                    inset=True,
                )
                self._number_field(
                    v_show=f"({main_phase_ready}) && radiation === 'neutron' && magnetic_precheck",
                    label="Q maximum",
                    v_model=("magnetic_q_max",),
                    density="compact",
                    variant="outlined",
                )
                vuetify.VTextField(
                    v_show=f"({main_phase_ready}) && radiation === 'neutron' && magnetic_precheck",
                    label="Commensurate denominators",
                    v_model=("magnetic_denominators",),
                    density="compact",
                    variant="outlined",
                    hint="Comma-separated integers, for example 2, 3, 4",
                    persistent_hint=True,
                )
            with self._setup_section(
                8,
                "Analysis Mode",
                7,
                "!!analysis_mode",
                display_number="radiation === 'neutron' ? '8' : '7'",
            ):
                with html.Div(classes="radar-mode-cards"):
                    with html.Div(
                        classes=("analysis_mode === 'rapid' ? 'radar-mode-card is-selected' : 'radar-mode-card'",),
                        role="button",
                        tabindex="0",
                        click="analysis_mode = 'rapid'",
                        keydown_enter="analysis_mode = 'rapid'",
                    ):
                        vuetify.VIcon("mdi-flash-outline", size="small")
                        html.Strong("Rapid")
                        html.Span("Staged hypothesis search and focused final refinements")
                    with html.Div(
                        classes=("analysis_mode === 'full' ? 'radar-mode-card is-selected' : 'radar-mode-card'",),
                        role="button",
                        tabindex="0",
                        click="analysis_mode = 'full'",
                        keydown_enter="analysis_mode = 'full'",
                    ):
                        vuetify.VIcon("mdi-layers-triple-outline", size="small")
                        html.Strong("Full")
                        html.Span("Residual-aware multi-pass discovery and refinement")
            with self._setup_section(
                9,
                "Runtime Budget",
                8,
                "true",
                display_number="radiation === 'neutron' ? '9' : '8'",
            ):
                self._budget_controls()
            with self._setup_section(
                10,
                "Expert Tuning",
                9,
                "true",
                display_number="radiation === 'neutron' ? '10' : '9'",
            ):
                self._expert_controls(main_phase_ready=main_phase_ready)
            ready_expression = f"connection_ok && !!sample_elements && ({data_ready}) && (database_source === 'builtin' || (database_source === 'archive' && ((library_archive_source === 'computer' && !!database_archive_path) || (library_archive_source === 'galaxy' && !!history_database_id))))"
            with self._setup_section(
                11,
                "Review Run Plan",
                10,
                ready_expression,
                display_number="radiation === 'neutron' ? '11' : '10'",
            ):
                vuetify.VTextField(label="Run name", v_model=("run_name",), density="compact", variant="outlined", placeholder="Generated automatically if blank")
                with html.Div(classes="radar-checklist"):
                    for label, expression in (
                        ("Connected to NDIP", "connection_ok"),
                        ("Measurement selected", "!!radiation && !!instrument_mode"),
                        ("Data and instrument ready", data_ready),
                        ("Sample chemistry entered", "!!sample_elements"),
                        ("Candidate library ready", "database_source === 'builtin' || (database_source === 'archive' && (!!database_archive_path || !!history_database_id))"),
                    ):
                        with html.Div(classes="radar-check-row"):
                            vuetify.VIcon(icon=(f"{expression} ? 'mdi-check-circle' : 'mdi-alert-circle-outline'",), color=(f"{expression} ? '#1f6b4b' : '#a66a00'",), size="small")
                            html.Span(label)
                with html.Div(classes="radar-review-summary"):
                    html.Div("{{ analysis_mode === 'rapid' ? 'Rapid Hypothesis Mode' : 'Full RADAR-PD' }}", classes="radar-review-primary")
                    html.Div("{{ radiation === 'neutron' ? 'Neutron' : 'X-ray' }} / {{ instrument_mode.toUpperCase() }}", classes="radar-review-secondary")
                    html.Div("Sample: {{ sample_elements || 'not entered' }}", classes="radar-review-secondary")
                    html.Div(
                        f"Main phase: {{{{ ({main_phase_ready}) ? 'selected' : 'not supplied' }}}}",
                        classes="radar-review-secondary",
                    )
                    html.Div(
                        "{{ analysis_mode === 'full' "
                        "? 'Server request: FULL / ' + full_profile + ' search profile' "
                        ": 'Server request: RAPID / ' + rapid_phases_per_hypothesis + ' phases per hypothesis / ' + rapid_gsas_validation_limit + ' final refinements' }}",
                        classes="radar-review-secondary radar-server-summary",
                    )
                vuetify.VAlert(
                    v_show="busy && !!selected_run_uid",
                    text=("selected_run_stage + ' — ' + selected_run_elapsed",),
                    type="info",
                    variant="tonal",
                    density="compact",
                    classes="mb-2",
                )
                vuetify.VAlert(v_show="!!error_message", text=("error_message",), type="error", variant="tonal", density="compact", classes="mb-2")
                vuetify.VAlert(v_show="!!notice", text=("notice",), type="success", variant="tonal", density="compact", classes="mb-2")
                with vuetify.VExpansionPanels(variant="accordion", classes="radar-config-import mb-2"):
                    with vuetify.VExpansionPanel(title="Import saved configuration"):
                        with vuetify.VExpansionPanelText():
                            NamedFileUpload(
                                "config_import_path",
                                label="RADAR-PD configuration",
                                extensions=[".yaml", ".yml"],
                                optional=True,
                                key="radar-config-upload",
                            )
                            vuetify.VBtn("Apply configuration", click=self.apply_uploaded_configuration, variant="outlined", size="small", block=True, disabled=("!config_import_path",), classes="mt-2")
                            vuetify.VAutocomplete(
                                label="Reusable configuration from Galaxy History",
                                v_model=("history_configuration_id",),
                                items=("history_configuration_datasets",),
                                item_title="display_name",
                                item_value="id",
                                density="compact",
                                variant="outlined",
                                classes="mt-3",
                                no_data_text="No reusable configurations are in this Galaxy History",
                                update_modelValue=(self._history_configuration_changed, "[$event]"),
                            )
                            with vuetify.VExpansionPanels(
                                v_show="!!history_configuration_id",
                                variant="accordion",
                                classes="radar-config-import mt-2",
                            ):
                                with vuetify.VExpansionPanel(title=("history_configuration_title",)):
                                    with vuetify.VExpansionPanelText():
                                        vuetify.VAlert(
                                            v_show="!!history_configuration_error",
                                            text=("history_configuration_error",),
                                            type="warning",
                                            variant="tonal",
                                            density="compact",
                                            classes="mb-2",
                                        )
                                        with html.Div(classes="radar-preflight-summary"):
                                            with html.Div(
                                                v_for="item in history_configuration_summary",
                                                key="item.label",
                                                classes="radar-preflight-row",
                                            ):
                                                html.Span("{{ item.label }}", classes="radar-preflight-label")
                                                html.Span("{{ item.value }}", classes="radar-preflight-value")
                                        html.Pre(
                                            "{{ history_configuration_yaml }}",
                                            v_show="!!history_configuration_yaml",
                                            classes="radar-config-preview mt-2",
                                        )
                            vuetify.VBtn(
                                "Apply History configuration",
                                click=self.apply_history_configuration,
                                variant="outlined",
                                size="small",
                                block=True,
                                disabled=("!history_configuration_id",),
                            )
                vuetify.VBtn(
                    "Save reusable configuration to History",
                    click=(self.save_current_configuration, f"[{self._submission_payload_expression()}]"),
                    prepend_icon="mdi-content-save-outline",
                    variant="outlined",
                    block=True,
                    classes="mb-2",
                    disabled=("library_builder_decision_pending",),
                )
                vuetify.VBtn(
                    "Run analysis on NDIP",
                    click=(self.submit_run, f"[{self._submission_payload_expression()}]"),
                    loading=("busy",),
                    disabled=(f"busy || library_builder_decision_pending || !({ready_expression})",),
                    color="#15543c",
                    size="large",
                    block=True,
                    prepend_icon="mdi-rocket-launch-outline",
                    classes="radar-primary-action",
                )
                vuetify.VBtn("Refresh Galaxy inputs", click=self.refresh_history, variant="text", block=True, size="small", prepend_icon="mdi-refresh", classes="mt-1")

    def _workspace_page(self) -> None:
        with html.Div(classes="radar-workspace-inner"):
            vuetify.VAlert(v_if="!!workspace_notice", text=("workspace_notice",),
                type=("workspace_notice_kind",), variant="tonal", density="compact", classes="mb-2")
            with html.Div(v_if="!['planning','preparation'].includes(workspace_view)"):
                vuetify.VAlert(v_if="selected_run_loading", text=("selected_result_load_message",),
                    type="info", variant="tonal", density="compact", classes="mb-2")
                vuetify.VProgressLinear(v_if="selected_run_loading", indeterminate=True, height=3, color="#15543c")
                vuetify.VAlert(v_if="!!selected_result_load_error", text=("selected_result_load_error",),
                    type="error", variant="tonal", density="compact", classes="mb-2")
                with html.Details(v_if="selected_result_load_rows.length", classes="radar-science-notes mb-2"):
                    html.Summary("Result loading details · {{ selected_result_load_elapsed }}")
                    html.P("Measured in this viewer. Concurrent stages overlap; browser paint time is not measured.")
                    vuetify.VDataTable(
                        headers=("[{title:'Path',key:'branch'},{title:'Stage',key:'stage'},{title:'Calls',key:'count'},{title:'Wall seconds',key:'seconds'},{title:'Transferred',key:'transferred'},{title:'Status',key:'status'}]",),
                        items=("selected_result_load_rows",), density="compact", hide_default_footer=True,
                        items_per_page=-1,
                    )
                vuetify.VAlert(v_if="live_launch_busy",
                    title=("powgen_results_refresh_busy ? 'Refreshing saved results' : 'Preparing Live analysis'",),
                    text=("powgen_results_refresh_busy ? powgen_message : (live_test_message || powgen_message)",),
                    type="info", variant="tonal", classes="mb-2")
                vuetify.VProgressLinear(v_if="live_launch_busy", indeterminate=True, height=3, color="#15543c")
            with html.Div(v_if="!live_launch_busy && !selected_run_uid && !['experiment','refinement','battery','preparation','planning'].includes(workspace_view)", classes="radar-workspace-empty"):
                html.Div("RADAR-PD SCIENTIFIC AI WORKSPACE", classes="radar-kicker")
                html.H1("Phase detection for powder diffraction")
                html.P(
                    "Configure inputs in the setup rail, then monitor the Galaxy-backed run and inspect its scientific result here.",
                    classes="radar-empty-lede",
                )
                with html.Div(classes="radar-empty-features"):
                    html.Div("Neutron and X-ray", classes="radar-feature-chip")
                    html.Div("Full and Rapid", classes="radar-feature-chip")
                    html.Div("Recoverable from Galaxy", classes="radar-feature-chip")
                with html.Div(classes="radar-empty-grid"):
                    with html.Div(classes="radar-empty-card"):
                        vuetify.VIcon("mdi-progress-clock", color="#15543c")
                        html.H3("Run Monitor")
                        html.P("Live stage, progress, messages, and bounded console output.")
                    with html.Div(classes="radar-empty-card"):
                        vuetify.VIcon("mdi-chart-line", color="#15543c")
                        html.H3("Scientific Results")
                        html.P("Best refinement, phase fractions, rankings, and diagnostics.")
                    with html.Div(classes="radar-empty-card"):
                        vuetify.VIcon("mdi-folder-outline", color="#15543c")
                        html.H3("Reproducibility")
                        html.P("Reports, tables, CIFs, GPX checkpoints, and configurations.")

            with html.Div(v_show="workspace_view === 'experiment'", classes="radar-workspace-view"):
                self._powgen_experiment_dashboard()

            with html.Div(v_show="workspace_view === 'battery'", classes="radar-workspace-view"):
                battery_dashboard(self)

            with html.Div(v_show="workspace_view === 'preparation'", classes="radar-workspace-view"):
                preparation_dashboard(self)

            with html.Div(v_show="workspace_view === 'planning'"):
                planning_dashboard(self)

            with html.Div(v_if="!!selected_run_uid && !['experiment','battery','preparation','planning'].includes(workspace_view)"):
                with html.Div(classes="radar-run-context"):
                    with html.Div():
                        html.Div("OPENED RADAR-PD RUN", classes="radar-context-kicker")
                        html.H1("{{ selected_run_display_name }}", classes="radar-run-title")
                        html.P("{{ viewed_run_mode === 'rapid' ? 'Rapid Hypothesis Mode' : 'Full RADAR-PD' }} / {{ selected_run_stage }}", classes="radar-run-subtitle")
                        html.P("Run ID: {{ selected_run_name }}", v_if="selected_run_display_name !== selected_run_name",
                               classes="radar-run-technical-id")
                        html.P("Refinement has its own experiment and scan selection below.",
                            v_if="workspace_view === 'refinement'", classes="radar-help-copy")
                    vuetify.VChip(text=("selected_run_badge",), color=("selected_run_badge_color",), variant="flat")
                with vuetify.VBtnToggle(
                    v_model=("workspace_view",),
                    update_modelValue=(self.select_workspace_view, "[$event]"),
                    mandatory=True,
                    divided=True,
                    color="#15543c",
                    classes="radar-workspace-nav",
                ):
                    with vuetify.VBtn(
                        v_for="item in workspace_options",
                        key="item.value",
                        value=("item.value",),
                        size="small",
                        click="workspace_view = item.value; $nextTick(() => window.setTimeout(() => window.document.querySelectorAll('.js-plotly-plot').forEach(el => el.getBoundingClientRect().width > 0 && el.getBoundingClientRect().height > 0 && window.Plotly && window.Plotly.Plots.resize(el)), 80))",
                    ):
                        # Plotly measures a hidden v-show panel as zero width.
                        # Resize after the selected workspace becomes visible.
                        vuetify.VIcon(icon=("item.icon",), size="small", classes="mr-2")
                        html.Span("{{ item.title }}")

                with html.Div(v_show="workspace_view === 'monitor'", classes="radar-workspace-view"):
                    self._run_monitor_view()
                vuetify.VAlert(
                    v_if="['results', 'plots', 'files'].includes(workspace_view) && !!result_readiness_message && !selected_run_loading",
                    text=("result_readiness_message",), type="info", variant="tonal", classes="mb-3",
                )
                vuetify.VAlert(
                    v_if="['results', 'plots', 'files'].includes(workspace_view) && result_owner_uid !== selected_run_uid",
                    text="Results for this run are not loaded yet. Follow its status in Run Monitor; results from other runs remain hidden.",
                    type="info", variant="tonal", classes="mb-3",
                )
                with html.Div(v_show="workspace_view === 'results' && result_owner_uid === selected_run_uid", classes="radar-workspace-view"):
                    self._results_dashboard()
                with html.Div(v_show="workspace_view === 'plots' && result_owner_uid === selected_run_uid", classes="radar-workspace-view"):
                    self._interactive_plots_view()
                with html.Div(v_show="workspace_view === 'files' && result_owner_uid === selected_run_uid", classes="radar-workspace-view"):
                    self._file_browser_view()
                self._activity_panel()
            with html.Div(v_show="workspace_view === 'refinement' || (workspace_view === 'experiment' && experiment_result_view === 'refinement')"):
                refinement_dashboard(self)
        self._post_analysis_inspection_dialogs()
        self._transition_tracking_dialog()
        self._unet_transition_tracking_dialog()

    def _powgen_experiment_dashboard(self) -> None:
        with html.Div(classes="radar-section-heading"):
            with html.Div(classes="radar-experiment-title"):
                html.H2("{{ powgen_dashboard_title }}")
                vuetify.VChip("Setup draft differs", v_if="powgen_dashboard_scope_changed",
                              title="Results use the displayed watch; setup edits form a separate draft.",
                              color="#fff2d8", variant="flat", size="small")
            with html.Div(classes="radar-button-row"):
                vuetify.VChip(
                    text=("powgen_monitoring ? 'Monitoring' : 'Stopped'",),
                    color=("powgen_monitoring ? '#dff2e8' : '#eef2ef'",),
                    variant="flat",
                    prepend_icon="mdi-access-point",
                )
                vuetify.VBtn(
                    "Refresh saved results", click=self.refresh_powgen_monitor_now,
                    v_if="!powgen_monitoring && powgen_results_refresh_available",
                    disabled=("live_launch_busy || live_restore_busy || powgen_results_refresh_busy",),
                    loading=("powgen_results_refresh_busy",), prepend_icon="mdi-refresh",
                    variant="outlined", size="small",
                )
                vuetify.VBtn(
                    "Resume existing watch", click=self.resume_existing_powgen_monitoring,
                    v_if="!!live_restored_checkpoint_id && !powgen_monitoring && powgen_results_refresh_available && !live_restore_resume_blocked",
                    disabled=("powgen_monitoring || live_launch_busy || live_restore_busy",),
                    loading=("live_launch_busy && !powgen_results_refresh_busy",),
                    prepend_icon="mdi-play-circle-outline", color="#15543c",
                    variant="outlined", size="small",
                )
                vuetify.VBtn(
                    "Back to current run",
                    v_show="!!selected_run_uid",
                    click="workspace_view = 'monitor'",
                    prepend_icon="mdi-arrow-left",
                    variant="text",
                    size="small",
                )
        with html.Div(v_if="powgen_results_refresh_available", classes="radar-watch-summary mb-3",
                      raw_attrs=['role="status"']):
            vuetify.VChip(text=("live_restored_checkpoint_id ? 'Restored watch · stopped' : powgen_monitoring ? 'Active watch · monitoring' : 'Watch · stopped'",),
                          prepend_icon="mdi-access-point", variant="flat", size="small",
                          color=("powgen_monitoring ? '#dff2e8' : '#eef2ef'",))
            html.Span("Results and actions here use this watch. The setup rail edits a separate draft.")
            vuetify.VBtn("Open setup draft", click="setup_collapsed = false",
                         variant="text", size="small", prepend_icon="mdi-pencil-outline")
        with vuetify.VExpansionPanels(variant="accordion", classes="radar-experiment-meta mb-3",
                                     v_show="experiment_result_view !== 'transitions'"):
            with vuetify.VExpansionPanel(title="Monitor setup and processing summary"):
                with vuetify.VExpansionPanelText():
                    html.P(
                        "{{ live_restored_checkpoint_id ? 'The editable setup draft is separate from this restored watch. Clear the workspace before configuring another watch.' : 'The setup draft differs from this watch. These results belong to the monitor named above.' }}",
                        v_if="powgen_dashboard_scope_changed", classes="radar-section-help mb-2",
                    )
                    html.P("Refresh saved results checks existing jobs and saves a checkpoint. It does not discover or submit scans.",
                           v_if="!powgen_monitoring && powgen_results_refresh_available", classes="radar-section-help mb-2")
                    with html.Div(classes="radar-experiment-provenance mb-3"):
                        html.Span("Monitor configuration: {{ powgen_dashboard_configuration }}")
                        html.Span("Monitor candidate library: {{ powgen_dashboard_library }}")
                        html.Span("Wavelength: {{ powgen_dashboard_wavelength }}")
                    html.P("{{ powgen_dashboard_notice }}", classes="radar-section-help mb-3")
                    with html.Div(classes="radar-metric-grid"):
                        with html.Div(v_for="metric in powgen_dashboard_metrics", key="metric.label", classes="radar-metric-card"):
                            html.Div("{{ metric.label }}", classes="radar-metric-label")
                            html.Div("{{ metric.value }}", classes="radar-metric-value")
                            html.Div("{{ metric.detail }}", classes="radar-run-list-meta")
        with html.Details(v_if="!!powgen_convergence_notice && experiment_result_view !== 'transitions'",
                          classes="radar-experiment-quality-note mb-3"):
            html.Summary("Baseline fit convergence needs review; all reported values remain visible")
            html.P("{{ powgen_convergence_notice }}")
        with vuetify.VTabs(v_model=("experiment_result_view",), color="#15543c", classes="radar-experiment-result-tabs"):
            for title, value in (("Results", "results"), ("Transition tracking", "transitions"), ("Live acquisition", "webmon"), ("Refinement", "refinement")):
                if value == "webmon" and not self._webmon_configured:
                    continue
                vuetify.VTab(
                    title, value=value, v_if="powgen_dashboard_instrument === 'PG3'" if value == "webmon" else None,
                    click=("setup_collapsed = true; $nextTick(() => window.setTimeout(() => { window.document.querySelectorAll('.js-plotly-plot').forEach(el => el.getBoundingClientRect().width > 0 && el.getBoundingClientRect().height > 0 && window.Plotly && window.Plotly.Plots.resize(el)); const map = window.document.querySelector('.radar-tracker-map-actions'); (map && map.getBoundingClientRect().height > 0 ? map : window.document.querySelector('.radar-experiment-result-tabs'))?.scrollIntoView({block:'start'}); }, 80))"
                           if value == "transitions" else
                           "setup_collapsed = true; $nextTick(() => window.setTimeout(() => window.document.querySelectorAll('.js-plotly-plot').forEach(el => el.getBoundingClientRect().width > 0 && el.getBoundingClientRect().height > 0 && window.Plotly && window.Plotly.Plots.resize(el)), 80))"),
                )
        html.P("{{ experiment_result_view === 'results' ? 'Preliminary fits and trends. Choose a completed scan to inspect its model and open the full fit.' : experiment_result_view === 'webmon' ? 'POWGEN WebMon shows a scan during collection. Live monitoring processes completed reduced scans.' : 'Prepare a reviewed recipe or compare structural and magnetic models. Preliminary fits remain in Results.' }}",
               v_if="experiment_result_view !== 'transitions'", classes='radar-section-help my-3')
        if self._webmon_configured:
            self._webmon_ui()
        with html.Div(v_show="experiment_result_view === 'results'", classes="radar-experiment-results"):
            self._experiment_results_dashboard()
        with html.Div(v_if="workspace_view === 'experiment' && experiment_result_view === 'transitions'"):
            with html.Div(classes="radar-transition-mode-row"):
                vuetify.VSelect(
                    label="Transition evidence", v_model=("transition_evidence_mode",),
                    items=("[{title:'Full-Q U-Net (experimental)',value:'unet'},{title:'Boundary indicators (legacy)',value:'indicators'}]",),
                    density="compact", variant="outlined", hide_details=True,
                    classes="radar-transition-evidence-select",
                )
                html.Span("Experimental suggestions; scores are uncalibrated. Refinements and phase assignments are unchanged.",
                          v_if="transition_evidence_mode === 'unet'", classes="radar-transition-mode-note")
            with html.Div(v_if="transition_evidence_mode === 'indicators'"):
                self._transition_tracking_dashboard()
            with html.Div(v_if="transition_evidence_mode === 'unet'"):
                self._unet_transition_tracking_dashboard()
        with html.Section(v_if="!['refinement', 'webmon'].includes(experiment_result_view) && powgen_rows.some(row => row.status !== 'Completed')", classes="radar-result-card radar-experiment-queue-card"):
            with html.Div(classes="radar-card-heading"):
                with html.Div():
                    html.Div("LIVE QUEUE", classes="radar-micro-label")
                    html.H3("Queued, running and failed scans")
                    html.P("Last status check: {{ powgen_last_checked }}", classes="radar-section-help")
            with vuetify.VDataTable(
                headers=("[{title:'Scan / bank',key:'scan_label'},{title:'File',key:'file'},{title:'Status',key:'status'},{title:'Current activity',key:'detail'}]",),
                items=("powgen_rows.filter(row => row.status !== 'Completed')",),
                item_value="run_id",
                density="compact",
                items_per_page=10,
                no_data_text="No live scans have been discovered yet.",
            ):
                with html.Template(raw_attrs=['v-slot:item.detail="{ item }"']):
                    with html.Div(classes="radar-queue-activity"):
                        html.Span("{{ item.detail_summary }}")
                        with html.Details(v_if="item.detail !== item.detail_summary", key="item.run_id"):
                            html.Summary("Show full activity",
                                raw_attrs=[":aria-label=\"'Show full activity for scan ' + item.scan_label\""])
                            html.Pre("{{ item.detail }}", classes="radar-console mt-2", tabindex="0",
                                raw_attrs=[":aria-label=\"'Full activity for scan ' + item.scan_label\""])

    def _experiment_results_dashboard(self) -> None:
        """The familiar experiment overview is the primary result view."""
        with html.Div(v_if="powgen_scientific_rows.length", classes="radar-experiment-grid"):
            with html.Section(classes="radar-result-card radar-experiment-phase-card"):
                with html.Div(classes="radar-card-heading"):
                    with html.Div():
                        html.Div("PHASE EVOLUTION", classes="radar-micro-label")
                        html.H3("Refined phase fractions")
                with html.Div(classes="radar-experiment-controls"):
                    vuetify.VSelect(
                        label="Samples shown",
                        v_model=("powgen_selected_samples",),
                        items=("powgen_sample_options",),
                        multiple=True,
                        chips=True,
                        closable_chips=True,
                        clearable=True,
                        placeholder="All samples",
                        persistent_placeholder=True,
                        density="compact",
                        variant="outlined",
                        hide_details=True,
                        update_modelValue=(self.update_powgen_sample_selection, "[$event]"),
                    )
                    vuetify.VSelect(
                        label="Horizontal axis",
                        v_model=("powgen_x_axis",),
                        items=("powgen_x_axis_options",),
                        density="compact",
                        variant="outlined",
                        hide_details=True,
                        update_modelValue=(self.update_powgen_dashboard_axis, "[$event]"),
                    )
                    vuetify.VSelect(
                        label="Phases shown",
                        v_model=("powgen_selected_phase_labels",),
                        items=("powgen_phase_options",),
                        multiple=True,
                        chips=True,
                        closable_chips=True,
                        density="compact",
                        variant="outlined",
                        hide_details=True,
                        update_modelValue=(self.update_powgen_phase_selection, "[$event]"),
                        classes="radar-phase-selector",
                    )
                with html.Div(classes="radar-plot-frame"):
                    self._powgen_phase_widget = plotly.Figure(display_mode_bar=True)
                html.P(
                    "Fractions are normalized over the fitted crystalline model. Omitted phases or amorphous material can remain.",
                    classes="radar-section-help",
                )
                html.P(
                    "Showing {{ powgen_selected_phase_labels.length }} of {{ powgen_phase_options.length }} phase labels. Add others under Phases shown.",
                    v_if="powgen_selected_phase_labels.length < powgen_phase_options.length",
                    classes="radar-section-help",
                )
            with html.Section(classes="radar-result-card radar-experiment-quality-card"):
                with html.Div(classes="radar-card-heading"):
                    with html.Div():
                        html.Div("FIT STABILITY", classes="radar-micro-label")
                        html.H3("Refinement quality")
                with html.Div(classes="radar-plot-frame"):
                    self._powgen_quality_widget = plotly.Figure(display_mode_bar=True)
                html.P(
                    "Trend checks compare the same sample, bank and recorded setup. A stable Rwp does not establish a complete phase model.",
                    classes="radar-section-help",
                )
            with html.Section(classes="radar-result-card radar-experiment-heatmap-card"):
                with html.Div(classes="radar-card-heading"):
                    with html.Div():
                        html.Div("COMPOSITION MAP", classes="radar-micro-label")
                        html.H3("All reported phases across scans")
                with html.Div(classes="radar-plot-frame radar-experiment-heatmap-frame"):
                    self._powgen_heatmap_widget = plotly.Figure(display_mode_bar=True)
            with html.Section(classes="radar-result-card radar-experiment-table-card"):
                with html.Div(classes="radar-card-heading"):
                    with html.Div():
                        html.Div("SCAN RECORD", classes="radar-micro-label")
                        html.H3("Completed analyses")
                vuetify.VDataTable(
                    headers=("[{title:'Scan / bank',key:'scan_label'},{title:'Sample',key:'sample_label'},{title:'Conditions',key:'conditions_display'},{title:'Rwp',key:'rwp_display'},{title:'Trend check',key:'quality_label'},{title:'Dominant refined phases',key:'phase_summary'},{title:'Runtime',key:'elapsed_display'},{title:'Mode',key:'analysis_mode'}]",),
                    items=("powgen_scientific_rows",),
                    density="compact",
                    items_per_page=15,
                    no_data_text="No completed scan summaries are available yet.",
                )
            with html.Section(classes="radar-result-card radar-experiment-latest-card"):
                with html.Div(classes="radar-card-heading"):
                    with html.Div():
                        html.Div("SCAN INSPECTOR", classes="radar-micro-label")
                        html.H3("Inspect one completed scan")
                vuetify.VSelect(
                    label="Completed scan",
                    v_model=("powgen_selected_run_id",),
                    items=("powgen_scan_options",),
                    density="compact",
                    variant="outlined",
                    hide_details=True,
                    update_modelValue=(self.select_powgen_scan, "[$event]"),
                )
                with html.Div(v_if="powgen_selected_scan.run_id", classes="radar-scan-inspector-summary"):
                    html.Strong("{{ powgen_selected_scan.scan_label || powgen_selected_scan.run_id }}", title=("powgen_selected_scan.run_id",))
                    html.Span("Rwp {{ powgen_selected_scan.rwp_display }} | {{ powgen_selected_scan.elapsed_display }} | {{ powgen_selected_scan.analysis_mode }}")
                    html.Span("{{ powgen_selected_scan.conditions_display }}")
                    html.Span(
                        "{{ powgen_selected_scan.temperature_provenance }}",
                        v_if="powgen_selected_scan.temperature_provenance",
                        classes="radar-section-help",
                    )
                    html.Span("{{ powgen_selected_scan.run_title }}", v_if="powgen_selected_scan.run_title")
                    html.Span(
                        "Sample: {{ powgen_selected_scan.sample_display }}",
                        v_if="powgen_selected_scan.sample_display",
                    )
                    vuetify.VChip(
                        text=("powgen_selected_quality_label",),
                        color=("powgen_selected_quality_color",),
                        variant="tonal",
                        size="small",
                    )
                with html.Div(v_if="powgen_selected_phases.length", classes="radar-phase-list"):
                    with html.Div(v_for="phase in powgen_selected_phases", key="phase.label", classes="radar-phase-row"):
                        with html.Div(classes="radar-phase-copy"):
                            html.Strong("{{ phase.phase }}")
                            html.Span("Space group {{ phase.space_group }}")
                        html.Strong("{{ phase.weight_display }}", classes="radar-phase-weight")
                vuetify.VAlert(v_if="powgen_selected_scan.scientific_status === 'needs_review'",
                    text=("(powgen_selected_scan.scientific_warnings || []).join('; ')",), type="warning", variant="tonal")
                with html.Details(v_if="powgen_selected_lattice.length", classes="radar-lattice-details my-2"):
                    html.Summary("Lattice parameters")
                    vuetify.VDataTable(items=("powgen_selected_lattice",), density="compact", items_per_page=-1,
                        hide_default_footer=True,
                        headers=([{"title": "Phase", "key": "phase"}, {"title": "Cell parameters", "key": "cell_display"}],))
                vuetify.VBtn(
                    "Open full scan result",
                    click=self.request_open_powgen_selected_run,
                    prepend_icon="mdi-open-in-new",
                    variant="outlined",
                    size="small",
                    classes="mt-3",
                    disabled=("!powgen_selected_run_id || selected_run_loading",),
                )
        with html.Div(v_if="!powgen_scientific_rows.length", classes="radar-result-not-ready"):
            vuetify.VAlert(
                text="Results will appear after the first analysis finishes. Transition tracking can show a measured pattern before its refinement completes.",
                v_if="!live_restored_checkpoint_id",
                type="info", variant="tonal",
            )
            vuetify.VAlert(
                text="No results are loaded from this saved checkpoint. Open Previous Run in the setup panel to find jobs that completed after it was saved. Refresh saved results checks only jobs already recorded in this watch; it does not discover or submit scans.",
                v_if="!!live_restored_checkpoint_id",
                type="info", variant="tonal",
            )
        with vuetify.VExpansionPanels(v_if="powgen_scientific_rows.length", variant="accordion", classes="radar-derived-results my-3"):
            with vuetify.VExpansionPanel(title="Additional plots and derived quantities"):
                with vuetify.VExpansionPanelText():
                    self._post_analysis_dashboard()

    def _run_monitor_view(self) -> None:
        with html.Div(classes="radar-section-heading"):
            with html.Div():
                html.H2("Run Monitor")
                html.P("The analysis remains in Galaxy even if this interactive session is closed.")
            with html.Div(classes="radar-button-row"):
                vuetify.VBtn("Refresh", click=self.refresh_selected_run, prepend_icon="mdi-refresh", variant="outlined", size="small")
                vuetify.VBtn(
                    "Reload results from Galaxy",
                    v_show="selected_analysis_status === 'Ok'",
                    click=self.reload_selected_results,
                    prepend_icon="mdi-cloud-download-outline",
                    variant="outlined",
                    size="small",
                )
                vuetify.VBtn("Use configuration", click=self.use_selected_configuration, prepend_icon="mdi-file-restore-outline", variant="outlined", size="small")
                vuetify.VBtn("Download diagnostics", click=self.download_diagnostics, prepend_icon="mdi-bug-outline", variant="text", size="small")
                vuetify.VBtn(
                    "Stop",
                    click="cancel_dialog = true",
                    prepend_icon="mdi-stop-circle-outline",
                    color="#9b2c2c",
                    variant="outlined",
                    size="small",
                    disabled=("selected_run_status !== 'Running' && selected_run_status !== 'Queued' && selected_run_status !== 'Uploading'",),
                )
        with html.Div(classes="radar-monitor-summary"):
            with html.Div(classes="radar-monitor-stage"):
                html.Div("CURRENT STAGE", classes="radar-micro-label")
                html.H3("{{ selected_run_stage }}")
                html.P("{{ selected_run_message || (selected_run_status === 'Ok' ? 'Completed analysis is ready to inspect.' : 'Waiting for the next Galaxy update.') }}")
                html.Span("{{ selected_run_elapsed }}", classes="radar-elapsed")
                with html.Div(classes="radar-job-context"):
                    html.Code("Galaxy job {{ selected_galaxy_job_id }}")
                    vuetify.VBtn(
                        icon="mdi-content-copy",
                        title="Copy Galaxy job ID",
                        size="x-small",
                        variant="text",
                        disabled=("selected_galaxy_job_id === 'Pending'",),
                        click="navigator.clipboard.writeText(selected_galaxy_job_id)",
                    )
                    vuetify.VChip(text=("'Analysis: ' + selected_analysis_status",), size="x-small", variant="tonal")
                    vuetify.VChip(text=("'Results: ' + selected_result_status",), size="x-small", variant="tonal")
                    vuetify.VChip(
                        v_show="selected_publication_status !== '-'",
                        text=("'IPTS export: ' + selected_publication_status",),
                        size="x-small",
                        variant="tonal",
                    )
            with html.Div(classes="radar-progress-number"):
                html.Strong("{{ selected_run_progress }}%", v_if="selected_run_progress_known")
                html.Span("{{ selected_result_status === 'Ready' ? 'Complete' : 'Analysis complete' }}", v_if="selected_run_status === 'Ok'")
                html.Span("stage estimate", v_else_if="selected_run_progress_known")
                html.Span("Stopped", v_else_if="['Error', 'Cancelled'].includes(selected_run_status)")
                html.Span("Awaiting stage updates", v_else=True)
        vuetify.VProgressLinear(model_value=("selected_run_progress_known ? selected_run_progress : 0",),
            indeterminate=("!selected_run_progress_known && !['Ok', 'Error', 'Cancelled'].includes(selected_run_status)",),
            color="#1f6b4b", height=10, rounded=True, classes="mb-4")
        vuetify.VAlert(v_show="selected_run_loading", text="Loading the completed run and reconstructing its scientific results...", type="info", variant="tonal", classes="mb-3")
        vuetify.VAlert(v_show="selected_run_status === 'Error' && !!selected_run_message", text=("selected_run_message",), type="error", variant="tonal", classes="mb-3")
        vuetify.VAlert(
            v_show="selected_analysis_status === 'Ok' && selected_result_status === 'Error'",
            text="The scientific analysis completed, but NOVA could not collect its archive. Use Reload results from Galaxy; the Galaxy job is not failed.",
            type="warning",
            variant="tonal",
            classes="mb-3",
        )
        vuetify.VAlert(
            v_show="selected_publication_status === 'Queued' || selected_publication_status === 'Running'",
            text=("selected_publish_message",),
            type="info",
            variant="tonal",
            classes="mb-3",
        )
        vuetify.VAlert(
            v_show="selected_publication_status === 'Ok'",
            text=("'Result archive exported to ' + selected_publication_target",),
            type="success",
            variant="tonal",
            classes="mb-3",
        )
        vuetify.VAlert(
            v_show="selected_publication_status === 'Error' || selected_publication_status === 'Cancelled'",
            text=("selected_publish_message",),
            type="warning",
            variant="tonal",
            classes="mb-3",
        )
        with html.Div(classes="radar-stage-timeline"):
            with html.Div(
                v_for="stage in monitor_stages",
                key="stage.name",
                classes=("'radar-stage-item is-' + stage.state",),
            ):
                vuetify.VIcon(icon=("stage.state === 'complete' ? 'mdi-check-circle' : stage.state === 'active' ? 'mdi-progress-clock' : 'mdi-circle-outline'",), size="small")
                with html.Div():
                    html.Strong("{{ stage.name }}")
                    html.Span("{{ stage.state === 'active' ? 'In progress' : stage.state === 'complete' ? 'Complete' : 'Pending' }}")
        with vuetify.VExpansionPanels(variant="accordion", classes="radar-detail-panels mt-4"):
            with vuetify.VExpansionPanel(v_show="!!selected_run_console", title="Live analysis log"):
                with vuetify.VExpansionPanelText():
                    html.Pre("{{ selected_run_console }}", classes="radar-console")
            with vuetify.VExpansionPanel(v_show="!!viewed_configuration", title="Saved run configuration"):
                with vuetify.VExpansionPanelText():
                    html.Pre("{{ viewed_configuration }}", classes="radar-config-preview")
        with vuetify.VDialog(v_model=("cancel_dialog",), max_width=440):
            with vuetify.VCard():
                vuetify.VCardTitle("Stop this Galaxy run?")
                vuetify.VCardText("The current RADAR-PD job will be cancelled. Completed Galaxy outputs will remain in History.")
                with vuetify.VCardActions():
                    vuetify.VSpacer()
                    vuetify.VBtn("Keep running", click="cancel_dialog = false", variant="text")
                    vuetify.VBtn("Stop run", click=self.confirm_cancel_selected_run, color="#9b2c2c", variant="flat")

    def _phase_fraction_panel(self) -> None:
        with html.Section(classes="radar-result-card radar-phase-card"):
            with html.Div(classes="radar-card-heading"):
                with html.Div():
                    html.Div("QUANTITATIVE SUMMARY", classes="radar-micro-label")
                    html.H3("Phase fractions")
                vuetify.VChip(text=("phase_total",), size="small", variant="tonal", color="#15543c")
            with html.Div(v_if="phase_rows.length", classes="radar-phase-list"):
                with html.Div(v_for="phase in phase_rows", key="phase.phase + phase.space_group", classes="radar-phase-row"):
                    with html.Div(classes="radar-phase-copy"):
                        html.Strong("{{ phase.phase_display }}", title=("phase.phase",))
                        html.Span("Space group {{ phase.space_group }}")
                        html.Span("{{ phase.component_role_label }}", v_if='!!phase.component_role_label')
                    with html.Div(classes="radar-phase-weight"):
                        html.Strong("{{ phase.weight_display }}")
                        vuetify.VProgressLinear(model_value=("phase.weight_value",), max=100, height=7, rounded=True, color="#1f6b4b")
            html.Div("Phase fractions are not available in this result.", v_if="!phase_rows.length", classes="radar-empty-compact")
            html.P("Long formula coefficients are rounded for display. Hover over a label for the original formula; exported values are unchanged.",
                   v_if="phase_rows.some(p => p.phase_display !== p.phase)", classes="radar-section-help")
            html.P(
                "{{ phase_rows.some(p => p.component_role === 'environment_only_chemistry') ? 'Normalized over sample and declared environment models; these shares do not measure bulk sample composition or container mass.' : 'Normalized over the fitted crystalline model; omitted phases or amorphous material can remain.' }}",
                v_if="phase_rows.length", classes="radar-section-help",
            )

    def _results_dashboard(self) -> None:
        with html.Div(classes="radar-section-heading"):
            with html.Div():
                html.H2("{{ viewed_run_mode === 'rapid' ? 'Rapid Results' : 'Scientific Results' }}")
                html.P("Curated from the normalized Galaxy result; technical fields remain available below.")
            with html.Div(classes="radar-button-row"):
                vuetify.VBtn(
                    text=(
                        "gsasii_session_status === 'starting' ? 'Starting GSAS-II...' : 'Open GPX in GSAS-II'",
                    ),
                    click=self.open_selected_checkpoint_in_gsasii,
                    prepend_icon="mdi-tune-vertical",
                    variant="outlined",
                    size="small",
                    loading=("gsasii_session_status === 'starting'",),
                    disabled=("result_actions_pending || !selected_checkpoint || gsasii_session_status === 'starting'",),
                    v_if="checkpoint_rows.length > 0 && gsasii_session_status !== 'ready'",
                )
                with html.A(
                    href=("gsasii_launch_url",),
                    target="_blank",
                    rel="noopener noreferrer",
                    classes="radar-secondary-link as-button radar-gsasii-launch",
                    v_if="gsasii_session_status === 'ready' && !!gsasii_launch_url",
                ):
                    vuetify.VIcon(icon="mdi-open-in-new", size="small", classes="mr-1")
                    html.Span("Open GSAS-II")
                vuetify.VBtn(
                    "Open Result Explorer",
                    click=self.launch_result_explorer,
                    prepend_icon="mdi-open-in-new",
                    variant="outlined",
                    size="small",
                    disabled=("result_actions_pending",),
                    v_if="result_explorer_available",
                )
                vuetify.VBtn("Back to monitor", click="workspace_view = 'monitor'", prepend_icon="mdi-arrow-left", variant="text", size="small")
        vuetify.VAlert(
            v_if="gsasii_session_status === 'starting' || gsasii_session_status === 'error' || gsasii_session_status === 'ready'",
            text=("gsasii_status_message",),
            type=("gsasii_session_status === 'error' ? 'error' : 'info'",),
            variant="tonal",
            density="compact",
            classes="mb-3",
        )
        html.P("A GSAS-II desktop is already open with its original GPX. Save and close that desktop before opening a different checkpoint.",
               v_if="gsasii_session_status === 'ready'", classes="radar-section-help mb-3")
        with html.Details(v_if="viewed_output_profile === 'monitor'", classes="radar-science-notes mb-3"):
            html.Summary("Compact result · fast publication; some exports require a standard Full run")
            html.P(
                "Compact publication includes the normalized dashboard, fit plots, and usable GPX checkpoints. "
                "Run a standard Full single-pattern analysis for the complete table, phase-CIF, configuration, "
                "and results-archive collections."
            )
        with html.Div(v_if="selected_run_status !== 'Ok'", classes="radar-result-not-ready"):
            vuetify.VAlert(text="Results will appear here after the selected Galaxy run completes.", type="info", variant="tonal")
        with html.Div(v_show="selected_run_status === 'Ok'"):
            vuetify.VAlert(
                v_show="selected_publication_status === 'Queued' || selected_publication_status === 'Running'",
                text=("selected_publish_message",),
                type="info",
                variant="tonal",
                classes="mb-3",
            )
            vuetify.VAlert(
                v_show="selected_publication_status === 'Ok'",
                text=("'Result archive exported to ' + selected_publication_target",),
                type="success",
                variant="tonal",
                classes="mb-3",
            )
            vuetify.VAlert(
                v_show="selected_publication_status === 'Error' || selected_publication_status === 'Cancelled'",
                text=("selected_publish_message",),
                type="warning",
                variant="tonal",
                classes="mb-3",
            )
            with html.Section(classes="radar-run-provenance mb-3", v_if="run_provenance_rows.length"):
                with html.Div(classes="radar-run-provenance-grid"):
                    with html.Div(
                        v_for="item in run_provenance_rows",
                        key="item.label",
                        classes="radar-run-provenance-item",
                    ):
                        html.Span("{{ item.label }}")
                        html.Strong("{{ item.value }}")
                with vuetify.VExpansionPanels(
                    v_if="!!viewed_configuration",
                    variant="accordion",
                    classes="radar-detail-panels mt-2",
                ):
                    with vuetify.VExpansionPanel(title="Resolved settings used for this run"):
                        with vuetify.VExpansionPanelText():
                            html.Pre("{{ viewed_configuration }}", classes="radar-config-preview")
            with html.Div(classes="radar-metric-grid"):
                with html.Div(v_for="metric in result_metrics", key="metric.label", classes="radar-metric-card"):
                    html.Div("{{ metric.label }}", classes="radar-metric-label")
                    html.Div("{{ metric.value }}", classes="radar-metric-value")
            with html.Details(v_if="viewed_run_mode === 'full' || result_warnings.length", classes="radar-science-notes radar-science-notes-warning mb-3"):
                html.Summary("Scientific qualifications · {{ result_warnings.length }} warning{{ result_warnings.length === 1 ? '' : 's' }} to review")
                html.P("Covariance-derived uncertainties are conditional on the fitted model and recorded convergence; they do not establish model adequacy or calibration accuracy.",
                    v_if="viewed_run_mode === 'full'")
                html.P("{{ warning }}", v_for="warning in result_warnings", key="warning")
            with html.Div(classes="radar-result-overview-grid"):
                self._phase_fraction_panel()
                with html.Section(classes="radar-result-card radar-primary-plot-card"):
                    with html.Div(classes="radar-card-heading"):
                        with html.Div():
                            html.Div("PRIMARY SCIENTIFIC VIEW", classes="radar-micro-label")
                            html.H3("Refinement fit")
                        vuetify.VBtn("Expand fit", click=(self.open_plot_inspector, "['fit']"), variant="outlined", size="small", disabled=("!plot_options.length",))
                    vuetify.VSelect(
                        v_show="plot_options.length > 1",
                        label="Inspect another published plot",
                        v_model=("selected_plot",),
                        items=("plot_options",),
                        item_title="name",
                        item_value="path",
                        density="compact",
                        variant="outlined",
                        hide_details=True,
                        update_modelValue=(self._primary_plot_changed, "[$event]"),
                        classes="mb-2",
                    )
                    with html.Div(classes="radar-plot-frame"):
                        self._primary_plot_widget = plotly.Figure(display_mode_bar=True)
                    html.Div("Scroll horizontally to inspect the full fit and legend.", classes="radar-plot-scroll-hint")
                    html.Div("No interactive refinement payload was published for this run.", v_if="!plot_options.length", classes="radar-empty-compact")

            with html.Section(v_show="viewed_run_mode === 'rapid'", classes="radar-stage-results"):
                html.H3("Rapid hypothesis path")
                html.P("Coarse search / lattice nudge / pattern scoring / final refinement ranking / solution inspector", classes="radar-section-help")
                with vuetify.VTabs(v_model=("rapid_stage",), color="#15543c", density="compact", classes="radar-stage-tabs"):
                    vuetify.VTab("Coarse Search", value="coarse_search")
                    vuetify.VTab("Lattice Nudge", value="lattice_nudge")
                    vuetify.VTab("Pattern Scoring", value="pattern_scoring")
                    vuetify.VTab("Final Refinement", value="final_refinement")
                    vuetify.VTab("Solution Inspector", value="inspector")
                with html.Div(v_show="rapid_stage === 'coarse_search'", classes="radar-result-card"):
                    vuetify.VDataTable(headers=("[{title:'Rank',key:'rank'},{title:'Hypothesis',key:'hypothesis'},{title:'Coarse match',key:'coarse_match'},{title:'Unexplained signal',key:'unexplained_signal'}]",), items=("rapid_coarse_rows",), density="compact", no_data_text=("result_actions_pending ? 'The coarse-search table is not loaded yet.' : 'No coarse-search table was published.'",))
                with html.Div(v_show="rapid_stage === 'lattice_nudge'", classes="radar-result-card"):
                    html.P("Valid proposals exclude the original cell; scored cells include it. Sampling counts are unavailable for older runs.", classes="radar-section-help")
                    vuetify.VDataTable(headers=("[{title:'Phase',key:'phase'},{title:'Space group',key:'space_group'},{title:'Nudge match',key:'nudge_match'},{title:'Cell adjustment',key:'cell_adjustment'},{title:'Generated proposals',key:'generated_proposals'},{title:'Valid proposals',key:'valid_proposals'},{title:'Scored cells',key:'scored_cells'},{title:'Sampling coverage',key:'lattice_coverage'},{title:'Best cell',key:'best_cell'},{title:'Time',key:'time'},{title:'Status',key:'status'}]",), items=("rapid_nudge_rows",), density="compact", no_data_text=("result_actions_pending ? 'The lattice-nudge table is not loaded yet.' : 'No lattice-nudge table was published.'",))
                with html.Div(v_show="rapid_stage === 'pattern_scoring'", classes="radar-result-card"):
                    vuetify.VDataTable(headers=("[{title:'Rank',key:'rank'},{title:'Hypothesis',key:'hypothesis'},{title:'Key peak support',key:'key_peak_support'},{title:'Coarse rank',key:'coarse_rank'},{title:'Pattern match',key:'pattern_match'},{title:'Explained signal',key:'explained_signal'},{title:'Unexplained signal',key:'unexplained_signal'}]",), items=("rapid_pattern_rows",), density="compact", no_data_text=("result_actions_pending ? 'The pattern-scoring table is not loaded yet.' : 'No pattern-scoring table was published.'",))
                with html.Div(v_show="rapid_stage === 'final_refinement'", classes="radar-stage-content"):
                    with html.Div(classes="radar-refinement-card-grid"):
                        with html.Div(v_for="row in top_refinements", key="row.rank", classes="radar-refinement-card"):
                            html.Div("Final rank {{ row.rank }}", classes="radar-micro-label")
                            html.H4("{{ row.hypothesis }}")
                            html.Div("Rwp {{ row.rwp }}%", classes="radar-refinement-rwp")
                            html.P("{{ row.phase_fractions }}")
                            html.Span("{{ row.status }} / {{ row.time }}")
                    with html.Div(classes="radar-result-card"):
                        vuetify.VDataTable(headers=("[{title:'Rank',key:'rank'},{title:'Hypothesis',key:'hypothesis'},{title:'Rwp',key:'rwp'},{title:'Phase fractions',key:'phase_fractions'},{title:'Pattern rank',key:'pattern_rank'},{title:'Status',key:'status'},{title:'Time',key:'time'}]",), items=("rapid_final_rows",), density="compact", no_data_text=("result_actions_pending ? 'The final-refinement ranking is not loaded yet.' : 'No final-refinement ranking was published.'",))
                with html.Div(v_show="rapid_stage === 'inspector'", classes="radar-result-card"):
                    html.H3("Solution Inspector")
                    html.P("Compare published refined hypotheses and carry an existing GSAS-II checkpoint into the downstream handoff workflow.", classes="radar-section-help")
                    with html.Div(classes="radar-field-pair"):
                        vuetify.VSelect(label="Primary hypothesis", v_model=("selected_hypothesis",), items=("rapid_final_rows",), item_title="hypothesis", item_value="rank", density="compact", variant="outlined", no_data_text=("result_actions_pending ? 'Refined hypotheses are not loaded yet.' : 'No refined hypotheses are available'",))
                        vuetify.VSelect(label="Compare with", v_model=("comparison_hypothesis",), items=("rapid_final_rows",), item_title="hypothesis", item_value="rank", density="compact", variant="outlined", clearable=True, no_data_text=("result_actions_pending ? 'Alternate hypotheses are not loaded yet.' : 'No alternate hypothesis is available'",))
                    with html.Div(classes="radar-refinement-card-grid"):
                        with html.Div(v_for="row in rapid_final_rows.filter(item => String(item.rank) === String(selected_hypothesis) || String(item.rank) === String(comparison_hypothesis))", key="'compare-' + row.rank", classes="radar-refinement-card"):
                            html.Div("Published rank {{ row.rank }}", classes="radar-micro-label")
                            html.H4("{{ row.hypothesis }}")
                            html.Div("Rwp {{ row.rwp }}%", classes="radar-refinement-rwp")
                            html.P("{{ row.phase_fractions }}")
                            html.Span("{{ row.status }} / {{ row.time }}")
                    vuetify.VSelect(label="GSAS-II checkpoint", v_model=("selected_checkpoint",), items=("checkpoint_rows",), item_title="name", item_value="id", density="compact", variant="outlined", no_data_text=("result_actions_pending ? 'Saved GPX checkpoints are not loaded yet.' : 'No published GPX checkpoint is available'",))
                    with html.Div(classes="radar-button-row"):
                        vuetify.VBtn("Download selected checkpoint", click=self.download_checkpoint, disabled=("result_actions_pending || !checkpoint_rows.some(item => item.id === selected_checkpoint && item.local_available)",), prepend_icon="mdi-download", color="#15543c", variant="outlined")

            with html.Section(v_show="viewed_run_mode === 'full'", classes="radar-full-results"):
                html.H3("Full refinement progression")
                with html.Div(v_if="full_progression.length", classes="radar-full-progression"):
                    with html.Div(v_for="item in full_progression", key="item.stage + item.status", classes="radar-progression-item"):
                        vuetify.VIcon(icon=("item.status.toLowerCase().includes('accept') ? 'mdi-check-circle' : 'mdi-checkbox-blank-circle-outline'",), color="#15543c", size="small")
                        with html.Div():
                            html.Strong("{{ item.stage }}")
                            html.Span("{{ item.status }}")
                html.Div("No GPX progression was published for this run.", v_if="!full_progression.length", classes="radar-empty-compact")
                with html.Div(classes="radar-result-card mt-3"):
                    html.H3("Pipeline model decisions")
                    html.P("Pipeline acceptance records model selection; native convergence and scientific qualification require separate review.", classes="radar-section-help")
                    vuetify.VDataTable(
                        headers=("[{title:'Model',key:'model'},{title:'Stage',key:'stage'},{title:'Rwp',key:'rwp'},{title:'Decision',key:'decision'},{title:'Note',key:'note'}]",),
                        items=("full_model_rows",),
                        density="compact",
                        no_data_text="No model-decision table was published.",
                    )

            with vuetify.VExpansionPanels(variant="accordion", classes="radar-technical-panel mt-4"):
                with vuetify.VExpansionPanel(title="Technical tables and raw fields"):
                    with vuetify.VExpansionPanelText():
                        vuetify.VAlert(v_if="!table_options.length && result_actions_pending", text="Published result tables are still loading.", type="info", variant="tonal", density="compact")
                        vuetify.VAlert(v_if="!table_options.length && !result_actions_pending && viewed_output_profile === 'monitor'", text="No technical tables were published for this compact result. The phase summary, fit plots and saved GPX checkpoints remain available above. A standard Full single-pattern analysis publishes the complete table and export collections.", type="info", variant="tonal", density="compact")
                        vuetify.VAlert(v_if="!table_options.length && !result_actions_pending && viewed_output_profile !== 'monitor'", text="No technical tables were published for this result.", type="info", variant="tonal", density="compact")
                        with html.Div(v_if="table_options.length", classes="radar-published-tables"):
                            vuetify.VSelect(label="Published result table", v_model=("selected_table",), items=("table_options",), item_title="name", item_value="path", density="compact", variant="outlined", update_modelValue=(self._table_changed, "[$event]"))
                            vuetify.VAlert(v_show="!!table_preview_notice", text=("table_preview_notice",), type="info", variant="tonal", density="compact", classes="mb-2")
                            vuetify.VDataTable(headers=("table_headers",), items=("table_rows",), density="compact", fixed_header=True, height=460, no_data_text="Select a result table.")

    def _interactive_plots_view(self) -> None:
        with html.Div(classes="radar-section-heading"):
            with html.Div():
                html.H2("Interactive Plots")
                html.P("Full-mode fit results and diagnostic plots, grouped by scientific role.")
        with html.Section(classes="radar-result-card"):
            with html.Div(classes="radar-plot-category-row"):
                with vuetify.VChip(v_for="group in plot_groups", key="group.name", size="small", variant="outlined", color="#15543c"):
                    html.Span("{{ group.name }} / {{ group.count }}")
            vuetify.VSelect(label="Published interactive plot", v_model=("gallery_selected_plot",), items=("plot_options",), item_title="name", item_value="path", density="compact", variant="outlined", update_modelValue=(self._gallery_plot_changed, "[$event]"))
            vuetify.VBtn("Expand plot", click=(self.open_plot_inspector, "['gallery']"), variant="outlined", size="small", disabled=("!plot_options.length",))
            with html.Div(classes="radar-plot-frame"):
                self._plot_widget = plotly.Figure(display_mode_bar=True)
            html.Div("No interactive plots were published.", v_if="!plot_options.length", classes="radar-empty-compact")

    def _file_browser_view(self) -> None:
        visible_file_filter = (
            "(show_technical_files || !item.technical) && "
            "(!file_search || (item.name + ' ' + item.filename).toLowerCase().includes(file_search.toLowerCase()))"
        )
        with html.Div(classes="radar-section-heading"):
            with html.Div():
                html.H2("Run File Browser")
                html.P("Published results grouped by scientific purpose; local container paths remain hidden.")
            vuetify.VBtn(
                "Open GPX in GSAS-II",
                click=self.open_selected_checkpoint_in_gsasii,
                disabled=("result_actions_pending || !selected_checkpoint || gsasii_session_status === 'starting'",),
                loading=("gsasii_session_status === 'starting'",),
                prepend_icon="mdi-tune-vertical",
                variant="outlined",
                size="small",
                classes="radar-gsasii-launch",
                v_if="checkpoint_rows.length > 0 && gsasii_session_status !== 'ready'",
            )
            with html.A(
                href=("gsasii_launch_url",),
                target="_blank",
                rel="noopener noreferrer",
                classes="radar-secondary-link as-button radar-gsasii-launch",
                v_if="gsasii_session_status === 'ready' && !!gsasii_launch_url",
            ):
                vuetify.VIcon(icon="mdi-open-in-new", size="small", classes="mr-1")
                html.Span("Open GSAS-II")
        vuetify.VAlert(
            v_if="gsasii_session_status === 'starting' || gsasii_session_status === 'error' || gsasii_session_status === 'ready'",
            text=("gsasii_status_message",),
            type=("gsasii_session_status === 'error' ? 'error' : 'info'",),
            variant="tonal",
            density="compact",
            classes="mb-3",
        )
        html.P("A GSAS-II desktop is already open with its original GPX. Save and close that desktop before opening a different checkpoint.",
               v_if="gsasii_session_status === 'ready'", classes="radar-section-help mb-3")
        html.P(
            "Choose a published GPX checkpoint, then open it in the hosted GSAS-II desktop. The RADAR-PD result remains unchanged; saved edits return to Galaxy History.",
            v_show="checkpoint_rows.length > 0",
            classes="radar-section-help mb-3",
        )
        html.P(
            "{{ result_preview ? 'Saved projects are still loading; downloads and handoffs from this view will be available when loading finishes.' : 'No GPX checkpoint was published for this run. The GSAS-II action appears only when the analysis produced a usable checkpoint.' }}",
            v_if="!checkpoint_rows.length",
            classes="radar-section-help mb-3",
        )
        with html.Div(classes="radar-file-toolbar"):
            vuetify.VSelect(
                label="GSAS-II checkpoint",
                v_model=("selected_checkpoint",),
                items=("checkpoint_rows",),
                item_title="name",
                item_value="id",
                density="compact",
                variant="outlined",
                hide_details=True,
                v_show="checkpoint_rows.length > 0",
            )
            vuetify.VTextField(
                label="Search published files",
                v_model=("file_search",),
                prepend_inner_icon="mdi-magnify",
                clearable=True,
                density="compact",
                variant="outlined",
                hide_details=True,
            )
            vuetify.VSwitch(
                label="Technical files",
                v_model=("show_technical_files",),
                color="#15543c",
                density="compact",
                hide_details=True,
            )
        with vuetify.VExpansionPanels(multiple=True, variant="accordion", classes="radar-file-groups"):
            with vuetify.VExpansionPanel(
                v_for="group in file_groups",
                key="group.name",
                value=("group.name",),
                v_show=f"group.files.some(item => {visible_file_filter})",
            ):
                with vuetify.VExpansionPanelTitle():
                    html.Strong("{{ group.name }}")
                    vuetify.VSpacer()
                    vuetify.VChip(
                        text=(f"String(group.files.filter(item => {visible_file_filter}).length)",),
                        size="x-small",
                        variant="tonal",
                        color="#15543c",
                    )
                with vuetify.VExpansionPanelText():
                    with html.Div(
                        v_for=f"file in group.files.filter(item => {visible_file_filter})",
                        key="file.id",
                        classes="radar-file-row",
                    ):
                        with html.Div(classes="radar-file-copy"):
                            html.Strong("{{ file.name }}")
                            html.Span("{{ file.filename }} / {{ file.size }}")
                        vuetify.VBtn(icon="mdi-download", title="Download", size="small", variant="text", color="#15543c", disabled=("result_actions_pending",), click=(self.download_artifact, "[file.path]"))
        html.Div("{{ result_preview ? 'Complete files are still loading.' : 'No downloadable files are available for this run.' }}", v_if="!file_groups.length", classes="radar-empty-compact")
        html.Div(
            "No published files match these filters.",
            v_if=f"file_groups.length && !file_groups.some(group => group.files.some(item => {visible_file_filter}))",
            classes="radar-empty-compact",
        )

    def _activity_panel(self) -> None:
        with vuetify.VExpansionPanels(variant="accordion", classes="radar-activity-panel mt-4"):
            with vuetify.VExpansionPanel(value="activity"):
                with vuetify.VExpansionPanelTitle():
                    vuetify.VIcon("mdi-pulse", size="small", classes="mr-2")
                    html.Strong("Companion-tool activity")
                    vuetify.VSpacer()
                    vuetify.VChip(text=("String(activity_rows.length)",), size="x-small", variant="tonal")
                with vuetify.VExpansionPanelText():
                    with html.Div(v_for="activity in activity_rows", key="activity.uid", classes="radar-activity-row"):
                        with html.Div(classes="radar-file-copy"):
                            html.Strong("{{ activity.name }}")
                            html.Span("{{ activity.status }} / {{ activity.run_name || 'Workbench' }} / {{ activity.job_id }}")
                            html.Span("{{ activity.message }}", v_if="!!activity.message")
                        with html.Div(classes="radar-button-row"):
                            html.A(
                                "Open",
                                v_if="!!activity.launch_url",
                                href=("activity.launch_url",),
                                target="_blank",
                                classes="radar-secondary-link",
                            )
                            vuetify.VBtn(
                                "Retry",
                                v_if="activity.can_retry",
                                click=(self.retry_utility, "[activity.uid]"),
                                size="x-small",
                                variant="text",
                                prepend_icon="mdi-refresh",
                            )
                    html.Div("No companion actions have run in this session.", v_if="!activity_rows.length", classes="radar-empty-compact")

    def _parse_regions(self, value: Any = None) -> list[tuple[float, float]]:
        regions: list[tuple[float, float]] = []
        source = self.server.state.ignore_regions if value is None else value
        for line in str(source or "").splitlines():
            if not line.strip():
                continue
            parts = [part.strip() for part in line.replace(";", ",").split(",")]
            if len(parts) != 2:
                raise ValueError(f"Ignored region must be 'start,end': {line}")
            regions.append((float(parts[0]), float(parts[1])))
        return regions

    @staticmethod
    def _selected_value(value: Any) -> str:
        if isinstance(value, dict):
            value = value.get("value", value.get("id", ""))
        if isinstance(value, (list, tuple)):
            value = value[0] if value else ""
        text = str(value or "").strip()
        if text[:1] in {"{", "[", "("} and text[-1:] in {"}", "]", ")"}:
            try:
                decoded = ast.literal_eval(text)
            except (SyntaxError, ValueError):
                pass
            else:
                if isinstance(decoded, (dict, list, tuple)):
                    return RadarPdNovaApp._selected_value(decoded)
        return text

    def discover_remote_sources(self, **_: Any) -> None:
        state = self.server.state
        try:
            sources = self.service.list_remote_file_sources()
            state.remote_sources = sources
            state.remote_available = bool(sources)
            if not sources:
                state.remote_message = (
                    "Galaxy did not expose an authenticated remote file source to this session. "
                    "Use Galaxy's Upload > Choose remote files, then select the imported file from Galaxy History."
                )
            else:
                current = str(state.remote_source or "")
                allowed = {str(item["value"]) for item in sources}
                if current not in allowed:
                    state.remote_source = str(sources[0]["value"])
                state.remote_message = (
                    "These folders are provided by Galaxy using your NDIP identity. "
                    "Selected files are imported into this History before RADAR-PD starts."
                )
                self._remote_source_changed(state.remote_source)
        except Exception as exc:
            state.remote_available = False
            state.remote_sources = []
            state.remote_message = f"Could not discover Galaxy remote sources: {exc}"
        state.flush()

    def _remote_source_changed(self, remote_source: Any = None, **_: Any) -> None:
        state = self.server.state
        root = self._selected_value(remote_source or state.remote_source)
        if not root:
            return
        for field in ("remote_data_directory", "remote_instrument_directory", "remote_cif_directory"):
            setattr(state, field, root)
        for field in (
            "remote_data_subdirectory",
            "remote_instrument_subdirectory",
            "remote_cif_subdirectory",
            "remote_data_uri",
            "remote_instrument_uri",
            "remote_main_cif_uri",
        ):
            setattr(state, field, "")
        self.refresh_remote_browser()

    def refresh_remote_browser(self, **_: Any) -> None:
        state = self.server.state
        root = str(state.remote_source or "")
        if not root:
            return
        try:
            for prefix, role in (("data", "data"), ("instrument", "instrument"), ("cif", "cif")):
                directory_field = f"remote_{prefix}_directory"
                directory = str(getattr(state, directory_field, "") or root)
                entries = self.service.list_remote_files(directory, role=role)
                setattr(
                    state,
                    f"remote_{prefix}_directories",
                    [entry for entry in entries if entry["kind"] == "directory"],
                )
                setattr(
                    state,
                    f"remote_{prefix}_files",
                    [entry for entry in entries if entry["kind"] == "file"],
                )
            state.remote_available = True
        except Exception as exc:
            state.remote_message = f"Could not browse the selected Galaxy source: {exc}"
        state.flush()

    def _open_remote_directory(self, prefix: str) -> None:
        state = self.server.state
        selection = str(getattr(state, f"remote_{prefix}_subdirectory", "") or "")
        if not selection:
            return
        setattr(state, f"remote_{prefix}_directory", selection)
        setattr(state, f"remote_{prefix}_subdirectory", "")
        selected_file = "remote_main_cif_uri" if prefix == "cif" else f"remote_{prefix}_uri"
        setattr(state, selected_file, "")
        self.refresh_remote_browser()

    def _up_remote_directory(self, prefix: str) -> None:
        state = self.server.state
        root = str(state.remote_source or "")
        current = str(getattr(state, f"remote_{prefix}_directory", "") or root)
        setattr(state, f"remote_{prefix}_directory", self.service.remote_parent_uri(current, root))
        self.refresh_remote_browser()

    def open_remote_data_directory(self, **_: Any) -> None:
        self._open_remote_directory("data")

    def up_remote_data_directory(self, **_: Any) -> None:
        self._up_remote_directory("data")

    def open_remote_instrument_directory(self, **_: Any) -> None:
        self._open_remote_directory("instrument")

    def up_remote_instrument_directory(self, **_: Any) -> None:
        self._up_remote_directory("instrument")

    def open_remote_cif_directory(self, **_: Any) -> None:
        self._open_remote_directory("cif")

    def up_remote_cif_directory(self, **_: Any) -> None:
        self._up_remote_directory("cif")

    def select_remote_data(self, value: Any = None, **_: Any) -> None:
        self.server.state.remote_data_uri = self._selected_value(value)
        self.server.state.flush()

    def select_remote_instrument(self, value: Any = None, **_: Any) -> None:
        self.server.state.remote_instrument_uri = self._selected_value(value)
        self.server.state.flush()

    def select_remote_main_cif(self, value: Any = None, **_: Any) -> None:
        self.server.state.remote_main_cif_uri = self._selected_value(value)
        self.server.state.flush()

    def _facility_site_changed(self, facility_site: Any = None, **_: Any) -> None:
        state = self.server.state
        site = self._selected_value(facility_site or state.facility_site).upper() or "SNS"
        try:
            self.facility = FacilityBrowser(facility=site)
            state.facility_site = self.facility.facility
            state.facility_root = str(self.facility.root)
            state.facility_available = self.facility.available
            state.facility_instruments = self.facility.list_instruments()
            state.facility_instrument = ""
            state.facility_ipts = ""
            state.facility_ipts_options = []
            state.facility_browser_message = f"Select a {site} instrument and IPTS."
        except Exception as exc:
            state.facility_available = False
            state.facility_instruments = []
            state.facility_browser_message = str(exc)
        self._reset_facility_browser()
        state.flush()

    def _facility_instrument_changed(self, facility_instrument: Any = None, **_: Any) -> None:
        state = self.server.state
        instrument = self._selected_value(facility_instrument or state.facility_instrument)
        state.facility_instrument = instrument
        state.facility_ipts = ""
        state.facility_ipts_options = self.facility.list_ipts(instrument) if instrument else []
        self._reset_facility_browser()
        state.flush()

    def _facility_ipts_changed(self, facility_ipts: Any = None, **_: Any) -> None:
        state = self.server.state
        ipts = self._selected_value(facility_ipts or state.facility_ipts)
        state.facility_ipts = ipts
        if ipts:
            self.refresh_facility_browser()
        else:
            self._reset_facility_browser()
            state.flush()

    def _reset_facility_browser(self) -> None:
        state = self.server.state
        for field, value in (
            ("facility_working_directory", "."),
            ("facility_working_subdirectory", ""),
            ("facility_working_directories", []),
            ("facility_working_readable", False),
            ("facility_working_writable", False),
            ("facility_data_directory", "."),
            ("facility_data_subdirectory", ""),
            ("facility_data_directories", []),
            ("facility_data_files", []),
            ("facility_data_path", ""),
            ("facility_data_relative_path", ""),
            ("facility_instrument_directory", "."),
            ("facility_instrument_subdirectory", ""),
            ("facility_instrument_directories", []),
            ("facility_instrument_files", []),
            ("facility_cif_directory", "."),
            ("facility_cif_subdirectory", ""),
            ("facility_cif_directories", []),
            ("facility_cif_files", []),
            ("facility_instrument_path", ""),
            ("facility_instrument_relative_path", ""),
            ("facility_main_cif_path", ""),
            ("facility_main_cif_relative_path", ""),
            ("facility_output_directory", "."),
            ("facility_output_subdirectory", ""),
            ("facility_output_directories", []),
        ):
            setattr(state, field, value)

    def refresh_facility_browser(self, **_: Any) -> None:
        state = self.server.state
        state.facility_browser_message = ""
        try:
            instrument = str(state.facility_instrument or "")
            ipts = str(state.facility_ipts or "")
            if not instrument or not ipts:
                raise FacilityPathError(f"Choose a {self.facility.facility} instrument and IPTS")
            directory = str(state.facility_working_directory or ".")
            data_entries = self.facility.list_directory(
                instrument, ipts, directory, role="data"
            )
            instrument_entries = self.facility.list_directory(
                instrument, ipts, directory, role="instrument"
            )
            cif_entries = self.facility.list_directory(
                instrument, ipts, directory, role="cif"
            )
            directories = [item.as_item() for item in data_entries if item.kind == "directory"]
            state.facility_working_directories = directories
            state.facility_data_directories = directories
            state.facility_data_files = [item.as_item() for item in data_entries if item.kind == "file"]
            state.facility_instrument_directories = directories
            state.facility_instrument_files = [item.as_item() for item in instrument_entries if item.kind == "file"]
            state.facility_cif_directories = directories
            state.facility_cif_files = [item.as_item() for item in cif_entries if item.kind == "file"]
            state.facility_output_directories = directories
            state.facility_data_directory = directory
            state.facility_instrument_directory = directory
            state.facility_cif_directory = directory
            state.facility_output_directory = directory
            access = self.facility.directory_access(instrument, ipts, directory)
            state.facility_working_readable = bool(access["readable"] and access["searchable"])
            state.facility_working_writable = bool(access["writable"])
            access_label = "read/write" if state.facility_working_writable else "read only in this session"
            state.facility_browser_message = (
                f"Browsing {self.facility.root}/{instrument}/{ipts}/{directory} ({access_label}). "
                "Only this folder's compatible files and immediate subfolders are shown. "
                "Result export is delegated to NDIP and does not require this NOVA pod to have write access."
            )
        except Exception as exc:
            state.facility_working_readable = False
            state.facility_working_writable = False
            state.publish_results_to_ipts = False
            state.facility_working_directories = []
            state.facility_data_files = []
            state.facility_instrument_files = []
            state.facility_cif_files = []
            state.facility_browser_message = str(exc)
        state.flush()

    def _clear_facility_file_selections(self) -> None:
        state = self.server.state
        for field in (
            "facility_data_path",
            "facility_data_relative_path",
            "facility_instrument_path",
            "facility_instrument_relative_path",
            "facility_main_cif_path",
            "facility_main_cif_relative_path",
        ):
            setattr(state, field, "")

    def open_facility_working_directory(self, value: Any = None, **_: Any) -> None:
        state = self.server.state
        selected = self._selected_value(value) or str(state.facility_working_subdirectory or "")
        if not selected:
            return
        state.facility_working_directory = selected
        state.facility_working_subdirectory = ""
        self._clear_facility_file_selections()
        self.refresh_facility_browser()

    def up_facility_working_directory(self, **_: Any) -> None:
        state = self.server.state
        current = str(state.facility_working_directory or ".")
        state.facility_working_directory = self.facility.parent_directory(current)
        state.facility_working_subdirectory = ""
        self._clear_facility_file_selections()
        self.refresh_facility_browser()

    # Kept for the currently hidden legacy automation panel while saved NOVA
    # sessions transition to the single working-folder state model.
    def open_facility_output_directory(self, **_: Any) -> None:
        self.open_facility_working_directory()

    def up_facility_output_directory(self, **_: Any) -> None:
        self.up_facility_working_directory()

    def _select_facility_file(self, value: Any, *, role: str, path_field: str, relative_field: str) -> None:
        state = self.server.state
        relative = self._selected_value(value)
        setattr(state, relative_field, relative)
        setattr(state, path_field, "")
        if not relative:
            state.flush()
            return
        try:
            selection = self.facility.select_file(
                str(state.facility_instrument or ""),
                str(state.facility_ipts or ""),
                relative,
                role=role,
            )
            setattr(state, path_field, selection.absolute_path)
            state.facility_browser_message = f"Selected {selection.relative_path}"
        except Exception as exc:
            state.facility_browser_message = str(exc)
            setattr(state, relative_field, "")
        state.flush()

    def select_facility_data(self, value: Any = None, **_: Any) -> None:
        self._select_facility_file(
            value, role="data", path_field="facility_data_path", relative_field="facility_data_relative_path"
        )

    def select_facility_instrument(self, value: Any = None, **_: Any) -> None:
        self._select_facility_file(
            value,
            role="instrument",
            path_field="facility_instrument_path",
            relative_field="facility_instrument_relative_path",
        )

    def select_facility_main_cif(self, value: Any = None, **_: Any) -> None:
        self._select_facility_file(
            value,
            role="cif",
            path_field="facility_main_cif_path",
            relative_field="facility_main_cif_relative_path",
        )

    def create_facility_output_directory(self, **_: Any) -> None:
        state = self.server.state
        try:
            created = self.facility.create_directory(
                str(state.facility_instrument or ""),
                str(state.facility_ipts or ""),
                str(state.facility_output_directory or "shared"),
                str(state.facility_new_output_folder or ""),
            )
            state.facility_output_directory = created
            state.facility_new_output_folder = "radar-pd-results"
            state.facility_browser_message = f"Created {created}"
            self.refresh_facility_browser()
        except Exception as exc:
            state.facility_browser_message = str(exc)
            state.flush()

    def save_watch_recipe(self, **_: Any) -> None:
        state = self.server.state
        state.watch_recipe_message = ""
        try:
            if state.input_source != InputSource.IPTS_BROWSER.value:
                raise ValueError("Choose Browse SNS IPTS shared files first")
            if not state.use_builtin_cuka and state.instrument_source != "ipts":
                raise ValueError("A folder watcher must use an instrument profile stored in this IPTS")
            if state.main_cif_source not in {"none", "ipts"}:
                raise ValueError("A folder watcher must use a main CIF stored in this IPTS or no main CIF")
            config = self._configuration()
            config_path = self.facility.write_configuration(
                str(state.facility_instrument or ""),
                str(state.facility_ipts or ""),
                str(state.facility_data_directory or "shared"),
                config.portable_contract(),
            )
            ipts_root = (self.facility.root / str(state.facility_instrument) / str(state.facility_ipts)).resolve()
            config_relative = config_path.resolve().relative_to(ipts_root).as_posix()
            recipe = WatchRecipe(
                instrument=str(state.facility_instrument or ""),
                ipts=str(state.facility_ipts or ""),
                source_directory=str(state.facility_data_directory or "shared"),
                output_directory=str(state.facility_output_directory or "shared"),
                configuration=config_relative,
                instrument_profile=str(state.facility_instrument_relative_path or "") or None,
                use_builtin_cuka=bool(state.use_builtin_cuka),
                main_cif=(str(state.facility_main_cif_relative_path or "") or None)
                if state.main_cif_source == "ipts"
                else None,
                include_patterns=[item.strip() for item in str(state.watch_patterns or "").split(",") if item.strip()],
                settle_seconds=int(state.watch_settle_seconds),
                process_existing=bool(state.watch_process_existing),
                max_attempts=int(state.watch_max_attempts),
                retry_delay_seconds=int(state.watch_retry_delay_seconds),
                analysis_mode=str(state.analysis_mode),
            )
            recipe_path = self.facility.write_watch_recipe(recipe)
            state.watch_recipe_message = (
                f"Saved {recipe_path.name} and {config_path.name} in {recipe.source_directory}. "
                "The persistent NDIP watcher can now consume this recipe."
            )
        except Exception as exc:
            state.watch_recipe_message = str(exc)
        state.flush()

    @staticmethod
    def _submission_payload_expression() -> str:
        return "{" + ",".join(f"{name}:{name}" for name in _SUBMISSION_FIELDS) + "}"

    def _workflow_mode_changed(self, **_: Any) -> None:
        """Keep the setup form visible when users leave the run-history drawer."""

        state = self.server.state
        state.history_panels = []
        state.run_search = ""
        state.flush()

    def _radiation_changed(self, radiation: Any = None, **_: Any) -> None:
        """Keep single-pattern controls scientifically compatible with the source."""

        state = self.server.state
        selected = self._selected_value(radiation if radiation is not None else state.radiation)
        if selected not in {"neutron", "xray"}:
            return
        previous = str(getattr(state, "last_radiation", selected) or selected)
        measurement_changed = previous in {"neutron", "xray"} and previous != selected
        state.radiation = selected
        if measurement_changed:
            # A diffraction pattern, instrument profile, and simulated candidate
            # library are radiation-specific. Requiring an explicit reselection
            # prevents a restored POWGEN neutron run from appearing valid after
            # the user changes only the measurement type to X-ray (or vice versa).
            for field in (
                "data_path",
                "history_data_id",
                "remote_data_uri",
                "facility_data_path",
                "facility_data_relative_path",
                "event_file_path",
                "instrument_path",
                "history_instrument_id",
                "remote_instrument_uri",
                "facility_instrument_path",
                "facility_instrument_relative_path",
                "database_archive_path",
                "history_database_id",
            ):
                setattr(state, field, "")
            state.instrument_source = "upload"
            state.database_source = "builtin"
            state.library_archive_source = "computer"
            state.use_builtin_cuka = False
        if selected == "xray":
            state.instrument_mode_options = list(_XRAY_GEOMETRY_OPTIONS)
            state.source_options = list(_XRAY_SOURCE_OPTIONS)
            state.instrument_source_options = list(_XRAY_INSTRUMENT_SOURCE_OPTIONS)
            state.main_cif_source_options = list(_XRAY_MAIN_CIF_SOURCE_OPTIONS)
            incompatible = False
            if state.instrument_mode == "tof":
                state.instrument_mode = "auto"
                incompatible = True
            if state.input_source in {"ipts_browser", "ipts_event", "ipts_manual"}:
                state.input_source = "upload"
                incompatible = True
            if state.instrument_source == "ipts":
                state.instrument_source = "upload"
                incompatible = True
            if state.main_cif_source == "ipts":
                state.main_cif_source = "none"
                incompatible = True
            state.use_facility_workspace = False
            state.magnetic_precheck = False
            if (incompatible or measurement_changed) and not getattr(state, "busy", False):
                state.notice = (
                    "X-ray mode uses upload or Galaxy History inputs and constant-wavelength geometry. "
                    "Reselect the diffraction pattern, instrument profile, and candidate library for X-ray. "
                    "Chemistry and the optional main-phase CIF were preserved."
                )
        else:
            state.instrument_mode_options = list(_NEUTRON_GEOMETRY_OPTIONS)
            state.source_options = list(_GENERAL_SOURCE_OPTIONS)
            state.instrument_source_options = list(_GENERAL_INSTRUMENT_SOURCE_OPTIONS)
            state.main_cif_source_options = list(_GENERAL_MAIN_CIF_SOURCE_OPTIONS)
            state.use_builtin_cuka = False
            state.light_calibration_enabled = False
            if measurement_changed and not getattr(state, "busy", False):
                state.notice = (
                    "Measurement type changed to neutron. Reselect the diffraction pattern, instrument "
                    "profile, and candidate library. Chemistry and the optional main-phase CIF were preserved."
                )
        state.last_radiation = selected
        state.flush()

    @staticmethod
    def _configuration_summary_rows(config: AnalysisConfig) -> list[dict[str, str]]:
        limits = "Full pattern"
        if config.limits:
            limits = f"{config.limits[0]:g} to {config.limits[1]:g} (pattern x-axis units)"
        sample = ", ".join(config.sample_elements) or "Not constrained"
        environment = ", ".join(config.environment_elements) or "None"
        radiation = "X-ray" if config.radiation.value == "xray" else "Neutron"
        rows = [
            {"label": "Mode", "value": config.mode.value.title()},
            {
                "label": "Measurement",
                "value": f"{radiation} / {config.instrument_mode.upper()}",
            },
            {"label": "Sample elements", "value": sample},
            {"label": "Can / environment", "value": environment},
            {"label": "Fit region", "value": limits},
            {
                "label": "Background",
                "value": f"{config.background_mode.replace('_', ' ')} / {config.background_type} / {config.background_terms} terms",
            },
        ]
        if config.mode == AnalysisMode.FULL:
            rows.append(
                {
                    "label": "Full search",
                    "value": f"{config.full_profile.title()} / up to {config.full_max_passes} discovery pass(es)",
                }
            )
        else:
            rows.append(
                {
                    "label": "Rapid budget",
                    "value": (
                        f"{config.rapid_phases_per_hypothesis} phase(s) per hypothesis / "
                        f"{config.rapid_gsas_validation_limit} final refinements"
                    ),
                }
            )
        if config.reference_masks_enabled:
            width = config.reference_window_mode.title()
            if config.reference_window_mode == "fixed" and config.reference_fixed_half_width is not None:
                width = f"Fixed half-width {config.reference_fixed_half_width:g}"
            rows.append(
                {
                    "label": "Reference masks",
                    "value": f"{', '.join(config.reference_mask_presets) or 'No structures selected'} / {width}",
                }
            )
        rows.append(
            {
                "label": "Candidate controls",
                "value": (
                    f"dedup {config.full_dedup_threshold:g} / Q max {config.full_score_q_max:g} / "
                    f"Pearson cutoff {config.full_pearson_cell_min_r:g} / "
                    f"pruning {'on' if config.full_candidate_pruning else 'off'}"
                ),
            }
        )
        rows.append(
            {
                "label": "Excluded space groups",
                "value": ", ".join(str(value) for value in config.excluded_space_groups) or "None",
            }
        )
        if config.radiation.value == "xray":
            rows.append(
                {
                    "label": "Light PXRD calibration",
                    "value": "Enabled" if config.light_calibration_enabled else "Disabled",
                }
            )
        rows.append(
            {
                "label": "Main-phase refinement",
                "value": (
                    "Cell anchor enabled"
                    if config.main_prenudge
                    else "No main-phase cell anchor in this configuration"
                ),
            }
        )
        return rows

    def _set_powgen_configuration_preview(
        self,
        dataset_id: str,
        config: AnalysisConfig | None = None,
    ) -> None:
        state = self.server.state
        state.powgen_configuration_dataset_id = dataset_id
        state.powgen_configuration_summary = []
        state.powgen_configuration_yaml = ""
        state.powgen_configuration_error = ""
        state.powgen_configuration_title = "No reusable configuration selected"
        state.powgen_configuration_label = "Not selected"
        if not dataset_id:
            return
        try:
            selected = config or self.service.load_configuration_dataset(dataset_id)
            label = self._powgen_dataset_label(
                state.history_configuration_datasets,
                dataset_id,
                "Selected Galaxy configuration",
            )
            state.powgen_configuration_label = label
            state.powgen_configuration_title = f"{selected.mode.value.title()} configuration details"
            state.powgen_configuration_summary = self._configuration_summary_rows(selected)
            beamline = self._live_adapter()
            if selected.radiation.value != 'neutron' or selected.instrument_mode not in {'auto', beamline.instrument_mode}:
                state.powgen_configuration_error = (
                    f"This configuration describes {selected.radiation.value} {selected.instrument_mode} data; "
                    f"{beamline.name} needs neutron {beamline.instrument_mode} settings. Edit a copy and review its fit limits."
                )
            try:
                contract = self.service.load_json_document(dataset_id)
            except Exception:
                contract = selected.portable_contract()
                contract.pop("created_utc", None)
            state.powgen_configuration_yaml = yaml.safe_dump(
                contract,
                sort_keys=False,
                allow_unicode=False,
            )
        except Exception as exc:
            state.powgen_configuration_title = "Configuration could not be read"
            state.powgen_configuration_error = str(exc)

    def _powgen_configuration_changed(self, value: Any = None, **_: Any) -> None:
        state = self.server.state
        dataset_id = self._selected_value(value)
        self._set_powgen_configuration_preview(dataset_id)
        state.powgen_preflight_ready = False
        state.powgen_preflight_status = "idle"
        state.powgen_preflight_message = "Check the experiment after changing its configuration."
        state.powgen_preflight_details = []
        state.powgen_preflight_errors = []
        state.powgen_preflight_error_page = 1
        state.flush()

    def _set_history_configuration_preview(
        self,
        dataset_id: str,
        config: AnalysisConfig | None = None,
    ) -> None:
        state = self.server.state
        state.history_configuration_id = dataset_id
        state.history_configuration_summary = []
        state.history_configuration_yaml = ""
        state.history_configuration_error = ""
        state.history_configuration_title = "No reusable configuration selected"
        if not dataset_id:
            return
        try:
            selected = config or self.service.load_configuration_dataset(dataset_id)
            state.history_configuration_title = f"{selected.mode.value.title()} configuration details"
            state.history_configuration_summary = self._configuration_summary_rows(selected)
            try:
                contract = self.service.load_json_document(dataset_id)
            except Exception:
                contract = selected.portable_contract()
                contract.pop("created_utc", None)
            state.history_configuration_yaml = yaml.safe_dump(
                contract,
                sort_keys=False,
                allow_unicode=False,
            )
        except Exception as exc:
            state.history_configuration_title = "Configuration could not be read"
            state.history_configuration_error = str(exc)

    def _history_configuration_changed(self, value: Any = None, **_: Any) -> None:
        self._set_history_configuration_preview(self._selected_value(value))
        self.server.state.flush()

    def _submission_form_changed(self, **_: Any) -> None:
        """Invalidate stale validation feedback and rotate form idempotency."""

        state = self.server.state
        if getattr(state, "busy", False):
            return
        state.error_message = ""
        state.form_revision = int(getattr(state, "form_revision", 0) or 0) + 1
        state.submission_token = uuid.uuid4().hex

    def _form_state(self, payload: dict[str, Any] | None = None) -> Any:
        state = self.server.state
        values = {
            name: (payload[name] if isinstance(payload, dict) and name in payload else getattr(state, name))
            for name in _SUBMISSION_FIELDS
        }
        return SimpleNamespace(**values)

    def _configuration(self, payload: dict[str, Any] | None = None) -> AnalysisConfig:
        self._require_library_decision("single")
        return configuration_from_form(self._form_state(payload))

    def _inputs(self, payload: dict[str, Any] | None = None) -> InputSelection:
        self._require_library_decision("single")
        state = self._form_state(payload)
        source = InputSource(state.input_source)
        instrument_source = "builtin" if bool(state.use_builtin_cuka) else str(state.instrument_source or "upload")
        if state.radiation == "xray" and source in {InputSource.IPTS_EVENT, InputSource.IPTS_MANUAL}:
            raise ValueError("SNS IPTS resolution is available only for neutron data")
        if source == InputSource.IPTS_MANUAL:
            require_manual_experiment(state.ipts_instrument, state.ipts)
        if state.main_cif_source == "upload":
            main_cif_path = state.main_cif_path or None
        elif state.main_cif_source == "ipts":
            main_cif_path = state.facility_main_cif_path or None
        else:
            main_cif_path = None
        main_cif_dataset_id = state.history_main_cif_id or None if state.main_cif_source == "galaxy" else None
        main_cif_remote_uri = (
            state.remote_main_cif_uri or None if state.main_cif_source == "galaxy_remote" else None
        )
        database_archive_path = (
            state.database_archive_path or None
            if state.database_source == "archive" and state.library_archive_source == "computer"
            else None
        )
        database_dataset_id = (
            state.history_database_id or None
            if state.database_source == "archive" and state.library_archive_source == "galaxy"
            else None
        )
        uses_facility_scope = (
            bool(state.use_facility_workspace)
            or source == InputSource.IPTS_BROWSER
            or instrument_source == "ipts"
            or state.main_cif_source == "ipts"
            or bool(state.publish_results_to_ipts)
        )
        return InputSelection(
            source=source,
            instrument_source=instrument_source,
            data_path=(state.data_path or None)
            if source == InputSource.UPLOAD
            else ((state.facility_data_path or None) if source == InputSource.IPTS_BROWSER else None),
            data_dataset_id=(state.history_data_id or None) if source == InputSource.GALAXY else None,
            data_remote_uri=(state.remote_data_uri or None) if source == InputSource.GALAXY_REMOTE else None,
            instrument_path=(state.instrument_path or None)
            if instrument_source == "upload"
            else ((state.facility_instrument_path or None) if instrument_source == "ipts" else None),
            instrument_dataset_id=(state.history_instrument_id or None) if instrument_source == "galaxy" else None,
            instrument_remote_uri=(state.remote_instrument_uri or None)
            if instrument_source == "galaxy_remote"
            else None,
            main_cif_path=main_cif_path,
            main_cif_dataset_id=main_cif_dataset_id,
            main_cif_remote_uri=main_cif_remote_uri,
            database_archive_path=database_archive_path,
            database_dataset_id=database_dataset_id,
            use_builtin_cuka=bool(state.use_builtin_cuka) if state.radiation == "xray" else False,
            event_file_path=state.event_file_path or None,
            facility_root=str(self.facility.root) if uses_facility_scope else "/SNS",
            instrument=(state.facility_instrument or None)
            if uses_facility_scope
            else (state.ipts_instrument or None),
            ipts=(state.facility_ipts or None) if uses_facility_scope else (state.ipts or None),
            run_number=int(state.run_number) if state.run_number not in (None, "") else None,
            bank=state.bank or None,
            data_relative_path=(state.facility_data_relative_path or None)
            if source == InputSource.IPTS_BROWSER
            else None,
            instrument_relative_path=(state.facility_instrument_relative_path or None)
            if instrument_source == "ipts"
            else None,
            main_cif_relative_path=(state.facility_main_cif_relative_path or None)
            if state.main_cif_source == "ipts"
            else None,
            publish_results_to_ipts=bool(state.publish_results_to_ipts) if uses_facility_scope else False,
            publish_directory=(state.facility_working_directory or None)
            if uses_facility_scope and state.publish_results_to_ipts
            else None,
            # Retained in the model only for recovery of older sessions. New
            # exports write one uniquely named archive into publish_directory.
            publish_subfolder=None,
        )

    @staticmethod
    def _normalize_powgen_ipts(value: Any) -> str:
        text = str(value or "").strip().upper()
        if text.isdigit():
            text = f"IPTS-{text}"
        if not re.fullmatch(r"IPTS-[1-9][0-9]*", text):
            raise ValueError("Live experiment must have the form IPTS-<number>")
        return text

    def _sync_powgen_dashboard_provenance(self) -> None:
        """Keep displayed results labeled with their monitor, independently of drafts."""
        state = self.server.state
        controller = getattr(self, "_powgen_controller", None)
        try:
            draft_ipts = self._normalize_powgen_ipts(getattr(state, "powgen_ipts", ""))
        except ValueError:
            draft_ipts = ""
        draft_instrument = getattr(state, "live_beamline", None) or "PG3"
        if controller is None:
            state.powgen_dashboard_instrument = draft_instrument
            state.powgen_dashboard_title = f"{beamline_adapter(draft_instrument).name} · {draft_ipts or 'Live experiment'}"
            state.powgen_dashboard_configuration = "No monitor started"
            state.powgen_dashboard_library = "No monitor started"
            state.powgen_dashboard_wavelength = ("Broadband neutron TOF" if draft_instrument in {"NOM", "SNAP"}
                else "Selected CW profile" if draft_instrument == "HB2A" else "Automatic per run")
            state.powgen_dashboard_scope_changed = False
            return
        settings = controller.settings
        instrument = self._watch_adapter(controller).instrument
        state.powgen_dashboard_instrument = instrument
        if instrument != "PG3" and getattr(state, "experiment_result_view", "") == "webmon":
            state.experiment_result_view = "results"
        ipts = str(getattr(settings, "ipts", "") or "")
        state.powgen_dashboard_title = f"{beamline_adapter(instrument).name} · {ipts or 'Live experiment'}"
        state.powgen_dashboard_configuration = self._dataset_display_label(
            getattr(settings, "configuration_dataset_id", ""), "Saved monitor configuration")
        database_id = getattr(settings, "database_dataset_id", "")
        state.powgen_dashboard_library = self._dataset_display_label(database_id, "Custom monitor library") if database_id else "Built-in MP/COD catalog"
        state.powgen_dashboard_wavelength = ("Broadband neutron TOF" if instrument in {"NOM", "SNAP"} else
            "Selected CW profile" if instrument == "HB2A" else
            str(getattr(settings, "wavelength_angstrom", "") or "Automatic per run"))
        state.powgen_dashboard_scope_changed = bool(ipts and (
            draft_ipts != ipts or draft_instrument != instrument or
            (getattr(state, "powgen_source_subfolder", None) or "shared/autoreduce") != getattr(settings, "subfolder", "shared/autoreduce")))

    def _sync_powgen_rows(self, *, refresh_dependents=True, load_patterns=True, persist_tracking=True) -> None:
        """Project controller lifecycle state into compact user-facing rows."""

        self._sync_powgen_dashboard_provenance()
        controller = self._powgen_controller
        self.server.state.powgen_results_refresh_available = controller is not None
        self.server.state.live_restored_checkpoint_id = str(getattr(controller, "restore_checkpoint_dataset_id", ""))
        self.server.state.live_restore_resume_blocked = bool(getattr(controller, "restore_resume_blocked_reasons", ()))
        if str(getattr(self.server.state, "workspace_view", "")) == "experiment":
            self._activate_watch_post_analysis(controller)
        self.server.state.powgen_failed_count = len(controller.state.failed) if controller else 0
        if controller is None:
            self._interpretation_all_watch_scans = []
            self.server.state.powgen_rows = []
            self.server.state.powgen_scientific_rows = []
            self.server.state.powgen_convergence_notice = ""
            self.server.state.powgen_all_scientific_rows = []
            state = self.server.state
            for field in ("powgen_dashboard_metrics", "powgen_latest_phases", "powgen_scan_options",
                          "powgen_selected_phases", "powgen_selected_lattice", "powgen_phase_options",
                          "powgen_selected_phase_labels", "powgen_selected_samples"):
                setattr(state, field, [])
            state.powgen_sample_options = []
            state.powgen_latest_run_id = "-"
            state.powgen_selected_run_id = ""
            state.powgen_selected_scan = {}
            state.powgen_selected_quality_label = "Collecting baseline"
            state.powgen_selected_quality_color = "#eef2ef"
            state.powgen_tracked_phase_count = 0
            state.powgen_attention_count = 0
            state.powgen_dashboard_notice = "Completed scans will populate this experiment view."
            state.powgen_x_axis = "run_number"
            state.powgen_x_axis_options = [{"title": "Scan number", "value": "run_number"}]
            self._update_powgen_dashboard_figures([])
            return

        rows: list[dict[str, Any]] = []
        active_count = len(controller.state.submitted)
        active_limit = controller.settings.max_active_jobs
        now_utc = datetime.now(timezone.utc)
        phases = (
            ("Failed", controller.state.failed),
            ("Completed", controller.state.completed),
            ("Submitted", controller.state.submitted),
            ("Discovered", controller.state.discovered),
        )
        for lifecycle, runs in phases:
            for run_id, run in runs.items():
                record = controller.records.get(run_id)
                status = lifecycle
                color = "#eef2ef"
                if lifecycle == "Failed":
                    color = "#fde7e7"
                    detail = run.error or "RADAR-PD submission or analysis failed."
                elif lifecycle == "Completed":
                    if run.scientific_summary:
                        color = "#dff2e8"
                        count = len(run.galaxy_result_ids)
                        detail = f"{count} Galaxy result dataset{'s' if count != 1 else ''} ready"
                    else:
                        status = "Loading results"
                        color = "#fff0d4"
                        detail = "Galaxy analysis finished; retrieving its scientific summary and fit. No new refinement is needed."
                elif lifecycle == "Submitted":
                    record_status = str(getattr(getattr(record, "status", None), "value", "") or "")
                    if record_status == "running":
                        status = "Running"
                        color = "#dcebf8"
                    elif record_status in {"queued", "uploading", "new"}:
                        status = "Queued"
                        color = "#fff0d4"
                    elif record_status == "ok":
                        status = "Loading results"
                        color = "#fff0d4"
                    else:
                        color = "#fff0d4"
                    stage = str(record.stage or "Waiting for Galaxy") if record is not None else "Waiting for Galaxy"
                    progress = int(record.progress or 0) if record is not None else 0
                    job_id = run.galaxy_job_id or (record.galaxy_job_id if record is not None else "")
                    measured_progress = (f" · {progress}% stage estimate"
                        if record is not None and stage_progress_is_known(stage, record.status) else "")
                    if record_status == "ok":
                        stage = "Galaxy analysis finished; retrieving its scientific summary and fit"
                        measured_progress = ""
                    detail = f"{stage}{measured_progress}{f' · job {job_id[:8]}' if job_id else ''}"
                else:
                    if run.scan_metadata.get("setup_error"):
                        status = "Waiting for complete data"
                        color = "#fff0d4"
                        detail = str(run.scan_metadata["setup_error"])
                    elif run.scan_metadata.get("source_revision_warning"):
                        status = "Input changed"
                        color = "#fff0d4"
                        detail = str(run.scan_metadata["source_revision_warning"])
                    elif run.submission_attempts:
                        color = "#fff0d4"
                        retry_at = _powgen_retry_time(run.next_retry_utc)
                        reason = _powgen_submission_error_summary(run.error)
                        attempt = (
                            f"Attempt {run.submission_attempts} of "
                            f"{controller.settings.max_submission_attempts} did not start."
                        )
                        if retry_at is not None and retry_at > now_utc:
                            status = "Waiting to retry"
                            detail = (
                                f"{reason} {attempt} Automatic retry after "
                                f"{_format_eastern_time(retry_at, '%H:%M:%S %Z')}."
                            )
                        elif active_count >= active_limit:
                            status = "Waiting for slot"
                            detail = (
                                f"{reason} {attempt} Retry is ready and will start automatically "
                                f"when one of the {active_limit} active analysis slots is available."
                            )
                        else:
                            status = "Retry queued"
                            detail = (
                                f"{reason} {attempt} The monitor will retry automatically on its "
                                "next submission check."
                            )
                    else:
                        detail = "Discovered in the selected read-only reduction folder; preparing submission."
                rows.append(
                    {
                        "run_id": run_id,
                        "run_number": int(run.run_number),
                        'experiment_number':getattr(run,'experiment_number',None),
                        "bank": _powgen_bank_number(run),
                        "scan_label": _powgen_scan_label(run),
                        "file": Path(run.source_path).name,
                        "status": status,
                        "color": color,
                        "detail": detail,
                        "detail_summary": _powgen_activity_summary(detail),
                    }
                )
        state = self.server.state
        state.powgen_rows = sorted(rows, key=_powgen_queue_sort_key)

        scientific_rows: list[dict[str, Any]] = []
        raw_post = getattr(state, "post_analysis", None) or {}
        mapped_settings = PostAnalysisSettings.model_validate(raw_post) if raw_post.get("axis_mappings") else None
        for run_id, run in controller.state.completed.items():
            record = controller.records.get(run_id)
            summary = dict(run.scientific_summary or {})
            if not summary:
                continue
            projected_phases: list[dict[str, Any]] = []
            for phase in phase_fraction_rows(summary):
                phase_name = str(phase.get("phase") or "Unknown")
                space_group = str(phase.get("space_group") or "-")
                weight = float(phase.get("weight_percent") or 0.0)
                projected_phases.append(
                    {
                        "phase": phase_name,
                        "space_group": space_group,
                        "label": f"{phase_name} (SG {space_group})" if space_group != "-" else phase_name,
                        "weight_percent": weight,
                        "weight_display": f"{weight:.2f}%",
                        **{key:phase[key] for key in ('component_role','component_role_label') if key in phase},
                    }
                )
            elapsed = summary.get("elapsed_seconds")
            elapsed_value = float(elapsed) if elapsed is not None else None
            elapsed_display = (
                f"{elapsed_value / 60:.1f} min" if elapsed_value is not None and elapsed_value >= 60
                else f"{elapsed_value:.1f} s" if elapsed_value is not None
                else "-"
            )
            rwp = summary.get("rwp")
            rwp_value = float(rwp) if rwp is not None else None
            metadata = qualified_metadata(run.scan_metadata or {})
            axis_overrides = {}
            if mapped_settings is not None:
                from .post_analysis import reviewed_axis_overrides
                source_scan = {"run_id": run_id, "run_number": run.run_number, "metadata": metadata}
                axis_overrides = reviewed_axis_overrides(source_scan, mapped_settings)
            display_metadata = {**metadata, **axis_overrides}

            def metric_display(key: str, fallback_unit: str, *, digits: int = 3) -> str:
                metric = display_metadata.get(key)
                if not isinstance(metric, dict) or metric.get("value") is None:
                    return ""
                value = float(metric["value"])
                unit = str(metric.get("unit") or fallback_unit)
                return f"{value:.{digits}g} {unit}".strip()

            temperature_display = metric_display("temperature", "", digits=6)
            field_display = metric_display("magnetic_field", "", digits=4)
            wavelength_display = metric_display("wavelength", "", digits=5)
            temperature_metric = display_metadata.get("temperature")
            temperature_provenance = ""
            if isinstance(temperature_metric, dict):
                source = str(temperature_metric.get("source") or "").strip()
                source_unit = str(temperature_metric.get("source_unit") or "").strip()
                display_unit = str(temperature_metric.get("unit") or "").strip()
                if source:
                    unit_note = ""
                    if source_unit and display_unit and source_unit != display_unit:
                        unit_note = f"; recorded in {source_unit}, displayed in {display_unit}"
                    elif display_unit:
                        unit_note = f"; unit {display_unit}"
                    else:
                        unit_note = "; unit not reported"
                    temperature_provenance = f"Temperature source: {source}{unit_note}"
                if temperature_metric.get("statistic") == "time_weighted_step_hold":
                    temperature_provenance = condition_display(temperature_metric, "Acquisition temperature") + ". " + temperature_provenance
            conditions = [
                value
                for value in (
                    f"T {temperature_display}" if temperature_display else "",
                    f"Field {field_display}" if field_display else "",
                    f"lambda {wavelength_display}" if wavelength_display else "",
                    f"Bank {_powgen_bank_number(run)}" if _powgen_bank_number(run) else "",
                )
                if value
            ]
            sample_name = str(metadata.get("sample_name") or "").strip()
            sample_formula = str(metadata.get("sample_formula") or "").strip()
            sample_id = str(metadata.get("sample_id") or "").strip()
            row = {
                "run_id": run_id,
                "record_uid": record.uid if record is not None else "",
                "run_number": int(run.run_number),
                'experiment_number':getattr(run,'experiment_number',None),
                "bank": _powgen_bank_number(run),
                "scan_label": _powgen_scan_label(run),
                "rwp": rwp_value,
                "final_rwp": summary.get("final_rwp"),
                "result_status": str(summary.get("status") or ""),
                "rwp_display": f"{rwp_value:.2f}%" if rwp_value is not None else "-",
                "phases": projected_phases,
                "phase_summary": " + ".join(
                    f"{phase['label']} {phase['weight_percent']:.1f}%"
                    for phase in projected_phases[:3]
                ) or "No refined phase fractions",
                "hypothesis": str(summary.get("hypothesis") or ""),
                "elapsed_seconds": elapsed_value,
                "elapsed_display": elapsed_display,
                "analysis_mode": str(summary.get("analysis_mode") or "-").title(),
                "metadata": metadata,
                "axis_overrides": axis_overrides,
                "conditions_display": " | ".join(conditions) or "Metadata unavailable",
                "temperature_display": temperature_display or "-",
                "temperature_provenance": temperature_provenance,
                "field_display": field_display or "-",
                "wavelength_display": wavelength_display or "-",
                "run_title": str(metadata.get("run_title") or ""),
                "sample_display": " | ".join(
                    value
                    for value in (
                        f"ID {sample_id}" if sample_id else "",
                        sample_name,
                        sample_formula,
                    )
                    if value
                ),
                "warning_count": int(summary.get("warning_count") or 0),
                "error_count": int(summary.get("error_count") or 0),
                "lattice_parameters": lattice_display_rows(summary.get("lattice_parameters") or []),
                "observables": dict(summary.get("observables") or {}),
                "pattern_observation": dict(summary.get("pattern_observation") or {}),
                "pattern_path": (summary.get("pattern_observation") or {}).get("local_path"),
                "source_family": metadata.get("source_family") or (metadata.get("nomad_setup") or {}).get("source_family"),
                "instrument": getattr(controller.settings, "instrument", "PG3"),
                "ipts": getattr(controller.settings, "ipts", ""),
                "configuration_id": getattr(controller.settings, "configuration_dataset_id", ""),
                "candidate_library_id": getattr(controller.settings, "database_dataset_id", ""),
                "scientific_status": str(summary.get("scientific_status") or "not_assessed"),
                "scientific_warnings": list(summary.get("scientific_warnings") or []),
                "native_convergence": (dict(summary["native_convergence"])
                    if isinstance(summary.get("native_convergence"), dict) else {}),
            }
            sample_identity = experiment_sample_identity(row)
            row["sample_key"] = sample_identity["key"]
            row["sample_label"] = sample_identity["label"]
            scientific_rows.append(row)
        scientific_rows.sort(key=lambda item: (item.get('experiment_number') or 0,item["run_number"]), reverse=True)
        complete_experiment_space_groups(scientific_rows)
        for row in scientific_rows:
            for phase in row["phases"]:
                phase_name = str(phase.get("phase") or "Unknown")
                space_group = str(phase.get("space_group") or "-")
                phase["label"] = (
                    f"{phase_name} (SG {space_group})" if space_group != "-" else phase_name
                )
            row["phase_summary"] = " + ".join(
                f"{phase['label']} {phase['weight_percent']:.1f}%"
                for phase in row["phases"][:3]
            ) or "No refined phase fractions"
        state.powgen_all_scientific_rows = scientific_rows
        if refresh_dependents:
            self._refinement_maybe_refresh()
        sample_labels = {
            str(row["sample_key"]): str(row["sample_label"])
            for row in scientific_rows
        }
        state.powgen_sample_options = [
            {"title": sample_labels[key], "value": key}
            for key in sorted(sample_labels, key=lambda key: sample_labels[key].lower())
        ]
        valid_sample_keys = set(sample_labels)
        selected_samples = [
            str(value)
            for value in (state.powgen_selected_samples or [])
            if str(value) in valid_sample_keys
        ]
        state.powgen_selected_samples = selected_samples
        all_scientific_rows = scientific_rows
        if selected_samples:
            selected_sample_keys = set(selected_samples)
            scientific_rows = [
                row for row in all_scientific_rows
                if str(row.get("sample_key") or "unassigned") in selected_sample_keys
            ]
        diagnostics = experiment_fit_diagnostics(scientific_rows)
        for row in scientific_rows:
            diagnostic = diagnostics.get(str(row["run_id"]), {})
            row["quality_label"] = str(diagnostic.get("label") or "No Rwp reported")
            row["quality_color"] = str(diagnostic.get("color") or "#64748b")
            if row.get("scientific_status") == "needs_review":
                row["quality_label"] = "Needs scientific review"
                row["quality_color"] = "#b45309"

        state.powgen_scientific_rows = scientific_rows
        state.powgen_convergence_notice = experiment_convergence_notice(all_scientific_rows)
        ranked_phase_labels = experiment_phase_labels(scientific_rows)
        state.powgen_phase_options = [
            {"title": label, "value": label}
            for label in ranked_phase_labels
        ]
        selected_phase_labels = [
            str(label)
            for label in (state.powgen_selected_phase_labels or [])
            if str(label) in ranked_phase_labels
        ]
        if not selected_phase_labels:
            selected_phase_labels = ranked_phase_labels[:5]
        state.powgen_selected_phase_labels = selected_phase_labels
        state.powgen_x_axis_options = experiment_axis_options(scientific_rows)
        valid_axes = {str(option["value"]) for option in state.powgen_x_axis_options}
        if str(state.powgen_x_axis or "run_number") not in valid_axes:
            state.powgen_x_axis = "run_number"
        state.powgen_latest_phases = scientific_rows[0]["phases"] if scientific_rows else []
        state.powgen_latest_run_id = scientific_rows[0]["run_id"] if scientific_rows else "-"
        state.powgen_scan_options = [
            {
                "title": f"{row['scan_label']} · {row['rwp_display']} Rwp · {row['quality_label']}",
                "value": row["run_id"],
            }
            for row in scientific_rows
        ]
        selected_run_id = str(state.powgen_selected_run_id or "")
        selected = next((row for row in scientific_rows if row["run_id"] == selected_run_id), None)
        if selected is None and scientific_rows:
            selected = scientific_rows[0]
            selected_run_id = str(selected["run_id"])
        state.powgen_selected_run_id = selected_run_id if selected is not None else ""
        state.powgen_selected_scan = selected or {}
        state.powgen_selected_quality_label = str((selected or {}).get("quality_label") or "Collecting baseline")
        state.powgen_selected_quality_color = str((selected or {}).get("quality_color") or "#eef2ef")
        state.powgen_selected_phases = list(selected.get("phases") or []) if selected is not None else []
        state.powgen_selected_lattice = self._powgen_lattice_rows(selected or {})
        state.powgen_tracked_phase_count = len(
            {
                str(phase.get("label") or "Unknown")
                for row in scientific_rows
                for phase in (row.get("phases") or [])
                if isinstance(phase, dict)
            }
        )
        state.powgen_attention_count = sum(
            1
            for row in scientific_rows
            if row.get("quality_label") in {"Elevated Rwp", "Rwp outlier"}
            or int(row.get("warning_count") or 0) > 0
            or int(row.get("error_count") or 0) > 0
        )

        rwp_values = sorted(row["rwp"] for row in scientific_rows if row["rwp"] is not None)
        median_rwp = None
        if rwp_values:
            middle = len(rwp_values) // 2
            median_rwp = (
                rwp_values[middle]
                if len(rwp_values) % 2
                else (rwp_values[middle - 1] + rwp_values[middle]) / 2
            )
        state.powgen_dashboard_metrics = [
            {
                "label": "Completed scans",
                "value": str(len(controller.state.completed)),
                "detail": (
                    f"Showing {len(scientific_rows)} of {len(all_scientific_rows)} scientific summaries"
                    if selected_samples
                    else f"{len(scientific_rows)} with scientific summaries"
                ),
            },
            {
                "label": "Active analyses",
                "value": str(len(controller.state.submitted)),
                "detail": f"{len(controller.state.discovered)} awaiting submission",
            },
            {
                "label": "Median Rwp",
                "value": f"{median_rwp:.2f}%" if median_rwp is not None else "-",
                "detail": "Across summarized scans",
            },
            {
                "label": "Phases tracked",
                "value": str(state.powgen_tracked_phase_count),
                "detail": "Distinct refined phase labels",
            },
            {
                "label": "Needs review",
                "value": str(state.powgen_attention_count + len(controller.state.failed)),
                "detail": (
                    f"{len(controller.state.failed)} failed, {state.powgen_attention_count} trend/warning flags"
                    if controller.state.failed or state.powgen_attention_count
                    else "No current processing or trend flags"
                ),
            },
        ]
        watch_adapter = self._watch_adapter(controller)
        state.powgen_dashboard_notice = (
            f"Showing {len(scientific_rows)} of {len(all_scientific_rows)} completed scan summaries "
            f"from {controller.source_directory}. "
            f"Conditions are read from each matching {watch_adapter.instrument} {'SPICE acquisition and reviewed channel mapping' if watch_adapter.instrument=='HB2A' else 'NeXus file'}. Missing phase points mean that a phase "
            "was not reported for that scan, not a forced zero fraction."
            if scientific_rows
            else "Completed scans will populate this experiment view as their normalized Galaxy summaries become available."
        )
        if any(row.get("axis_overrides") for row in scientific_rows):
            state.powgen_dashboard_notice += " Explicit reviewed run mappings take precedence in the displayed conditions and axes. Original acquisition metadata is retained."
        self._interpretation_all_watch_scans = all_scientific_rows
        previous = getattr(self, '_transition_read_only_refresh', False)
        self._transition_read_only_refresh = not persist_tracking
        try:
            if load_patterns:
                self._update_powgen_dashboard_figures(scientific_rows)
            else:
                self._update_powgen_dashboard_figures(scientific_rows, load_patterns=False)
        finally:
            self._transition_read_only_refresh = previous

    def _update_powgen_dashboard_figures(self, rows: list[dict[str, Any]], *, load_patterns=True, refresh_tracking=True) -> None:
        controller = getattr(self, "_powgen_controller", None)
        pending = (
            [
                {
                    "run_id": run.run_id,
                    "run_number": run.run_number,
                    "metadata": qualified_metadata(run.scan_metadata),
                    "bank": run.bank,
                    "instrument": run.instrument,
                    "ipts": controller.settings.ipts,
                }
                for phase in (controller.state.discovered, controller.state.submitted)
                for run in phase.values()
            ]
            if controller is not None else []
        )
        clearing_watch = controller is None and str(
            getattr(self, "_post_analysis_scope", "")
        ).startswith("watch:")
        if load_patterns and (str(getattr(self.server.state, "workspace_view", "")) == "experiment" or clearing_watch):
            self._activate_watch_post_analysis(controller)
            if refresh_tracking:
                self._refresh_post_analysis(rows, pending=pending)
            else:
                self._refresh_post_analysis(rows, pending=pending, refresh_tracking=False)
        x_key = str(self.server.state.powgen_x_axis or "run_number")
        selected_labels = [str(label) for label in (self.server.state.powgen_selected_phase_labels or [])]
        if self._powgen_phase_widget is not None:
            self._powgen_phase_widget.update(
                experiment_phase_fraction_figure(
                    rows,
                    selected_labels=selected_labels,
                    x_key=x_key,
                )
            )
        if self._powgen_heatmap_widget is not None:
            self._powgen_heatmap_widget.update(experiment_phase_heatmap_figure(rows, x_key=x_key))
        if self._powgen_quality_widget is not None:
            self._powgen_quality_widget.update(experiment_fit_quality_figure(rows, x_key=x_key))

    @staticmethod
    def _powgen_lattice_rows(scan):
        rows = []
        for source in lattice_display_rows(scan.get("lattice_parameters") or []):
            row = dict(source)
            for key in ("a", "b", "c", "alpha", "beta", "gamma", "volume"):
                value, error = row.get(key), row.get(key + "_esd")
                row[key + "_display"] = (f"{value:.7g}" + (f" ± {error:.2g}" if error is not None else " (s.u. unavailable)")) if value is not None else "—"
            row["cell_display"] = "; ".join(
                f"{key}={row[key + '_display']} " + ("Å" if key in {"a", "b", "c"} else "Å³" if key == "volume" else "°")
                for key in ("a", "b", "c", "alpha", "beta", "gamma", "volume")
                if row.get(key) is not None
            ) or "Not reported"
            rows.append(row)
        return rows

    def download_powgen_lattice(self, **_):
        rows = []
        for scan in self.server.state.powgen_scientific_rows or []:
            for lattice in scan.get("lattice_parameters") or []:
                rows.append({"run_number": scan["run_number"], "bank": scan.get("bank"),
                    "sample": scan.get("sample_label"), "temperature": scan.get("temperature_display"),
                    "rwp": scan.get("rwp"), "scientific_status": scan.get("scientific_status"), **lattice})
        if not rows:
            return
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
        self.download_file("powgen_lattice_series.csv", "text/csv", output.getvalue().encode("utf-8"))

    def update_powgen_dashboard_axis(self, value: Any = None, **_: Any) -> None:
        """Redraw experiment trends against scan number or one NeXus condition."""

        selected = str(value or self.server.state.powgen_x_axis or "run_number")
        valid = {str(option["value"]) for option in (self.server.state.powgen_x_axis_options or [])}
        self.server.state.powgen_x_axis = selected if selected in valid else "run_number"
        if hasattr(self, "_post_analysis_scans"):
            settings = self._post_settings()
            # Main charts also support wavelength and proton charge. Those
            # do not yet have a registered post-analysis axis contract.
            # Preserve the independent selection instead of serializing an
            # invalid enum that breaks the next dashboard refresh/recovery.
            from .post_analysis import AXES
            if self.server.state.powgen_x_axis in AXES:
                settings.axis = self.server.state.powgen_x_axis
            self.server.state.post_analysis = settings.model_dump(mode="json")
        # A display-axis choice cannot change pattern membership or evidence.
        # Redraw derived quantities without reading/comparing the raw patterns.
        self._update_powgen_dashboard_figures(list(self.server.state.powgen_scientific_rows or []), refresh_tracking=False)
        self.server.state.flush()

    def update_powgen_phase_selection(self, values: Any = None, **_: Any) -> None:
        """Keep the line chart readable while retaining every phase in the selector."""

        if isinstance(values, (list, tuple)):
            requested = [str(value) for value in values]
        else:
            requested = [str(value) for value in (self.server.state.powgen_selected_phase_labels or [])]
        ordered_valid = [str(option["value"]) for option in (self.server.state.powgen_phase_options or [])]
        valid = set(ordered_valid)
        selected = [value for value in requested if value in valid]
        self.server.state.powgen_selected_phase_labels = selected or ordered_valid[:5]
        # This selector changes only the main phase chart, not the tracker or
        # the independently configured post-analysis views.
        self._update_powgen_dashboard_figures(list(self.server.state.powgen_scientific_rows or []), load_patterns=False)
        self.server.state.flush()

    def update_powgen_sample_selection(self, values: Any = None, **_: Any) -> None:
        """Filter the experiment dashboard without changing the monitored scans."""

        if isinstance(values, (list, tuple)):
            requested = [str(value) for value in values]
        else:
            requested = [str(value) for value in (self.server.state.powgen_selected_samples or [])]
        valid = {str(option["value"]) for option in (self.server.state.powgen_sample_options or [])}
        self.server.state.powgen_selected_samples = [value for value in requested if value in valid]
        self._sync_powgen_rows()
        self.server.state.flush()

    def select_powgen_scan(self, run_id: Any = None, **_: Any) -> None:
        """Keep the scan inspector synchronized with its experiment row."""

        selected_id = str(run_id or self.server.state.powgen_selected_run_id or "")
        selected = next(
            (row for row in self.server.state.powgen_scientific_rows or [] if row.get("run_id") == selected_id),
            None,
        )
        self.server.state.powgen_selected_run_id = selected_id if selected is not None else ""
        self.server.state.powgen_selected_scan = selected or {}
        self.server.state.powgen_selected_quality_label = str((selected or {}).get("quality_label") or "Collecting baseline")
        self.server.state.powgen_selected_quality_color = str((selected or {}).get("quality_color") or "#eef2ef")
        self.server.state.powgen_selected_phases = list(selected.get("phases") or []) if selected is not None else []
        self.server.state.powgen_selected_lattice = self._powgen_lattice_rows(selected or {})
        self.server.state.flush()

    def open_powgen_selected_run(self, **_: Any) -> None:
        """Open the selected experiment scan in the standard result workspace."""

        run_id = str(self.server.state.powgen_selected_run_id or "")
        controller = self._powgen_controller
        record = controller.records.get(run_id) if controller is not None else None
        if record is None:
            self.server.state.error_message = "The selected scan is not available in this monitor session."
            self.server.state.flush()
            return
        completed = controller.state.completed.get(run_id)
        if completed is not None and (
            record.status != RunStatus.OK or not record.output_dataset_ids
        ):
            try:
                record = self.service.refresh(record)
                controller.records[run_id] = record
            except Exception as exc:
                self.server.state.error_message = (
                    f"Could not recover the published result for {run_id}: {exc}"
                )
                self.server.state.flush()
                return
        if record.status != RunStatus.OK:
            self.server.state.error_message = (
                f"The published result for {run_id} is not ready in Galaxy "
                f"(current state: {record.status.value})."
            )
            self.server.state.flush()
            return
        self.records[record.uid] = record
        self._select_record(record)
        self._open_record_results(record)

    def request_open_powgen_selected_run(self, **_: Any) -> None:
        """Return the browser RPC before the result archive is downloaded."""
        if not hasattr(self, "_result_open_tasks"):
            self._result_open_tasks = set()
        task = asyncio.create_task(self.open_powgen_selected_run_async())
        self._result_open_tasks.add(task)
        task.add_done_callback(self._result_open_tasks.discard)

    async def open_powgen_selected_run_async(self, **_: Any) -> None:
        """Keep the UI responsive while a completed result is fetched from Galaxy."""
        state = self.server.state
        run_id = str(state.powgen_selected_run_id or '')
        controller = self._powgen_controller
        record = controller.records.get(run_id) if controller is not None else None
        if record is None:
            state.selected_result_load_error = 'This scan is not available in the current monitor.'
            state.flush()
            return
        if self._opening_run_uid == record.uid and state.selected_run_uid == record.uid:
            return
        service = self.service
        context = self._result_context
        self.records[record.uid] = record
        self._select_record(record)
        owner = self._result_open_owner = object()
        self._opening_run_uid = record.uid
        state.selected_run_loading = True
        state.selected_result_load_error = ''
        state.selected_result_load_message = f'Opening {record.name}: checking its published result…'
        state.workspace_view = 'experiment'
        state.setup_collapsed = True
        state.flush()
        expected = record
        identity = self._result_source_identity(record)
        def owns_selection():
            return self._result_open_current(owner, expected, service, identity, controller, run_id, context=context)
        preview_shown = False
        trace = None
        def load_progress(current):
            nonlocal trace
            trace = current
            if owns_selection():
                self._result_loading_progress(current)
        def preview_ready(preview):
            nonlocal preview_shown
            if owns_selection() and state.workspace_view == 'experiment':
                preview_shown = self._display_result_preview(expected, preview, service, identity, context)
                if preview_shown:
                    state.active_page = 'results'
                    state.workspace_view = 'results'
                    state.flush()
            return preview_shown and state.result_owner_uid == expected.uid and state.result_preview
        try:
            if record.status != RunStatus.OK or not record.output_dataset_ids:
                record = await asyncio.to_thread(service.refresh, record.model_copy(deep=True))
                if not owns_selection():
                    return
                record = self._merge_refreshed_result(record, self.records[record.uid])
                self.records[record.uid] = expected = record
                controller.records[run_id] = record
                identity = self._result_source_identity(record)
            if record.status != RunStatus.OK:
                raise RuntimeError(f'Galaxy reports {record.status.value}; the completed result is not available yet')
            if not owns_selection() or state.workspace_view != 'experiment':
                return
            self._select_record(record)
            self._reset_result_state()
            # Keep the completed-scan dashboard visible until collection has
            # finished. An empty result template otherwise falsely says that
            # fractions, fits and saved projects were never published.
            state.workspace_view = 'experiment'
            state.selected_result_load_message = f'Opening {record.name}: downloading fit plots and saved projects…'
            state.flush()
            async with self._shared_result_read(record, record.model_copy(deep=True), service,
                                                context=context, preview_ready=preview_ready,
                                                load_progress=load_progress) as loaded:
                if loaded is not None:
                    identity = self._completed_result_identity(expected, loaded, service, identity, context)
                if loaded is None or not owns_selection():
                    return
                loaded = self._cache_result_record(expected, loaded, service, identity, context)
                if loaded is None:
                    return
                self.records[loaded.uid] = expected = loaded
                identity = self._result_source_identity(loaded)
                self._sync_runs()
                if state.workspace_view != 'experiment' and not (
                        preview_shown and state.workspace_view in {'results', 'plots', 'files'}):
                    return
                self._select_record(loaded)
                if preview_shown and loaded.result_status != ResultStatus.READY:
                    self._result_preview_enrichment_failed(loaded.message)
                    return
                with trace.activate("display"), measure("view_prepare"):
                    self._load_results(loaded)
                if not owns_selection():
                    return
                if state.result_owner_uid == loaded.uid:
                    trace.mark("canonical_display_queued")
                loaded.result_load_profile = trace.profile()
                load_progress(trace)
                state.active_page = 'results'
                if not preview_shown:
                    state.workspace_view = 'results'
                state.flush()
                scroll = getattr(self, '_scroll_workspace_top', None)
                if callable(scroll):
                    scroll()
        except Exception as exc:
            if owns_selection():
                if preview_shown and state.result_preview:
                    self._result_preview_enrichment_failed(str(exc))
                elif state.workspace_view == 'experiment':
                    state.selected_result_load_error = f'Could not open {record.name}: {exc}'
        finally:
            self._finish_result_open(owner, record.uid)

    def _refresh_transition_tracking(self, scans, pending=()):
        """Keep boundary tracking authoritative; U-Net runs only on request."""
        super()._refresh_transition_tracking(scans, pending)
        self._optional_unet_sources = (list(scans), list(pending))
        if hasattr(self, "_unet_transition_engine"):
            self._optional_unet_view_changed()

    def show_powgen_dashboard(self, **_: Any) -> None:
        self.server.state.workspace_view = "experiment"
        self.server.state.setup_collapsed = True
        self._sync_powgen_rows()
        self.server.state.flush()

    def _watch_transition_view_changed(self, **_: Any) -> None:
        """Lazily hydrate a restored watch when its measured-history view opens."""
        state = self.server.state
        controller = getattr(self, '_powgen_controller', None)
        if (controller is None or state.workspace_view != 'experiment'
                or state.experiment_result_view != 'transitions'
                or getattr(state, 'workspace_clearing', False)
                or getattr(state, 'session_closing', False)):
            return
        service, context = self.service, self._result_context
        owner = (controller, service, context)
        completed = controller.state.completed
        receipts, missing = [], False
        for run_id, run in sorted(completed.items()):
            summary = run.scientific_summary or {}
            receipt = summary.get('pattern_observation') or {}
            receipts.append((run_id, run.galaxy_job_id, run.fingerprint,
                             receipt.get('sha256'), receipt.get('source_gpx_sha256')))
            if not summary:
                missing = True
            elif receipt.get('sha256'):
                stamp = controller._curve_cache_stamp(receipt)
                missing |= stamp is None or controller._curve_cache_stamps.get(
                    (run_id, str(run.galaxy_job_id or ''))) != stamp
        key = (tuple(map(id, owner)), tuple(receipts))
        self._activate_watch_post_analysis(controller)
        self._prepare_transition_scope(str(self._post_analysis_scope))
        post_scope = self._post_analysis_scope
        if not missing:
            self._watch_transition_hydration_key = None
            state.transition_hydration_loading = False
            state.transition_hydration_message = ''
            state.transition_hydration_error = ''
            # The tracker checks its content signature; a warm tab switch does
            # not re-read Galaxy or recompute unchanged pattern evidence.
            self._sync_powgen_rows(refresh_dependents=False, persist_tracking=False)
            return
        if getattr(self, '_watch_transition_hydration_key', None) == key:
            return
        self._watch_transition_hydration_key = key
        self._watch_transition_hydration_owner = owner  # Keep identities alive.
        state.transition_hydration_loading = True
        state.transition_hydration_message = f'Loading saved measured patterns for {len(completed)} completed scans. Existing refinements are reused.'
        state.transition_hydration_error = ''
        state.flush()

        async def hydrate():
            def current():
                return (controller is self._powgen_controller and service is self.service
                        and context is self._result_context
                        and self._post_analysis_scope == post_scope
                        and self._post_analysis_scope_owner is controller
                        and not getattr(state, 'workspace_clearing', False)
                        and not getattr(state, 'session_closing', False))
            warnings = []
            try:
                await self._refresh_powgen_jobs(controller, warnings, is_current=current,
                                                refresh_dependents=False, observations_only=True,
                                                persist_tracking=False)
                if current() and warnings:
                    state.transition_hydration_error = 'Saved measured patterns need attention. Use Refresh saved results to retry. ' + ' '.join(warnings)
                elif current():
                    self._watch_transition_hydration_key = None
            except Exception as exc:
                if current():
                    state.transition_hydration_error = 'Could not load saved measured patterns. Use Refresh saved results to retry: ' + _powgen_submission_error_summary(exc)
            finally:
                if getattr(self, '_watch_transition_hydration_owner', None) is owner:
                    state.transition_hydration_loading = False
                    state.transition_hydration_message = ''
                    state.flush()
                if getattr(self, '_watch_transition_hydration_task', None) is asyncio.current_task():
                    self._watch_transition_hydration_task = None
        self._watch_transition_hydration_task = asyncio.create_task(hydrate())

    def select_workspace_view(self, value: Any, **_: Any) -> None:
        """Restore the selected cached result or the stopped Live scope."""
        if value not in {item["value"] for item in self.server.state.workspace_options}:
            return
        if value != "monitor":
            self.server.state.setup_collapsed = True
        if value == "experiment":
            self.show_powgen_dashboard()
        else:
            self.server.state.workspace_view = value
            if value == "monitor":
                record = self.records.get(self.server.state.selected_run_uid)
                if record is not None:
                    self._sync_selected_run_status(record)
            elif value in {"results", "plots", "files"}:
                record = self.records.get(self.server.state.selected_run_uid)
                if record is not None:
                    # Completion may have arrived while Refinement or Battery
                    # owned the workspace. Refresh this selected run's header
                    # and verified cache on return, without another download.
                    cache_ready = ((record.analysis_status or record.status) == RunStatus.OK
                                   and record.result_status in {ResultStatus.READY, ResultStatus.STALE}
                                   and record.local_output_dir)
                    if not (cache_ready and self._rendered_result_current(record)):
                        self._select_record(record)
                        if cache_ready and self._opening_run_uid != record.uid:
                            self._load_results(record, local_only=True)
                            # The result may establish a different mode from
                            # the submitted configuration; honor this click
                            # only when the loaded result offers that panel.
                            if value in {item["value"] for item in self.server.state.workspace_options}:
                                self.server.state.workspace_view = value
            self.server.state.flush()

    @staticmethod
    def _powgen_dataset_label(items: Any, dataset_id: str, fallback: str) -> str:
        selected = next(
            (
                item
                for item in (items or [])
                if str(item.get("id") or "") == str(dataset_id or "")
            ),
            None,
        )
        return str((selected or {}).get("display_name") or (selected or {}).get("name") or fallback)

    def _live_adapter(self):
        return beamline_adapter(getattr(self.server.state, "live_beamline", None) or "PG3")

    def _watch_adapter(self, controller=None):
        """Prefer the displayed watch's beamline over the editable setup draft."""
        if controller is None:
            controller = getattr(self, "_powgen_controller", None)
        for owner in (getattr(controller, "settings", None), getattr(controller, "state", None)):
            instrument = getattr(owner, "instrument", None)
            if isinstance(instrument, str) and instrument in BEAMLINES:
                return beamline_adapter(instrument)
        return self._live_adapter()

    def _live_beamline_changed(self, **_: Any) -> None:
        state = self.server.state
        if state.powgen_monitoring:
            state.live_beamline = self._powgen_controller.settings.instrument
            state.notice = "Stop monitoring before changing the beamline."
            return
        adapter = self._live_adapter()
        previous_beamline = getattr(self, "_active_live_beamline", None)
        if previous_beamline == adapter.instrument:
            return
        displayed_watch = self._powgen_controller
        self._invalidate_powgen_resume()
        self._active_live_beamline = adapter.instrument
        if previous_beamline is not None:
            # An IPTS number from another facility must be chosen deliberately
            # for the new draft; it is not evidence of a matching experiment.
            state.powgen_ipts = ""
        acquisition_instrument = (displayed_watch.settings.instrument if displayed_watch is not None
                                  else adapter.instrument)
        if acquisition_instrument != 'PG3' and getattr(state,'experiment_result_view','') == 'webmon':
            state.experiment_result_view = 'results'
            if hasattr(self,'_webmon_stream'):self.webmon_pause_stream()
        if displayed_watch is None:
            self._init_scan_interpretation()
        state.live_beamline_label = adapter.name
        state.powgen_processing_options = [
            {'title':'All sample labels' if adapter.instrument=='HB2A' else 'All samples','value':'all'},
            {'title':'Only selected sample labels' if adapter.instrument=='HB2A' else 'Only selected sample IDs','value':'selected'}]
        state.live_instrument_mode = adapter.instrument_mode
        self._powgen_sample_request = object()
        if displayed_watch is None:
            self._powgen_controller_configuration = None
            self._powgen_settings_signature = None
            self._sync_powgen_rows()
        self._powgen_form_ipts = None
        self._powgen_ipts_changed()
        state.powgen_source_subfolder = adapter.default_folder
        state.powgen_source_options = [{"title": "Individual Bragg reductions" if adapter.instrument != "PG3" else "Current autoreduce folder", "value": adapter.default_folder}]
        state.powgen_source_directory = f"/{adapter.facility}/{adapter.instrument}/<IPTS>/{adapter.default_folder}"
        state.powgen_bank_scope = "selected" if adapter.instrument in {"NOM", "SNAP"} else "all"
        state.powgen_processing_banks = []
        state.nomad_physical_bank = None
        state.powgen_bank_options = [{"title": f"Histogram {n}", "value": n} for n in range(1,7 if adapter.instrument == "NOM" else 19)] if adapter.instrument in {"NOM", "SNAP"} else []
        state.powgen_wavelength = ""
        state.powgen_instrument_source_options = [
            *([{"title":"Use the official cycle profile automatically","value":"automatic"}] if adapter.automatic_profiles else []),
            {"title":"Upload a GSAS-II profile from this computer","value":"computer"},
            {"title":"Choose a GSAS-II profile from Galaxy History","value":"galaxy"}]
        state.powgen_instrument_source = "automatic" if adapter.automatic_profiles else "computer"
        for field in ("powgen_instrument_path", "powgen_instrument_dataset_id", "powgen_configuration_dataset_id", "powgen_database_dataset_id", "powgen_main_cif_path", "powgen_main_cif_dataset_id"):
            setattr(state, field, "")
        state.powgen_main_cif_source = "none"
        state.nomad_profile_acknowledged = False
        state.nomad_allow_exploratory = False
        state.nomad_quality_notices = []
        state.powgen_instrument_label = f"Automatic {adapter.name} cycle profile" if adapter.automatic_profiles else f"Matching {adapter.name} profile required"
        state.powgen_message = ("Select an IPTS, reduction folder/export variant, source histogram and reviewed matching profile. Configure the Live analysis here."
                                if adapter.instrument in {"NOM", "SNAP"} else 'Select an IPTS, experiment-scoped sample, normalization and matching CW profile.' if adapter.instrument == 'HB2A' else "Select an IPTS and configure Live here. The wavelength is auto-detected unless you choose an override.")
        state.hb2a_profile_acknowledged = False
        state.hb2a_temperature_channel = ''
        state.hb2a_condition_reviewed = False
        state.hb2a_collimator_override = ''
        state.hb2a_allow_stopped = False
        for quantity in ('magnetic_field','pressure'):
            setattr(state,f'hb2a_{quantity}_channel','')
            setattr(state,f'hb2a_{quantity}_reviewed',False)
        self._powgen_processing_changed()

    def _powgen_processing_changed(self, **_: Any) -> None:
        state = self.server.state
        self._clear_live_test_feedback()
        self._clear_shared_main_on_sample_change()
        self._sync_powgen_dashboard_provenance()
        state.powgen_preflight_ready = False
        state.powgen_preflight_status = "idle"
        state.powgen_preflight_details = []
        state.powgen_preflight_errors = []
        state.powgen_preflight_error_page = 1
        state.powgen_preflight_checked = "Not checked"
        state.powgen_metadata_resolution = []
        state.powgen_metadata_notices = []
        self._reset_powgen_identity_review()
        state.powgen_preflight_message = "Check experiment and inputs after changing the scan, sample, wavelength or bank selection."
        if not getattr(state, "powgen_monitoring", False):
            state.powgen_message = state.powgen_preflight_message
        state.flush()

    def _nomad_profile_context_changed(self, **_: Any) -> None:
        """A prior bank/profile acknowledgement cannot approve a new source."""
        state = self.server.state
        if getattr(state, 'live_beamline', '') not in {'NOM', 'SNAP'}:
            return
        keys = ('live_beamline', 'powgen_ipts', 'powgen_source_subfolder',
            'snap_product_family', 'nomad_physical_bank', 'nomad_profile_bank',
            'powgen_instrument_source', 'powgen_instrument_path', 'powgen_instrument_dataset_id')
        values = {key: getattr(state, key, None) for key in keys}
        try:
            values['powgen_ipts'] = self._normalize_powgen_ipts(values['powgen_ipts'])
        except (TypeError, ValueError):
            pass
        context = tuple(values[key] for key in keys)
        if context != getattr(self, '_nomad_profile_context', None):
            self._nomad_profile_context = context
            state.nomad_profile_acknowledged = False

    def _hb2a_normalization_changed(self, **_):
        if self._live_adapter().instrument != 'HB2A':
            return
        state=self.server.state
        self._powgen_sample_request=object()
        state.powgen_sample_loading=False
        state.powgen_sample_discovery_ipts=''
        state.powgen_discovered_sample_options=[]
        state.powgen_processing_sample_ids=[]
        state.powgen_run_options=[]
        state.powgen_excluded_runs=[]
        state.powgen_sample_message='Refresh sample labels for the selected normalization family.'

    def _snap_product_changed(self, **_: Any) -> None:
        state = self.server.state
        family = str(getattr(state, "snap_product_family", "") or "")
        if family == getattr(self, "_snap_selected_family", ""):
            return
        self._snap_selected_family = family
        self._reset_snap_conditions()
        self._powgen_sample_request = object()
        state.powgen_sample_discovery_ipts = ""
        state.powgen_discovered_sample_options = []
        state.powgen_processing_sample_ids = []
        state.powgen_run_options = []
        state.powgen_excluded_runs = []
        state.powgen_sample_message = "Refresh sample IDs for the selected SNAP export variant."
        self._powgen_processing_changed()

    def _reset_snap_conditions(self):
        state = self.server.state
        state.snap_condition_options = []
        state.snap_condition_scope_json = '{}'
        state.snap_temperature_channel = ''
        state.snap_temperature_reviewed = False
        state.snap_condition_window_reviewed = False

    def _snap_condition_context_changed(self, **_):
        state = self.server.state
        values = {key:getattr(state,key,None) for key in (
            'live_beamline','powgen_ipts','powgen_source_subfolder','snap_product_family',
            'powgen_processing_scope','powgen_processing_sample_ids')}
        try:
            values['powgen_ipts'] = self._normalize_powgen_ipts(values['powgen_ipts'])
        except (ValueError,TypeError):
            pass
        context = json.dumps(values,sort_keys=True)
        if context != getattr(self,'_snap_condition_context',None):
            self._snap_condition_context = context
            self._reset_snap_conditions()

    def _snap_condition_choice_changed(self, **_):
        state = self.server.state
        choice = (state.snap_temperature_channel,state.snap_temperature_unit)
        if choice != getattr(self,'_snap_condition_choice',None):
            self._snap_condition_choice = choice
            state.snap_temperature_reviewed = False

    def _powgen_processing_bank_ids(self) -> tuple[int, ...] | None:
        state = self.server.state
        if self._live_adapter().instrument == 'HB2A':
            return (1,)
        if self._live_adapter().instrument in {"NOM", "SNAP"}:
            bank = getattr(state, "nomad_physical_bank", None)
            allowed = range(1, 7) if self._live_adapter().instrument == "NOM" else [int(v["value"]) for v in (state.powgen_bank_options or [])]
            if isinstance(bank, bool) or bank not in allowed:
                raise ValueError("Choose exactly one source histogram for this watch")
            return (int(bank),)
        if str(getattr(state, "powgen_bank_scope", "all") or "all") == "all":
            return None
        banks = tuple(sorted({int(b) for b in (state.powgen_processing_banks or [])}))
        if not banks:
            raise ValueError("Choose at least one diffraction bank, or All banks")
        return banks

    def _powgen_ipts_changed(self, **_: Any) -> None:
        state = self.server.state
        try:
            ipts = self._normalize_powgen_ipts(state.powgen_ipts)
        except ValueError:
            ipts = str(state.powgen_ipts or "")
        if ipts == getattr(self, "_powgen_form_ipts", None):
            return
        self._invalidate_powgen_resume()
        self._powgen_form_ipts = ipts
        adapter = self._live_adapter()
        if adapter.instrument == "SNAP":
            self._snap_selected_family = ""
            state.snap_product_family = ""
            state.snap_product_family_options = []
        state.powgen_source_subfolder = adapter.default_folder
        state.powgen_source_directory = f"/{adapter.facility}/{adapter.instrument}/{ipts or '<IPTS>'}/{adapter.default_folder}"
        state.powgen_source_options = [{"title": "Individual Bragg reductions" if adapter.instrument != "PG3" else "Current autoreduce folder", "value": adapter.default_folder}]
        self._powgen_sample_request = object()  # Discard a previous IPTS's in-flight discovery.
        state.powgen_sample_loading = False
        state.powgen_sample_discovery_ipts = ""
        state.powgen_discovered_sample_options = []
        state.powgen_processing_sample_ids = []
        state.powgen_run_options = []
        state.powgen_metadata_resolution = []
        state.powgen_metadata_notices = []
        state.powgen_excluded_runs = []
        state.hb2a_temperature_channel = ''
        state.hb2a_condition_reviewed = False
        state.hb2a_channel_options = []
        state.hb2a_profile_acknowledged = False
        state.hb2a_collimator_override = ''
        state.hb2a_allow_stopped = False
        for quantity in ('magnetic_field','pressure'):
            setattr(state,f'hb2a_{quantity}_channel','')
            setattr(state,f'hb2a_{quantity}_reviewed',False)
        state.powgen_sample_message = "Leave the IPTS field or refresh sample IDs to discover samples."
        self._powgen_processing_changed()

    def _powgen_source_changed(self, **_: Any) -> None:
        state = self.server.state
        folder = str(getattr(state, "powgen_source_subfolder", "shared/autoreduce") or "shared/autoreduce")
        try:
            ipts = self._normalize_powgen_ipts(state.powgen_ipts)
        except ValueError:
            ipts = "<IPTS>"
        adapter = self._live_adapter()
        state.powgen_source_directory = f"/{adapter.facility}/{adapter.instrument}/{ipts}/{folder}"
        if folder == getattr(self, "_powgen_form_source", "shared/autoreduce"):
            return
        self._powgen_form_source = folder
        if self._live_adapter().instrument == "SNAP":
            self._snap_selected_family = ""
            state.snap_product_family = ""
            state.snap_product_family_options = []
        self._powgen_sample_request = object()
        state.powgen_sample_loading = False
        state.powgen_sample_discovery_ipts = ""
        state.powgen_discovered_sample_options = []
        state.powgen_processing_sample_ids = []
        state.powgen_run_options = []
        state.powgen_excluded_runs = []
        state.powgen_bank_options = [{"title": f"Histogram {n}", "value": n} for n in range(1,7 if self._live_adapter().instrument == "NOM" else 19)] if self._live_adapter().instrument in {"NOM", "SNAP"} else []
        state.powgen_processing_banks = []
        state.nomad_physical_bank = None
        state.powgen_sample_message = "Refresh sample IDs for this reduction folder."
        self._powgen_processing_changed()

    def _powgen_identity_review_key(self):
        """Bind display-only evidence to one service and full source, not a sample filter."""
        state = self.server.state
        if self._live_adapter().instrument != "PG3":
            return None
        try:
            ipts = self._normalize_powgen_ipts(getattr(state, "powgen_ipts", None))
        except ValueError:
            return None
        service = getattr(self, "service", None)
        return (id(service), getattr(service, "galaxy_url", None),
                getattr(service, "history_id", None), "PG3", ipts,
                str(getattr(state, "powgen_source_subfolder", "shared/autoreduce") or "shared/autoreduce"))

    def _reset_powgen_identity_review(self):
        state = self.server.state
        key = self._powgen_identity_review_key()
        if key is None or key != getattr(self, "_powgen_identity_review_context", None):
            self._powgen_identity_review_request = object()
            self._powgen_identity_review_source = []
            self._powgen_identity_review_context = None
            state.powgen_identity_review_rows = []
            state.powgen_identity_review_notices = []
        else:
            from .sample_identity_review import identity_review_rows
            state.powgen_identity_review_rows = identity_review_rows(self._powgen_identity_review_source)

    def _begin_powgen_identity_review(self, context):
        if context is None:
            return None
        token = self._powgen_identity_review_request = object()
        self._powgen_identity_review_source = []
        self._powgen_identity_review_context = context
        self.server.state.powgen_identity_review_rows = []
        self.server.state.powgen_identity_review_notices = []
        return token

    def _publish_powgen_identity_review(self, result, context, request):
        if request is not getattr(self, "_powgen_identity_review_request", None):
            return False
        if context is None or context != self._powgen_identity_review_key():
            self._reset_powgen_identity_review()
            return False
        from .sample_identity_review import identity_review_rows
        self._powgen_identity_review_context = context
        self._powgen_identity_review_source = deepcopy(result.get("metadata_resolution", []))
        self.server.state.powgen_identity_review_rows = identity_review_rows(self._powgen_identity_review_source)
        self.server.state.powgen_identity_review_notices = list(result.get("metadata_notices", []))
        return True

    async def _check_powgen_identity_review(self, ipts, signature, context, request):
        """Read the full identity inventory before any selected-run validation."""
        if context is None:
            return True
        folder = context[-1]
        args = (ipts, self._powgen_sample_index(ipts))
        if folder != "shared/autoreduce":
            args += (folder,)
        result = await asyncio.to_thread(discover_powgen_samples, *args)
        if signature != self._powgen_preflight_signature():
            if request is getattr(self, "_powgen_identity_review_request", None):
                self._reset_powgen_identity_review()
            return False
        return self._publish_powgen_identity_review(result, context, request)

    def _powgen_sample_index(self, ipts: str) -> PowgenSampleIndex:
        if not hasattr(self, "_powgen_sample_indexes"):
            self._powgen_sample_indexes = {}
        adapter = self._live_adapter()
        key = ipts if adapter.instrument == "PG3" else f"{adapter.instrument}:{ipts}"
        if key not in self._powgen_sample_indexes:
            self._powgen_sample_indexes[key] = adapter.sample_index(ipts)
        return self._powgen_sample_indexes[key]

    def _powgen_processing_ids(self) -> tuple[str, ...] | None:
        state = self.server.state
        scope = getattr(state, "powgen_processing_scope", "all") or "all"
        if scope == "all":
            return None
        if scope != "selected":
            raise ValueError("Choose All samples or Only selected sample IDs")
        selected = tuple(sorted({str(value).strip() for value in (state.powgen_processing_sample_ids or []) if str(value).strip()}))
        if not selected:
            raise ValueError("Select at least one sample ID, or choose All samples")
        return selected

    def _setup_folder_scope(self):
        state = self.server.state
        try:
            return (str(state.live_beamline), self._normalize_powgen_ipts(state.powgen_ipts))
        except ValueError:
            return None

    def _queue_setup_folder_listing(self, **_: Any) -> None:
        """List folders shortly after the IPTS stops changing in the setup guide."""
        state = self.server.state
        task = getattr(self, "_setup_folder_task", None)
        if task and not task.done():
            task.cancel()
        state.live_assistant_folder_note = ""
        if (not getattr(state, "live_assistant_open", False) or state.live_assistant_step != "experiment"
                or getattr(state, "powgen_monitoring", False)):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._setup_folder_task = loop.create_task(self.list_setup_folders(delay=1.0))

    async def list_setup_folders(self, delay: float = 0.0) -> None:
        await asyncio.sleep(delay)
        state = self.server.state
        scope = self._setup_folder_scope()
        if scope is None:
            return
        try:
            options = await asyncio.to_thread(list_source_folders, *scope)
        except (OSError, ValueError) as exc:
            if scope == self._setup_folder_scope():
                state.live_assistant_error = self._setup_folder_error = str(exc)
                state.flush()
            return
        if scope != self._setup_folder_scope():
            return
        beamline, ipts = scope
        if state.live_assistant_error and state.live_assistant_error == getattr(self, "_setup_folder_error", None):
            state.live_assistant_error = ""
        if options:
            state.powgen_source_options = options
            self._setup_folders_listed = scope
            listed = state.powgen_source_subfolder in {option["value"] for option in options}
            state.live_assistant_folder_note = f"{len(options)} reduction folder(s) listed for {ipts}. " + (
                "Check the one selected under Reduced-data folder." if listed else
                f"{state.powgen_source_subfolder} is not one of them; choose a folder under Reduced-data folder.")
        else:
            state.live_assistant_folder_note = f"No reduction folder was found in {ipts} yet."
        state.flush()

    def request_powgen_sample_refresh(self, current_ipts: Any = None, **_: Any) -> None:
        """Release the UI RPC while the bounded facility reader fills its cache.

        Awaiting the full inventory inside an event RPC serializes later file
        uploads on the same wslink client, even though the read is off-thread.
        Keep the async worker available for direct callers and tests.
        """
        if not hasattr(self, "_powgen_sample_tasks"):
            self._powgen_sample_tasks = set()
        task = asyncio.create_task(self.refresh_powgen_samples(current_ipts))
        self._powgen_sample_tasks.add(task)
        task.add_done_callback(self._powgen_sample_tasks.discard)

    async def refresh_powgen_samples(self, current_ipts: Any = None, **_: Any) -> dict[str, Any] | None:
        """Discover identities off-thread; stale IPTS responses never update the form."""
        state = self.server.state
        if state.powgen_monitoring:
            return
        # The action carries the visible input because its RPC can precede
        # Trame's debounced model update, especially just after reconnecting.
        if current_ipts is not None:
            state.powgen_ipts = str(current_ipts)
        # A blur/Refresh can arrive before the queued input-change callback.
        # Establish the current scope before assigning its discovery token so
        # that the delayed callback cannot invalidate this same request.
        self._powgen_ipts_changed()
        self._powgen_source_changed()
        if state.powgen_sample_loading:
            return
        token = object()
        self._powgen_sample_request = token
        identity_context = self._powgen_identity_review_key()
        if identity_context is not None:
            self._powgen_processing_changed()
        identity_request = self._begin_powgen_identity_review(identity_context)
        try:
            ipts = self._normalize_powgen_ipts(state.powgen_ipts)
            state.powgen_sample_loading = True
            state.powgen_sample_message = "Finding sample IDs and names from completed scans…"
            state.flush()
            folder = str(getattr(state, "powgen_source_subfolder", "shared/autoreduce") or "shared/autoreduce")
            args = (ipts, self._powgen_sample_index(ipts))
            if folder != "shared/autoreduce" or self._live_adapter().instrument != "PG3":
                args += (folder,)
            discovery = discover_powgen_samples if self._live_adapter().instrument == "PG3" else self._live_adapter().discover_samples
            loop=asyncio.get_running_loop()
            def publish_progress(done,total):
                def update():
                    if (self._powgen_sample_request is token and
                            (identity_context is None or identity_request is self._powgen_identity_review_request)):
                        state.powgen_sample_message=f"Reading sample identities: {done:,} of {total:,} completed scans…"
                        state.flush()
                try:
                    loop.call_soon_threadsafe(update)
                except RuntimeError:
                    pass  # A closed viewer must not break a read-only cache fill.
            kwargs = {'normalization': str(state.hb2a_normalization)} if self._live_adapter().instrument == 'HB2A' else {}
            if self._live_adapter().instrument in {'PG3', 'NOM'}:
                kwargs['progress'] = publish_progress
            if self._live_adapter().instrument == 'SNAP':
                kwargs['product_family'] = str(state.snap_product_family or '')
            result = await asyncio.to_thread(discovery, *args, **kwargs)
            if self._powgen_sample_request is not token:
                return
            if identity_context is not None and identity_request is not self._powgen_identity_review_request:
                return
            if identity_context is not None and identity_context != self._powgen_identity_review_key():
                self._reset_powgen_identity_review()
                return
            state.powgen_source_options = result.get("source_options") or getattr(state, "powgen_source_options", [])
            if self._live_adapter().instrument == "SNAP":
                state.snap_product_family_options = result.get("product_family_options", [])
                self._snap_selected_family = result.get("product_family", "")
                state.snap_product_family = self._snap_selected_family
            state.powgen_discovered_sample_options = result["options"]
            state.powgen_run_options = result.get("run_options", [])
            if self._live_adapter().instrument == 'HB2A':
                state.hb2a_channel_options = result.get('condition_channels', [])
                from .hb2a_temperature import HE3_AUTOMATIC_CHANNEL
                if not state.hb2a_temperature_channel and HE3_AUTOMATIC_CHANNEL in state.hb2a_channel_options:
                    state.hb2a_temperature_channel=HE3_AUTOMATIC_CHANNEL
                    state.hb2a_temperature_unit='K'
                    state.hb2a_condition_reviewed=False
            state.powgen_metadata_resolution = result.get('metadata_resolution', [])
            state.powgen_metadata_notices = result.get('metadata_notices', [])
            self._publish_powgen_identity_review(result, identity_context, identity_request)
            state.powgen_sample_discovery_ipts = ipts
            from .powgen_samples import sample_identity_summary
            state.powgen_sample_message = (
                (f"Found {len(result['options'])} experiment-scoped sample labels across {result['scan_count']} reduced acquisitions. "
                    if self._live_adapter().instrument=='HB2A' else f"Found {len(result['options'])} sample IDs across {result['scan_count']} completed scans. ")
                + sample_identity_summary(result)
                + (" Sample list uses catalog metadata; selected runs are verified from source files before analysis."
                   if result.get("catalog_preview_count") else "")
            )
            if (self._live_adapter().instrument == "SNAP"
                    and len(result.get("product_family_options", [])) > 1
                    and not result.get("product_family")):
                state.powgen_sample_message = (
                    f"Found {len(result['product_family_options'])} SNAP export variants. "
                    "Choose a SNAP grouping / export variant below, then refresh sample IDs. "
                    "Scan and sample counts appear after this choice; variants are not combined."
                )
            if result.get('source_unavailable'):
                state.powgen_sample_message=result.get('source_message') or 'The selected reduction folder is unavailable. Choose one of the available reduction families, then refresh sample IDs.'
            return result
        except Exception as exc:
            if (self._powgen_sample_request is token and
                    (identity_context is None or identity_request is self._powgen_identity_review_request)):
                state.powgen_sample_message = (str(exc) if isinstance(exc, ExperimentNotFound) else
                    f"Sample discovery failed: {exc}. You can still check All samples; unresolved identities block Live submission.")
                state.powgen_discovered_sample_options = []
        finally:
            if self._powgen_sample_request is token:
                state.powgen_sample_loading = False
                state.flush()

    def _powgen_preflight_signature(self) -> str:
        fields = ("powgen_ipts", "powgen_source_subfolder", "powgen_configuration_dataset_id",
                  "powgen_backfill_mode", "powgen_processing_scope", "powgen_processing_sample_ids",
                  "powgen_bank_scope", "powgen_processing_banks", "powgen_wavelength",
                  "powgen_instrument_source", "powgen_instrument_path", "powgen_instrument_dataset_id",
                  "powgen_main_cif_source", "powgen_main_cif_path", "powgen_main_cif_dataset_id",
                  "powgen_database_dataset_id")
        fields += ("powgen_excluded_runs", "powgen_include_background", "powgen_include_ramps")
        fields += ("live_beamline", "nomad_physical_bank", "nomad_profile_bank", "nomad_profile_acknowledged", "nomad_allow_exploratory", "snap_product_family")
        fields += ('snap_temperature_channel','snap_temperature_unit','snap_temperature_reviewed')
        fields += ('snap_condition_window_reviewed',)
        fields += ('hb2a_normalization','hb2a_profile_acknowledged','hb2a_temperature_channel','hb2a_temperature_unit','hb2a_condition_reviewed','hb2a_collimator_override','hb2a_allow_stopped')
        fields += ('hb2a_magnetic_field_channel','hb2a_magnetic_field_unit','hb2a_magnetic_field_reviewed','hb2a_pressure_channel','hb2a_pressure_unit','hb2a_pressure_reviewed')
        state = self.server.state
        values = {key: getattr(state, key, None) for key in fields}
        for name in ("live_configuration_source", "live_database_source", "live_library_archive_source", "live_database_archive_path"):
            values[name] = getattr(state, name, None)
        if getattr(state, "live_configuration_source", None) == "inline":
            values.pop("powgen_configuration_dataset_id", None)
            values.update({"live_" + field: getattr(state, "live_" + field, None) for field in CONFIG_FORM_FIELDS})
        # A changed local upload at the same path also invalidates the check.
        for field in ("powgen_instrument_path", "powgen_main_cif_path", "live_database_archive_path"):
            try:
                path = Path(str(getattr(state, field, None) or ""))
                stat = path.stat() if path.is_file() else None
                values[field + "_signature"] = [stat.st_size, stat.st_mtime_ns] if stat else None
            except OSError:
                values[field + "_signature"] = None
        return json.dumps(values, sort_keys=True)

    async def check_powgen_experiment(self, **_: Any) -> bool:
        if getattr(self, "_powgen_check_running", False):
            return False
        self._powgen_check_running = True
        try:
            return await self._check_powgen_experiment()
        finally:
            self._powgen_check_running = False

    async def _check_powgen_experiment(self) -> bool:
        """Validate a live-monitor setup without writing to the IPTS or submitting jobs."""

        state = self.server.state
        signature = self._powgen_preflight_signature()
        identity_context = self._powgen_identity_review_key()
        self._reset_powgen_identity_review()
        identity_request = self._begin_powgen_identity_review(identity_context)
        state.powgen_preflight_status = "checking"
        state.powgen_preflight_ready = False
        state.powgen_preflight_checked = "Checking now"
        state.powgen_preflight_message = f"Checking the read-only {self._live_adapter().name} source and instrument profile..."
        state.powgen_preflight_details = []
        state.powgen_preflight_errors = []
        state.powgen_preflight_error_page = 1
        state.powgen_profile_error = ""
        state.flush()
        try:
            ipts = self._normalize_powgen_ipts(state.powgen_ipts)
            if not await self._check_powgen_identity_review(ipts, signature, identity_context, identity_request):
                if signature == self._powgen_preflight_signature() and identity_context == self._powgen_identity_review_key():
                    state.powgen_preflight_status = "idle"
                    state.powgen_preflight_message = "Sample identities were refreshed during this check. Check the current inputs again."
                    state.flush()
                return False
            configuration_id = str(state.powgen_configuration_dataset_id or "").strip()
            configuration = await asyncio.to_thread(self._live_configuration)
            source = getattr(state, "live_configuration_source", None) or "history"
            if source == "history":
                self._set_powgen_configuration_preview(configuration_id, configuration)
            else:
                state.powgen_configuration_error = ""
                state.powgen_configuration_title = "Live analysis settings"
                state.powgen_configuration_summary = self._configuration_summary_rows(configuration)
                contract = configuration.portable_contract()
                contract.pop("created_utc", None)
                state.powgen_configuration_yaml = yaml.safe_dump(contract, sort_keys=False)
            library = ({"dataset_id": None, "path": None, "label": "Per-sample model assignments"}
                       if configuration.sample_models else self._live_library_selection())

            backfill_mode = str(state.powgen_backfill_mode or "latest_5")
            if backfill_mode not in _POWGEN_BACKFILL_LIMITS:
                raise ValueError("Choose how many existing scans should be processed")

            instrument_source = str(state.powgen_instrument_source or "automatic")
            instrument_profile_name: str | None = None
            if instrument_source == "computer":
                instrument_path = Path(str(state.powgen_instrument_path or ""))
                if not instrument_path.is_file():
                    raise ValueError("Choose a GSAS-II instrument profile from this computer")
                if instrument_path.suffix.lower() not in {".instprm", ".prm", ".inst", ".ins"}:
                    raise ValueError(
                        "The instrument profile must use .instprm, .prm, .inst, or .ins; NOMAD requires .instprm"
                    )
                instrument_profile_name = instrument_path.name
            elif instrument_source == "galaxy":
                instrument_id = str(state.powgen_instrument_dataset_id or "").strip()
                if not instrument_id:
                    raise ValueError("Choose a GSAS-II instrument profile from Galaxy History")
                instrument_profile_name = self._powgen_dataset_label(
                    state.history_instrument_datasets,
                    instrument_id,
                    "Selected Galaxy instrument profile",
                ).split(" · ", 1)[0]
            elif instrument_source != "automatic":
                raise ValueError(f"Unsupported instrument-profile source: {instrument_source}")

            main_source = "none" if configuration.sample_models else str(state.powgen_main_cif_source or "none")
            if main_source == "computer":
                main_path = Path(str(state.powgen_main_cif_path or ""))
                if not main_path.is_file() or main_path.suffix.lower() != ".cif":
                    raise ValueError("Choose a valid .cif main-phase file from this computer")
                main_label = main_path.name
            elif main_source == "galaxy":
                main_id = str(state.powgen_main_cif_dataset_id or "").strip()
                if not main_id:
                    raise ValueError("Choose a main-phase CIF from Galaxy History")
                main_label = self._powgen_dataset_label(
                    state.history_cif_datasets,
                    main_id,
                    "Selected Galaxy CIF",
                )
            else:
                main_label = "Not supplied"

            preflight_arguments = dict(
                selected_sample_ids=self._powgen_processing_ids(),
                sample_index=self._powgen_sample_index(ipts),
                selected_banks=self._powgen_processing_bank_ids(),
                excluded_run_numbers=self._live_excluded_numbers(getattr(state,"powgen_excluded_runs",[])),
                include_background_runs=bool(getattr(state, "powgen_include_background", False)),
                include_ramp_runs=bool(getattr(state, "powgen_include_ramps", False)),
                initial_backfill_limit=_POWGEN_BACKFILL_LIMITS[backfill_mode],
                subfolder=str(getattr(state, "powgen_source_subfolder", "shared/autoreduce") or "shared/autoreduce"),
            )
            if self._live_adapter().instrument in {'NOM', 'SNAP', 'HB2A'}:
                if instrument_source == "automatic" and self._live_adapter().instrument != 'HB2A':
                    raise ValueError(f"Supply a matching {self._live_adapter().name} profile; automatic mappings are not yet validated")
                profile_path = str(state.powgen_instrument_path or "") if instrument_source != 'automatic' else None
                if instrument_source == "galaxy":
                    profile_text = await asyncio.to_thread(self.service.load_text_document, instrument_id)
                    if not hasattr(self, "_nomad_profile_directory"):
                        self._nomad_profile_directory = tempfile.TemporaryDirectory(prefix="radar-nomad-profile-")
                    materialized = Path(self._nomad_profile_directory.name) / "selected.instprm"
                    materialized.write_text(profile_text, encoding="utf-8")
                    profile_path = str(materialized)
                if self._live_adapter().instrument in {'NOM', 'SNAP'}:
                    preflight_arguments.update(profile_path=profile_path,
                        profile_bank=int(state.nomad_profile_bank or 0),
                        profile_acknowledged=bool(state.nomad_profile_acknowledged),
                        allow_exploratory=bool(state.nomad_allow_exploratory))
                else:
                    preflight_arguments.update(profile_path=profile_path,
                        profile_acknowledged=bool(state.hb2a_profile_acknowledged),
                        collimator_override=str(state.hb2a_collimator_override or ''),
                        allow_stopped=bool(state.hb2a_allow_stopped),
                        normalization=str(state.hb2a_normalization),
                        condition_bindings=self._hb2a_condition_bindings(),
                        excluded_acquisitions=tuple(state.powgen_excluded_runs or []))
                if self._live_adapter().instrument == "SNAP":
                    preflight_arguments["product_family"] = str(getattr(state, "snap_product_family", "") or "")
                    preflight_arguments['condition_bindings'] = self._snap_condition_bindings()
                if self._live_adapter().instrument == 'NOM':
                    preflight_arguments['native_limits'] = configuration.limits
                result = await asyncio.to_thread(self._live_adapter().preflight, ipts, **preflight_arguments)
            else:
                result = await asyncio.to_thread(preflight_powgen_experiment, ipts,
                    requested_wavelength=str(state.powgen_wavelength or ""),
                    instrument_profile_name=instrument_profile_name, **preflight_arguments)
            if (signature != self._powgen_preflight_signature() or identity_context != self._powgen_identity_review_key()
                    or (identity_context is not None and identity_request is not self._powgen_identity_review_request)):
                state.powgen_preflight_ready = False
                state.powgen_preflight_status = "idle"
                state.powgen_preflight_message = "Inputs changed during the experiment check. Check the current selection again."
                state.flush()
                return False
            from .sample_models import check_model_selection
            if result.get("scan_count"):
                model_scope = check_model_selection(configuration,
                    instrument=self._live_adapter().instrument, ipts=ipts,
                    selected_sample_ids=self._powgen_processing_ids(),
                    galaxy_url=self.service.galaxy_url, history_id=self.service.history_id,
                    cohort_metadata=result.get("metadata_resolution", []))
            else:
                # An empty readable experiment can still be configured. There
                # is no acquisition whose identity can be checked yet, and it
                # must not become ready or obscure the original no-data notice.
                model_scope = "No completed reductions; sample model scope will be checked before submission"
                result = {**result, "ready": False,
                          "message": result.get("message") or "No completed reductions match the selection."}
            state.nomad_quality_notices = result.get("quality_notices", []) if self._live_adapter().instrument != "PG3" else []
            state.powgen_metadata_resolution = result.get('metadata_resolution', [])
            state.powgen_metadata_notices = result.get('metadata_notices', [])
            if identity_context is not None:
                from .sample_identity_review import identity_review_rows
                state.powgen_identity_review_rows = identity_review_rows(
                    self._powgen_identity_review_source, result.get('metadata_resolution', []), checked=True)
            if self._live_adapter().instrument == 'SNAP':
                state.snap_condition_options = result.get('condition_options', [])
                scope = json.dumps(result.get('condition_scope', {}),sort_keys=True)
                if state.snap_condition_scope_json != scope:
                    state.snap_temperature_reviewed = False
                    state.snap_condition_window_reviewed = False
                state.snap_condition_scope_json = scope
            details = {b["bank"]: b for b in result.get("bank_details", [])}
            state.powgen_bank_options = [{"title": (f"Bank {b} · {details[b]['angle']:.1f}° · d ≈ {details[b]['approx_d_min']:.2f}-{details[b]['approx_d_max']:.2f} Å" if b in details else f"Bank {b}") + (" · invalid records in checked selection" if details.get(b,{}).get('quality_errors') else ""), "value": b} for b in result.get("available_banks", [])]
            state.powgen_ipts = ipts
            state.powgen_source_directory = str(result.get("source_directory") or "")
            state.powgen_profile_error = str(result.get("profile_error") or "")
            state.powgen_preflight_errors = list(result.get("preflight_errors") or [])
            state.powgen_preflight_error_page = 1
            state.powgen_instrument_label = str(
                result.get("profile_filename")
                or instrument_profile_name
                or "Automatic POWGEN cycle profile"
            )
            detected = str(result.get("detected_wavelength") or "")

            configuration_label = (
                self._powgen_dataset_label(state.history_configuration_datasets, configuration_id, "Selected Galaxy configuration")
                if source == "history" else "Live settings (saved automatically when starting)"
            )
            database_label = library["label"]
            state.powgen_configuration_label = configuration_label
            state.powgen_database_label = database_label
            backfill_label = next(
                (
                    str(option["title"])
                    for option in state.powgen_backfill_options
                    if option["value"] == backfill_mode
                ),
                backfill_mode,
            )
            scan_range = (
                f"{result.get('first_run')} to {result.get('latest_run')}"
                if result.get("scan_count")
                else "No completed scans"
            )
            available_scan_count = int(result.get("scan_count") or 0)
            backfill_limit = _POWGEN_BACKFILL_LIMITS[backfill_mode]
            selected_scan_count = (
                available_scan_count
                if backfill_limit is None
                else min(available_scan_count, backfill_limit)
            )
            turnaround = (
                "No existing scans; each new scan will be processed when it appears."
                if selected_scan_count == 0
                else (
                    f"{selected_scan_count} scan(s), up to five active analyses. "
                    "Results appear as jobs finish; Galaxy queue and file staging add to analysis time."
                )
            )
            state.powgen_preflight_details = [
                {"label": "Read-only source", "value": state.powgen_source_directory},
                {"label": "Samples to process", "value": ", ".join(self._powgen_processing_ids() or ()) or "All samples"},
                {"label": "Sample model scope", "value": model_scope},
                {"label": "Run review", "value": run_review_summary(result)},
                {"label": "Bank analyses", "value": f"{result.get('analysis_count', 0)}; selected source banks {list(preflight_arguments['selected_banks']) if preflight_arguments['selected_banks'] is not None else result.get('available_banks', [])}; each bank is analyzed separately"},
                {
                    "label": "Available reductions",
                    "value": f"{result.get('scan_count', 0)} ({scan_range})",
                },
                {
                    "label": "Latest scan",
                    "value": str(result.get("latest_file") or "Not available"),
                },
                {
                    "label": "Latest acquisition",
                    "value": _format_eastern_time(result.get("latest_start_time")),
                },
                {
                    "label": "Latest sample",
                    "value": str(result.get("sample_display") or "Not reported"),
                },
                {
                    "label": "Latest temperature",
                    "value": str(result.get("temperature_display") or "Not reported"),
                },
                {
                    "label": "Wavelength",
                    "value": (
                        ("Broadband neutron TOF; no monochromatic wavelength selection" if self._live_adapter().instrument in {"NOM", "SNAP"} else f"{result.get('selected_wavelength')} A - {result.get('wavelength_source')}")
                    ),
                },
                {
                    "label": "Instrument profile",
                    "value": (
                        f"{result.get('profile_filename')} - {result.get('profile_source')}"
                        if result.get("profile_filename")
                        else str(result.get("profile_error") or "Unavailable")
                    ),
                },
                {"label": "Initial processing", "value": backfill_label},
                {
                    "label": "Expected turnaround",
                    "value": turnaround,
                },
                {
                    "label": "RADAR-PD configuration",
                    "value": f"{configuration_label} ({configuration.mode.value.title()})",
                },
                {"label": "Candidate library", "value": database_label},
                {"label": "Known/main phase", "value": main_label},
                {"label": "Application", "value": str(state.application_version)},
            ]
            allowed_banks = list(result.get("available_banks") or [])
            selected_banks = self._powgen_processing_bank_ids()
            allowed_banks = [int(bank) for bank in allowed_banks if selected_banks is None or int(bank) in selected_banks]
            state.live_test_bank_options = [{"title": f"Bank {bank}", "value": bank} for bank in sorted(set(allowed_banks))]
            if getattr(state, "live_test_bank", None) not in allowed_banks:
                state.live_test_bank = allowed_banks[0] if allowed_banks else None
            self._live_checked_configuration = configuration.model_copy(deep=True)
            state.powgen_preflight_ready = bool(result.get("ready"))
            state.powgen_preflight_status = "ready" if state.powgen_preflight_ready else "warning"
            state.powgen_preflight_message = str(result.get("message") or "Experiment check completed.")
            state.powgen_message = (
                "Inputs verified. Start monitoring when ready."
                if state.powgen_preflight_ready
                else state.powgen_preflight_message
            )
            state.error_message = "" if state.powgen_preflight_ready else state.powgen_preflight_message
        except Exception as exc:
            if (signature != self._powgen_preflight_signature() or identity_context != self._powgen_identity_review_key()
                    or (identity_context is not None and identity_request is not self._powgen_identity_review_request)):
                return False
            state.powgen_preflight_status = "error"
            state.powgen_preflight_ready = False
            state.powgen_preflight_message = _powgen_submission_error_summary(exc)
            state.error_message = state.powgen_preflight_message
        state.powgen_preflight_checked = _format_eastern_time(datetime.now(timezone.utc))
        state.flush()
        return bool(state.powgen_preflight_ready)

    async def start_powgen_monitoring(self, **_: Any) -> None:
        """Start one session-scoped read-only POWGEN monitor."""

        state = self.server.state
        if state.powgen_monitoring or getattr(state, "live_launch_busy", False) or getattr(state, "live_restore_busy", False):
            return
        if self._powgen_controller is not None:
            if getattr(self._powgen_controller, "restore_requires_explicit_inspection", False):
                state.error_message = "This saved watch remains read-only. Use Restore a saved Live watch to inspect its restrictions before resuming."
            else:
                state.error_message = "Use Resume existing watch to continue the saved settings, or Clear workspace before starting a separate watch."
            state.flush()
            return
        launch_service = self.service
        owns_view, check, finish = self._begin_live_launch()
        state.live_launch_busy = True
        state.live_test_message = ""
        state.powgen_message = "Preparing the Live analysis and checking the selected inputs..."
        state.flush()
        try:
            prepared = await self._prepare_live_settings()
            if prepared is None:
                return
            check()
            settings, configuration = prepared
            checked = self._powgen_preflight_signature()
            ipts = settings.ipts
            database_id = settings.database_dataset_id
            adapter = self._live_adapter()
            signature = (adapter.instrument, json.dumps(asdict(settings), sort_keys=True))
            controller = self._powgen_controller
            if self._powgen_controller is None or self._powgen_settings_signature != signature:
                state.powgen_retry_requested=False;state.powgen_retry_busy=False
                controller_class = PowgenWatchController if adapter.instrument == "PG3" else adapter.controller
                controller = controller_class(launch_service, settings, sample_index=self._powgen_sample_index(ipts))
                state.powgen_message = "Inputs saved. Checking for a previous watch with the same settings..."
                state.flush()
                try:
                    restored = await asyncio.to_thread(controller.restore_latest_state)
                except Exception:
                    check(checked)
                    checkpoint_id = getattr(controller, "restore_checkpoint_dataset_id", "")
                    if (checkpoint_id and getattr(controller, "restore_requires_explicit_inspection", False)
                            and getattr(controller, "restore_resume_blocked_reasons", ())
                            and getattr(controller, "state_dataset_ids", ()) == [checkpoint_id]):
                        # Only an adopted, validated checkpoint can remain visible
                        # after restore refuses it. Unparsed checkpoints stay errors.
                        self._powgen_controller = controller
                        self._powgen_settings_signature = signature
                        self._powgen_controller_configuration = None
                        state.powgen_next_check = "Stopped"
                        state.live_restored_checkpoint_id = checkpoint_id
                        state.live_restore_resume_blocked = True
                        state.live_restore_message = "This matching checkpoint remains read-only. Use Restore a saved Live watch to inspect its restrictions before resuming."
                        self._sync_powgen_rows(refresh_dependents=False, load_patterns=False, persist_tracking=False)
                    raise
                check(checked)
                if restored and controller.state.post_analysis:
                    self._set_post_settings(
                        PostAnalysisSettings.model_validate(controller.state.post_analysis)
                    )
                else:
                    self._set_post_settings(configuration.post_analysis)
                    controller.state.post_analysis = configuration.post_analysis.model_dump(mode="json")
                if not (restored and controller.state.scan_interpretation):
                    controller.state.scan_interpretation = configuration.scan_interpretation.model_dump(mode="json")
                self._powgen_controller = controller
                self._powgen_settings_signature = signature

            else:
                restored = False

            check(checked)
            self._powgen_controller_configuration = (self._powgen_controller, configuration.model_copy(deep=True))
            state.powgen_ipts = ipts
            state.powgen_source_directory = self._powgen_controller.source_directory
            state.workflow_mode = "powgen"
            state.powgen_monitoring = True
            state.workspace_view = "experiment"
            state.powgen_next_check = "Now"
            recovery_note = " Previous Galaxy watch state was restored." if restored else ""
            state.powgen_message = (
                f"Processing the selected initial scan range in {state.powgen_source_directory}, then monitoring for new scans. "
                f"Instrument profile: {state.powgen_instrument_label}. "
                f"Candidate library: {'custom Galaxy archive' if database_id else 'built-in catalog'}. "
                f"The IPTS remains read-only.{recovery_note}"
            )
            state.error_message = ""
            self._sync_powgen_rows()
            self._sync_workspace_options(configuration.mode)
            state.flush()
            self._powgen_wake_event.clear()
            task = asyncio.create_task(
                self._powgen_monitor_loop(),
                name=f"radar-powgen-watch-{ipts.lower()}",
            )
            self._powgen_monitor_task = task
            self.webmon_attach_monitor()
        except _StagingCancelled:
            pass
        except Exception as exc:
            try:
                check()
            except _StagingCancelled:
                return
            state.powgen_monitoring = False
            state.powgen_message = f"{self._live_adapter().name} monitor could not start: {exc}"
            state.error_message = str(exc)
            state.flush()
        finally:
            finish()

    def _invalidate_powgen_resume(self) -> None:
        """Release a read-only resume lease before clearing or ending the view."""
        self._live_staging_owner = None
        self._live_launch_owner = None
        if getattr(self, "_powgen_resume_owner", None) is not None:
            self._powgen_resume_owner = None
            self.server.state.live_launch_busy = False

    async def resume_existing_powgen_monitoring(self, **_: Any) -> None:
        """Resume only the already approved controller, without rebuilding a form."""
        state = self.server.state
        controller = self._powgen_controller
        if (state.powgen_monitoring or state.live_launch_busy or getattr(state, "live_restore_busy", False)
                or getattr(self, "_powgen_resume_owner", None) is not None
                or state.workspace_clearing or state.session_closing):
            return
        owner = object()
        service, session_context = self.service, self._result_context
        selection = (service.history_id, state.live_beamline, state.powgen_ipts,
                     self._powgen_preflight_signature(), LibraryDraft(state, "live").signature())
        self._powgen_resume_owner = owner

        def owns_view() -> bool:
            return (self._powgen_resume_owner is owner and session_context is self._result_context
                    and service is self.service and controller is self._powgen_controller
                    and not state.workspace_clearing and not state.session_closing)

        def current() -> bool:
            return owns_view() and selection == (
                service.history_id, state.live_beamline, state.powgen_ipts,
                self._powgen_preflight_signature(), LibraryDraft(state, "live").signature())

        try:
            if controller is None:
                raise ValueError("There is no existing watch to resume. Resolve the library review before starting a new watch.")
            blocked = getattr(controller, "restore_resume_blocked_reasons", ())
            if blocked:
                raise ValueError("This saved watch is read-only and cannot resume: " + "; ".join(blocked))
            if service.history_id != controller.settings.history_id:
                raise ValueError("Return to the existing watch's History before resuming its previous settings.")
            task = self._powgen_monitor_task
            if task is not None and not task.done():
                raise ValueError("The existing watch is still saving its stopped state. Wait for that save before resuming.")
            state.live_launch_busy = True
            state.live_test_message = ""
            state.powgen_message = "Preparing to resume the existing watch; checking its saved configuration. Monitoring remains stopped…"
            state.flush()
            saved = getattr(self, "_powgen_controller_configuration", None)
            configuration = (saved[1] if saved and saved[0] is controller else
                await asyncio.to_thread(service.load_configuration_dataset, controller.settings.configuration_dataset_id))
            if not current():
                if owns_view():
                    state.error_message = "The Live context changed while the saved configuration was read. The existing watch was not resumed."
                return
            if not await self._checkpoint_live_continuation(controller, service, current=current):
                return
            state.powgen_monitoring = True
            state.workflow_mode = "powgen"
            state.workspace_view = "experiment"
            state.powgen_source_directory = controller.source_directory
            state.powgen_next_check = "Now"
            state.powgen_message = (
                f"Resuming the existing {controller.settings.instrument} watch for {controller.settings.ipts} "
                "with its previously approved configuration and library. "
                + ("Missing monitor settings use the explicit continuation review. " if getattr(controller, "restore_settings_review", None) else "")
                + ("The new partial-library choice remains unresolved." if self._library_decision_pending("live") else ""))
            state.error_message = ""
            self._sync_powgen_rows()
            self._sync_workspace_options(configuration.mode)
            self._powgen_wake_event.clear()
            self._powgen_monitor_task = asyncio.create_task(
                self._powgen_monitor_loop(), name=f"radar-powgen-watch-{controller.settings.ipts.lower()}")
            # Resuming an existing watch must not silently start acquisition
            # capture while the editable setup is for a different experiment.
            # The saved watch can still be inspected from Live acquisition.
            try:
                draft_ipts = self._normalize_powgen_ipts(state.powgen_ipts)
            except ValueError:
                draft_ipts = ""
            if (state.live_beamline == controller.settings.instrument
                    and draft_ipts == controller.settings.ipts):
                self.webmon_attach_monitor()
        except Exception as exc:
            if owns_view():
                state.error_message = str(exc)
        finally:
            if self._powgen_resume_owner is owner:
                self._powgen_resume_owner = None
                state.live_launch_busy = False
                state.flush()

    def _resolve_powgen_instrument_profile_id(self) -> str | None:
        """Return a durable fallback profile, or ``None`` for cycle resolution."""

        state = self.server.state
        source = str(getattr(state, "powgen_instrument_source", "automatic") or "automatic")
        if source == "automatic":
            return None
        if source == "galaxy":
            dataset_id = str(getattr(state, "powgen_instrument_dataset_id", "") or "").strip()
            if not dataset_id:
                raise ValueError("Choose a GSAS-II instrument profile from Galaxy History")
            return dataset_id
        if source != "computer":
            raise ValueError(f"Unsupported instrument-profile source: {source}")

        path = Path(str(getattr(state, "powgen_instrument_path", "") or ""))
        if not path.is_file():
            raise ValueError("Choose a GSAS-II instrument profile from this computer")
        if path.suffix.lower() not in {".instprm", ".prm", ".inst", ".ins"}:
            raise ValueError(
                "The instrument profile must use .instprm, .prm, .inst, or .ins; NOMAD requires .instprm"
            )

        dataset_id = self.service.upload_document(path, label=f"{self._live_adapter().name} instrument profile")
        state.powgen_instrument_dataset_id = dataset_id
        state.powgen_instrument_source = "galaxy"
        state.powgen_instrument_label = path.name
        self.refresh_history()
        state.notice = f"Saved {path.name} to Galaxy History for {self._live_adapter().name} monitoring."
        return dataset_id

    def _resolve_powgen_database_id(self) -> str | None:
        """Return only the explicit durable Live library selection."""
        selection = self._live_library_selection()
        if selection["path"]:
            raise ValueError("The Live library upload must be saved before monitoring")
        return selection["dataset_id"]

    def _resolve_powgen_main_cif_id(self) -> str | None:
        """Return the durable Galaxy dataset used as the main-phase anchor."""

        state = self.server.state
        source = str(getattr(state, "powgen_main_cif_source", "none") or "none")
        if source == "none":
            return None
        if source == "galaxy":
            dataset_id = str(state.powgen_main_cif_dataset_id or "").strip()
            if not dataset_id:
                raise ValueError("Choose a main-phase CIF from Galaxy History")
            return dataset_id
        if source != "computer":
            raise ValueError(f"Unsupported live main-phase source: {source}")

        path = Path(str(getattr(state, "powgen_main_cif_path", "") or ""))
        if not path.is_file():
            raise ValueError("Choose a main-phase CIF from this computer")
        if path.suffix.lower() != ".cif":
            raise ValueError("The supplied main-phase file must use the .cif extension")

        dataset_id = self.service.upload_document(path, label=f"{self._live_adapter().name} main phase CIF")
        state.powgen_main_cif_dataset_id = dataset_id
        state.powgen_main_cif_source = "galaxy"
        self.refresh_history()
        state.notice = f"Saved {path.name} to Galaxy History for {self._live_adapter().name} monitoring."
        return dataset_id

    def stop_powgen_monitoring(self, **_: Any) -> None:
        """Stop discovery without cancelling Galaxy jobs already submitted."""

        self._invalidate_powgen_resume()
        state = self.server.state
        state.powgen_monitoring = False
        state.powgen_retry_requested = False
        pause = getattr(self._powgen_controller, '_submission_pause_event', None)
        if pause is not None:
            pause.set()
        self.webmon_pause_stream()
        task = self._powgen_monitor_task
        if task is not None and not task.done():
            # to_thread cannot cancel a running discovery/upload. Let the loop
            # finish that operation, acknowledge jobs and drain its checkpoint.
            state.live_launch_busy = True
        self._powgen_wake_event.set()
        state.powgen_next_check = "Stopped"
        state.powgen_message = (
            f"{self._watch_adapter().name} monitoring stopped. Already-submitted RADAR-PD jobs continue in Galaxy and remain recoverable. "
            "Use NDIP Ingress for unattended triggering."
        )
        state.flush()

    def refresh_powgen_monitor_now(self, **_: Any) -> None:
        """Wake an active monitor, or only refresh existing results while stopped."""

        state = self.server.state
        state.transition_hydration_error = ''
        if state.powgen_monitoring:
            state.powgen_next_check = "Now"
            state.powgen_message = f"Refresh requested; checking the {self._watch_adapter().name} source and Galaxy jobs now."
            self._powgen_wake_event.set()
            state.flush()
            return
        current_task = getattr(self, '_powgen_stopped_refresh_task', None)
        monitor_task = getattr(self, '_powgen_monitor_task', None)
        controller, service, context = self._powgen_controller, self.service, self._result_context
        if (controller is None or state.live_launch_busy
                or (current_task is not None and not current_task.done())
                or (monitor_task is not None and not monitor_task.done())
                or getattr(state, 'workspace_clearing', False) or getattr(state, 'session_closing', False)):
            return
        state.powgen_results_refresh_busy = True
        state.live_launch_busy = True  # Starting a new watch must wait for this read.
        state.powgen_message = 'Refreshing existing jobs and observations; monitoring remains stopped...'
        state.flush()
        self._powgen_stopped_refresh_task = asyncio.create_task(self._refresh_stopped_powgen_results(
            controller, service, context))

    async def _refresh_stopped_powgen_results(self, controller, service, context) -> None:
        state = self.server.state
        def current():
            return (controller is self._powgen_controller and service is self.service
                    and context is self._result_context and not state.powgen_monitoring
                    and not getattr(state, 'workspace_clearing', False)
                    and not getattr(state, 'session_closing', False))
        warnings = []
        try:
            if not current():
                return
            await self._refresh_powgen_jobs(controller, warnings, is_current=current, refresh_dependents=False)
            if not current():
                return
            state.powgen_last_checked = _format_eastern_time(datetime.now(timezone.utc))
            snapshot = controller.capture_checkpoint()
            state.powgen_message = 'Existing results refreshed; saving their recovery checkpoint. Monitoring remains stopped...'
            state.flush()
            await asyncio.to_thread(controller.persist_state, snapshot)
            if current():
                self._powgen_checkpoint_error = None
                state.powgen_next_check = 'Stopped'
                state.powgen_message = 'Existing results refreshed and checkpoint saved. Monitoring remains stopped.'
                if warnings:
                    state.powgen_message += ' ' + ' '.join(warnings)
        except Exception as exc:
            if current():
                self._powgen_checkpoint_error = exc
                state.powgen_message = 'Results refresh needs attention; monitoring remains stopped: ' + _powgen_submission_error_summary(exc)
        finally:
            if current():
                state.powgen_results_refresh_busy = False
                state.live_launch_busy = False
                state.flush()
            if getattr(self, '_powgen_stopped_refresh_task', None) is asyncio.current_task():
                self._powgen_stopped_refresh_task = None

    def retry_powgen_interrupted_uploads(self, **_: Any) -> None:
        """Compatibility entry point for the renamed explicit control."""
        self.retry_powgen_failed_runs()

    def retry_powgen_failed_runs(self, **_: Any) -> None:
        """Queue an explicit retry on the monitor's serial lifecycle loop."""
        state=self.server.state
        if (not state.powgen_monitoring or self._powgen_controller is None
                or state.powgen_retry_busy or state.powgen_retry_requested):
            return
        state.powgen_retry_requested=True
        pause = getattr(self._powgen_controller, '_submission_pause_event', None)
        if pause is not None:
            pause.set()
        state.powgen_message='Retry requested: verifying terminal failures and saving fresh-analysis intent; earlier work remains in History.'
        self._powgen_wake_event.set()
        state.flush()

    async def _refresh_powgen_jobs(self, controller, warnings, *, is_current=None,
                                   refresh_dependents=True, observations_only=False,
                                   persist_tracking=True) -> None:
        """Publish job progress before any slow recovery-checkpoint upload."""
        # A restored watch may contain only completed runs. Its immutable
        # observation receipts still need to be cached in this container before
        # the fit/transition views can use them; the old local paths are not
        # portable. refresh() validates existing cache files and fetches only
        # missing small observations, never full result archives.
        if not (controller.state.submitted or controller.state.completed):
            return
        context, service = self._result_context, self.service
        try:
            kwargs = {'checkpoint': False}
            if observations_only:
                kwargs['observations_only'] = True
            refreshed = await asyncio.to_thread(controller.refresh, **kwargs)
            if (controller is not self._powgen_controller or service is not self.service
                    or context is not self._result_context or (is_current is not None and not is_current())):
                return
            for run_id, record in refreshed.items():
                current = self.records.get(record.uid)
                if current is not None:
                    record = self._merge_refreshed_result(record, current)
                    controller.records[run_id] = record
                self.records[record.uid] = record
            self._sync_runs()
            if controller.refresh_errors:
                warnings.append(f"{len(controller.refresh_errors)} Galaxy status update(s) will be retried")
        except Exception as exc:
            warnings.append(f"Galaxy status refresh failed: {_powgen_submission_error_summary(exc)}")
        if is_current is not None and not is_current():
            return
        if not persist_tracking:
            self._sync_powgen_rows(refresh_dependents=refresh_dependents, persist_tracking=False)
        elif refresh_dependents:
            self._sync_powgen_rows()
        else:
            self._sync_powgen_rows(refresh_dependents=False)
        self.server.state.flush()

    async def _powgen_monitor_loop(self) -> None:
        """Discover, submit, and refresh POWGEN scans while NOVA stays open."""

        state = self.server.state
        controller = self._powgen_controller
        if controller is None:
            state.powgen_monitoring = False
            return
        checkpoints = CoalescedCheckpoint(controller.capture_checkpoint, controller.persist_state)
        retry_context, retry_service = self._result_context, self.service
        admission_pause = threading.Event()
        controller._submission_pause_event = admission_pause

        def owns_monitor():
            return (controller is self._powgen_controller and retry_context is self._result_context
                    and retry_service is self.service)

        controller._retry_submission_allowed = lambda: (
            state.powgen_monitoring and owns_monitor())
        self._powgen_checkpoint_error = None
        try:
            while state.powgen_monitoring and owns_monitor():
                admission_pause.clear()  # No prior launch workers remain at this boundary.
                state.powgen_last_checked = _format_eastern_time(datetime.now(timezone.utc))
                warnings: list[str] = []
                state.powgen_message = "Checking completed reduced files and scan metadata..."
                state.flush()
                if state.powgen_retry_requested or getattr(controller,'interrupted_retries_pending',False):
                    requested=bool(state.powgen_retry_requested)
                    state.powgen_retry_requested=False;state.powgen_retry_busy=True
                    state.powgen_message='Verifying failed runs and saving retry recovery state before any fresh analysis...'
                    state.flush()
                    try:
                        retried=await asyncio.to_thread(controller.retry_failed_runs,request=requested)
                        warnings.append(f'{retried} explicitly requested failed run(s) returned to the submission queue' if retried else
                            'No additional failed runs qualified; existing jobs and artifacts were kept')
                    except Exception as exc:
                        warnings.append(f'Failed-run retry is held for recovery: {_powgen_submission_error_summary(exc)}')
                    finally:
                        if owns_monitor():
                            state.powgen_retry_busy=False
                if not owns_monitor() or not state.powgen_monitoring:
                    break
                try:
                    await asyncio.to_thread(controller.discover, checkpoint=False)
                except Exception as exc:
                    warnings.append(f"Source check failed: {_powgen_submission_error_summary(exc)}")
                if not owns_monitor() or not state.powgen_monitoring:
                    break

                try:
                    state.powgen_message = "Recovering any previously accepted Galaxy jobs for this configuration..."
                    state.flush()
                    recovered = await asyncio.to_thread(controller.reconcile_recent_runs, checkpoint=False)
                    if recovered:
                        warnings.append(f"recovered {recovered} acknowledged Galaxy job(s) from recent History")
                except Exception as exc:
                    warnings.append(
                        "Galaxy job reconciliation will be retried: "
                        f"{_powgen_submission_error_summary(exc)}"
                    )
                if not owns_monitor() or not state.powgen_monitoring:
                    break

                self._sync_powgen_rows()
                checkpoints.offer()
                state.flush()

                # Refresh first so jobs that finished since the last poll free
                # their worker slots before this cycle chooses more scans.
                await self._refresh_powgen_jobs(controller, warnings)

                due_runs = controller.due_submissions()
                if due_runs and state.powgen_monitoring and owns_monitor():
                    state.powgen_message = f"Preparing and submitting {len(due_runs)} selected bank analyses..."
                    state.flush()
                    submission_lanes = asyncio.Semaphore(_POWGEN_SUBMISSION_CONCURRENCY)

                    async def launch(
                        position: int,
                        run: Any,
                    ) -> tuple[Any, RunRecord | None, Exception | None]:
                        try:
                            # A short offset prevents simultaneous multipart
                            # uploads from arriving at the NDIP gateway in the
                            # same instant. The semaphore remains the actual
                            # concurrency boundary.
                            await asyncio.sleep(min(position, 4) * 0.75)
                            async with submission_lanes:
                                if not state.powgen_monitoring or not owns_monitor() or admission_pause.is_set():
                                    return run, None, None
                                record = await asyncio.to_thread(controller.launch_submission, run)
                            return run, record, None
                        except Exception as exc:
                            return run, None, exc

                    pending = [
                        asyncio.create_task(launch(position, run))
                        for position, run in enumerate(due_runs)
                    ]
                    reserved = {run.run_id for run in due_runs}
                    acknowledged_since_checkpoint = 0
                    self._powgen_submissions_in_flight = len(pending)
                    while pending:
                        if state.powgen_retry_requested or not state.powgen_monitoring or not owns_monitor():
                            # Yield only pre-POST admission waits. Workers already
                            # posting still finish and are acknowledged below.
                            admission_pause.set()
                        # A cancelled asyncio task cannot stop work already
                        # running in ``to_thread``. Always acknowledge this
                        # batch so every Galaxy job remains recoverable; the
                        # monitoring flag prevents the next batch from starting.
                        done, pending = await asyncio.wait(pending, timeout=5, return_when=asyncio.FIRST_COMPLETED)
                        for future in done:
                            run, launched, launch_error = future.result()
                            try:
                                if launch_error is not None:
                                    raise launch_error
                                if launched is None:
                                    if admission_pause.is_set() or not state.powgen_monitoring or not owns_monitor():
                                        continue
                                    raise RuntimeError(f"Galaxy did not return a record for {run.run_id}")
                                record = await asyncio.to_thread(
                                    controller.acknowledge_submission,
                                    run,
                                    launched,
                                    persist=False,
                                )
                                if owns_monitor():
                                    self.records[record.uid] = record
                                    self._sync_runs()
                                acknowledged_since_checkpoint += 1
                            except Exception as exc:
                                from .live_recovery import RetrySourceChanged
                                if isinstance(exc, SubmissionReceiptPending):
                                    current = controller.state.discovered.get(run.run_id)
                                    if current is not None:
                                        controller.state.discovered[run.run_id] = replace(current, scan_metadata={
                                            **current.scan_metadata, 'submission_receipt_pending': True})
                                        controller._recent_runs_reconciled = False
                                    warnings.append(f"{run.run_id} is waiting for acknowledgement recovery; no replacement was submitted")
                                elif isinstance(exc, SubmissionDeferred):
                                    pass  # Same generation/token and prepared inputs remain reusable.
                                elif isinstance(exc, RetrySourceChanged):
                                    controller.hold_failed_retry(run,str(exc))
                                    warnings.append(f"{run.run_id} explicit retry was held: {exc}")
                                elif run.run_id in controller.state.discovered:
                                    warnings.append(f"{run.run_id} submission failed and will be retried: {exc}")
                                    try:
                                        await asyncio.to_thread(
                                            controller.defer_submission,
                                            run,
                                            str(exc),
                                            persist=False,
                                        )
                                    except Exception as persist_exc:
                                        warnings.append(f"{run.run_id} retry checkpoint also failed: {persist_exc}")
                                else:
                                    warnings.append(f"{run.run_id} submission status uncertain: {exc}")
                            finally:
                                reserved.discard(run.run_id)
                        # A later multipart upload must not hide an earlier
                        # scan's completed result until the whole batch ends.
                        if owns_monitor():
                            await self._refresh_powgen_jobs(controller, warnings)
                        # Fill freed slots without waiting for the slowest
                        # upload in the original batch. Pending uploads reserve
                        # capacity just like acknowledged active Galaxy jobs.
                        if state.powgen_monitoring and owns_monitor() and not admission_pause.is_set():
                            refill = controller.due_submissions(reserved_run_ids=reserved)
                            for position, run in enumerate(refill):
                                reserved.add(run.run_id)
                                pending.add(asyncio.create_task(launch(position, run)))
                        if owns_monitor():
                            self._powgen_submissions_in_flight = len(pending)
                        # A rolling backfill can last hours. Offer the newest
                        # job IDs at least once per active-job window.
                        if acknowledged_since_checkpoint >= controller.settings.max_active_jobs or (done and not pending):
                            try:
                                checkpoints.offer()
                                acknowledged_since_checkpoint = 0
                            except Exception as exc:
                                warnings.append(f"Acknowledged jobs will be checkpointed again: {_powgen_submission_error_summary(exc)}")
                        if owns_monitor():
                            self._sync_powgen_rows()
                            state.flush()

                if not owns_monitor():
                    break
                if state.powgen_monitoring and state.powgen_retry_requested:
                    # Service the request serially, only after every launch
                    # thread has returned and accepted jobs are checkpointed.
                    continue

                self._sync_powgen_rows()
                state.powgen_message = "Scan and job results updated. Recovery checkpoint saving in the background..."
                state.flush()
                try:
                    checkpoints.offer()
                    if checkpoints.error:
                        warnings.append("Recovery checkpoint will be retried: " + _powgen_submission_error_summary(checkpoints.error))
                except Exception as exc:
                    warnings.append(
                        "The batch ran, but its recovery checkpoint will be retried: "
                        f"{_powgen_submission_error_summary(exc)}"
                    )

                self._sync_powgen_rows()
                counts = {
                    "discovered": len(controller.state.discovered),
                    "submitted": len(controller.state.submitted),
                    "completed": len(controller.state.completed),
                    "failed": len(controller.state.failed),
                }
                state.powgen_message = (
                    f"{'Monitoring' if state.powgen_monitoring else 'Stopped'} {controller.source_directory}: "
                    f"{counts['discovered']} awaiting submission, {counts['submitted']} active, "
                    f"{counts['completed']} completed, {counts['failed']} failed."
                )
                if warnings:
                    state.powgen_message += " " + " ".join(warnings) + "."
                if not state.powgen_monitoring:
                    state.powgen_next_check = "Stopped"
                    state.flush()
                    break
                delay = max(5, int(state.powgen_poll_seconds or 15))
                state.powgen_next_check = (
                    _format_eastern_time(
                        datetime.now(timezone.utc) + timedelta(seconds=delay),
                        "%H:%M:%S %Z",
                    )
                )
                state.flush()
                try:
                    await asyncio.wait_for(self._powgen_wake_event.wait(), timeout=delay)
                    self._powgen_wake_event.clear()
                except asyncio.TimeoutError:
                    pass
        except asyncio.CancelledError:
            pass
        finally:
            admission_pause.set()
            if owns_monitor():
                state.powgen_message = "Monitoring stopped. Finishing the latest recovery checkpoint..."
                state.flush()
            try:
                if getattr(controller,'pause_failed_run_retries',lambda:False)():
                    checkpoints.offer()
                await checkpoints.drain()
            except Exception as exc:
                if owns_monitor():
                    self._powgen_checkpoint_error = exc
                    state.powgen_message = "Monitoring stopped; Galaxy jobs remain in History. Recovery checkpoint needs retry: " + _powgen_submission_error_summary(exc)
            else:
                if owns_monitor():
                    state.powgen_message = "Monitoring stopped. The latest recovery checkpoint is saved in Galaxy History."
            if getattr(controller, '_submission_pause_event', None) is admission_pause:
                controller._submission_pause_event = None
            if owns_monitor():
                self._powgen_submissions_in_flight = 0
                state.powgen_monitoring = False
                state.live_launch_busy = False
                if self._powgen_monitor_task is asyncio.current_task():
                    self._powgen_monitor_task = None
                state.flush()

    def submit_run(self, submission_payload: dict[str, Any] | None = None, **_: Any) -> None:
        state = self.server.state
        state.error_message = ""
        state.notice = ""
        try:
            config = self._configuration(submission_payload)
            inputs = self._inputs(submission_payload)
            token = str(
                (submission_payload or {}).get("submission_token")
                or getattr(state, "submission_token", "")
                or uuid.uuid4().hex
            )
            snapshot = self.service.create_submission_snapshot(
                config,
                inputs,
                client_revision=int((submission_payload or {}).get("form_revision") or state.form_revision or 0),
                idempotency_token=token,
            )
            record = self.service.pending_record(snapshot)
            self.records[record.uid] = record
            state.run_name = config.run_name
            state.selected_run_uid = record.uid
            state.notice = f"Preparing {config.run_name} as {config.mode.value.title()} mode."
            state.active_page = "runs"
            state.workspace_view = "monitor"
            state.setup_collapsed = True
            state.busy = True
            self._sync_runs()
            self._select_record(record)
            state.flush()
            if token in self._pending_submission_tokens:
                state.notice = "This submission is already being prepared; the existing pending run remains active."
                return
            self._pending_submission_tokens.add(token)
            task = asyncio.create_task(self._submit_pending(snapshot), name=f"radar-submit-{token[:8]}")
            self._submission_tasks.add(task)
            task.add_done_callback(self._submission_tasks.discard)
        except Exception as exc:
            state.error_message = str(exc)
            state.busy = False
            state.flush()

    def _submission_update(self, record: RunRecord) -> None:
        """Publish pending progress on Trame's event loop."""

        self.records[record.uid] = record
        self._sync_runs()
        state = self.server.state
        if state.selected_run_uid == record.uid:
            self._select_record(record)
        state.flush()

    async def _submit_pending(self, snapshot: SubmissionSnapshot) -> None:
        loop = asyncio.get_running_loop()

        def publish(record: RunRecord) -> None:
            # Upload callbacks run on isolated worker connections. Copy their
            # state and marshal UI work back to Trame's event loop.
            copied = record.model_copy(deep=True)
            loop.call_soon_threadsafe(self._submission_update, copied)

        try:
            record = await asyncio.to_thread(self.service.submit_snapshot, snapshot, callback=publish)
            self._submission_update(record)
            if record.galaxy_job_id:
                self.server.state.notice = (
                    f"Galaxy accepted {record.name} as {record.mode.value.title()} mode "
                    f"(job {record.galaxy_job_id[:8]})."
                )
                self.server.state.submission_token = uuid.uuid4().hex
                self._start_monitor(record)
            elif record.status == RunStatus.CANCELLED:
                self.server.state.notice = "Submission cancelled before the Analyze job was created."
        except Exception as exc:
            record = self.service.pending_record(snapshot)
            record.message = str(exc)
            self._submission_update(record)
            self.server.state.error_message = f"Could not submit {snapshot.config.run_name}: {exc}"
        finally:
            self._pending_submission_tokens.discard(snapshot.idempotency_token)
            self.server.state.busy = bool(self._pending_submission_tokens)
            self.server.state.flush()

    def _monitor_update(self, record: RunRecord) -> None:
        self.records[record.uid] = record
        self._sync_runs()
        if self.server.state.selected_run_uid == record.uid:
            # Status remains relevant while a different workspace owns its
            # own plots and selection. Updating it must not render a result or
            # take the user away from Refinement, Battery or the experiment.
            self._sync_selected_run_status(record)
        if (self.server.state.selected_run_uid == record.uid
                and self.server.state.workspace_view in {"monitor", "results", "plots", "files"}):
            self._select_record(record)
            if (record.status == RunStatus.OK and record.output_dir
                    and self._opening_run_uid != record.uid):
                self._load_results(record)
                if record.uid not in self._auto_opened_uids:
                    self._auto_opened_uids.add(record.uid)
                    if self.server.state.workspace_view == "monitor":
                        self.server.state.workspace_view = "results"
            elif record.status == RunStatus.ERROR:
                self.server.state.workspace_view = "monitor"
        self.server.state.flush()

    def _start_monitor(self, record: RunRecord) -> None:
        if record.uid in self._monitored_uids or record.status not in {RunStatus.NEW, RunStatus.UPLOADING, RunStatus.QUEUED, RunStatus.RUNNING}:
            return
        self._monitored_uids.add(record.uid)
        task = asyncio.create_task(self._monitor_record(record), name=f"radar-monitor-{record.uid[:8]}")
        self._monitor_tasks.add(task)
        task.add_done_callback(self._monitor_tasks.discard)

    async def _monitor_record(self, record: RunRecord, *, poll_seconds: float = 5.0) -> None:
        """Poll Galaxy off-thread and publish UI state on Trame's event loop."""

        terminal = {RunStatus.OK, RunStatus.ERROR, RunStatus.CANCELLED}
        service, context = self.service, self._result_context
        try:
            while record.status not in terminal:
                identity = self._result_source_identity(record)
                if not self._result_source_current(record, service, identity, context=context):
                    return
                try:
                    refreshed = await asyncio.to_thread(service.refresh, record.model_copy(deep=True))
                except Exception as exc:
                    if not self._result_source_current(record, service, identity, context=context):
                        return
                    refreshed = self.records[record.uid].model_copy(deep=True)
                    refreshed.message = str(exc)
                if not self._result_source_current(record, service, identity, context=context):
                    return
                current = self.records[record.uid]
                record = self._merge_refreshed_result(refreshed, current)
                self._monitor_update(record)
                if record.status in terminal:
                    break
                await asyncio.sleep(poll_seconds)
            if record.status == RunStatus.OK:
                identity = self._result_source_identity(record)
                try:
                    async with self._shared_result_read(
                            record, record.model_copy(deep=True), service, context=context) as loaded:
                        if loaded is None:
                            return
                        identity = self._completed_result_identity(record, loaded, service, identity, context)
                        cached = self._cache_result_record(record, loaded, service, identity, context)
                        if cached is None:
                            return
                        record = cached
                except Exception as exc:
                    if not self._result_source_current(record, service, identity, context=context):
                        return
                    record = self.records[record.uid].model_copy(deep=True)
                    record.analysis_status = RunStatus.OK
                    record.status = RunStatus.OK
                    record.result_status = ResultStatus.ERROR
                    record.stage = "Analysis complete; results unavailable"
                    record.progress = 100
                    record.message = f"Analysis finished, but result download failed: {exc}"
                self._monitor_update(record)
                if record.publication_job_id and record.publication_status not in {
                    RunStatus.OK,
                    RunStatus.ERROR,
                    RunStatus.CANCELLED,
                }:
                    self._schedule_utility(
                        self._monitor_results_publication(record),
                        f"radar-publish-{record.uid}",
                    )
        finally:
            self._monitored_uids.discard(record.uid)

    def _publish_results_if_requested(self, record: RunRecord, *, service: Any = None,
                                      context: object | None = None,
                                      source_identity: tuple | None = None) -> RunRecord:
        """Serialize exports across copied records and retain acknowledged job IDs."""
        if record.result_status != ResultStatus.READY and not record.publication_job_id:
            return record
        service = self.service if service is None else service
        inputs = record.inputs
        if (
            inputs is None
            or not inputs.publish_results_to_ipts
            or record.published_output_dir
        ):
            return record
        context = self._result_context if context is None else context
        key = (context, id(service), record.history_id, record.galaxy_job_id,
               record.output_dataset_ids.get("results_archive"), inputs.instrument, inputs.ipts,
               inputs.publish_directory, inputs.publish_subfolder)
        lock, acknowledged = self._result_publications.setdefault(key, (threading.Lock(), {}))
        with lock:
            if context is not self._result_context or service is not self.service:
                return record
            if source_identity is not None and not self._result_source_current(
                    record, service, source_identity, context=context):
                return record
            private = record.model_copy(deep=True)
            for name, value in acknowledged.items():
                setattr(private, name, deepcopy(value))
            private = self._publish_results_once(private, service)
            if private.publication_job_id or private.published_output_dir:
                for name in ("publication_job_id", "publication_status", "publication_target",
                             "published_output_dir", "publish_message"):
                    acknowledged[name] = deepcopy(getattr(private, name))
            return private

    def _publish_results_once(self, record: RunRecord, service: Any) -> RunRecord:
        """Submit or refresh one source's authenticated export under its lock."""

        def set_message(message: str) -> None:
            previous = record.publish_message
            if previous and previous in record.message:
                record.message = record.message.replace(previous, "").strip()
            record.publish_message = message
            record.message = "\n".join(value for value in (record.message, message) if value)

        try:
            if record.publication_job_id:
                action = UtilityActionRecord(
                    uid=f"publication-{record.uid}",
                    tool_id="neutrons_export",
                    name="Publish RADAR-PD results to IPTS",
                    associated_run_uid=record.uid,
                    galaxy_job_id=record.publication_job_id,
                    status=record.publication_status or RunStatus.QUEUED,
                )
                action = service.refresh_utility(action)
                record.publication_status = action.status
                if action.status == RunStatus.OK:
                    record.published_output_dir = record.publication_target
                    set_message(f"Published the complete result archive to {record.publication_target}")
                elif action.status in {RunStatus.ERROR, RunStatus.CANCELLED}:
                    detail = action.message or f"NDIP export ended with status {action.status.value}"
                    job_label = f" (Galaxy export job {record.publication_job_id})" if record.publication_job_id else ""
                    set_message(
                        "Analysis completed, but the IPTS copy"
                        f"{job_label} failed. The complete archive remains available in Galaxy's "
                        f"Run File Browser for manual download. {detail}"
                    )
                else:
                    set_message(f"Publishing the complete result archive to {record.publication_target}")
                return record

            archive_dataset_id = record.output_dataset_ids.get("results_archive")
            if not archive_dataset_id:
                raise RuntimeError("Galaxy did not expose the completed results archive for export")
            action, destination = service.submit_results_export(
                record,
                archive_dataset_id=archive_dataset_id,
            )
            record.publication_job_id = action.galaxy_job_id
            record.publication_status = action.status
            record.publication_target = destination
            set_message(f"Publishing the complete result archive to {destination}")
        except Exception as exc:
            # Galaxy remains the authoritative result store. Publication is a
            # separate provenance-tracked job and never invalidates analysis.
            record.publication_status = RunStatus.ERROR
            set_message(f"Analysis completed, but authenticated IPTS export failed: {exc}")
        return record

    async def _monitor_results_publication(self, record: RunRecord) -> None:
        terminal = {RunStatus.OK, RunStatus.ERROR, RunStatus.CANCELLED}
        service, context = self.service, self._result_context
        identity = self._result_source_identity(record)
        while record.publication_status not in terminal:
            await asyncio.sleep(2.0)
            if not self._result_source_current(record, service, identity, context=context):
                return
            loaded = await asyncio.to_thread(self._publish_results_if_requested,
                                             self.records[record.uid].model_copy(deep=True),
                                             service=service, context=context, source_identity=identity)
            record = self._cache_result_record(record, loaded, service, identity, context)
            if record is None:
                return
            self._monitor_update(record)

    def _sync_runs(self) -> None:
        rows: list[dict[str, Any]] = []
        for record in sorted(self.records.values(), key=lambda item: item.created_utc, reverse=True):
            row = record.as_row()
            row["display_name"] = _run_display_name(record.name)
            row["created_display"] = _format_eastern_time(record.created_utc, "%Y-%m-%d %H:%M %Z")
            row["job_short"] = (record.galaxy_job_id or "pending")[:8]
            rows.append(row)
        self.server.state.run_rows = rows

    def restore_earlier_runs(self, **_: Any) -> None:
        self._run_visibility_cutoff = None
        self.server.state.previous_runs_hidden = False
        self._recover_runs()

    def _recover_runs(self, **_: Any) -> None:
        state = self.server.state
        try:
            self.service.validate_connection()
            state.connection_ok = True
            state.connection_status = "Connected to NDIP"
            self.refresh_history()
            for recovered in self.service.recent_runs():
                if self._run_visibility_cutoff and recovered.created_utc < self._run_visibility_cutoff:
                    continue
                current = self.records.get(recovered.uid) or next(
                    (
                        candidate
                        for candidate in self.records.values()
                        if candidate.galaxy_job_id and candidate.galaxy_job_id == recovered.galaxy_job_id
                    ),
                    None,
                )
                if current is None:
                    record = recovered
                else:
                    record = current.model_copy(
                        update={
                            "galaxy_job_id": recovered.galaxy_job_id,
                            "name": recovered.name,
                            "mode": recovered.mode,
                            "status": recovered.status,
                            "analysis_status": recovered.analysis_status,
                            "stage": recovered.stage,
                            "progress": recovered.progress,
                            "updated_utc": recovered.updated_utc,
                            "message": recovered.message or current.message,
                            "console_tail": recovered.console_tail or current.console_tail,
                            "config": getattr(recovered, "config", None) or getattr(current, "config", None),
                            "inputs": getattr(recovered, "inputs", None) or getattr(current, "inputs", None),
                        }
                    )
                try:
                    record = self.service.refresh(record)
                except Exception as exc:
                    record.message = f"Recovered from Galaxy; live refresh will retry: {exc}"
                self.records[record.uid] = record
                self._start_monitor(record)
            self._sync_runs()
        except Exception as exc:
            state.connection_ok = False
            state.connection_status = "NDIP connection unavailable"
            state.error_message = str(exc)
        state.flush()

    def refresh_history(self, **_: Any) -> None:
        state = self.server.state
        try:
            state.history_offset = 0
            datasets = self.service.search_history_datasets(
                query=str(state.history_search or ""),
                limit=100,
                offset=0,
                include_generated=True,
            )
            merged = list(datasets)
            known_ids = {str(item.get("id")) for item in merged}
            # Large uploads and repeated analyses can fill the newest page.
            # Query each durable input class independently so POWGEN setup does
            # not lose an older configuration, library, CIF, or profile. Include
            # filename suffixes for inputs without our conventional labels.
            for targeted_query in (
                "radar_pd_config",
                "custom library",
                ".zip",
                ".yaml",
                ".yml",
                ".cif",
                ".instprm",
            ):
                targeted = self.service.search_history_datasets(
                    query=targeted_query,
                    limit=100,
                    offset=0,
                    include_generated=True,
                )
                for item in targeted:
                    identifier = str(item.get("id"))
                    if identifier in known_ids:
                        continue
                    merged.append(item)
                    known_ids.add(identifier)
            self._apply_history_page(merged, append=False)
            state.history_has_more = len(datasets) == 100
            state.notice = f"Loaded the newest {len(state.history_datasets)} relevant Galaxy inputs."
        except Exception as exc:
            state.error_message = f"Could not load Galaxy datasets: {exc}"
        state.flush()

    def _apply_history_page(self, datasets: list[dict[str, Any]], *, append: bool) -> None:
        state = self.server.state
        selected_ids = {
            str(identifier)
            for identifier in (
                state.history_data_id,
                state.history_instrument_id,
                state.history_main_cif_id,
                state.history_database_id,
                state.history_configuration_id,
                getattr(state, "powgen_configuration_dataset_id", ""),
                getattr(state, "powgen_database_dataset_id", ""),
                getattr(state, "powgen_main_cif_dataset_id", ""),
                *(state.library_builder_cif_ids or []),
                *(getattr(state, "live_library_builder_cif_ids", None) or []),
            )
            if identifier
        }
        visible = [
            item
            for item in datasets
            if item.get("role") in {"diffraction", "instrument", "cif", "candidate_library", "event", "configuration"}
            and (
                state.history_show_all
                or not item.get("generated")
                or item.get("role") in {"configuration", "candidate_library"}
                or str(item.get("id") or "") in selected_ids
            )
        ]
        previous = list(state.history_datasets)
        if append:
            combined = previous
        else:
            # Retain selected records while the user searches for a sibling
            # input. Otherwise Vuetify can only render the opaque Galaxy ID.
            combined = [item for item in previous if str(item.get("id")) in selected_ids]
        known = {str(item.get("id")) for item in combined}
        combined.extend(item for item in visible if str(item.get("id")) not in known)
        state.history_datasets = combined
        state.history_data_datasets = [item for item in combined if item.get("role") == "diffraction"]
        state.history_instrument_datasets = [item for item in combined if item.get("role") == "instrument"]
        state.history_cif_datasets = [item for item in combined if item.get("role") == "cif"]
        state.history_archive_datasets = [item for item in combined if item.get("role") == "candidate_library"]
        state.history_configuration_datasets = [item for item in combined if item.get("role") == "configuration"]
        cache = getattr(self, "_dataset_label_cache", {})
        for item in combined:
            identifier = str(item.get("id") or "").strip()
            label = str(item.get("display_name") or item.get("name") or "").strip()
            if identifier and label:
                cache[identifier] = label
        self._dataset_label_cache = cache
        state.history_has_more = len(datasets) == 100

    def _restore_selected_history_labels(self) -> None:
        """Resolve exact reused inputs even when generated copies are hidden."""

        state = self.server.state
        selected_ids = [
            str(identifier)
            for identifier in (
                state.history_data_id,
                state.history_instrument_id,
                state.history_main_cif_id,
                state.history_database_id,
            )
            if identifier
        ]
        known_ids = {str(item.get("id") or "") for item in (state.history_datasets or [])}
        restored: list[dict[str, Any]] = []
        for dataset_id in selected_ids:
            if dataset_id in known_ids:
                continue
            try:
                item = self.service.history_dataset_item(dataset_id)
            except Exception:
                item = None
            if item is not None:
                restored.append(item)
                known_ids.add(dataset_id)
        if restored:
            self._apply_history_page(restored, append=True)

    def search_history(self, query: str | None = None, **_: Any) -> None:
        state = self.server.state
        state.history_search = str(query or "")
        if self._history_search_task is not None and not self._history_search_task.done():
            self._history_search_task.cancel()
        try:
            self._history_search_task = asyncio.create_task(self._debounced_history_search())
        except RuntimeError:
            self.refresh_history()

    async def _debounced_history_search(self) -> None:
        try:
            await asyncio.sleep(0.35)
            state = self.server.state
            query = str(state.history_search or "")
            datasets = await asyncio.to_thread(
                self.service.search_history_datasets,
                query=query,
                limit=100,
                offset=0,
                include_generated=True,
            )
            state.history_offset = 0
            self._apply_history_page(datasets, append=False)
            state.flush()
        except asyncio.CancelledError:
            return
        except Exception as exc:
            self.server.state.error_message = f"Could not search Galaxy History: {exc}"
            self.server.state.flush()

    def load_more_history(self, **_: Any) -> None:
        state = self.server.state
        try:
            next_offset = int(state.history_offset or 0) + 100
            datasets = self.service.search_history_datasets(
                query=str(state.history_search or ""),
                limit=100,
                offset=next_offset,
                include_generated=True,
            )
            state.history_offset = next_offset
            self._apply_history_page(datasets, append=True)
        except Exception as exc:
            state.error_message = f"Could not load more Galaxy inputs: {exc}"
        state.flush()

    def _run_selection_changed(self, run_selection: Any = None, **__: Any) -> None:
        uid = selected_run_uid(run_selection)
        if not uid or uid not in self.records:
            return
        if self._opening_run_uid == uid and self.server.state.selected_run_uid == uid:
            return
        record = self.records[uid]
        self._select_record(record)
        if record.status == RunStatus.OK:
            self._open_record_results(record)
            return
        self.server.state.workspace_view = "monitor"
        self.server.state.setup_collapsed = True
        self.server.state.flush()

    def _sync_workspace_options(self, mode: AnalysisMode | str) -> None:
        state = self.server.state
        value = mode.value if isinstance(mode, AnalysisMode) else str(mode)
        if value == AnalysisMode.RAPID.value:
            options = [
                {"title": "Run Monitor", "value": "monitor", "icon": "mdi-progress-clock"},
                {"title": "Rapid Results", "value": "results", "icon": "mdi-chart-line"},
                {"title": "Run File Browser", "value": "files", "icon": "mdi-folder-outline"},
            ]
        else:
            options = [
                {"title": "Run Monitor", "value": "monitor", "icon": "mdi-progress-clock"},
                {"title": "Results", "value": "results", "icon": "mdi-chart-line"},
                {"title": "Interactive Plots", "value": "plots", "icon": "mdi-chart-scatter-plot"},
                {"title": "Run File Browser", "value": "files", "icon": "mdi-folder-outline"},
            ]
        if getattr(self, "_powgen_controller", None) is not None:
            options.append(
                {
                    "title": "Experiment Dashboard",
                    "value": "experiment",
                    "icon": "mdi-chart-timeline-variant",
                }
            )
        options.append({"title": "Refinement", "value": "refinement", "icon": "mdi-playlist-edit"})
        state.workspace_options = options
        if (getattr(state, "workspace_view", "monitor") not in {item["value"] for item in options}
                and state.workspace_view not in {"battery", "preparation"}):
            state.workspace_view = "monitor"

    @staticmethod
    def _monitor_stage_rows(record: RunRecord) -> list[dict[str, str]]:
        if record.mode == AnalysisMode.RAPID:
            names = [
                "Signal preparation",
                "Coarse search",
                "Lattice nudge",
                "Pattern scoring",
                "Final refinement",
                "Result collection",
            ]
            tokens = [
                ("prepar", "upload", "queue", "wait"),
                ("coarse", "search64", "hypothesis search"),
                ("nudge", "lattice"),
                ("pattern", "512", "scoring"),
                ("gsas", "refin", "validation"),
                ("result", "download", "collect", "ready"),
            ]
        else:
            names = [
                "Input preparation",
                "Main-phase model",
                "Candidate search",
                "Refinement passes",
                "Finalization",
                "Result collection",
            ]
            tokens = [
                ("prepar", "upload", "queue", "wait"),
                ("main", "anchor"),
                ("candidate", "search", "screen"),
                ("pass", "refin", "compare"),
                ("final", "polish"),
                ("result", "download", "collect", "ready"),
            ]
        if record.status == RunStatus.OK:
            active_index = len(names) if record.result_status == ResultStatus.READY else len(names) - 1
        elif record.status in {RunStatus.QUEUED, RunStatus.ERROR, RunStatus.CANCELLED}:
            # A scheduler state or a terminal error does not prove which
            # scientific stages ran. Do not manufacture milestones from a
            # fallback percentage (including the historical error value 100).
            active_index = None
        else:
            lowered = str(record.stage or "").lower()
            active_index = next(
                (index for index, stage_tokens in enumerate(tokens) if any(token in lowered for token in stage_tokens)),
                None,
            )
        return [
            {
                "name": name,
                "state": "complete" if active_index is not None and index < active_index else "active" if index == active_index and record.result_status != ResultStatus.ERROR else "pending",
            }
            for index, name in enumerate(names)
        ]

    def _dataset_display_label(self, dataset_id: str, fallback: str) -> str:
        identifier = str(dataset_id or "").strip()
        if not identifier:
            return fallback
        state = self.server.state
        selected = next(
            (
                item
                for item in (getattr(state, "history_datasets", []) or [])
                if str(item.get("id") or "") == identifier
            ),
            None,
        )
        if selected:
            return str(selected.get("display_name") or selected.get("name") or fallback)
        cache = getattr(self, "_dataset_label_cache", {})
        if identifier in cache:
            return cache[identifier]
        return f"{fallback} ({identifier[:8]})"

    @staticmethod
    def _input_value(inputs: InputSelection | dict[str, Any] | None, name: str) -> Any:
        if isinstance(inputs, InputSelection):
            return getattr(inputs, name, None)
        if isinstance(inputs, dict):
            return inputs.get(name)
        return None

    def _run_provenance(self, record: RunRecord) -> list[dict[str, str]]:
        inputs = getattr(record, "inputs", None) or getattr(record, "input_selection", None)
        config = getattr(record, "config", None)
        data_id = str(self._input_value(inputs, "data_dataset_id") or "")
        instrument_id = str(self._input_value(inputs, "instrument_dataset_id") or "")
        main_id = str(self._input_value(inputs, "main_cif_dataset_id") or "")
        database_id = str(self._input_value(inputs, "database_dataset_id") or "")
        configuration_id = str(
            (record.input_dataset_ids or {}).get("configuration")
            or (record.prepared_dataset_ids or {}).get("configuration")
            or ""
        )

        data_path = str(self._input_value(inputs, "data_path") or "")
        instrument_path = str(self._input_value(inputs, "instrument_path") or "")
        main_path = str(self._input_value(inputs, "main_cif_path") or "")
        use_builtin_cuka = bool(self._input_value(inputs, "use_builtin_cuka"))
        configuration_label = (
            f"{config.mode.value.title()} / {config.radiation.value.title()} / {config.instrument_mode.upper()}"
            if isinstance(config, AnalysisConfig)
            else record.mode.value.title()
        )
        return [
            {
                "label": "Saved configuration",
                "value": self._dataset_display_label(configuration_id, "Galaxy configuration")
                if configuration_id
                else "Inline run configuration",
            },
            {"label": "Analysis profile", "value": configuration_label},
            {
                "label": "Candidate library",
                "value": self._dataset_display_label(database_id, "Custom Galaxy library")
                if database_id
                else "Built-in MP/COD catalog",
            },
            {
                "label": "Diffraction data",
                "value": self._dataset_display_label(data_id, "Galaxy diffraction dataset")
                if data_id
                else (Path(data_path).name if data_path else "Facility-resolved input"),
            },
            {
                "label": "Instrument profile",
                "value": (
                    "Built-in Cu K-alpha profile"
                    if use_builtin_cuka
                    else self._dataset_display_label(instrument_id, "Galaxy instrument profile")
                    if instrument_id
                    else (Path(instrument_path).name if instrument_path else "Facility-resolved profile")
                ),
            },
            {
                "label": "Known/main phase",
                "value": self._dataset_display_label(main_id, "Galaxy main-phase CIF")
                if main_id
                else (Path(main_path).name if main_path else "Not supplied"),
            },
            {"label": "Viewer version", "value": str(getattr(self.server.state, "application_version", "RADAR-PD"))},
        ]

    @staticmethod
    def _record_configuration_yaml(record: RunRecord) -> str:
        root = record.local_output_dir
        if root is not None and root.is_dir():
            resolved = next(root.rglob("resolved_config.yaml"), None)
            if resolved is not None:
                try:
                    raw_document = resolved.read_text(encoding="utf-8")
                    document = yaml.safe_load(raw_document)
                    if isinstance(document, dict):
                        return raw_document
                except Exception:
                    pass
        saved = getattr(record, "config", None)
        if isinstance(saved, AnalysisConfig):
            contract = saved.portable_contract()
            # ``portable_contract`` timestamps newly serialized files. A
            # reconstructed run record does not know that original timestamp,
            # so do not present a synthetic time as saved provenance.
            contract.pop("created_utc", None)
            return yaml.safe_dump(contract, sort_keys=False, allow_unicode=False)
        configuration = getattr(record, "configuration", {}) or {}
        if isinstance(configuration, dict) and configuration:
            return yaml.safe_dump(configuration, sort_keys=False, allow_unicode=False)
        return ""

    def _select_record(self, record: RunRecord) -> None:
        state = self.server.state
        previous_run_uid = str(getattr(state, "selected_run_uid", "") or "")
        previous_result_uid = str(getattr(state, "result_owner_uid", "") or "")
        if previous_run_uid != record.uid and getattr(self, "_result_open_owner", None) is not None:
            self._result_open_owner = None
            self._opening_run_uid = None
            state.selected_run_loading = False
            state.selected_result_load_message = ""
        if previous_run_uid != record.uid:
            state.selected_result_load_rows = []
            state.selected_result_load_elapsed = ""
        if previous_result_uid != record.uid:
            self._reset_result_state()
        state.selected_run_uid = record.uid
        state.run_selection = [record.uid]
        state.selected_run_name = record.name
        state.selected_run_display_name = _run_display_name(record.name)
        self._sync_selected_run_status(record)
        state.viewed_run_mode = record.mode.value
        state.viewed_output_profile = record.output_profile
        if previous_run_uid != record.uid or (previous_result_uid and previous_result_uid != record.uid):
            state.gsasii_launch_url = ""
            state.gsasii_session_status = ""
            state.gsasii_status_message = ""
            state.selected_result_load_error = ""
        self._sync_workspace_options(record.mode)
        state.viewed_configuration = self._record_configuration_yaml(record)
        state.run_provenance_rows = self._run_provenance(record)

    def _sync_selected_run_status(self, record: RunRecord) -> None:
        """Refresh the selected run's status without changing workspace content."""
        state = self.server.state
        state.selected_run_status = record.status.value.title()
        state.selected_analysis_status = (record.analysis_status or record.status).value.title()
        state.selected_result_status = record.result_status.value.replace("_", " ").title()
        if record.status == RunStatus.OK and record.result_status == ResultStatus.NOT_REQUESTED:
            state.selected_result_status = "Loading"
        state.selected_publication_status = record.publication_status.value.title() if record.publication_status else "-"
        state.selected_publication_target = record.publication_target or ""
        state.selected_publication_job_id = record.publication_job_id or ""
        state.selected_publish_message = record.publish_message
        state.result_explorer_available = bool(record.output_dataset_ids.get("results_archive"))
        state.selected_galaxy_job_id = record.galaxy_job_id or "Pending"
        state.selected_run_stage = record.stage
        if record.status == RunStatus.OK and record.result_status not in {ResultStatus.READY, ResultStatus.STALE}:
            state.selected_run_stage = (
                "Analysis complete; results unavailable" if record.result_status == ResultStatus.ERROR
                else "Analysis complete; loading results"
            )
        state.selected_run_progress = 100 if record.status == RunStatus.OK else record.progress
        state.selected_run_progress_known = stage_progress_is_known(record.stage, record.status)
        state.selected_run_message = record.message
        state.selected_run_console = record.console_tail
        state.monitor_stages = self._monitor_stage_rows(record)
        state.selected_run_elapsed = run_elapsed_label(record)
        self._sync_selected_run_badge()

    def _sync_selected_run_badge(self) -> None:
        state = self.server.state
        owns_result = bool(getattr(state, "selected_run_uid", "") and
            getattr(state, "result_owner_uid", "") == state.selected_run_uid)
        badge = run_status_badge(getattr(state, "selected_run_status", "-"),
            getattr(state, "result_review_status", "") if owns_result else "")
        state.selected_run_badge = badge["label"]
        state.selected_run_badge_color = badge["color"]

    def use_selected_configuration(self, **_: Any) -> None:
        uid = self.server.state.selected_run_uid
        record = self.records.get(uid)
        if record is None:
            return
        try:
            saved_config = getattr(record, "config", None)
            configuration = saved_config.portable_contract() if isinstance(saved_config, AnalysisConfig) else (getattr(record, "configuration", {}) or {})
            if not configuration and record.local_output_dir:
                path = record.local_output_dir / "resolved_config.yaml"
                if path.is_file():
                    import yaml

                    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
                    configuration = loaded if isinstance(loaded, dict) else {}
            if not configuration:
                raise ValueError("This recovered run does not expose a reusable configuration yet")
            config = saved_config if isinstance(saved_config, AnalysisConfig) else config_from_contract(configuration)
            saved_inputs = getattr(record, "inputs", None)
            selection = saved_inputs.model_dump(mode="json") if isinstance(saved_inputs, InputSelection) else (getattr(record, "input_selection", {}) or {})
            self._apply_configuration(config, selection)
            state = self.server.state
            for key in ("data_dataset_id", "instrument_dataset_id", "main_cif_dataset_id", "database_dataset_id"):
                dataset_id = selection.get(key)
                if not dataset_id:
                    continue
                state_name = {
                    "data_dataset_id": "history_data_id",
                    "instrument_dataset_id": "history_instrument_id",
                    "main_cif_dataset_id": "history_main_cif_id",
                    "database_dataset_id": "history_database_id",
                }[key]
                setattr(state, state_name, dataset_id)
            if selection.get("data_dataset_id"):
                state.input_source = "galaxy"
            if selection.get("main_cif_dataset_id"):
                state.main_cif_source = "galaxy"
            if selection.get("database_dataset_id"):
                state.database_source = "archive"
                state.library_archive_source = "galaxy"
                state.powgen_database_dataset_id = str(selection["database_dataset_id"])
            self._restore_selected_history_labels()
            state.run_name = ""
            state.notice = (
                f"Loaded the scientific configuration and durable Galaxy inputs from {record.name}. "
                "Review or replace any input, then submit a new run."
            )
            state.active_page = "setup"
            state.setup_collapsed = False
            state.setup_panels = [2, 10]
        except Exception as exc:
            self.server.state.error_message = str(exc)
        self.server.state.flush()

    def apply_uploaded_configuration(self, **_: Any) -> None:
        try:
            path = str(self.server.state.config_import_path or "")
            if not path:
                raise ValueError("Choose a RADAR-PD configuration YAML first")
            config = load_configuration(path)
            self._apply_configuration(config)
            self.server.state.notice = "Loaded the saved scientific configuration. Choose inputs, review the setup, and submit a new run."
            self.server.state.active_page = "setup"
            self.server.state.setup_collapsed = False
            self.server.state.setup_panels = [2, 10]
        except Exception as exc:
            self.server.state.error_message = str(exc)
        self.server.state.flush()

    def apply_history_configuration(self, **_: Any) -> None:
        dataset_id = str(self.server.state.history_configuration_id or "")
        if not dataset_id:
            return
        try:
            config = self.service.load_configuration_dataset(dataset_id)
            self._set_history_configuration_preview(dataset_id, config)
            self._apply_configuration(config)
            self.server.state.notice = "Loaded the reusable Galaxy configuration. Input selections and run name remain independent."
            self.server.state.setup_panels = [2, 10]
        except Exception as exc:
            self.server.state.error_message = f"Could not load History configuration: {exc}"
        self.server.state.flush()

    def _apply_configuration(self, config: AnalysisConfig, selection: dict[str, Any] | None = None) -> None:
        state = self.server.state
        for state_field, value in configuration_form_values(config).items():
            if state_field == "run_name":
                continue
            if state_field == "post_analysis":
                self._set_post_settings(config.post_analysis)
            else:
                setattr(state, state_field, value)
        self._radiation_changed(config.radiation.value)
        if selection is None:
            # A reusable configuration contains scientific settings, not data
            # provenance. Keep all compatible input choices independent.
            state.run_name = ""
            return
        selection = selection or {}
        state.main_cif_source = "none"
        state.database_source = "builtin"
        state.library_archive_source = "computer"
        state.use_builtin_cuka = bool(selection.get("use_builtin_cuka", False)) if config.radiation.value == "xray" else False
        raw_source = selection.get("source") or state.input_source
        if selection.get("data_dataset_id"):
            state.input_source = InputSource.GALAXY.value
        else:
            state.input_source = raw_source.value if hasattr(raw_source, "value") else str(raw_source)
        raw_instrument_source = selection.get("instrument_source")
        if state.use_builtin_cuka:
            state.instrument_source = "upload"
        elif selection.get("instrument_dataset_id"):
            state.instrument_source = "galaxy"
        elif raw_instrument_source:
            state.instrument_source = (
                raw_instrument_source.value if hasattr(raw_instrument_source, "value") else str(raw_instrument_source)
            )
        elif selection.get("instrument_relative_path"):
            state.instrument_source = "ipts"
        else:
            state.instrument_source = "upload"

        uses_facility_scope = bool(
            state.input_source == InputSource.IPTS_BROWSER.value
            or state.instrument_source == "ipts"
            or selection.get("main_cif_relative_path")
            or selection.get("publish_results_to_ipts")
        )
        if uses_facility_scope:
            self.facility = FacilityBrowser.for_root(str(selection.get("facility_root") or "/SNS"))
            state.use_facility_workspace = True
            state.facility_site = self.facility.facility
            state.facility_root = str(self.facility.root)
            state.facility_available = self.facility.available
            state.facility_instruments = self.facility.list_instruments()
            state.facility_instrument = str(selection.get("instrument") or "")
            state.facility_ipts = str(selection.get("ipts") or "")
            state.facility_ipts_options = (
                self.facility.list_ipts(state.facility_instrument) if state.facility_instrument else []
            )

        if state.input_source == InputSource.IPTS_BROWSER.value:
            state.facility_data_path = str(selection.get("data_path") or "")
            state.facility_data_relative_path = str(selection.get("data_relative_path") or "")
            if state.facility_data_relative_path:
                state.facility_working_directory = Path(state.facility_data_relative_path).parent.as_posix()

        if state.instrument_source == "ipts":
            state.facility_instrument_path = str(selection.get("instrument_path") or "")
            state.facility_instrument_relative_path = str(selection.get("instrument_relative_path") or "")
            if state.facility_instrument_relative_path:
                state.facility_working_directory = Path(state.facility_instrument_relative_path).parent.as_posix()

        if selection.get("main_cif_relative_path"):
            state.facility_main_cif_path = str(selection.get("main_cif_path") or "")
            state.facility_main_cif_relative_path = str(selection.get("main_cif_relative_path") or "")
            state.facility_working_directory = Path(state.facility_main_cif_relative_path).parent.as_posix()
            state.main_cif_source = "ipts"

        if uses_facility_scope:
            state.publish_results_to_ipts = bool(selection.get("publish_results_to_ipts", False))
            if selection.get("publish_directory"):
                state.facility_working_directory = str(selection["publish_directory"])
            state.facility_output_subfolder = str(selection.get("publish_subfolder") or "radar-pd-results")
            self.refresh_facility_browser()
        else:
            state.use_facility_workspace = False
            state.publish_results_to_ipts = False

        state.data_path = str(selection.get("data_path") or "") if state.input_source == InputSource.UPLOAD.value else ""
        state.history_data_id = str(selection.get("data_dataset_id") or "") if state.input_source == InputSource.GALAXY.value else ""
        state.remote_data_uri = (
            str(selection.get("data_remote_uri") or "")
            if state.input_source == InputSource.GALAXY_REMOTE.value
            else ""
        )
        state.instrument_path = (
            str(selection.get("instrument_path") or "") if state.instrument_source == "upload" else ""
        )
        state.history_instrument_id = (
            str(selection.get("instrument_dataset_id") or "") if state.instrument_source == "galaxy" else ""
        )
        state.remote_instrument_uri = (
            str(selection.get("instrument_remote_uri") or "")
            if state.instrument_source == "galaxy_remote"
            else ""
        )
        state.main_cif_path = ""
        state.history_main_cif_id = ""
        state.remote_main_cif_uri = ""
        state.database_archive_path = ""
        state.history_database_id = ""
        if selection.get("main_cif_dataset_id"):
            state.main_cif_source = "galaxy"
            state.history_main_cif_id = str(selection["main_cif_dataset_id"])
        elif selection.get("main_cif_remote_uri"):
            state.main_cif_source = "galaxy_remote"
            state.remote_main_cif_uri = str(selection["main_cif_remote_uri"])
        elif selection.get("main_cif_path") and not selection.get("main_cif_relative_path"):
            state.main_cif_source = "upload"
            state.main_cif_path = str(selection["main_cif_path"])
        if selection.get("database_dataset_id"):
            state.database_source = "archive"
            state.library_archive_source = "galaxy"
            state.history_database_id = str(selection["database_dataset_id"])
            state.powgen_database_dataset_id = str(selection["database_dataset_id"])
        elif selection.get("database_archive_path"):
            state.database_source = "archive"
            state.library_archive_source = "computer"
            state.database_archive_path = str(selection["database_archive_path"])
        state.run_name = ""

    def refresh_selected_run(self, **_: Any) -> None:
        uid = self.server.state.selected_run_uid
        if uid and uid in self.records:
            self._open_record_results(self.records[uid], refresh=True)

    def reload_selected_results(self, **_: Any) -> None:
        uid = self.server.state.selected_run_uid
        record = self.records.get(uid)
        if record is None or (record.analysis_status or record.status) != RunStatus.OK:
            return
        self._open_record_results(record, force=True)

    def download_diagnostics(self, **_: Any) -> None:
        record = self.records.get(self.server.state.selected_run_uid)
        if record is None:
            return
        payload = {
            "schema": "radar-pd-nova-diagnostics/v1",
            "nova_version": _application_version(),
            "run": {
                "name": record.name,
                "mode_submitted": record.mode.value,
                "galaxy_job_id": record.galaxy_job_id,
                "analysis_status": (record.analysis_status or record.status).value,
                "result_status": record.result_status.value,
                "stage": record.stage,
                "progress": record.progress,
                "created_utc": record.created_utc,
                "updated_utc": record.updated_utc,
            },
            "input_dataset_ids": record.input_dataset_ids,
            "output_dataset_ids": record.output_dataset_ids,
            "cache_manifest": record.cache_manifest.model_dump(mode="json") if record.cache_manifest else None,
            "recovery": record.recovery_diagnostics,
            "message": self._safe_diagnostic_text(record.message),
            "console_tail": self._safe_diagnostic_text(record.console_tail[-12000:]),
        }
        self.download_file(
            f"{record.name}_nova_diagnostics.json",
            "application/json",
            json.dumps(payload, indent=2).encode("utf-8"),
        )

    @staticmethod
    def _safe_diagnostic_text(value: str) -> str:
        text = str(value or "")
        text = re.sub(r"(?i)(x-api-key|api[_ -]?key|authorization)\s*[:=]\s*\S+", r"\1=<redacted>", text)
        text = re.sub(r"(?<!https:)(?<!http:)(?:[A-Za-z]:\\|/)[^\s\"']+", "<redacted-path>", text)
        return text

    def cancel_selected_run(self, **_: Any) -> None:
        uid = self.server.state.selected_run_uid
        if not uid:
            return
        try:
            record = self.records[uid]
            if not record.galaxy_job_id and record.idempotency_token:
                self.service.cancel_pending_submission(record.idempotency_token)
                record.cancel_requested = True
                record.stage = "Cancelling after current uploads"
            else:
                self.service.cancel(record.galaxy_job_id or uid)
                record.status = RunStatus.CANCELLED
                record.analysis_status = RunStatus.CANCELLED
                record.stage = "Stopped by user"
            self._select_record(record)
            self._sync_runs()
        except Exception as exc:
            self.server.state.selected_run_message = str(exc)
        self.server.state.flush()

    def confirm_cancel_selected_run(self, **_: Any) -> None:
        self.server.state.cancel_dialog = False
        self.cancel_selected_run()

    def open_selected_results(self, **_: Any) -> None:
        uid = self.server.state.selected_run_uid
        if not uid or uid not in self.records:
            return
        self._open_record_results(self.records[uid])

    def _open_record_results(self, record: RunRecord, *, refresh: bool = False, force: bool = False) -> None:
        """Return to the browser before reading a saved run's remote artifacts."""
        if record.status != RunStatus.OK and not refresh:
            return
        state = self.server.state
        pending = getattr(self, "_history_result_requests", {})
        options = getattr(self, "_history_result_request_options", {})
        if record.uid in pending and not pending[record.uid].done() and self._opening_run_uid == record.uid:
            if not force or options.get(record.uid, {}).get("force"):
                return
        owner = object()
        self._result_open_owner = owner
        self._opening_run_uid = record.uid
        state.selected_run_loading = True
        state.selected_run_message = ""
        state.selected_result_load_error = ""
        state.selected_result_load_rows = []
        state.selected_result_load_elapsed = ""
        state.selected_result_load_message = (
            f"Refreshing {record.name}: checking its published result…" if refresh
            else f"Opening {record.name}: downloading fit plots and saved projects…")
        state.error_message = ""
        state.workspace_view = "results"
        state.setup_collapsed = True
        state.flush()
        operation = self._open_record_results_async(
            record, record.model_copy(deep=True), owner, self.service,
            context=self._result_context, refresh=refresh, force=force)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # Preserve direct synchronous callers; browser RPCs always have
            # the server loop and return immediately through the task below.
            asyncio.run(operation)
            return
        task = loop.create_task(operation)
        self._history_result_requests = pending
        self._history_result_request_options = options
        options[record.uid] = {"force": force}
        pending[record.uid] = task
        def finished(done):
            if pending.get(record.uid) is done:
                pending.pop(record.uid, None)
                options.pop(record.uid, None)
        task.add_done_callback(finished)

    def _prune_history_result_download(self, uid: str, entry: tuple) -> None:
        downloads = getattr(self, "_history_result_downloads", {})
        if entry[2].done() and not entry[4]["waiters"]:
            if not entry[2].cancelled():
                entry[2].exception()  # consume a failure after every waiter has left
            if downloads.get(uid) is entry:
                downloads.pop(uid)

    @staticmethod
    def _result_source_identity(record: RunRecord) -> tuple:
        return (record.history_id, record.galaxy_job_id,
                dict(record.output_dataset_ids))

    @staticmethod
    def _result_sources_compatible(left: tuple | None, right: tuple | None) -> bool:
        """One Galaxy job may discover more HDAs, but never replace a known HDA."""
        if left is None or right is None or left[:2] != right[:2]:
            return False
        return all(key not in right[2] or right[2][key] == value for key, value in left[2].items())

    def _result_source_current(self, record: RunRecord, service: Any, identity: tuple | None,
                               controller: Any = None, run_id: str = "", *, context: object | None = None) -> bool:
        state = self.server.state
        current = self.records.get(record.uid)
        watched = controller.records.get(run_id) if controller is not None else None
        return (self.service is service and current is not None
                and (context is None or context is self._result_context)
                and self._result_sources_compatible(self._result_source_identity(current), identity)
                and not state.workspace_clearing and not state.session_closing
                and (controller is None or (self._powgen_controller is controller
                     and watched is not None
                     and self._result_sources_compatible(self._result_source_identity(watched), identity))))

    def _result_open_current(self, owner: object, record: RunRecord, service: Any,
                             identity: tuple | None, controller: Any = None, run_id: str = "", *,
                             context: object | None = None) -> bool:
        return (getattr(self, "_result_open_owner", None) is owner
                and self.server.state.selected_run_uid == record.uid
                and (controller is None or self.server.state.powgen_selected_run_id == run_id)
                and self._result_source_current(record, service, identity, controller, run_id, context=context))

    @staticmethod
    def _copy_result_cache(target: RunRecord, cached: RunRecord) -> RunRecord:
        """Merge downloaded artifacts into fresh metadata without sharing mutable records."""
        result = target.model_copy(deep=True)
        if cached.output_dir:
            for name in ("output_dir", "result_status", "cache_manifest", "result_load_profile"):
                setattr(result, name, deepcopy(getattr(cached, name)))
            result.output_dataset_ids.update(cached.output_dataset_ids)
            if result.status == RunStatus.OK:
                result.stage, result.progress, result.message = cached.stage, cached.progress, cached.message
        if cached.publication_job_id or cached.published_output_dir or cached.publish_message:
            for name in ("publication_job_id", "publication_status", "publication_target",
                         "published_output_dir", "publish_message"):
                setattr(result, name, deepcopy(getattr(cached, name)))
        return result

    def _merge_refreshed_result(self, refreshed: RunRecord, current: RunRecord) -> RunRecord:
        if self._result_sources_compatible(self._result_source_identity(refreshed),
                                           self._result_source_identity(current)):
            return self._copy_result_cache(refreshed, current)
        # A metadata copy can still carry local paths from the replaced source.
        return refreshed.model_copy(deep=True, update={
            "output_dir": None, "cache_manifest": None, "result_status": ResultStatus.NOT_REQUESTED,
            "result_load_profile": {},
            "publication_job_id": None, "publication_status": None, "publication_target": None,
            "published_output_dir": None, "publish_message": "",
        })

    def _cache_result_record(self, original: RunRecord, loaded: RunRecord, service: Any,
                             identity: tuple | None, context: object) -> RunRecord | None:
        if not self._result_source_current(original, service, identity, context=context):
            return None
        result = self._copy_result_cache(self.records[original.uid], loaded)
        self.records[result.uid] = result
        if result.result_status == ResultStatus.READY:
            getattr(self, "_result_preview_sources", {}).pop(result.uid, None)
        elif result.result_status in {ResultStatus.STALE, ResultStatus.ERROR, ResultStatus.COLLECTING}:
            self._remember_incomplete_result(result, service, context, self._result_source_identity(result))
        controller = self._powgen_controller
        if controller is not None:
            for run_id, watched in tuple(controller.records.items()):
                if watched.uid == original.uid and self._result_sources_compatible(
                        self._result_source_identity(watched), identity):
                    controller.records[run_id] = self._copy_result_cache(watched, loaded)
        return result

    def _completed_result_identity(self, original: RunRecord, loaded: RunRecord,
                                   service: Any, identity: tuple | None, context: object) -> tuple | None:
        # Another waiter (for example the run monitor) may already have applied
        # the extra output associations resolved by this same transaction.
        loaded_identity = self._result_source_identity(loaded)
        if not self._result_sources_compatible(identity, loaded_identity):
            return None
        if self._result_source_current(original, service, loaded_identity, context=context):
            return loaded_identity
        return identity

    def _finish_result_open(self, owner: object, uid: str) -> None:
        if getattr(self, "_result_open_owner", None) is owner and self._opening_run_uid == uid:
            state = self.server.state
            state.selected_run_loading = False
            state.selected_result_load_message = ""
            self._opening_run_uid = None
            self._result_open_owner = None
            state.flush()

    def _display_result_preview(self, record: RunRecord, preview: Any, service: Any,
                                identity: tuple, context: object) -> bool:
        """Render an immutable partial view without publishing a canonical cache."""
        published = dict(preview.output_dataset_ids)
        source = (record.history_id, record.galaxy_job_id, published)
        if (not self._result_sources_compatible(identity, source)
                or not self._result_source_current(record, service, source, context=context)):
            return False
        private = record.model_copy(deep=True, update={
            "output_dir": str(preview.root), "output_dataset_ids": published,
            "cache_manifest": None, "result_status": ResultStatus.COLLECTING})
        self._remember_incomplete_result(record, service, context, source)
        with measure("view_prepare"):
            self._load_results(private, local_only=True, preview=True)
        self.server.state.selected_result_load_message = self.server.state.result_readiness_message
        self.server.state.flush()
        return True

    def _remember_incomplete_result(self, record: RunRecord, service: Any, context: object, source: tuple) -> None:
        pending = getattr(self, "_result_preview_sources", None)
        if pending is None:
            pending = self._result_preview_sources = {}
        pending[record.uid] = (service, context, source)

    def _result_preview_pending(self, uid: str) -> bool:
        pending = getattr(self, "_result_preview_sources", {}).get(uid)
        record = self.records.get(uid)
        if record is not None and record.result_status in {ResultStatus.STALE, ResultStatus.ERROR, ResultStatus.COLLECTING}:
            return True
        # An HDA replacement invalidates the pending view; it cannot grant
        # native authority. Only a current, verified canonical read clears it.
        return bool(pending is not None and record is not None
                    and pending[0] is self.service and pending[1] is self._result_context)

    def _result_actions_ready(self, uid: str | None = None) -> bool:
        """Partial display files never authorize native handoff or exports."""
        state = self.server.state
        uid = uid or state.selected_run_uid
        if (self._result_preview_pending(uid)
                or (state.result_owner_uid == uid and state.result_preview)):
            state.error_message = "Complete result files are not ready for downloads or handoffs from this view."
            state.flush()
            return False
        return True

    def _result_preview_enrichment_failed(self, message: str) -> None:
        state = self.server.state
        state.result_readiness_message = "Fit preview available; complete result loading is incomplete. Reopen results to retry."
        state.selected_result_load_error = str(message)
        state.flush()

    def _result_loading_progress(self, trace: ResultLoadTrace) -> None:
        """The caller checks selection ownership before exposing measurements."""
        try:
            state = self.server.state
            state.selected_result_load_rows = trace.rows()
            state.selected_result_load_elapsed = f"{trace.snapshot()['elapsed_seconds']:.1f} s observed"
            state.flush()
        except Exception:
            # Optional diagnostics must not fail a verified result transfer or
            # revoke its presentation if the client disconnects during a push.
            pass

    @asynccontextmanager
    async def _shared_result_read(self, original: RunRecord, captured: RunRecord,
                                  service: Any, *, context: object, force: bool = False,
                                  preview_ready: Any = None, load_progress: Any = None):
        """Share a private archive/publication transaction across every waiter."""
        identity = self._result_source_identity(captured)
        read_entry = None
        try:
            downloads = getattr(self, "_history_result_downloads", None)
            if downloads is None:
                downloads = self._history_result_downloads = {}
                self._history_result_download_lock = asyncio.Lock()
            entry = downloads.get(original.uid)
            reusable = not (entry is None or entry[1] is not service
                    or entry[2].cancelled() or (entry[2].done() and entry[2].exception())
                    or not any(self._result_sources_compatible(identity, source) for source in entry[4]["identities"])
                    or entry[4]["context"] is not context)
            previous = entry if reusable and force and not entry[4]["force"] else None
            if not reusable or previous is not None:
                trace = ResultLoadTrace(captured.galaxy_job_id or captured.uid)
                root = getattr(service, "output_root", None)
                if root is not None:
                    try:
                        trace.transfers = ResultTransfers(Path(root), captured.history_id, service=service)
                    except OSError:
                        pass  # Optional transfer reuse never prevents an ordinary read.
                async def collect() -> RunRecord | None:
                    prior = None
                    if previous is not None:
                        try:
                            with trace.activate("complete"), measure("canonical_wait"):
                                prior = await asyncio.shield(previous[2])
                        except Exception:
                            pass  # An explicit forced reload can retry a failed ordinary read.
                    with trace.activate("complete"), measure("canonical_wait"):
                        await self._history_result_download_lock.acquire()
                    try:
                        source = identity
                        if prior is not None:
                            source = self._completed_result_identity(original, prior, service, source, context)
                        if not self._result_source_current(original, service, source, context=context):
                            return None
                        private = self.records[original.uid].model_copy(deep=True)
                        if prior is not None:
                            private = self._copy_result_cache(private, prior)
                        collect_results = service.collect_results
                        if not force and not private.output_dir:
                            collect_results = getattr(service, "collect_results_for_display", collect_results)
                        with trace.activate("complete"):
                            if force:
                                private = await asyncio.to_thread(collect_results, private, force=True)
                            elif not private.output_dir:
                                private = await asyncio.to_thread(collect_results, private)
                            else:
                                repair = getattr(service, "repair_result_cache", None)
                                if callable(repair):
                                    private = await asyncio.to_thread(repair, private)
                        if not private.output_dir or (force and private.result_status == ResultStatus.ERROR):
                            raise RuntimeError(private.message or "Galaxy result collection is not ready; try opening this run again")
                    finally:
                        self._history_result_download_lock.release()
                    if not self._result_source_current(original, service, source, context=context):
                        return None
                    if not self._result_sources_compatible(source, self._result_source_identity(private)):
                        return None
                    if private.result_status == ResultStatus.READY:
                        with trace.activate("complete"), measure("export"):
                            private = await asyncio.to_thread(
                                self._publish_results_if_requested, private, service=service,
                                context=context, source_identity=source)
                    trace.mark("canonical_ready" if private.result_status == ResultStatus.READY else "canonical_incomplete")
                    private.result_load_profile = trace.profile()
                    entry[4]["identities"].append(self._result_source_identity(private))
                    return private
                entry = downloads[original.uid] = (
                    original, service, asyncio.create_task(collect()), identity,
                    {"waiters": 0, "force": force, "context": context, "identities": [identity], "trace": trace})
                entry[2].add_done_callback(lambda done: self._prune_history_result_download(original.uid, entry))
            def settled(_=None):
                tasks = [entry[2], entry[4].get("preview")]
                if all(task is None or task.done() for task in tasks):
                    if entry[4]["trace"].transfers is not None:
                        entry[4]["trace"].transfers.close()
                    root = getattr(service, "output_root", None)
                    if root is not None:
                        entry[4]["trace"].persist(Path(root))
            entry[2].add_done_callback(settled)
            read_entry = entry
            trace = entry[4]["trace"]
            if preview_ready is not None or load_progress is not None:
                trace.mark("open_requested")
            entry[4]["waiters"] += 1
            def progress():
                if load_progress is not None:
                    load_progress(trace)
            async def wait_for(*tasks):
                while True:
                    progress()
                    done, _ = await asyncio.wait(tasks, timeout=1., return_when=asyncio.FIRST_COMPLETED)
                    if done:
                        progress()
                        return done
            if preview_ready is not None and not force and not captured.output_dir:
                if self._result_source_current(original, service, identity, context=context):
                    self._remember_incomplete_result(original, service, context, identity)
                preview = entry[4].get("preview")
                if preview is None:
                    async def read_preview():
                        from .result_preview import collect_result_preview
                        if not self._result_source_current(original, service, identity, context=context):
                            return None
                        with trace.activate("preview"):
                            return await asyncio.to_thread(collect_result_preview, service, captured.model_copy(deep=True))
                    preview = entry[4]["preview"] = asyncio.create_task(read_preview())
                    # Preview failure falls back to the canonical collector;
                    # it is never a failure of the scientific job.
                    preview.add_done_callback(lambda done: None if done.cancelled() else done.exception())
                    preview.add_done_callback(settled)
                done = await wait_for(entry[2], preview)
                full_succeeded = (entry[2] in done and not entry[2].cancelled()
                                  and entry[2].exception() is None and entry[2].result() is not None
                                  and entry[2].result().result_status == ResultStatus.READY)
                if not full_succeeded:
                    try:
                        await wait_for(preview)
                        prepared = await asyncio.shield(preview)
                    except Exception:
                        prepared = None
                    if prepared is not None:
                        try:
                            with trace.activate("preview"):
                                presented = preview_ready(prepared)
                            if presented:
                                trace.mark("preview_display_queued")
                        except Exception:
                            # A partial renderer must not abandon the already
                            # running canonical result transaction.
                            pass
            await wait_for(entry[2])
            record = await asyncio.shield(entry[2])
            yield record
        finally:
            if read_entry is not None:
                read_entry[4]["waiters"] -= 1
                if read_entry[4]["waiters"] == 0:
                    root = getattr(service, "output_root", None)
                    if root is not None:
                        read_entry[4]["trace"].persist(Path(root))
                self._prune_history_result_download(original.uid, read_entry)

    async def _open_record_results_async(self, original: RunRecord, captured: RunRecord,
                                       owner: object, service: Any, *, context: object,
                                       refresh: bool = False, force: bool = False) -> None:
        state = self.server.state
        expected = original
        identity = self._result_source_identity(captured)
        def owns_selection():
            return self._result_open_current(owner, expected, service, identity, context=context)
        preview_shown = False
        trace = None
        def load_progress(current):
            nonlocal trace
            trace = current
            if owns_selection():
                self._result_loading_progress(current)
        def preview_ready(preview):
            nonlocal preview_shown
            if owns_selection() and state.workspace_view in {'results', 'plots', 'files'}:
                preview_shown = self._display_result_preview(expected, preview, service, identity, context)
            return preview_shown and state.result_owner_uid == expected.uid and state.result_preview
        try:
            if refresh:
                record = await asyncio.to_thread(service.refresh, captured)
                if not owns_selection():
                    return
                current = self.records[original.uid]
                record = self._merge_refreshed_result(record, current)
                self.records[record.uid] = expected = record
                identity = self._result_source_identity(record)
                controller = self._powgen_controller
                if controller is not None:
                    for run_id, watched in tuple(controller.records.items()):
                        if watched.uid == original.uid and self._result_sources_compatible(
                                self._result_source_identity(watched), self._result_source_identity(current)):
                            controller.records[run_id] = record.model_copy(deep=True)
                self._select_record(record)
                self._sync_runs()
                if record.status != RunStatus.OK:
                    if state.workspace_view in {'monitor','results','plots','files'}:
                        state.workspace_view = "monitor"
                    return
                captured = record.model_copy(deep=True)
            async with self._shared_result_read(expected, captured, service, context=context,
                                                force=force, preview_ready=preview_ready, load_progress=load_progress) as record:
                if record is not None:
                    identity = self._completed_result_identity(expected, record, service, identity, context)
                if record is None or not owns_selection():
                    return
                record = self._cache_result_record(expected, record, service, identity, context)
                if record is None:
                    return
                self.records[record.uid] = expected = record
                identity = self._result_source_identity(record)
                self._sync_runs()
                # Cache a completed read without replacing a newer workspace.
                if state.workspace_view not in {"results", "plots", "files"}:
                    return
                self._select_record(record)
                if preview_shown and record.result_status != ResultStatus.READY:
                    self._result_preview_enrichment_failed(record.message)
                    return
                with trace.activate("display"), measure("view_prepare"):
                    self._load_results(record)
                if not owns_selection():
                    return
                if state.result_owner_uid == record.uid:
                    trace.mark("canonical_display_queued")
                record.result_load_profile = trace.profile()
                load_progress(trace)
                state.active_page = "results"
                state.notice = (record.message if record.result_status == ResultStatus.STALE else
                                f"Reloaded the canonical result archive for {record.name}." if force else
                                f"Showing results for {record.name}.")
        except Exception as exc:
            if owns_selection() and preview_shown and state.result_preview:
                self._result_preview_enrichment_failed(str(exc))
            elif owns_selection() and state.workspace_view == "results":
                message = f"Could not load results for {original.name}: {exc}"
                state.active_page = "runs"
                state.workspace_view = "monitor"
                state.error_message = message
                state.selected_run_message = message
                state.selected_result_load_error = message
        finally:
            self._finish_result_open(owner, original.uid)

    @staticmethod
    def _result_display_state(record: RunRecord) -> tuple:
        return (RadarPdNovaApp._result_source_identity(record), record.output_dir,
                record.cache_manifest.model_dump(mode="json") if record.cache_manifest else None)

    def _rendered_result_current(self, record: RunRecord) -> bool:
        binding = getattr(self, "_result_display_binding", None)
        return (self.server.state.result_owner_uid == record.uid
                and binding is not None and binding[0] is self.service
                and binding[1] is getattr(self, "_result_context", None)
                and binding[2:] == self._result_display_state(record))

    def _load_results(self, record: RunRecord, *, local_only: bool = False, preview: bool = False) -> None:
        state = self.server.state
        service, context = self.service, getattr(self, "_result_context", None)
        source = self._result_source_identity(record)
        selected_uid = str(getattr(state, "selected_run_uid", "") or "")
        registered = record.uid in self.records
        def current():
            if (self.service is not service or getattr(self, "_result_context", None) is not context
                    or (selected_uid and state.selected_run_uid != selected_uid)
                    or (state.selected_run_uid and state.selected_run_uid != record.uid)
                    or not self._result_sources_compatible(source, self._result_source_identity(record))):
                return False
            live = self.records.get(record.uid)
            return (not registered if live is None else
                    self._result_sources_compatible(source, self._result_source_identity(live)))
        if selected_uid and selected_uid != record.uid:
            return
        # Every synchronous render reads local files. Missing observations and
        # declared collections are repaired by the shared background read.
        # Prepare the replacement before clearing a visible fit. A failed full
        # view must not destroy the independently prepared preview.
        reader = getattr(service, "cached_result_payload", None)
        payload = (reader if callable(reader) else GalaxyService.cached_result_payload)(record)
        result_document = payload.get("summary") or {}
        root = record.local_output_dir
        if root is None:
            # Selecting an uncollected single run still leaves the prior Live
            # analysis scope, without clearing a displayed fit prematurely.
            if not current():
                return
            if not local_only and not preview:
                self._refinement_maybe_refresh()
            if current():
                self._activate_post_analysis_scope(
                    "single:" + record.uid, record.config.post_analysis if record.config is not None else None)
            return
        view = build_result_view(result_document, root, submitted_mode=record.mode.value).to_state()
        checkpoints = [] if preview else self._launchable_checkpoint_rows(record, view["checkpoints"])
        tables = [] if preview else view["tables"]
        primary_table = next((item for item in tables if item.get("primary")), tables[0] if tables else None)
        selected_table = primary_table["path"] if primary_table else ""
        table_rows, table_headers, table_notice = self._table_display_data(selected_table)
        selected_plot = view["primary_plot_path"] or (view["plots"][0]["path"] if view["plots"] else "")
        figure = None
        if self._primary_plot_widget is not None or self._plot_widget is not None:
            rendered = load_plot_with_fallback(view["plots"], selected_plot) if view["plots"] else None
            if rendered is not None:
                rendered_path, _, figure = rendered
                if rendered_path != selected_plot:
                    view["warnings"] = [*view["warnings"],
                        "The preferred plot payload was incomplete; NOVA displayed the next valid ranked fit."]
                selected_plot = rendered_path
            else:
                figure = figure_for_payload({})
                if view["plots"]:
                    view["warnings"] = [*view["warnings"],
                        "NOVA found plot metadata but none of the ranked payloads could be rendered."]
        if not current():
            return
        if not local_only and not preview:
            self._refinement_maybe_refresh()
        if not current():
            return
        self._activate_post_analysis_scope(
            "single:" + record.uid, record.config.post_analysis if record.config is not None else None)
        if not current():
            return
        # Widget transport can flush callbacks or fail. Keep the working view
        # and its gates until both replacement figures have been accepted.
        if self._primary_plot_widget is not None:
            with measure("view_transport"):
                self._primary_plot_widget.update(figure)
        if not current():
            return
        if self._plot_widget is not None:
            with measure("view_transport"):
                self._plot_widget.update(figure)
        if not current():
            return
        self._reset_result_state()
        if record.config is not None:
            state.scan_interpretation = record.config.scan_interpretation.model_dump(mode="json")
        # A single fit has its own result page. Preserve the live experiment's
        # history rather than replaying its trend/transition tools on one point.
        state.viewed_run_mode = record.mode.value
        state.viewed_output_profile = record.output_profile
        state.viewed_run_name = record.name
        state.viewed_run_mode = view["mode"]
        state.result_metrics = view["metrics"]
        state.result_review_status = view["review_status"]
        state.summary_cards = view["metrics"]
        state.result_warnings = view["warnings"]
        state.phase_rows = view["phases"]
        state.phase_total = view["phase_total"]
        state.table_options = tables
        state.selected_table = selected_table
        state.table_rows = table_rows
        state.table_headers = table_headers
        state.table_preview_notice = table_notice
        state.plot_options = view["plots"]
        state.primary_plot_path = view["primary_plot_path"]
        state.file_groups = view["file_groups"]
        state.checkpoint_rows = checkpoints
        state.gpx_rows = [] if preview else view["checkpoints"]
        state.rapid_coarse_rows = view["rapid_stages"]["coarse_search"]
        state.rapid_nudge_rows = view["rapid_stages"]["lattice_nudge"]
        state.rapid_pattern_rows = view["rapid_stages"]["pattern_scoring"]
        state.rapid_final_rows = view["rapid_stages"]["final_refinement"]
        state.top_refinements = view["top_refinements"]
        state.solution_rows = view["rapid_stages"]["final_refinement"]
        state.solution_headers = [
            {"title": "Rank", "key": "rank"},
            {"title": "Hypothesis", "key": "hypothesis"},
            {"title": "Rwp", "key": "rwp"},
            {"title": "Phase fractions", "key": "phase_fractions"},
        ]
        state.full_progression = view["full_progression"]
        state.full_model_rows = view["full_models"]
        state.artifact_options = [
            {"title": f"{group['name']} / {item['name']} ({item['size']})", "path": item["path"]}
            for group in view["file_groups"]
            for item in group["files"]
        ]
        if preview:
            state.file_groups = []
            state.artifact_options = []
            state.table_options = []
        counts: dict[str, int] = {}
        for item in state.plot_options:
            counts[item["category"]] = counts.get(item["category"], 0) + 1
        state.plot_groups = [{"name": name, "count": count} for name, count in counts.items()]
        if state.plot_options:
            state.selected_plot = selected_plot
            state.gallery_selected_plot = state.selected_plot
        if state.artifact_options:
            state.selected_artifact = state.artifact_options[0]["path"]
        if state.checkpoint_rows:
            state.selected_checkpoint = next(
                (item["id"] for item in state.checkpoint_rows if item.get("handoff_available")),
                "",
            )
        if state.rapid_final_rows:
            state.selected_hypothesis = state.rapid_final_rows[0]["rank"]
            state.comparison_hypothesis = (
                state.rapid_final_rows[1]["rank"] if len(state.rapid_final_rows) > 1 else None
            )
        self._sync_workspace_options(view["mode"])
        state.result_owner_uid = record.uid
        state.result_preview = preview
        state.result_actions_pending = preview or self._result_preview_pending(record.uid) or record.result_status in {
            ResultStatus.STALE, ResultStatus.ERROR, ResultStatus.COLLECTING}
        state.result_readiness_message = (
            "Fit ready; loading the complete archive and saved projects. Downloads and handoffs from this view will be available when loading finishes."
            if preview else "Complete result loading is incomplete. Reopen results to retry downloads and handoffs from this view."
            if state.result_actions_pending else "")
        self._sync_selected_run_badge()
        self._result_display_binding = (service, context,
                                        *self._result_display_state(record))
        # Commit all presentation fields and their owner together. Table and
        # selection listeners must never receive an intermediate empty owner.
        state.flush()

    def _launchable_checkpoint_rows(
        self,
        record: RunRecord,
        checkpoints: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Expose a GSAS-II action only when a real GPX source is reachable."""

        if (self._result_preview_pending(record.uid)
                or record.result_status in {ResultStatus.STALE, ResultStatus.ERROR, ResultStatus.COLLECTING}):
            return []

        rows = list(checkpoints or [])
        if not rows:
            return []
        collection_id = str(record.output_dataset_ids.get("gpx_projects") or "").strip()

        launchable: list[dict[str, Any]] = []
        for item in rows:
            local_path = Path(str(item.get("path") or ""))
            local_available = (
                bool(item.get("local_available"))
                and local_path.suffix.casefold() == ".gpx"
                and local_path.is_file()
            )
            if not local_available and not collection_id:
                continue
            launchable.append(
                {
                    **item,
                    "local_available": local_available,
                    "handoff_available": True,
                }
            )
        return launchable

    def _reset_result_state(self) -> None:
        state = self.server.state
        self._result_display_binding = None
        state.result_owner_uid = ""
        state.result_preview = False
        state.result_actions_pending = False
        state.result_readiness_message = ""
        state.summary_cards = []
        state.result_metrics = []
        state.result_review_status = ""
        self._sync_selected_run_badge()
        state.result_warnings = []
        state.phase_rows = []
        state.phase_total = "-"
        state.viewed_output_profile = ""
        state.table_options = []
        state.selected_table = ""
        state.table_rows = []
        state.table_headers = []
        state.table_preview_notice = ""
        state.plot_options = []
        state.selected_plot = ""
        state.gallery_selected_plot = ""
        state.primary_plot_path = ""
        state.plot_groups = []
        state.artifact_options = []
        state.selected_artifact = ""
        state.file_groups = []
        state.file_search = ""
        state.show_technical_files = False
        state.gpx_rows = []
        state.checkpoint_rows = []
        state.selected_checkpoint = ""
        state.solution_rows = []
        state.solution_headers = []
        state.rapid_coarse_rows = []
        state.rapid_nudge_rows = []
        state.rapid_pattern_rows = []
        state.rapid_final_rows = []
        state.top_refinements = []
        state.full_progression = []
        state.full_model_rows = []
        state.selected_hypothesis = None
        state.comparison_hypothesis = None
        state.result_tab = "overview"

    @staticmethod
    def _table_display_data(path: str) -> tuple[list[dict[str, Any]], list[dict[str, str]], str]:
        rows = read_table(path, limit=501) if path else []
        truncated = len(rows) > 500
        notice = (
            "Preview limited to 500 rows. Download the published table from Run File Browser for the complete file."
            if truncated
            else ""
        )
        keys = list(rows[0].keys()) if rows else []
        headers = [{"title": key.replace("_", " ").title(), "key": key} for key in keys]
        return rows[:500], headers, notice

    def _table_changed(self, path: str | None = None, **_: Any) -> None:
        path = path or self.server.state.selected_table
        if path:
            self.server.state.selected_table = path
        rows, headers, notice = self._table_display_data(path)
        self.server.state.table_rows = rows
        self.server.state.table_headers = headers
        self.server.state.table_preview_notice = notice
        self.server.state.flush()

    def _primary_plot_changed(self, path: str | None = None, **_: Any) -> None:
        path = path or self.server.state.selected_plot
        if not path or self._primary_plot_widget is None:
            return
        selected = load_plot_with_fallback(self.server.state.plot_options, path)
        if selected is None:
            self._primary_plot_widget.update(figure_for_payload({}))
            self.server.state.result_warnings = [
                *list(self.server.state.result_warnings),
                "NOVA found plot metadata but none of the ranked payloads could be rendered.",
            ]
            return
        selected_path, _, figure = selected
        self.server.state.selected_plot = selected_path
        self._primary_plot_widget.update(figure)
        if selected_path != path:
            self.server.state.result_warnings = [
                *list(self.server.state.result_warnings),
                "The preferred plot payload was incomplete; NOVA displayed the next valid ranked fit.",
            ]

    def _gallery_plot_changed(self, path: str | None = None, **_: Any) -> None:
        path = path or self.server.state.gallery_selected_plot
        if not path or self._plot_widget is None:
            return
        selected = load_plot_with_fallback(self.server.state.plot_options, path)
        if selected is None:
            self._plot_widget.update(figure_for_payload({}))
            return
        selected_path, _, figure = selected
        self.server.state.gallery_selected_plot = selected_path
        self._plot_widget.update(figure)

    def _plot_changed(self, path: str | None = None, **_: Any) -> None:
        """Backward-compatible alias for existing callbacks and tests."""

        self._primary_plot_changed(path)

    def download_artifact(self, path: str | None = None, **_: Any) -> None:
        if not self._result_actions_ready():
            return
        path = Path(str(path or self.server.state.selected_artifact or ""))
        if not path.is_file():
            self.server.state.error_message = "The selected artifact is no longer available in this NOVA session."
            return
        mime = {
            ".html": "text/html",
            ".json": "application/json",
            ".csv": "text/csv",
            ".txt": "text/plain",
            ".yaml": "application/yaml",
            ".yml": "application/yaml",
            ".zip": "application/zip",
            ".gpx": "application/octet-stream",
            ".cif": "chemical/x-cif",
            ".png": "image/png",
            ".svg": "image/svg+xml",
        }.get(path.suffix.lower(), "application/octet-stream")
        self.download_file(path.name, mime, path.read_bytes())

    def download_checkpoint(self, **_: Any) -> None:
        if not self._result_actions_ready():
            return
        selected = str(self.server.state.selected_checkpoint or "")
        checkpoint = next(
            (
                item
                for item in self.server.state.checkpoint_rows or []
                if str(item.get("id") or "") == selected or str(item.get("path") or "") == selected
            ),
            {},
        )
        path = str(checkpoint.get("path") or "")
        if not path:
            self.server.state.error_message = (
                "This GPX is available in Galaxy for GSAS-II, but no downloadable copy was included in the local result bundle."
            )
            self.server.state.flush()
            return
        self.download_artifact(path)

    def _absolute_launch_url(self, launch_url: str) -> str:
        if launch_url.startswith("/"):
            return f"{self.service.galaxy_url}{launch_url}"
        return launch_url

    def _activity_row(self, action: UtilityActionRecord) -> dict[str, Any]:
        run = self.records.get(action.associated_run_uid or "")
        launch_url = self._absolute_launch_url(action.outputs.get("launch_url", ""))
        if not launch_url and action.status == RunStatus.OK:
            preferred = next(
                (
                    action.outputs[key]
                    for key in (
                        "comparison_report",
                        "handoff_report",
                        "library_archive",
                        "config_output",
                        "resolution_metadata",
                    )
                    if action.outputs.get(key)
                ),
                "",
            )
            if preferred:
                launch_url = f"{self.service.galaxy_url}/datasets/{preferred}/display"
        return {
            "uid": action.uid,
            "name": action.name,
            "status": (('Status unknown · last observed ' + action.status.value.title())
                       if action.galaxy_job_id else 'Submission unknown')
                      if action.observation_uncertain else action.status.value.title(),
            "run_name": run.name if run else "",
            "job_id": (action.galaxy_job_id or "pending")[:8],
            "message": action.message,
            "launch_url": launch_url,
            "can_retry": bool(action.status == RunStatus.ERROR and action.galaxy_job_id
                              and not action.observation_uncertain),
        }

    def _sync_activities(self) -> None:
        self.server.state.activity_rows = [
            self._activity_row(action)
            for action in sorted(self.utility_actions.values(), key=lambda item: item.created_utc, reverse=True)
        ]

    def _register_utility(self, action: UtilityActionRecord) -> None:
        self.utility_actions[action.uid] = action
        self._sync_activities()
        self.server.state.flush()

    def _schedule_utility(self, coroutine: Any, name: str) -> None:
        try:
            task = asyncio.create_task(coroutine, name=name)
        except RuntimeError as exc:
            self.server.state.error_message = str(exc)
            return
        self._utility_tasks.add(task)
        task.add_done_callback(self._utility_tasks.discard)

    async def _submit_utility_action(
        self,
        *,
        tool_id: str,
        name: str,
        inputs: dict[str, Any],
        associated_run_uid: str | None = None,
        library_context: dict[str, Any] | None = None,
    ) -> UtilityActionRecord | None:
        cancel_event = threading.Event()
        action = None
        try:
            action = await asyncio.to_thread(
                self.service.submit_utility,
                tool_id=tool_id,
                name=name,
                inputs=inputs,
                associated_run_uid=associated_run_uid,
                cancel_event=cancel_event,
            )
            if library_context is not None:
                if not hasattr(self, "_library_action_contexts"):
                    self._library_action_contexts = {}
                self._library_action_contexts[action.uid] = dict(library_context)
            self._register_utility(action)
            await self._monitor_utility(action)
            return action
        except asyncio.CancelledError:
            cancel_event.set()
            raise
        except Exception as exc:
            from .galaxy_service import _redact_runner_secrets
            detail = ' '.join(_redact_runner_secrets(str(exc)).split())[:300]
            detail = re.sub(r'(?i)(\bbearer\s+)[^\s,;]+', r'\1[redacted]', detail)
            if action is None:
                action = UtilityActionRecord(
                    uid=f"utility-{uuid.uuid4().hex}", tool_id=tool_id, name=name,
                    associated_run_uid=associated_run_uid, inputs=inputs,
                    status=RunStatus.ERROR, observation_uncertain=True,
                )
                message = ('Galaxy did not confirm the submission. The job may exist; '
                           'check Galaxy History before trying again.')
            else:
                action.observation_uncertain = True
                message = (f"Monitoring stopped for Galaxy job {action.galaxy_job_id or 'unknown'}. "
                           'Its status is unknown; check the existing job in Galaxy History before trying again.')
            action.message = message + (f' Details: {detail}' if detail else '')
            self._register_utility(action)
            self.server.state.error_message = action.message
            return None

    async def _monitor_utility(self, action: UtilityActionRecord) -> None:
        terminal = {RunStatus.OK, RunStatus.ERROR, RunStatus.CANCELLED}
        entrypoint_announced = False
        while action.status not in terminal:
            await asyncio.sleep(2.0)
            try:
                action = await asyncio.to_thread(self.service.refresh_utility, action)
            except Exception as exc:
                action.message = str(exc)
            if action.tool_id == GSASII_INTERACTIVE_TOOL_ID:
                self.server.state.gsasii_status_message = (
                    action.message or "Waiting for NDIP to allocate the GSAS-II desktop."
                )
                if entrypoint_announced and action.status not in terminal and not action.outputs.get('launch_url'):
                    self.server.state.gsasii_session_status = 'starting'
                    self.server.state.gsasii_launch_url = ''
                    entrypoint_announced = False
            self._register_utility(action)
            if action.outputs.get("launch_url") and not entrypoint_announced:
                entrypoint_announced = True
                await self._utility_ready(action)
        if action.status == RunStatus.OK:
            await self._utility_completed(action)
        elif action.tool_id == GSASII_INTERACTIVE_TOOL_ID:
            state = self.server.state
            state.gsasii_launch_url = ""
            state.gsasii_session_status = "closed" if action.status == RunStatus.CANCELLED else "error"
            state.gsasii_status_message = action.message or "The GSAS-II session failed to start."
            if action.status == RunStatus.ERROR:
                state.error_message = action.message or "The GSAS-II session failed to start."
            else:
                state.notice = "GSAS-II session stopped. Check Galaxy History for saved project outputs; unsaved changes may be unavailable."
            state.flush()

    async def _utility_ready(self, action: UtilityActionRecord) -> None:
        state = self.server.state
        if action.tool_id == GSASII_INTERACTIVE_TOOL_ID:
            state.gsasii_launch_url = self._absolute_launch_url(action.outputs.get("launch_url", ""))
            state.gsasii_session_status = "ready"
            state.gsasii_status_message = "GSAS-II is ready. Open the desktop session to continue refinement."
            state.notice = "GSAS-II is ready. Open the desktop session to continue refinement."
        elif action.tool_id == RESULT_EXPLORER_TOOL_ID:
            state.notice = "Result Explorer is ready; open it from Companion-tool activity."
        self._sync_activities()
        state.flush()

    async def _utility_completed(self, action: UtilityActionRecord) -> None:
        state = self.server.state
        if action.tool_id == LIBRARY_BUILDER_TOOL_ID and action.outputs.get("library_archive"):
            owner_context = getattr(self, "_library_action_contexts", {}).get(action.uid)
            owner = deepcopy(owner_context or {})
            state = LibraryDraft(self.server.state, owner.get("workflow", "single"))
            if not self._library_build_owner_current(action, owner_context, owner):
                self._remember_history_dataset(action.outputs["library_archive"], action.name + ".zip", "candidate_library")
                return
            manifest: dict[str, Any] = {}
            manifest_id = action.outputs.get("library_manifest")
            state.library_builder_status = "verifying"
            state.library_builder_message = "Build completed; verifying the published library manifest..."
            state.flush()

            def retry_manifest(reason: str) -> None:
                if not self._library_build_owner_current(action, owner_context, owner):
                    return
                state.library_builder_message = (
                    f"Build completed; the manifest read was unavailable ({reason}). "
                    "Checking the same output once more; the library will not be rebuilt."
                )
                state.flush()

            manifest_error = ""
            try:
                manifest = await read_library_manifest(
                    self.service._dataset_document, manifest_id, on_retry=retry_manifest
                )
                built = library_manifest_phase_count(manifest)
            except asyncio.CancelledError:
                if self._library_build_owner_current(action, owner_context, owner):
                    state.library_builder_active = False
                    state.library_builder_status = "interrupted"
                    state.library_builder_message = "Library verification was interrupted. The completed outputs remain in History; no library was selected."
                    state.flush()
                raise
            except LibraryManifestReadError as exc:
                built = 0
                manifest_error = (
                    f"The build completed, but its manifest could not be read: {exc} "
                    "The library was not selected. Inspect the existing manifest and build log in History; do not rebuild it."
                )
            except ValueError as exc:
                built = 0
                manifest_error = (
                    f"The completed library manifest could not be verified: {exc} "
                    "The library was not selected; inspect the existing manifest and build log."
                )
            self._complete_candidate_library(action, owner_context, owner, manifest, built, manifest_error)
        elif action.tool_id == SNS_RESOLVER_TOOL_ID:
            pattern_id = action.outputs.get("pattern")
            profile_id = action.outputs.get("instrument_profile")
            if pattern_id and profile_id:
                state.input_source = "galaxy"
                state.history_data_id = pattern_id
                state.history_instrument_id = profile_id
                metadata: dict[str, Any] = {}
                metadata_id = action.outputs.get("resolution_metadata")
                if metadata_id:
                    try:
                        metadata = await asyncio.to_thread(self.service._dataset_document, metadata_id)
                        metadata = metadata or {}
                    except Exception:
                        metadata = {}
                state.sns_resolution = {
                    "status": "ready",
                    "pattern": Path(str(metadata.get("resolved_pattern") or "diffraction pattern")).name,
                    "profile": Path(str(metadata.get("resolved_instrument") or "instrument profile")).name,
                    "bank": str(metadata.get("bank") or action.inputs.get("source|bank") or state.bank or "resolved"),
                    "provenance": " / ".join(
                        str(value)
                        for value in (metadata.get("instrument"), metadata.get("ipts"), metadata.get("run"))
                        if value
                    )
                    or "SNS archive",
                }
                state.notice = "SNS input resolved and selected from Galaxy History."
        elif action.tool_id == GPX_HANDOFF_TOOL_ID:
            state.notice = "The selected GSAS-II checkpoint is ready in Galaxy History."
        elif action.tool_id == GSASII_INTERACTIVE_TOOL_ID:
            state.gsasii_launch_url = ""
            state.gsasii_session_status = "closed"
            state.gsasii_status_message = "GSAS-II session closed. Check Galaxy History for saved project outputs; unsaved changes may be unavailable."
            state.notice = state.gsasii_status_message
        elif action.tool_id == COMPARE_SERIES_TOOL_ID:
            state.notice = "Series comparison completed; open its report from Companion-tool activity."
        elif action.tool_id == RESULT_EXPLORER_TOOL_ID:
            state.notice = "Result Explorer is ready; open it from Companion-tool activity."
        if action.tool_id == LIBRARY_BUILDER_TOOL_ID and action.outputs.get("library_archive"):
            self._remember_history_dataset(action.outputs["library_archive"], action.name + ".zip", "candidate_library")
        else:
            self.refresh_history()
        self._sync_activities()
        state.flush()

    def _remember_history_dataset(self, dataset_id: str, name: str, role: str) -> None:
        """Expose a just-created immutable input without a blocking History search."""
        self._apply_history_page([{"id": str(dataset_id), "name": name, "display_name": name,
                                  "role": role, "state": "ok", "generated": True}], append=True)

    def save_current_configuration(self, submission_payload: dict[str, Any] | None = None, **_: Any) -> None:
        state = self.server.state
        try:
            config = self._configuration(submission_payload)
        except Exception as exc:
            state.error_message = str(exc)
            state.flush()
            return

        state.error_message = ""
        state.flush()

        async def save() -> None:
            try:
                action = await asyncio.to_thread(self.service.save_configuration, config)
                self._register_utility(action)
                state.error_message = ""
                state.notice = "Reusable configuration saved to Galaxy History."
                self.refresh_history()
                state.flush()
            except Exception as exc:
                state.error_message = f"Could not save configuration: {exc}"
                state.flush()

        self._schedule_utility(save(), "radar-save-configuration")

    def _clear_inactive_library_build_error(self, draft: LibraryDraft) -> None:
        if (draft.database_source in {'archive', 'builtin'} and not draft.library_builder_active
                and draft.library_builder_status == 'error'):
            # The failed job remains in Activities; it does not describe the
            # selected archive or built-in library.
            draft.library_builder_status = 'idle'
            draft.library_builder_message = ''
            draft.library_builder_error = {}
            draft.library_builder_progress = 0

    def _invalidate_library_review(self, context: str = 'single') -> None:
        from .library_setup import library_source_key
        draft=LibraryDraft(self.server.state,context)
        self._clear_inactive_library_build_error(draft)
        current=library_source_key(draft)
        if getattr(draft,'library_review_source','') != current:
            getattr(self,'_library_review_tokens',{}).pop(context,None)
            draft.library_review={}
            draft.library_review_preview={}
            draft.library_review_source=''
            draft.library_review_message=''
            draft.library_review_filter=''
            draft.library_review_loading=False

    def review_candidate_library(self, context: str = 'single', **_) -> None:
        from .library_setup import library_source_key, inspect_library_review
        draft=LibraryDraft(self.server.state,context)
        if getattr(draft,'library_review_loading',False):return
        signature=library_source_key(draft)
        if draft.database_source!='archive':return
        identifier=str(getattr(draft,'history_database_id','') or '')
        local=str(getattr(draft,'database_archive_path','') or '')
        source=str(draft.library_archive_source)
        tokens=getattr(self,'_library_review_tokens',None)
        if tokens is None:tokens=self._library_review_tokens={}
        token=object();tokens[context]=token
        draft.library_review_loading=True
        draft.library_review_message='Reading the selected library manifest and source hashes...'
        draft.flush()

        async def inspect():
            try:
                if source=='galaxy':
                    if not identifier:raise ValueError('Choose a library archive first')
                    preview=await asyncio.to_thread(self.service.inspect_library_review,identifier)
                else:
                    if not local:raise ValueError('Choose a library archive first')
                    preview=await asyncio.to_thread(inspect_library_review,local)
                if tokens.get(context) is not token or library_source_key(draft)!=signature:return
                draft.library_review_preview={**preview,'source_key':signature}
                self._clear_inactive_library_build_error(draft)
                draft.library_review_message=(
                    'Unverified archive declaration: review the listed source failures and bounded occupancy allowance. Actual affected sites remain unknown until native source validation. Values must remain unchanged; this does not certify specimen composition.'
                    if preview['requires_review'] else 'The archive declares no source failures or occupancy allowance. This is not a crystallographic validation.')
            except Exception as exc:
                if tokens.get(context) is token and library_source_key(draft)==signature:
                    draft.library_review_message=f'Library review failed: {exc}'
            finally:
                if tokens.get(context) is token:
                    tokens.pop(context,None)
                    draft.library_review_loading=False
                    draft.flush()
        self._schedule_utility(inspect(),'radar-library-review')

    def approve_candidate_library_review(self, context: str = 'single', **_) -> None:
        from .library_setup import library_source_key, activation_for_review
        draft=LibraryDraft(self.server.state,context)
        preview=getattr(draft,'library_review_preview',{}) or {}
        current=library_source_key(draft)
        if not preview or preview.get('source_key')!=current or getattr(draft,'library_review_loading',False):return
        draft.library_review={**activation_for_review(preview),'source_key':current}
        draft.library_review_source=current
        draft.library_review_message='Bounded library policy permitted for this configuration. Native validation must verify the original source before analysis; this is not certification. Replacing the library invalidates this permission.'
        draft.flush()

    def build_candidate_library(self, context: str = "single", **_: Any) -> None:
        state = LibraryDraft(self.server.state, context)
        if state.library_builder_active or (context == "live" and (self.server.state.powgen_monitoring or self.server.state.live_launch_busy)):
            return
        build_signature = state.signature()
        radiation = str(state.radiation or "neutron")
        cif_ids = [str(item) for item in state.library_builder_cif_ids or []]
        local_paths = [str(item) for item in state.library_builder_local_paths or []]
        if not cif_ids and not local_paths:
            state.library_builder_message = 'Select at least one CIF file or ZIP archive before building the candidate library.'
            state.flush()
            return

        library_name = re.sub(r"[^A-Za-z0-9_. -]+", "_", str(state.library_builder_name or "")).strip(" ._")
        if not library_name:
            state.error_message = "Enter a library name before building."
            return
        library_mode = "augmented" if state.database_source == "custom_augmented" else "mini"
        rounding=bool(getattr(state,'library_builder_allow_rounding',False))
        rounding_note=str(getattr(state,'library_builder_rounding_note','') or '').strip()
        if rounding and not rounding_note:
            state.library_builder_message='Enter a review note before allowing occupancy rounding.'
            state.flush()
            return
        generation = uuid.uuid4().hex
        state.library_builder_generation = generation
        state.library_builder_partial_review = {}
        source_signature = library_review_signature(state)
        state.library_builder_mode = library_mode
        state.library_builder_active = True
        state.library_builder_status = "uploading"
        state.library_builder_progress = 5
        state.library_builder_built_count = 0
        state.library_builder_skipped_count = 0
        state.library_builder_failure_rows = []
        state.library_builder_requested_count = 0
        state.library_builder_duplicate_count = 0
        state.library_builder_duplicate_rows = []
        state.library_builder_message = "Preparing CIF structures for Galaxy…"
        state.library_builder_error = {}
        state.library_builder_failure_search = ""
        state.flush()

        async def build() -> None:
            try:
                if rounding:
                    supported=await asyncio.to_thread(self.service.tool_has_input,LIBRARY_BUILDER_TOOL_ID,'reviewed_occupancy_excess')
                    if not supported:
                        raise ValueError('The installed Library Builder does not support reviewed occupancy rounding. Strict builds remain available; a compatible builder wrapper and backend are required.')
                state.library_builder_message = "Validating and deduplicating selected CIF and ZIP sources..."
                state.library_builder_progress = 12
                state.flush()

                def prepare_bundle() -> tuple[Path, dict[str, Any]]:
                    with tempfile.TemporaryDirectory(prefix="radar_pd_history_cifs_") as temporary:
                        combined_paths = list(local_paths)
                        for index, dataset_id in enumerate(dict.fromkeys(cif_ids), start=1):
                            metadata = self.service._dataset_metadata(dataset_id)
                            original_name = Path(str(metadata.get("name") or f"history_{index}.cif").replace("\\", "/")).name
                            if not original_name.lower().endswith(".cif"):
                                original_name = f"{original_name}.cif"
                            target = Path(temporary) / f"{index:05d}_{original_name}"
                            self.service._download_dataset(dataset_id, target)
                            combined_paths.append(str(target))
                        return build_cif_source_archive(combined_paths, library_name)

                bundle_path, bundle_stats = await asyncio.to_thread(prepare_bundle)
                if state.library_builder_generation != generation:
                    return
                preflight = {
                    "requested_count": int(bundle_stats.get("source_count") or
                        int(bundle_stats.get("cif_count") or 0) + int(bundle_stats.get("skipped_count") or 0)),
                    "skipped_count": int(bundle_stats.get("skipped_count") or 0),
                    "failure_rows": list(bundle_stats.get("failure_rows") or bundle_stats.get("failures") or []),
                }
                preflight_outcome = library_build_outcome({}, int(bundle_stats.get("cif_count") or 0), preflight)
                state.library_builder_elements = list(bundle_stats.get("elements") or [])
                state.library_builder_unknown_elements = int(bundle_stats.get("unknown_elements") or 0)
                state.library_builder_requested_count = preflight_outcome["requested_count"]
                state.library_builder_skipped_count = preflight_outcome["skipped_count"]
                state.library_builder_failure_rows = preflight_outcome["failure_rows"]
                state.library_builder_duplicate_count = preflight_outcome["duplicate_count"]
                state.library_builder_duplicate_rows = preflight_outcome["duplicate_rows"]
                state.library_builder_message = (
                    f"Uploading one validated bundle containing {int(bundle_stats.get('cif_count') or 0):,} unique CIF(s)..."
                )
                state.library_builder_progress = 24
                state.flush()
                _, archive_id = await asyncio.to_thread(
                    self.service._upload_one,
                    "library_cif_bundle",
                    str(bundle_path),
                    "CIF source bundle",
                )
                if state.library_builder_generation != generation:
                    return
                source_inputs = {"cif_archive": {"dataset_id": archive_id}}
                state.library_builder_status = "building"
                state.library_builder_progress = 35
                state.library_builder_message = f"Building {library_name} in Galaxy..."
                state.flush()
            except asyncio.CancelledError:
                self._interrupt_candidate_library(state, generation)
                raise
            except Exception as exc:
                if state.library_builder_generation != generation:
                    return
                state.library_builder_active = False
                if self._record_library_build_failure(state, f"Could not prepare the CIF inputs: {exc}",
                        dict(workflow=context, signature=build_signature, source_signature=source_signature, generation=generation)):
                    if isinstance(exc, CifSourceArchiveError) and exc.failures:
                        outcome=library_build_outcome({},0,dict(requested_count=len(exc.failures),
                            skipped_count=len(exc.failures),failure_rows=exc.failures))
                        state.library_builder_requested_count=outcome['requested_count']
                        state.library_builder_skipped_count=outcome['skipped_count']
                        state.library_builder_failure_rows=outcome['failure_rows']
                        state.library_builder_duplicate_count=outcome['duplicate_count']
                        state.library_builder_duplicate_rows=outcome['duplicate_rows']
                        state.library_builder_error={**state.library_builder_error,
                            'summary':'None of the selected CIFs could be used. Review the source-by-source reasons below before building again.'}
                    state.error_message = state.library_builder_error['summary']
                else:
                    state.library_builder_status = "idle"
                    state.library_builder_message = "Inputs changed. Build the current selection."
                    state.library_builder_error = {}
                state.flush()
                return
            try:
                action = await self._submit_utility_action(
                    tool_id=LIBRARY_BUILDER_TOOL_ID,
                    library_context={"workflow": context, "signature": build_signature,
                        "source_signature": source_signature, "generation": generation, "preflight": preflight},
                    name=f"Build custom library: {library_name}",
                    inputs={
                        **source_inputs,
                        "library_name": library_name,
                        "library_mode": library_mode,
                        "radiation": radiation,
                        "overwrite": "",
                        **({"reviewed_occupancy_excess": "0.001", "occupancy_review_note": rounding_note}
                           if rounding else {}),
                    },
                )
            except asyncio.CancelledError:
                self._interrupt_candidate_library(state, generation)
                raise
            if state.library_builder_generation != generation:
                return
            state.library_builder_active = False
            if action is None or action.status != RunStatus.OK:
                recorded = self._record_library_build_failure(state,
                    action.message if action is not None and action.message else "Galaxy could not build the custom library.",
                    dict(workflow=context, signature=build_signature, source_signature=source_signature, generation=generation), action)
                if not recorded:
                    state.library_builder_status = "idle"
                    state.library_builder_message = "Inputs changed. Build the current selection."
                    state.library_builder_error = {}
                state.library_builder_progress = 0
            state.flush()

        self._schedule_utility(build(), "radar-build-library")

    def resolve_sns_input(self, **_: Any) -> None:
        try:
            selection = self._inputs()
        except Exception as exc:
            self.server.state.error_message = str(exc)
            return

        async def resolve() -> None:
            utility_inputs: dict[str, Any]
            if selection.source == InputSource.IPTS_EVENT:
                event_id = selection.event_dataset_id
                if not event_id and selection.event_file_path:
                    _, event_id = await asyncio.to_thread(
                        self.service._upload_one, "event_file", selection.event_file_path, "NeXus event file"
                    )
                utility_inputs = {
                    "source|source_kind": "event_file",
                    "source|event_file": {"dataset_id": event_id},
                    "source|bank": selection.bank,
                }
            else:
                utility_inputs = {
                    "source|source_kind": "ipts_manual",
                    "source|instrument": selection.instrument,
                    "source|ipts": selection.ipts,
                    "source|run_number": selection.run_number,
                    "source|bank": selection.bank,
                    "source|facility_root": selection.facility_root,
                }
            await self._submit_utility_action(
                tool_id=SNS_RESOLVER_TOOL_ID,
                name="Resolve SNS input",
                inputs=utility_inputs,
            )

        self._schedule_utility(resolve(), "radar-resolve-sns")

    def launch_result_explorer(self, **_: Any) -> None:
        record = self.records.get(self.server.state.selected_run_uid)
        if not self._result_actions_ready(record.uid if record else None):
            return
        archive_id = record.output_dataset_ids.get("results_archive") if record else None
        if record is None or not archive_id:
            self.server.state.error_message = "This run does not expose a Complete Results Archive dataset."
            return
        self._schedule_utility(
            self._submit_utility_action(
                tool_id=RESULT_EXPLORER_TOOL_ID,
                name="Open Result Explorer",
                inputs={
                    "result_source|source_kind": "archive",
                    "result_source|results_archive": {"dataset_id": archive_id},
                },
                associated_run_uid=record.uid,
            ),
            "radar-result-explorer",
        )

    async def _selected_checkpoint_element(
        self,
        record: RunRecord,
        selected: str,
        checkpoint_rows: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        if not self._result_actions_ready(record.uid):
            return None
        checkpoint = next(
            (
                item
                for item in checkpoint_rows or self.server.state.checkpoint_rows or []
                if str(item.get("id") or "") == selected or str(item.get("path") or "") == selected
            ),
            {},
        )
        collection_id = record.output_dataset_ids.get("gpx_projects")
        if not collection_id:
            job_id = str(record.galaxy_job_id or record.uid or "").strip()
            if job_id:
                try:
                    output_ids = await asyncio.to_thread(self.service.job_output_ids, job_id)
                except Exception:
                    output_ids = {}
                record.output_dataset_ids.update(output_ids)
                collection_id = record.output_dataset_ids.get("gpx_projects")
        if not collection_id:
            local_path = Path(str(checkpoint.get("path") or ""))
            if local_path.suffix.casefold() != ".gpx" or not local_path.is_file():
                return None
            cache = getattr(self, "_published_checkpoint_ids", None)
            if cache is None:
                cache = {}
                self._published_checkpoint_ids = cache
            from .refinement_sources import file_sha
            local_sha = await asyncio.to_thread(file_sha, local_path)
            cache_key = (record.uid, selected, local_sha)
            dataset_id = cache.get(cache_key)
            if not dataset_id:
                dataset_id = await asyncio.to_thread(
                    self.service.upload_document,
                    local_path,
                    label=f"GSAS-II checkpoint {record.name}",
                )
                if await asyncio.to_thread(file_sha, local_path) != local_sha:
                    raise ValueError('The selected local GPX changed during upload. Refresh and select it again; no GSAS-II session was started.')
                cache[cache_key] = dataset_id
            return {"id": dataset_id, "name": local_path.name}
        try:
            elements = await asyncio.to_thread(self.service.collection_elements, collection_id)
        except Exception as exc:
            raise RuntimeError('Could not inspect the published checkpoint collection. Refresh the results and try again; no GSAS-II session was started.') from exc
        expected_name = str(checkpoint.get('galaxy_element_name') or '').strip()
        if not expected_name and checkpoint.get('path'):
            expected_name = Path(str(checkpoint['path'])).stem
        expected = Path(expected_name).stem.casefold() if expected_name else ''
        matches = [item for item in elements if expected
                   and Path(str(item.get('name') or '')).stem.casefold() == expected]
        if len(matches) > 1:
            raise ValueError('Several published GPX elements match this checkpoint. Refresh and choose an unambiguous checkpoint; no GSAS-II session was started.')
        if not matches:
            return None
        from .refinement_sources import file_sha
        expected_sha = str(checkpoint.get('published_sha256') or '').lower()
        local_path = Path(str(checkpoint.get('path') or ''))
        if (not re.fullmatch(r'[a-f0-9]{64}', expected_sha) and local_path.is_file()
                and local_path.stem.casefold() == expected):
            expected_sha = await asyncio.to_thread(file_sha, local_path)
        if not re.fullmatch(r'[a-f0-9]{64}', expected_sha):
            raise ValueError('The selected published checkpoint has no recorded SHA-256 or matching local copy. Restore its result archive and select the checkpoint again; no GSAS-II session was started.')
        with tempfile.TemporaryDirectory(prefix='radar-checkpoint-verify-') as directory:
            downloaded = Path(directory) / 'selected.gpx'
            await asyncio.to_thread(self.service._download_dataset, str(matches[0]['id']), downloaded,
                                    maximum_bytes=512*1024*1024)
            if await asyncio.to_thread(file_sha, downloaded) != expected_sha:
                raise ValueError('The published GPX content does not match the selected checkpoint SHA-256. Refresh or restore the exact result; no GSAS-II session was started.')
        return matches[0]

    def open_selected_checkpoint_in_gsasii(self, **_: Any) -> None:
        state = self.server.state
        record = self.records.get(state.selected_run_uid)
        if not self._result_actions_ready(record.uid if record else None):
            return
        selected = str(state.selected_checkpoint or "")
        checkpoint_rows = list(state.checkpoint_rows or [])
        if record is None or not selected:
            return
        if state.gsasii_session_status in {"starting", "ready"}:
            state.notice = "A GSAS-II session is already starting or ready."
            state.flush()
            return
        state.gsasii_launch_url = ""
        state.gsasii_session_status = "starting"
        state.error_message = ""
        state.gsasii_status_message = (
            "Submitting the selected checkpoint and waiting for NDIP to allocate the GSAS-II desktop."
        )
        state.flush()
        owner = object()
        self._gsasii_checkpoint_launch_owner = owner

        def current_selection() -> bool:
            return (getattr(self, '_gsasii_checkpoint_launch_owner', None) is owner
                    and state.selected_run_uid == record.uid
                    and str(state.selected_checkpoint or '') == selected
                    and state.gsasii_session_status == 'starting')

        def release_stale_selection() -> None:
            if (getattr(self, '_gsasii_checkpoint_launch_owner', None) is owner
                    and state.gsasii_session_status == 'starting'):
                state.gsasii_session_status = ''
                state.gsasii_status_message = 'The checkpoint selection changed. Choose the current checkpoint again; no GSAS-II session was started.'
                state.notice = state.gsasii_status_message
                state.flush()

        async def launch() -> None:
            try:
                match = await self._selected_checkpoint_element(record, selected, checkpoint_rows)
            except Exception as exc:
                if not current_selection():
                    release_stale_selection();return
                state.gsasii_session_status = "error"
                state.gsasii_status_message = f"Could not publish the selected GPX checkpoint to Galaxy: {exc}"
                state.error_message = state.gsasii_status_message
                state.flush()
                return
            if not current_selection():
                release_stale_selection()
                return
            collection_id = record.output_dataset_ids.get("gpx_projects")
            if match is not None:
                launch_name = Path(match["name"]).stem
                launch_inputs: dict[str, Any] = {
                    "project_source|source_kind": "single",
                    "project_source|gpx_project": {"dataset_id": match["id"]},
                }
            elif collection_id:
                state.gsasii_session_status = "error"
                state.gsasii_status_message = (
                    "The selected checkpoint could not be matched to a published GPX. "
                    "Refresh the results and choose the checkpoint again; no GSAS-II session was started."
                )
                state.error_message = state.gsasii_status_message
                state.flush()
                return
            else:
                state.gsasii_session_status = "error"
                state.gsasii_status_message = (
                    "This run has neither a published Galaxy GPX nor an available GPX checkpoint in its results archive."
                )
                state.error_message = state.gsasii_status_message
                state.flush()
                return
            action = await self._submit_utility_action(
                tool_id=GSASII_INTERACTIVE_TOOL_ID,
                name=f"Refine in GSAS-II: {launch_name}",
                inputs=launch_inputs,
                associated_run_uid=record.uid,
            )
            if action is None:
                state.gsasii_session_status = "error"
                state.gsasii_status_message = (state.error_message or
                    "Galaxy did not confirm the GSAS-II launch. Check Galaxy History before trying again; the session may exist.")
                state.flush()

        self._schedule_utility(launch(), "radar-gsasii-interactive")

    def handoff_selected_checkpoint(self, **_: Any) -> None:
        record = self.records.get(self.server.state.selected_run_uid)
        if not self._result_actions_ready(record.uid if record else None):
            return
        selected = str(self.server.state.selected_checkpoint or "")
        if record is None or not selected:
            return

        async def handoff() -> None:
            match = await self._selected_checkpoint_element(record, selected)
            if match is None:
                return
            inputs: dict[str, Any] = {"gpx_project": {"dataset_id": match["id"]}}
            if record.output_dataset_ids.get("gpx_index"):
                inputs["gpx_index"] = {"dataset_id": record.output_dataset_ids["gpx_index"]}
            await self._submit_utility_action(
                tool_id=GPX_HANDOFF_TOOL_ID,
                name="GSAS-II checkpoint handoff",
                inputs=inputs,
                associated_run_uid=record.uid,
            )

        self._schedule_utility(handoff(), "radar-gpx-handoff")

    def compare_selected_runs(self, **_: Any) -> None:
        records = [self.records[uid] for uid in self.server.state.comparison_run_uids or [] if uid in self.records]
        summary_ids = [record.output_dataset_ids.get("summary") for record in records]
        summary_ids = [str(identifier) for identifier in summary_ids if identifier]
        if len(summary_ids) < 2:
            self.server.state.error_message = "Select at least two completed runs with published summary datasets."
            return

        async def compare() -> None:
            collection_id = await asyncio.to_thread(
                self.service.create_dataset_collection,
                f"RADAR-PD series summaries {datetime.now().strftime('%Y%m%d_%H%M%S')}",
                summary_ids,
            )
            await self._submit_utility_action(
                tool_id=COMPARE_SERIES_TOOL_ID,
                name="Compare scan series",
                inputs={"summaries": {"collection_id": collection_id}},
            )

        self._schedule_utility(compare(), "radar-compare-series")

    def retry_utility(self, uid: str | None = None, **_: Any) -> None:
        action = self.utility_actions.get(str(uid or ""))
        if action is None:
            return
        if (action.status != RunStatus.ERROR or not action.galaxy_job_id
                or action.observation_uncertain):
            self.server.state.notice = ('This action may already have a Galaxy job. Check Galaxy History '
                                        'before retrying; no new job was submitted.')
            self.server.state.flush()
            return
        self._schedule_utility(
            self._submit_utility_action(
                tool_id=action.tool_id,
                name=f"Retry: {action.name}",
                inputs=action.inputs,
                associated_run_uid=action.associated_run_uid,
            ),
            f"radar-retry-{action.uid[-8:]}",
        )

    @staticmethod
    def _css() -> str:
        return """
        :root {
          color-scheme: light;
          --radar-brand-900: #0d3428;
          --radar-brand-800: #124331;
          --radar-brand-700: #15543c;
          --radar-brand-600: #1f6b4b;
          --radar-ink: #18231f;
          --radar-muted: #64746e;
          --radar-surface: #ffffff;
          --radar-surface-muted: #f6faf8;
          --radar-line: #d9e5df;
          --radar-line-strong: #b8cec2;
          --radar-warn: #a66a00;
          --radar-danger: #9b2c2c;
        }
        * { box-sizing: border-box; }
        body { margin: 0; background: #f2f7f4; color: var(--radar-ink); font-family: Inter, "Segoe UI", Arial, sans-serif; }
        .radar-app-shell { min-height: calc(100vh - 64px); background: #f2f7f4; }
        .radar-context-header {
          min-height: 58px; display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 8px 18px;
          background: var(--radar-surface); border-bottom: 1px solid var(--radar-line); position: sticky; top: 0; z-index: 8;
        }
        .radar-context-header > .v-chip, .radar-context-header > .v-btn { flex-shrink: 0; }
        .radar-context-title { min-width: 0; }
        .radar-product-name { color: var(--radar-brand-900); font-size: 16px; font-weight: 800; line-height: 1.2; }
        .radar-product-subtitle { color: var(--radar-muted); font-size: 12px; margin-top: 2px; }
        .radar-run-chip { max-width: 310px; }
        .radar-guide-link { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 4px; color: var(--radar-brand-700); font-size: 12px; font-weight: 600; text-decoration: none; white-space: nowrap; }
        .radar-guide-link:hover { background: #edf5ef; }
        .radar-guide-link:focus-visible { outline: 2px solid var(--radar-brand-700); outline-offset: 2px; }
        .radar-run-chip .v-chip__content { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .radar-layout { display: grid; grid-template-columns: 360px minmax(0, 1fr); min-height: calc(100vh - 122px); }
        .radar-layout.is-collapsed { grid-template-columns: minmax(0, 1fr); }
        .radar-setup-scrim { display: none; }
        .radar-drawer-close { display: none !important; }
        .radar-setup-rail {
          width: 360px; max-height: calc(100vh - 122px); overflow-y: auto; padding: 18px 14px 36px;
          background: #eef5f1; border-right: 1px solid var(--radar-line-strong); scrollbar-gutter: stable;
        }
        .radar-watch-context, .radar-watch-summary {
          border: 1px solid #bed8ca; border-left: 4px solid var(--radar-brand-700);
          border-radius: 8px; background: #f7fbf8; padding: 10px 12px;
        }
        .radar-watch-context strong { display: block; margin: 4px 0; color: var(--radar-brand-900); font-size: 14px; }
        .radar-watch-context p { margin: 3px 0 9px; color: #3c5a4b; font-size: 12px; line-height: 1.4; }
        .radar-watch-context-actions, .radar-watch-summary { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
        .radar-watch-summary span { color: #3c5a4b; font-size: 12px; line-height: 1.4; }
        .radar-fix-list { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; padding: 10px;
          border: 1px solid #d6e7dd; border-radius: 8px; background: #f7faf8; }
        .radar-fix-list .radar-micro-label { flex: 1 0 100%; }
        .radar-fix-list .v-btn { text-transform: none; letter-spacing: 0; }
        .radar-rail-kicker, .radar-kicker, .radar-context-kicker, .radar-micro-label {
          color: var(--radar-brand-700); font-size: 11px; line-height: 1.2; font-weight: 800; letter-spacing: .075em; text-transform: uppercase;
        }
        .radar-rail-heading { margin: 5px 0 4px; color: var(--radar-brand-900); font-size: 23px; line-height: 1.2; }
        .radar-rail-help { margin: 0 0 15px; color: var(--radar-muted); font-size: 13px; line-height: 1.45; }
        .radar-workflow-toggle { display: flex !important; width: 100%; border: 1px solid var(--radar-line-strong); border-radius: 6px; overflow: hidden; }
        .radar-workflow-toggle .v-btn { flex: 1 1 50%; min-width: 0; text-transform: none; font-weight: 730; }
        .radar-history-panel, .radar-setup-panels { border: 1px solid var(--radar-line-strong); border-radius: 8px; overflow: hidden; box-shadow: none; }
        .radar-setup-panel { border-left: 3px solid var(--radar-brand-700); }
        .radar-setup-panel + .radar-setup-panel { border-top: 1px solid var(--radar-line); }
        .radar-setup-title { min-height: 48px !important; padding: 8px 11px !important; font-size: 13px; }
        .radar-step-number {
          display: inline-grid; place-items: center; flex: 0 0 25px; width: 25px; height: 25px; margin-right: 9px;
          border-radius: 50%; background: #dceee5; color: var(--radar-brand-700); font-size: 12px; font-weight: 850;
        }
        .radar-step-label { color: var(--radar-brand-900); font-weight: 750; }
        .radar-setup-panels .v-expansion-panel-text__wrapper, .radar-history-panel .v-expansion-panel-text__wrapper { padding: 8px 11px 13px; }
        .radar-field-pair { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
        .radar-plain-fieldset { border: 0; padding: 0; margin: 0; min-width: 0; }
        .radar-custom-budget-controls { display: grid; gap: 8px; margin-top: 10px; }
        .radar-custom-budget-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(300px, 100%), 1fr)); gap: 8px; }
        .radar-custom-budget-grid .v-input { min-width: 0; }
        .radar-facility-picker { margin: 10px 0; padding: 10px; background: #fff; border: 1px solid var(--radar-line); border-radius: 8px; }
        .radar-facility-picker-title { display: block; margin-bottom: 8px; color: var(--radar-brand-900); font-size: 12px; }
        .radar-facility-path-row { display: grid; grid-template-columns: minmax(0, 1fr) 38px; gap: 7px; align-items: center; }
        .radar-soft-panel { padding: 10px; background: var(--radar-surface-muted); border: 1px solid var(--radar-line); border-radius: 8px; }
        .radar-soft-panel code { display: block; margin: 5px 0 7px; color: var(--radar-brand-900); font-size: 11px; overflow-wrap: anywhere; }
        .radar-preflight-summary { border-top: 1px solid var(--radar-line); border-bottom: 1px solid var(--radar-line); }
        .radar-preflight-row { display: grid; grid-template-columns: 112px minmax(0, 1fr); gap: 8px; padding: 6px 2px; border-bottom: 1px solid #e7efeb; }
        .radar-preflight-row:last-child { border-bottom: 0; }
        .radar-preflight-label { color: var(--radar-muted); font-size: 10px; font-weight: 750; text-transform: uppercase; }
        .radar-preflight-value { min-width: 0; color: var(--radar-ink); font-size: 11px; line-height: 1.35; overflow-wrap: anywhere; }
        .radar-mode-cards { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
        .radar-mode-card { display: grid; grid-template-columns: auto 1fr; gap: 4px 7px; align-items: center; padding: 11px; border: 1px solid var(--radar-line-strong); border-radius: 8px; background: #fff; cursor: pointer; }
        .radar-mode-card strong { color: var(--radar-brand-900); font-size: 14px; }
        .radar-mode-card span { grid-column: 1 / -1; color: var(--radar-muted); font-size: 11px; line-height: 1.35; }
        .radar-mode-card.is-selected { border: 2px solid var(--radar-brand-600); padding: 10px; background: #edf7f2; box-shadow: 0 0 0 2px rgba(31,107,75,.08); }
        .radar-mode-card:focus-visible { outline: 3px solid rgba(31,107,75,.28); outline-offset: 2px; }
        .radar-secondary-link {
          display: inline-flex; align-items: center; color: var(--radar-brand-700); font-size: 13px; font-weight: 750;
          text-decoration: none; border-bottom: 1px solid currentColor; margin-top: 5px;
        }
        .radar-secondary-link.as-button { min-height: 34px; padding: 6px 11px; border: 1px solid var(--radar-brand-700); border-radius: 7px; margin: 0; }
        .radar-secondary-link:hover { color: var(--radar-brand-900); background: #e7f3ed; }
        .radar-hidden-file-input { position: absolute !important; width: 1px !important; height: 1px !important; overflow: hidden !important; opacity: 0 !important; pointer-events: none !important; }
        .radar-upload-card {
          position: relative; display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 8px; align-items: center;
          margin: 8px 0; padding: 10px; background: #fff; border: 1px solid var(--radar-line); border-radius: 8px;
        }
        .radar-upload-copy { min-width: 0; }
        .radar-upload-label { color: var(--radar-ink); font-size: 13px; font-weight: 760; }
        .radar-upload-help { color: var(--radar-muted); font-size: 11px; line-height: 1.35; margin-top: 2px; }
        .radar-upload-filename { color: #7a8982; font-size: 12px; line-height: 1.35; overflow-wrap: anywhere; margin-top: 4px; }
        .radar-upload-filename.is-ready { color: var(--radar-brand-600); font-weight: 720; }
        .radar-upload-actions { display: flex; align-items: center; gap: 2px; }
        .radar-multi-upload { display: grid; gap: 8px; margin: 4px 0 12px; }
        .radar-library-panel { display: grid; gap: 8px; margin-top: 10px; }
        .radar-library-scope-callout, .radar-library-source-summary {
          display: grid; gap: 3px; padding: 10px 11px; border: 1px solid var(--radar-line); border-radius: 7px; background: var(--radar-brand-050);
        }
        .radar-library-scope-callout strong, .radar-library-source-summary strong { color: var(--radar-brand-900); font-size: 12px; }
        .radar-library-scope-callout span, .radar-library-source-summary span { color: var(--radar-muted); font-size: 11px; line-height: 1.4; }
        .radar-library-source-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
        .radar-library-source-card { display: grid; align-content: start; gap: 6px; padding: 10px; border: 1px solid var(--radar-line); border-radius: 7px; background: #fff; }
        .radar-library-source-card strong { color: var(--radar-brand-900); font-size: 12px; }
        .radar-library-source-card > span { min-height: 31px; color: var(--radar-muted); font-size: 11px; line-height: 1.35; }
        .radar-library-source-action { align-self: end; width: 100%; min-width: 0; height: auto !important; min-height: 36px; padding-block: 6px !important; }
        .radar-library-source-action .v-btn__content { min-width: 0; max-width: 100%; white-space: normal; overflow-wrap: anywhere; line-height: 1.25; text-align: center; }
        .radar-library-source-action .v-btn__prepend { flex: 0 0 auto; margin-inline-end: 6px; }
        .radar-library-upload-pending { padding: 9px 11px; border: 1px solid #b8d2c7; border-radius: 6px; background: #edf7f2; color: var(--radar-brand-900); font-size: 12px; font-weight: 650; }
        .radar-source-review .v-expansion-panel-title { min-height: 38px !important; font-size: 12px; }
        .radar-source-review .v-expansion-panel-text__wrapper { display: grid; gap: 6px; padding: 7px !important; }
        .radar-cif-file-row { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 8px 10px; border: 1px solid var(--radar-line); border-radius: 6px; background: #fff; }
        .radar-cif-file-row .radar-file-copy { min-width: 0; }
        .radar-cif-file-row .radar-file-copy strong { display: block; max-width: 220px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 12px; }
        .radar-cif-file-row .radar-file-copy span { display: block; color: var(--radar-muted); font-size: 11px; }
        .radar-inline-divider { color: var(--radar-muted); font-size: 11px; font-weight: 700; margin: 10px 0 6px; text-transform: uppercase; }
        .radar-library-build-status { padding: 10px 12px; margin: 8px 0 10px; border: 1px solid var(--radar-line); border-radius: 6px; background: var(--radar-brand-050); color: var(--radar-ink); font-size: 12px; }
        .radar-library-build-status span { display: block; color: var(--radar-muted); margin-top: 6px; }
        .radar-library-failure-row { margin-top: 7px; padding-top: 7px; border-top: 1px solid var(--radar-line); }
        .radar-library-failure-row strong, .radar-library-failure-row span { display: block; overflow-wrap: anywhere; }
        .radar-checklist { display: grid; gap: 6px; margin: 7px 0 12px; }
        .radar-check-row { display: flex; align-items: center; gap: 7px; color: #344740; font-size: 12px; }
        .radar-review-summary { padding: 10px; margin-bottom: 11px; background: var(--radar-surface-muted); border: 1px solid var(--radar-line); border-radius: 7px; }
        .radar-review-primary { color: var(--radar-brand-900); font-size: 13px; font-weight: 780; }
        .radar-review-secondary { color: var(--radar-muted); font-size: 12px; margin-top: 3px; overflow-wrap: anywhere; }
        .radar-primary-action { font-weight: 800; letter-spacing: 0; }
        .radar-run-list { max-height: 245px; overflow-y: auto; margin-top: 8px; border: 1px solid var(--radar-line); border-radius: 7px; background: #fff; }
        .radar-run-list-item { min-height: 65px !important; border-bottom: 1px solid var(--radar-line); cursor: pointer; }
        .radar-run-list-name { color: var(--radar-brand-900); font-size: 12px; font-weight: 760; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .radar-run-list-meta, .radar-run-list-stage { color: var(--radar-muted); font-size: 11px; margin-top: 2px; }
        .radar-workspace { min-width: 0; background: #f7faf8; }
        .radar-workspace-inner { max-width: 1520px; margin: 0 auto; padding: 22px clamp(16px, 2.2vw, 34px) 56px; }
        .radar-workspace-empty { min-height: 620px; display: flex; flex-direction: column; justify-content: center; align-items: flex-start; max-width: 1040px; margin: 0 auto; }
        .radar-workspace-empty h1 { max-width: 760px; margin: 16px 0 12px; color: var(--radar-brand-900); font-size: clamp(36px, 5vw, 62px); line-height: 1.02; letter-spacing: -.025em; }
        .radar-empty-lede { max-width: 760px; color: #52645c; font-size: 18px; line-height: 1.55; }
        .radar-empty-features { display: flex; flex-wrap: wrap; gap: 8px; margin: 9px 0 26px; }
        .radar-feature-chip { padding: 5px 10px; color: var(--radar-brand-700); border: 1px solid var(--radar-line-strong); border-radius: 999px; background: #fff; font-size: 12px; font-weight: 700; }
        .radar-empty-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; width: 100%; }
        .radar-empty-card { min-height: 145px; padding: 18px; background: #fff; border: 1px solid var(--radar-line); border-left: 4px solid var(--radar-brand-700); border-radius: 8px; }
        .radar-empty-card h3 { margin: 10px 0 4px; font-size: 16px; }
        .radar-empty-card p { margin: 0; color: var(--radar-muted); font-size: 13px; line-height: 1.45; }
        .radar-run-context { display: flex; justify-content: space-between; align-items: center; gap: 18px; margin-bottom: 13px; }
        .radar-run-title { margin: 3px 0 2px; color: var(--radar-brand-900); font-size: clamp(25px, 3vw, 38px); line-height: 1.12; overflow-wrap: anywhere; }
        .radar-run-subtitle { margin: 0; color: var(--radar-muted); font-size: 13px; }
        .radar-run-technical-id { margin: 3px 0 0; color: var(--radar-muted); font-size: 11px; overflow-wrap: anywhere; }
        .radar-workspace-nav { display: flex !important; width: 100%; min-height: 40px; margin-bottom: 20px; border: 1px solid var(--radar-line-strong); border-radius: 8px; background: #fff; overflow: hidden; }
        .radar-workspace-nav .v-btn { flex: 1 1 160px; text-transform: none; font-weight: 730; }
        .radar-workspace-view { min-width: 0; }
        .radar-experiment-grid { display: grid; grid-template-columns: minmax(0, 1.45fr) minmax(320px, .75fr); gap: 16px; align-items: start; }
        .radar-experiment-phase-card, .radar-experiment-heatmap-card { grid-column: 1; }
        .radar-experiment-quality-card, .radar-experiment-latest-card { grid-column: 2; }
        .radar-experiment-latest-card { grid-row: 1; }
        .radar-experiment-heatmap-card { grid-row: 2; }
        .radar-experiment-quality-card { grid-row: 2; }
        .radar-experiment-table-card, .radar-experiment-queue-card { grid-column: 1 / -1; }
        .radar-experiment-table-card { grid-row: 3; }
        .radar-experiment-queue-card { grid-row: 4; }
        .radar-experiment-phase-card .radar-plot-frame { height: 430px; min-height: 430px; }
        .radar-experiment-quality-card .radar-plot-frame { height: 340px; min-height: 340px; }
        .radar-experiment-heatmap-frame { height: 430px; min-height: 320px; }
        .radar-experiment-controls { display: grid; grid-template-columns: minmax(220px, 1fr) minmax(180px, .7fr); gap: 10px; margin: 2px 0 10px; }
        .radar-experiment-controls .radar-phase-selector { grid-column: 1 / -1; }
        .radar-experiment-controls .v-field { background: #fff; }
        .radar-experiment-controls .v-chip { max-width: 240px; }
        .radar-experiment-controls .v-chip__content { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .radar-experiment-provenance { display: flex; flex-wrap: wrap; gap: 7px 16px; color: var(--radar-muted); font-size: 12px; }
        .radar-experiment-provenance span { overflow-wrap: anywhere; }
        .radar-experiment-quality-note { border:1px solid #e3cda7; border-left:3px solid #a66a00; border-radius:6px; background:#fff9ef; color:#684a1b; padding:7px 11px; font-size:12px; }
        .radar-experiment-quality-note summary { cursor:pointer; font-weight:700; }
        .radar-experiment-quality-note p { margin:6px 0 0; line-height:1.4; }
        .radar-scan-inspector-summary { display: grid; gap: 4px; margin: 12px 0; padding: 10px 12px; border: 1px solid var(--radar-line); border-radius: 7px; background: var(--radar-soft); }
        .radar-lattice-details .v-data-table td { white-space:normal; overflow-wrap:anywhere; }
        .radar-scan-inspector-summary strong { color: var(--radar-brand-900); font-size: 14px; }
        .radar-scan-inspector-summary span { color: var(--radar-muted); font-size: 12px; }
        .radar-section-heading { display: flex; justify-content: space-between; align-items: flex-end; gap: 18px; margin: 0 0 15px; }
        .radar-section-heading h2 { margin: 0; color: var(--radar-brand-900); font-size: 27px; }
        .radar-experiment-title { display:flex; align-items:center; flex-wrap:wrap; gap:9px; min-width:0; }
        .radar-section-heading p, .radar-section-help { margin: 4px 0 0; color: var(--radar-muted); font-size: 13px; line-height: 1.5; }
        .radar-button-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
        .radar-monitor-summary { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 18px; padding: 19px; background: #fff; border: 1px solid var(--radar-line); border-left: 4px solid var(--radar-brand-700); border-radius: 8px; }
        .radar-monitor-stage h3 { margin: 5px 0 3px; color: var(--radar-brand-900); font-size: 21px; }
        .radar-monitor-stage p { margin: 0; color: var(--radar-muted); }
        .radar-elapsed { display: block; color: var(--radar-muted); font-size: 12px; margin-top: 6px; }
        .radar-job-context { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-top: 9px; }
        .radar-job-context code { color: var(--radar-brand-900); font-size: 11px; }
        .radar-progress-number { display: flex; flex-direction: column; align-items: flex-end; justify-content: center; }
        .radar-progress-number strong { color: var(--radar-brand-700); font-size: 30px; }
        .radar-progress-number span { color: var(--radar-muted); font-size: 11px; text-transform: uppercase; }
        .radar-stage-timeline { display: grid; grid-template-columns: repeat(6, minmax(105px, 1fr)); gap: 8px; overflow-x: auto; }
        .radar-stage-item { display: flex; gap: 7px; min-width: 110px; padding: 10px; border: 1px solid var(--radar-line); border-radius: 7px; background: #fff; color: #91a099; }
        .radar-stage-item strong, .radar-stage-item span { display: block; }
        .radar-stage-item strong { font-size: 12px; color: inherit; }
        .radar-stage-item span { margin-top: 2px; font-size: 10px; }
        .radar-stage-item.is-active { color: var(--radar-warn); border-color: #e2c87e; background: #fffaf0; }
        .radar-stage-item.is-complete { color: var(--radar-brand-600); background: #f0f8f4; }
        .radar-console, .radar-config-preview { max-height: 440px; overflow: auto; margin: 0; padding: 14px; border-radius: 7px; font: 12px/1.45 Consolas, "Courier New", monospace; white-space: pre-wrap; }
        .radar-console { background: #17251f; color: #e7f2ed; }
        .radar-queue-activity { max-width: 44rem; padding: 4px 0; white-space: normal; overflow-wrap: anywhere; }
        .radar-queue-activity summary { margin-top: 4px; color: var(--radar-brand-700); cursor: pointer; font-size: 12px; }
        .radar-queue-activity .radar-console { max-height: 320px; }
        .radar-config-preview { background: #f5f8f7; color: #263a32; border: 1px solid var(--radar-line); }
        .radar-run-provenance { padding: 12px; background: #fff; border: 1px solid var(--radar-line); border-radius: 8px; }
        .radar-science-notes { padding: 10px 13px; border: 1px solid #cbded1; border-radius: 8px; background: #f5faf6; font-size: 12px; line-height: 1.5; }
        .radar-science-notes-warning { border-color: #e4cd9b; background: #fffaf0; }
        .radar-science-notes summary { cursor: pointer; font-weight: 700; color: #244b37; }
        .radar-science-notes-warning summary { color: #75521a; }
        .radar-science-notes p { margin: 8px 0 0; }
        .radar-run-provenance-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 8px; }
        .radar-run-provenance-item { min-width: 0; padding: 8px 9px; background: var(--radar-surface-muted); border-radius: 6px; }
        .radar-run-provenance-item span, .radar-run-provenance-item strong { display: block; overflow-wrap: anywhere; }
        .radar-run-provenance-item span { color: var(--radar-muted); font-size: 10px; font-weight: 760; text-transform: uppercase; }
        .radar-run-provenance-item strong { margin-top: 3px; color: var(--radar-ink); font-size: 12px; }
        .radar-metric-grid { display: grid; grid-template-columns: repeat(6, minmax(118px, 1fr)); gap: 9px; margin-bottom: 14px; }
        .radar-metric-card { min-width: 0; min-height: 78px; padding: 12px 13px; background: #fff; border: 1px solid var(--radar-line); border-top: 3px solid var(--radar-brand-700); border-radius: 8px; }
        .radar-metric-label { color: var(--radar-muted); font-size: 10px; font-weight: 800; letter-spacing: .055em; text-transform: uppercase; }
        .radar-metric-value { margin-top: 6px; color: var(--radar-ink); font-size: 16px; font-weight: 780; overflow-wrap: anywhere; }
        .radar-result-overview-grid { display: grid; grid-template-columns: minmax(290px, .78fr) minmax(520px, 1.7fr); gap: 13px; align-items: start; }
        .radar-result-card { min-width: 0; padding: 16px; background: #fff; border: 1px solid var(--radar-line); border-radius: 8px; box-shadow: 0 3px 10px rgba(13,52,40,.04); }
        .radar-card-heading { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; margin-bottom: 12px; }
        .radar-card-heading h3 { margin: 3px 0 0; color: var(--radar-brand-900); font-size: 19px; }
        .radar-phase-list { display: grid; gap: 8px; }
        .radar-phase-row { padding: 9px 0; border-bottom: 1px solid var(--radar-line); }
        .radar-phase-row:last-child { border-bottom: 0; }
        .radar-phase-copy, .radar-phase-weight { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 8px; align-items: center; }
        .radar-phase-copy strong { color: var(--radar-ink); font-size: 13px; overflow-wrap: anywhere; }
        .radar-phase-copy span { color: var(--radar-muted); font-size: 11px; }
        .radar-phase-weight { grid-template-columns: 58px minmax(0, 1fr); margin-top: 7px; }
        .radar-phase-weight strong { color: var(--radar-brand-700); font-size: 12px; }
        .radar-primary-plot-card { overflow: hidden; }
        .radar-plot-frame { position: relative; width: 100%; height: 720px; min-height: 560px; overflow: hidden; }
        .radar-plot-frame > div { width: 100% !important; height: 100% !important; }
        .radar-plot-scroll-hint { display: none; }
        .radar-post-toolbar { display: flex; align-items: center; flex-wrap: wrap; gap: 12px; margin-top: 12px; }
        .radar-post-toolbar > .v-input { flex: 1 1 260px; min-width: 0; }
        .radar-post-controls { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 230px), 1fr)); gap: 12px; }
        .radar-experiment-result-tabs { border-bottom: 1px solid var(--radar-line); scroll-margin-top: 88px; }
        .radar-experiment-result-tabs .v-tab, .radar-scan-evidence-tabs .v-tab { text-transform: none; letter-spacing: 0; }
        .radar-transition-mode-row { display:flex; align-items:center; gap:12px; margin:9px 0 4px; }
        .radar-transition-evidence-select { flex:0 0 285px; max-width:100%; }
        .radar-transition-mode-note { color:var(--radar-muted); font-size:11px; line-height:1.3; }
        .radar-transition-workspace { padding:14px 16px; scroll-margin-top: 88px; }
        .radar-tracker-header, .radar-tracker-pair-heading, .radar-tracker-detail-heading { display:flex; justify-content:space-between; align-items:flex-start; gap:16px; }
        .radar-tracker-header { align-items:center; justify-content:flex-start; gap:8px; padding-bottom:8px; border-bottom:1px solid var(--radar-line); }
        .radar-tracker-header h3 { margin:0 auto 0 0; color:var(--radar-brand-900); font-size:18px; }
        .radar-tracker-header p, .radar-tracker-pair-heading p, .radar-tracker-detail-heading p { margin:0; }
        .radar-tracker-header-action { display:flex; align-items:center; gap:10px; flex-wrap:wrap; justify-content:flex-end; }
        .radar-tracker-eyebrow { color:#58756a; font-size:10px; font-weight:800; letter-spacing:.11em; }
        .radar-tracker-candidate-badge, .radar-tracker-attention, .radar-tracker-count { display:inline-flex; align-items:center; justify-content:center; border-radius:999px; padding:5px 11px; font-size:12px; font-weight:750; white-space:nowrap; }
        .radar-tracker-candidate-badge { background:#eaf3ee; color:#15543c; }
        .radar-tracker-attention.attention, .radar-tracker-scan-result.attention { background:#f9e9ec; color:#8b273d; }
        .radar-tracker-attention.clear, .radar-tracker-scan-result.clear { background:#eaf5ee; color:#216943; }
        .radar-tracker-attention.baseline, .radar-tracker-scan-result.baseline { background:#eef1f0; color:#485b54; }
        .radar-tracker-attention.pending, .radar-tracker-scan-result.pending { background:#fff2d8; color:#805717; }
        .radar-tracker-causes { display:flex; flex-wrap:wrap; gap:6px; margin:3px 0 5px; }
        .radar-tracker-cause { display:inline-flex; border-radius:999px; padding:4px 9px; font-size:11px; font-weight:650; background:#eef2f1; color:#54645e; }
        .radar-tracker-cause.selected { background:#e6f3ed; color:#146346; border:1px solid #9bceb4; }
        .radar-tracker-selectors { display:grid; grid-template-columns:minmax(230px,1.4fr) minmax(210px,1fr) auto; align-items:center; gap:9px; margin:9px 0 4px; }
        .radar-tracker-order-controls { display:grid; grid-template-columns:repeat(3,minmax(170px,1fr)); gap:8px; margin:7px 0 8px; }
        .radar-tracker-order-controls > .v-input { min-width:0; }
        .radar-tracker-map-controls { display:grid; grid-template-columns:minmax(340px,2.1fr) minmax(175px,1fr) minmax(120px,.65fr) minmax(120px,.65fr); align-items:start; gap:8px; margin:9px 0 3px; }
        .radar-tracker-map-controls > .v-input { min-width:0; }
        .radar-tracker-overlay-select .v-field__input { max-height:42px; overflow-x:auto; overflow-y:hidden; flex-wrap:nowrap; white-space:nowrap; }
        .radar-tracker-overlay-select .v-chip { flex:0 0 auto; }
        .radar-tracker-map-actions { display:flex; justify-content:space-between; align-items:center; gap:7px; flex-wrap:wrap; margin:0 0 4px; scroll-margin-top:128px; }
        .radar-tracker-map-context { display:flex; flex-wrap:wrap; align-items:baseline; gap:3px 10px; min-width:0; font-size:11px; line-height:1.35; }
        .radar-tracker-map-context strong { color:var(--radar-brand-900); font-size:12px; }
        .radar-tracker-map-context span { color:var(--radar-muted); }
        .radar-tracker-map-frame { min-width:0; width:100%; border-radius:7px; background:#fff; box-shadow:inset 0 0 0 1px var(--radar-line); overflow:hidden; }
        .radar-tracker-map-shell { display:grid; grid-template-columns:58px minmax(0,1fr); align-items:start; gap:7px; }
        .radar-tracker-map-scroll { box-sizing:border-box; position:relative; min-width:0; border-radius:7px; background:#f8faf8; box-shadow:inset 0 0 0 1px var(--radar-line); }
        .radar-tracker-map-cursor { position:absolute; top:var(--map-cursor-top); height:var(--map-cursor-height); width:42px; left:50%; transform:translateX(-50%); }
        .radar-tracker-map-scroll .v-slider { height:100%; min-height:0; width:42px; margin:0; }
        .radar-tracker-map-scroll .v-slider .v-input__control, .radar-tracker-map-scroll .v-slider .v-slider__container { min-height:0; height:100%; }
        .radar-tracker-map-scroll .v-slider .v-input__prepend { position:absolute; width:1px; height:1px; margin:0; overflow:hidden; clip-path:inset(50%); }
        .radar-tracker-map-scroll .v-btn { position:absolute; width:100%; min-width:0; }
        .radar-tracker-page-back { top:calc(var(--map-data-top) - 28px); }
        .radar-tracker-page-forward { top:calc(var(--map-data-bottom) + 4px); }
        .radar-tracker-map-scroll .v-slider .v-label { position:absolute; width:1px; height:1px; overflow:hidden; clip-path:inset(50%); white-space:nowrap; }
        .radar-tracker-map-scroll > span { position:absolute; top:calc(var(--map-data-bottom) + 30px); width:100%; color:var(--radar-muted); font-size:10px; line-height:1.2; text-align:center; overflow-wrap:anywhere; }
        .radar-tracker-fit-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; margin-top:10px; }
        .radar-tracker-fit-card { min-width:0; border:1px solid var(--radar-line); border-radius:8px; padding:8px 10px; background:#fff; }
        .radar-tracker-fit-card h4 { margin:3px 5px 4px; color:var(--radar-brand-900); font-size:14px; }
        .radar-tracker-fit-card p { margin:2px 6px 5px; }
        .radar-tracker-map-help { margin:6px 2px 0; color:var(--radar-muted); font-size:11px; }
        .radar-tracker-map-help summary { cursor:pointer; color:var(--radar-brand-700); font-weight:650; }
        .radar-tracker-map-help p { margin:5px 0 0; }
        .radar-tracker-selected-inline { margin:0 0 8px; padding:6px 9px; border-left:3px solid #15543c; background:#edf5ef; color:#214333; font-size:12px; }
        .radar-tracker-scan-arrows, .radar-tracker-feature-arrows { display:flex; flex-wrap:wrap; gap:7px; }
        .radar-tracker-series-summary { margin:0 0 5px; color:var(--radar-muted); font-size:12px; }
        .radar-tracker-scan-rail { display:flex; gap:8px; overflow-x:auto; padding:2px 1px 13px; scrollbar-color:#aabeb3 #edf3ef; }
        .radar-tracker-scan-card { position:relative; display:flex; flex:0 0 158px; flex-direction:column; align-items:flex-start; min-height:96px; padding:11px 12px; border:1px solid #d6e3da; border-radius:9px; background:#f9fbf9; color:var(--radar-ink); text-align:left; cursor:pointer; }
        .radar-tracker-scan-card:hover { border-color:#6eaa89; background:#f1f8f3; }
        .radar-tracker-scan-card.is-current { border:2px solid #15543c; background:#eaf5ed; padding:10px 11px; }
        .radar-tracker-scan-card strong { margin:4px 0 2px; font-size:13px; }
        .radar-tracker-scan-ordinal { color:#6a8175; font-size:10px; font-weight:800; letter-spacing:.08em; }
        .radar-tracker-scan-condition { color:#52665d; font-size:11px; }
        .radar-tracker-scan-result { margin-top:auto; border-radius:4px; padding:2px 6px; font-size:10px; font-weight:750; }
        .radar-tracker-pair-heading { align-items:center; padding:9px 0 6px; border-top:1px solid var(--radar-line); }
        .radar-tracker-pair-heading h4 { margin:0 0 3px; color:var(--radar-brand-900); font-size:16px; }
        .radar-tracker-notice { margin:0 0 12px; padding:8px 11px; border-left:3px solid #b17827; background:#fff8ea; color:#6f4d16; font-size:12px; }
        .radar-tracker-main-grid { display:grid; grid-template-columns:minmax(0,1fr) minmax(270px,320px); align-items:start; gap:16px; }
        .radar-tracker-overview, .radar-tracker-feature-panel, .radar-tracker-detail { min-width:0; border:1px solid var(--radar-line); border-radius:9px; background:#fff; }
        .radar-tracker-overview { padding:14px 12px 8px; }
        .radar-tracker-feature-panel { padding:14px; }
        .radar-tracker-panel-title { display:flex; justify-content:space-between; align-items:center; gap:10px; margin-bottom:8px; }
        .radar-tracker-panel-title h4 { margin:0; color:var(--radar-brand-900); font-size:15px; }
        .radar-tracker-panel-title .v-input { flex:0 1 220px; }
        .radar-tracker-overview > p { margin:0 0 6px; font-size:11px; }
        .radar-tracker-plot-actions { display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap; }
        .radar-tracker-count { background:#edf3ef; color:#15543c; min-width:30px; padding:3px 8px; }
        .radar-tracker-feature-panel > .v-input { margin:7px 0 12px; }
        .radar-tracker-score-note { margin:0 0 9px; color:#65786d; font-size:11px; }
        .radar-tracker-feature-list { display:grid; gap:6px; max-height:370px; overflow-y:auto; padding-right:3px; }
        .radar-tracker-feature { display:grid; grid-template-columns:24px minmax(0,1fr) auto; align-items:center; gap:8px; min-height:54px; padding:7px 9px; border:1px solid #e1e8e3; border-left:4px solid #778a80; border-radius:6px; background:#fff; text-align:left; color:var(--radar-ink); cursor:pointer; }
        .radar-tracker-feature:hover { background:#f5f8f6; border-color:#aabfb2; }
        .radar-tracker-feature.is-selected { background:#eaf4ed; outline:2px solid #15543c; outline-offset:-2px; }
        .radar-tracker-feature.emergence { border-left-color:#137a55; }
        .radar-tracker-feature.disappearance { border-left-color:#9d3747; }
        .radar-tracker-feature.intensity { border-left-color:#925a12; }
        .radar-tracker-feature.position { border-left-color:#315fa4; }
        .radar-tracker-feature.shape { border-left-color:#4b6b9c; }
        .radar-tracker-feature.background { border-left-color:#73634c; }
        .radar-tracker-feature-number { color:#637a6f; font-size:11px; font-weight:800; }
        .radar-tracker-feature-copy { display:flex; flex-direction:column; min-width:0; }
        .radar-tracker-feature-copy strong { font-size:12px; line-height:1.25; }
        .radar-tracker-feature-copy small { color:#5d7065; font-size:10px; }
        .radar-tracker-feature-score { color:#425f50; font-size:11px; font-variant-numeric:tabular-nums; }
        .radar-tracker-empty { margin:14px 0; color:var(--radar-muted); font-size:12px; }
        .radar-tracker-detail { margin-top:16px; padding:15px 12px 6px; }
        .radar-tracker-detail-heading { align-items:center; padding:0 5px 8px; }
        .radar-tracker-detail-heading h4 { margin:3px 0 4px; color:var(--radar-brand-900); font-size:17px; }
        .radar-tracker-detail > p { margin:3px 5px 0; font-size:11px; }
        .radar-tracker-method-note { color:#61766a; }
        .radar-tracker-provenance { margin-top:16px; padding:11px 13px; border:1px solid var(--radar-line); border-radius:8px; background:#f8faf8; font-size:12px; }
        .radar-tracker-provenance summary { color:var(--radar-brand-900); font-weight:750; cursor:pointer; }
        .radar-tracker-provenance p { margin:9px 0 0; overflow-wrap:anywhere; }
        .radar-tracker-scan-card:focus-visible, .radar-tracker-feature:focus-visible { outline:3px solid #1b7151; outline-offset:2px; }
        @media(max-width:1100px) { .radar-tracker-main-grid { grid-template-columns:minmax(0,1fr); } .radar-tracker-feature-list { max-height:250px; } .radar-tracker-map-controls { grid-template-columns:repeat(2,minmax(0,1fr)); } .radar-tracker-fit-grid { grid-template-columns:minmax(0,1fr); } }
        @media(max-width:760px) { .radar-transition-mode-row { align-items:stretch; flex-direction:column; gap:4px; } .radar-transition-evidence-select { flex:1 1 auto; } .radar-transition-workspace { padding:12px; } .radar-tracker-header,.radar-tracker-pair-heading,.radar-tracker-detail-heading { flex-wrap:wrap; } .radar-tracker-selectors,.radar-tracker-order-controls,.radar-tracker-map-controls { grid-template-columns:minmax(0,1fr); } .radar-tracker-map-shell { grid-template-columns:50px minmax(0,1fr); gap:5px; } .radar-tracker-map-frame { overflow-x:auto; } .radar-tracker-map-frame > div { min-width:640px; } .radar-tracker-map-scroll { padding-left:1px; padding-right:1px; } .radar-tracker-map-scroll .v-btn { min-width:0; padding:0 2px; font-size:10px; } .radar-tracker-panel-title { flex-wrap:wrap; } .radar-tracker-panel-title .v-input { flex:1 1 100%; } }
        .radar-transition-selectors { display:grid; grid-template-columns:2fr 1.3fr 130px; gap:12px; margin:14px 0; }
        .radar-transition-policy-controls { display:grid; grid-template-columns:minmax(0,2fr) minmax(120px,.45fr) minmax(230px,1fr); gap:12px; margin:14px 0; }
        .radar-transition-timeline { list-style:none; display:grid; grid-template-columns:repeat(auto-fit,minmax(66px,1fr)); gap:7px; padding:0; margin:15px 0 10px; }
        .radar-transition-timeline li { min-width:0; }
        .radar-transition-marker { width:100%; min-height:64px; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:6px; border:1px solid transparent; border-radius:5px; background:transparent; color:#294b3b; }
        .radar-transition-marker span { font-size:11px; overflow-wrap:anywhere; }
        .radar-transition-marker.is-related { background:#f1f7f3; }
        .radar-transition-marker.is-selected { border-color:#087b44; background:#edf6ef; }
        .radar-transition-summary { margin:12px 0 22px; font-weight:600; }
        .radar-transition-map-controls { display:grid; grid-template-columns:1fr 1fr 1fr; gap:16px; align-items:center; margin:14px 0; }
        .radar-transition-map-frame { width:100%; min-width:0; }
        .radar-transition-cursor-map { display:grid; grid-template-columns:38px minmax(0,1fr); gap:0; align-items:stretch; }
        .radar-transition-scan-cursor { position:relative; min-width:0; }
        .radar-transition-inspector-heading { display:flex; gap:12px; flex-wrap:wrap; align-items:center; justify-content:space-between; border-top:1px solid #dce6df; padding-top:20px; margin-top:18px; margin-bottom:16px; }
        .radar-transition-plot-controls { display:flex; gap:10px; flex-wrap:wrap; align-items:center; margin:14px 0 8px; }
        .radar-transition-plot-controls .v-input { min-width:160px; flex:1; }
        @media(max-width:760px) { .radar-transition-selectors,.radar-transition-policy-controls,.radar-transition-map-controls { grid-template-columns:minmax(0,1fr); } }
        .radar-scan-workspace { padding: 18px; scroll-margin-top: 150px; }
        .radar-scan-heading { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 14px; }
        .radar-scan-heading h3 { margin: 0; font-size: 19px; color: var(--radar-brand-900); }
        .radar-scan-selectors { display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 14px; }
        .radar-scan-conditions-line { margin: 10px 0 16px; color: var(--radar-muted); font-size: 13px; }
        .radar-scan-evidence-grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(270px, 320px); gap: 22px; align-items: start; }
        .radar-scan-curve, .radar-scan-evidence { min-width: 0; }
        .radar-scan-curve-controls { display: flex; align-items: center; flex-wrap: wrap; gap: 10px; }
        .radar-scan-curve-controls > .v-autocomplete { flex: 1 1 240px; min-width: 0; }
        .radar-scan-curve-controls > .v-checkbox { flex: 0 0 auto; }
        .radar-scan-chart { width: 100%; height: 460px; min-width: 0; }
        .radar-scan-chart.is-expanded { height: 680px; }
        .radar-scan-caption { margin-top: 0; }
        .radar-scan-evidence { border-left: 1px solid var(--radar-line); padding-left: 18px; }
        .radar-scan-evidence-tabs .v-tab { min-width: 0; padding: 0 9px; font-size: 13px; }
        .radar-scan-findings { display: grid; gap: 0; }
        .radar-scan-finding { display: block; width: 100%; text-align: left; padding: 11px 9px; color: var(--radar-ink); border-bottom: 1px solid var(--radar-line); border-left: 3px solid transparent; cursor: pointer; }
        .radar-scan-finding:hover { background: var(--radar-soft); }
        .radar-scan-finding[aria-pressed='true'] { border-left-color: var(--radar-brand-700); background: var(--radar-soft); }
        .radar-scan-finding strong, .radar-scan-finding span, .radar-scan-finding small { display: block; overflow-wrap: anywhere; }
        .radar-scan-finding strong { font-size: 14px; font-weight: 650; }
        .radar-scan-finding span { margin-top: 3px; font-size: 13px; line-height: 1.45; }
        .radar-scan-finding small { margin-top: 4px; color: var(--radar-muted); font-size: 12px; }
        .radar-scan-selected-evidence { margin-top: 16px; font-size: 13px; overflow-wrap: anywhere; }
        .radar-scan-selected-evidence h4 { margin: 0 0 7px; font-size: 14px; }
        .radar-scan-notes { padding-left: 18px; font-size: 13px; line-height: 1.55; overflow-wrap: anywhere; }
        .radar-scan-notes li { margin: 7px 0; }
        .radar-scan-model table { table-layout: fixed; }
        .radar-scan-model td { white-space: normal; overflow-wrap: anywhere; font-size: 13px; }
        .radar-scan-model th:last-child, .radar-scan-model td:last-child { width: 100px; white-space: nowrap; text-align: right; font-variant-numeric: tabular-nums; }
        .radar-scan-model-note { margin: 14px 0; font-size: 13px; }
        .radar-scan-review-note { margin: 16px 0 0; padding-top: 10px; border-top: 1px solid var(--radar-line); color: var(--radar-muted); font-size: 12px; }
        .radar-scan-settings .v-expansion-panel-title, .radar-experiment-meta .v-expansion-panel-title { background: var(--radar-soft) !important; color: var(--radar-ink) !important; box-shadow: none; font-size: 13px; min-height: 38px; }
        .radar-scan-settings .v-expansion-panel { box-shadow: none; }
        .radar-experiment-meta .v-expansion-panel { box-shadow: none; }
        .radar-scan-empty { padding: 32px 0; color: var(--radar-muted); }
        .radar-scan-inspector .v-card-text { padding: 16px 24px; }
        @media (max-width: 1000px) {
          .radar-scan-evidence-grid { grid-template-columns: minmax(0, 1fr); }
          .radar-scan-evidence { border-left: 0; border-top: 1px solid var(--radar-line); padding: 12px 0 0; }
        }
        @media (max-width: 600px) {
          .radar-scan-workspace { padding: 12px; }
          .radar-scan-selectors { grid-template-columns: minmax(0,1fr); gap: 12px; }
          .radar-scan-heading { align-items: flex-start; flex-wrap: wrap; }
          .radar-scan-curve-controls > .v-autocomplete { flex-basis: 100%; }
          .radar-scan-chart { height: 420px; }
          .radar-scan-chart.is-expanded { height: 520px; }
          .radar-scan-inspector .v-card-text { padding: 12px; }
          .radar-scan-workspace > .radar-scan-heading { margin-bottom: 10px; flex-wrap: nowrap; }
          .radar-scan-heading .v-btn { min-width: 0; padding: 0 6px; }
          .radar-experiment-result-tabs .v-tab { min-width: 0; }
        }
        .radar-inspector-card { height: 100vh; height: 100dvh; display: flex; flex-direction: column; overflow: hidden; }
        .radar-inspector-toolbar { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px; padding: 16px; position: sticky; top: 0; z-index: 2; background: white; }
        .radar-inspector-toolbar, .radar-inspector-card > .radar-section-help { flex: 0 0 auto; }
        .radar-inspector-frame { width: 100%; flex: 1 1 0; min-height: 0; overflow: auto; }
        .radar-inspector-frame > div { min-width: 0; width: 100%; height: 100%; }
        .radar-inspector-fit > div { min-width: 650px; min-height: calc(100% + max(0px, var(--radar-fit-min-height, 720px) - 720px)); }
        .radar-observation-details { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 330px), 1fr)); column-gap: 20px; }
        .radar-observation-details > div { padding: 8px 0; border-bottom: 1px solid #dce5df; }
        .radar-observation-details dt { font-weight: 700; }
        .radar-observation-details dd { margin: 2px 0; overflow-wrap: anywhere; white-space: pre-wrap; }
        .radar-observations-table { overflow-x: auto; }
        @media (max-width: 600px) {
            .radar-primary-plot-card .radar-plot-frame { overflow-x: auto; }
            .radar-primary-plot-card .radar-plot-frame > div { min-width: 650px; }
            .radar-plot-scroll-hint { display: block; margin-top: 6px; font-size: 0.85rem; color: #52635b; }
        }
        .radar-stage-results, .radar-full-results { margin-top: 18px; }
        .radar-stage-results > h3, .radar-full-results > h3 { margin: 0; color: var(--radar-brand-900); font-size: 20px; }
        .radar-stage-tabs { margin: 12px 0 10px; border-bottom: 1px solid var(--radar-line); }
        .radar-stage-content { min-width: 0; }
        .radar-refinement-card-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(215px, 1fr)); gap: 9px; margin-bottom: 10px; }
        .radar-refinement-card { min-width: 0; padding: 13px; background: #fff; border: 1px solid var(--radar-line); border-left: 4px solid var(--radar-brand-700); border-radius: 8px; }
        .radar-refinement-card h4 { margin: 5px 0 8px; color: var(--radar-ink); font-size: 13px; overflow-wrap: anywhere; }
        .radar-refinement-card p { margin: 6px 0; color: #344740; font-size: 11px; line-height: 1.45; }
        .radar-refinement-card span { color: var(--radar-muted); font-size: 11px; }
        .radar-refinement-rwp { color: var(--radar-brand-700); font-size: 18px; font-weight: 800; }
        .radar-full-progression { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 8px; margin: 11px 0; }
        .radar-progression-item { display: flex; gap: 8px; padding: 11px; background: #fff; border: 1px solid var(--radar-line); border-radius: 7px; }
        .radar-progression-item strong, .radar-progression-item span { display: block; }
        .radar-progression-item strong { font-size: 12px; color: var(--radar-ink); }
        .radar-progression-item span { margin-top: 3px; font-size: 11px; color: var(--radar-muted); }
        .radar-plot-category-row { display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 10px; }
        .radar-file-groups { border: 1px solid var(--radar-line); border-radius: 8px; overflow: hidden; }
        .radar-gsasii-launch { flex: 0 0 auto; }
        .radar-file-toolbar { display: grid; grid-template-columns: minmax(240px, 1fr) minmax(210px, 280px); gap: 12px; align-items: center; margin-bottom: 11px; }
        .radar-file-row { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding: 9px 2px; border-bottom: 1px solid var(--radar-line); }
        .radar-file-row:last-child { border-bottom: 0; }
        .radar-file-copy { min-width: 0; }
        .radar-file-copy strong, .radar-file-copy span { display: block; overflow-wrap: anywhere; }
        .radar-file-copy strong { color: var(--radar-ink); font-size: 13px; }
        .radar-file-copy span { margin-top: 2px; color: var(--radar-muted); font-size: 11px; }
        .radar-activity-panel { border: 1px solid var(--radar-line); border-radius: 8px; overflow: hidden; }
        .radar-activity-row { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding: 9px 0; border-bottom: 1px solid var(--radar-line); }
        .radar-activity-row:last-child { border-bottom: 0; }
        .radar-empty-compact { padding: 12px; color: var(--radar-muted); font-size: 12px; line-height: 1.45; text-align: center; }
        .radar-technical-panel { border: 1px solid var(--radar-line); border-radius: 8px; overflow: hidden; }
        .radar-result-card .v-data-table, .radar-technical-panel .v-data-table { max-width: 100%; overflow-x: auto; }
        @media (max-width: 1280px) {
          .radar-metric-grid { grid-template-columns: repeat(3, minmax(120px, 1fr)); }
          .radar-result-overview-grid { grid-template-columns: 1fr; }
        }
        @media (max-width: 1050px) {
          .radar-context-header { position: static; flex-wrap: wrap; }
          .radar-layout, .radar-layout.is-collapsed { display: block; }
          .radar-setup-scrim { display: block; position: fixed; inset: 64px 0 0; z-index: 10; background: rgba(9, 30, 20, .44); }
          .radar-setup-rail { position: fixed; top: 64px; bottom: 0; left: 0; z-index: 11; width: min(420px, 92vw);
            max-height: none; border-right: 1px solid var(--radar-line-strong); border-bottom: 0;
            box-shadow: 12px 0 32px rgba(9, 30, 20, .18); }
          .radar-drawer-close { display: inline-flex !important; position: sticky; top: -18px; z-index: 2;
            width: 100%; justify-content: flex-start; background: #eef5f1; }
          .radar-workspace-empty { min-height: 430px; }
          .radar-empty-grid { grid-template-columns: 1fr; }
        }
        @media (max-width: 700px) {
          .radar-library-source-grid { grid-template-columns: 1fr; }
          .radar-context-header { padding: 8px 10px; }
          .radar-product-subtitle, .radar-run-chip { display: none; }
          .radar-workspace-inner { padding: 15px 10px 38px; }
          .radar-run-context, .radar-section-heading { align-items: flex-start; flex-direction: column; }
          .radar-workspace-nav { overflow-x: auto; }
          .radar-workspace-nav .v-btn { flex: 0 0 auto; }
          .radar-experiment-grid { grid-template-columns: minmax(0, 1fr); }
          .radar-experiment-phase-card, .radar-experiment-quality-card,
          .radar-experiment-heatmap-card, .radar-experiment-table-card,
          .radar-experiment-latest-card, .radar-experiment-queue-card { grid-column: 1; grid-row: auto; }
          .radar-experiment-controls { grid-template-columns: minmax(0, 1fr); }
          .radar-metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
          .radar-field-pair { grid-template-columns: 1fr; }
          .radar-mode-cards, .radar-file-toolbar { grid-template-columns: 1fr; }
          .radar-stage-timeline { grid-template-columns: repeat(6, 130px); }
          .radar-monitor-summary { grid-template-columns: 1fr; }
          .radar-progress-number { align-items: flex-start; }
          .radar-upload-card { grid-template-columns: 1fr; }
          .radar-upload-actions { justify-content: flex-start; }
        }
        """
