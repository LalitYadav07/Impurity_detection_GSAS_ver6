"""NOVA controls for saved, replayable post-analysis view instances."""

from __future__ import annotations

import asyncio
import csv
import math
from collections import Counter
from pathlib import Path

from trame.widgets import html, plotly, vuetify3 as vuetify
from pydantic import ValidationError

from .post_analysis import (
    PostAnalysisSettings,
    ViewSettings,
    RECIPES,
    AXES,
    AxisMapping,
    calculate_views,
    recipe_options,
    _phase_rows,
)
from .post_analysis_plot import view_figure, export_bundle, display_x
from .uploads import NamedFileUpload
from .scan_interpretation_ui import ScanInterpretationMixin
from .transition_tracking_ui import TransitionTrackingMixin


class PostAnalysisMixin(TransitionTrackingMixin, ScanInterpretationMixin):
    def _init_post_analysis(self):
        state = self.server.state
        state.post_analysis = PostAnalysisSettings().model_dump(mode="json")
        state.post_analysis_selected = [v["kind"] for v in state.post_analysis["views"]]
        state.post_analysis_recipes = [
            option for option in recipe_options()
            if option["value"] not in {"broadening", "atomic_structure"}
        ]
        state.post_analysis_active = "cells"
        state.post_analysis_view_options = []
        state.post_analysis_phase_options = []
        state.post_analysis_metric_options = []
        state.post_analysis_branch_options = ["all"]
        state.post_analysis_reference_options = []
        state.post_analysis_editor = {}
        state.post_analysis_status = "Waiting for completed scans"
        state.post_analysis_notices = []
        state.post_analysis_fit_rows = []
        state.post_analysis_panels = []
        state.post_analysis_mapping_path = ""
        state.post_analysis_curve_path = ""
        state.post_analysis_curve_options = []
        state.post_analysis_signal_options = []
        state.post_analysis_error = ""
        state.post_analysis_show_all = False
        state.post_analysis_bank_options = []
        state.post_analysis_sample_options = []
        state.post_analysis_reference_needed = False
        state.post_analysis_active_points = 0
        state.post_analysis_temperature_axis = False
        state.post_analysis_observation_rows = []
        state.post_analysis_observation_search = ""
        state.post_analysis_controls_panel = 0
        state.post_analysis_inspector_open = False
        state.post_analysis_inspector_title = ""
        state.post_analysis_inspector_view = ""
        state.post_analysis_inspector_kind = "post"
        state.post_analysis_inspector_min_height = 0
        state.post_analysis_inspector_figure = {"data": [], "layout": {}}
        state.post_analysis_point_open = False
        state.post_analysis_point_details = []
        state.post_analysis_point_can_open = False
        self._post_analysis_widgets = []
        self._post_analysis_scans = []
        self._post_analysis_result = {"views": []}
        self._post_analysis_scope_states = {}
        self._post_analysis_scope_owner = None
        self._select_post_analysis_editor()
        self._init_scan_interpretation()
        self._init_transition_tracking()

    def _post_analysis_setup(self):
        vuetify.VAutocomplete(
            label="Additional result plots",
            v_model=("post_analysis_selected",),
            items=("post_analysis_recipes",),
            multiple=True,
            chips=True,
            closable_chips=True,
            density="compact",
            variant="outlined",
            hide_details=True,
            update_modelValue=(self.update_post_analysis_selection, "[$event]"),
        )
        html.P(
            "Choose the scientific views to update as scans finish. Requirements are checked per phase and bank.",
            classes="radar-section-help",
        )

    def _post_control(self, label, field, items, **kwargs):
        vuetify.VSelect(
            label=label,
            v_model=(f"post_analysis_editor.{field}",),
            items=(items,),
            density="compact",
            variant="outlined",
            hide_details=True,
            update_modelValue=(self.update_post_analysis_setting, f"['{field}', $event]"),
            **kwargs,
        )

    def _post_analysis_dashboard(self):
        with html.Section(classes="radar-result-card radar-post-analysis-card mb-4"):
            html.H3("Additional result plots")
            with html.Div(classes="radar-post-toolbar"):
                vuetify.VSelect(
                    label="View",
                    v_model=("post_analysis_active",),
                    items=("post_analysis_view_options",),
                    density="compact",
                    variant="outlined",
                    hide_details=True,
                    update_modelValue=(self.select_post_analysis_view, "[$event]"),
                )
                vuetify.VBtn(
                    "Expand plot",
                    click=(self.open_plot_inspector, "['post']"),
                    variant="outlined",
                    size="small",
                    disabled=("!post_analysis_active_points",),
                )
            vuetify.VAlert(
                v_show="!!post_analysis_error",
                text=("post_analysis_error",),
                type="error",
                variant="tonal",
                density="compact",
                classes="my-2",
            )
            with vuetify.VExpansionPanels(
                v_if="!!post_analysis_active", variant="accordion", classes="my-2",
                v_model=("post_analysis_controls_panel",),
            ):
                with vuetify.VExpansionPanel(title="Axis, phases and display"):
                    with vuetify.VExpansionPanelText():
                        with html.Div(classes="radar-post-controls"):
                            self._post_control(
                                "Horizontal axis",
                                "axis",
                                [
                                    {
                                        "title": {
                                            "shared": "Use experiment axis",
                                            "auto": "Automatic",
                                            "run_number": "Run number",
                                            "start_time": "Acquisition time",
                                            "elapsed_time": "Elapsed time",
                                            "sample_state": "Composition / preparation state",
                                        }.get(a, a.replace("_", " ").title()),
                                        "value": a,
                                    }
                                    for a in AXES
                                ],
                            )
                            self._post_control("Metric", "metric", "post_analysis_metric_options",
                                v_if="!post_analysis_editor.lattice_series?.length")
                            self._post_control(
                                "Representation",
                                "representation",
                                "post_analysis_representation_options",
                            )
                            self._post_control(
                                "Phases shown",
                                "phases",
                                "post_analysis_phase_options",
                                multiple=True,
                                chips=True,
                                clearable=True,
                                v_if="post_analysis_editor.metric !== 'phase_ratio' && !post_analysis_editor.lattice_series?.length",
                            )
                            self._post_control(
                                "Lattice signals (optional)", "lattice_series", "post_analysis_signal_options",
                                multiple=True, chips=True, clearable=True,
                                v_if="post_analysis_editor.kind === 'thermal_expansion' && post_analysis_editor.metric !== 'phase_ratio' && !post_analysis_editor.reference_curve_id",
                            )
                            for field, label in [("ratio_numerator", "Ratio numerator"), ("ratio_denominator", "Ratio denominator")]:
                                self._post_control(label, field, "post_analysis_signal_options", clearable=True,
                                    v_if="post_analysis_editor.metric === 'phase_ratio'")
                            self._post_control(
                                "Banks shown",
                                "banks",
                                "post_analysis_bank_options",
                                v_if="post_analysis_bank_options.length > 1",
                                multiple=True,
                                chips=True,
                                clearable=True,
                            )
                            self._post_control(
                                "Samples shown",
                                "samples",
                                "post_analysis_sample_options",
                                v_if="post_analysis_sample_options.length > 1",
                                multiple=True,
                                chips=True,
                                clearable=True,
                            )
                            vuetify.VCombobox(
                                v_if="post_analysis_reference_needed",
                                label="Reference scan",
                                v_model=("post_analysis_editor.reference_run",),
                                items=("post_analysis_reference_options",),
                                clearable=True,
                                density="compact",
                                variant="outlined",
                                hint="Blank pins the first eligible acquisition in each compatible series.",
                                persistent_hint=True,
                                update_modelValue=(
                                    self.update_post_analysis_setting,
                                    "['reference_run', $event]",
                                ),
                            )
                            self._post_control(
                                "Branch / cycle",
                                "branch",
                                "post_analysis_branch_options",
                                v_if="post_analysis_branch_options.length > 2",
                            )
                            self._post_control("Temperature display", "temperature_display_unit",
                                [{"title": "Kelvin (K)", "value": "K"}, {"title": "Celsius (°C)", "value": "C"}],
                                v_if="post_analysis_temperature_axis")
                        html.P(
                            "Empty phase, bank or sample filters show all. Hiding a phase does not renormalize its fraction.",
                            classes="radar-section-help",
                        )
                        with html.Div(classes="radar-button-row"):
                            vuetify.VCheckbox(
                                label="Connect within each path",
                                v_model=("post_analysis_editor.connect",),
                                density="compact",
                                hide_details=True,
                                update_modelValue=(
                                    self.update_post_analysis_setting,
                                    "['connect', $event]",
                                ),
                            )
                            vuetify.VCheckbox(
                                label="Show conditional 1σ error bars",
                                v_model=("post_analysis_editor.show_uncertainty",),
                                density="compact",
                                hide_details=True,
                                update_modelValue=(
                                    self.update_post_analysis_setting,
                                    "['show_uncertainty', $event]",
                                ),
                            )
                            vuetify.VCheckbox(
                                label="Show recorded temperature span on x (range, not 1σ)",
                                v_if="post_analysis_temperature_axis",
                                v_model=("post_analysis_editor.show_temperature_span",),
                                density="compact", hide_details=True,
                                update_modelValue=(self.update_post_analysis_setting, "['show_temperature_span', $event]"),
                            )
                        html.P("For several phases or cell directions, choose explicit lattice signals. Relative scales allow their changes to be compared. Error bars exclude calibration and model systematics; normalized points share a baseline.",
                            v_if="post_analysis_editor.kind === 'thermal_expansion'", classes="radar-section-help")
            self._post_reference_controls()
            with html.Div(
                v_for="postView in post_analysis_panels.filter(v => post_analysis_show_all || v.id === post_analysis_active)",
                key="postView.id",
                classes="radar-post-view my-3",
            ):
                html.H3("{{ postView.title }}")
                html.P(
                    "{{ postView.status }} · {{ postView.point_count }} eligible observations",
                    classes="radar-section-help",
                )
                vuetify.VAlert(
                    v_if="postView.review_required",
                    text="Scientific review required. Values depend on the model, calibration and recorded metadata.",
                    type="warning",
                    variant="tonal",
                    density="compact",
                    classes="my-2",
                )
                vuetify.VAlert(
                    v_if="postView.point_count === 0",
                    text=("postView.empty_reason",),
                    type="info",
                    variant="tonal",
                    density="compact",
                    classes="my-2",
                )
                vuetify.VBtn(
                    "Edit this view",
                    v_if="post_analysis_show_all",
                    click=(self.select_post_analysis_view, "[postView.id]"),
                    variant="text",
                    size="small",
                )
                with html.Div(
                    v_if="postView.point_count > 0",
                    classes="radar-plot-frame",
                    style=("'height:' + postView.figure.layout.height + 'px; min-height:360px'",),
                ):
                    figure = plotly.Figure(
                        display_mode_bar=True,
                        responsive=True,
                        style="height:100%;width:100%",
                        click=(
                            self.select_post_analysis_point,
                            "[{points: ($event.points || []).map(p => ({customdata: p.customdata}))}, postView.id]",
                        ),
                        relayout=(self.relayout_post_analysis, "[postView.id, $event]"),
                    )
                    figure.data = ("postView.figure.data",)
                    figure.layout = ("postView.figure.layout",)
                html.P(
                    "Click a point to inspect its scan, phase, reference and source. Drag to zoom; double-click to reset.",
                    v_if="postView.point_count > 0",
                    classes="radar-section-help",
                )
                with vuetify.VExpansionPanels(variant="accordion", classes="my-2"):
                    with vuetify.VExpansionPanel(
                        title=(
                            "'Requirements and skipped values (' + postView.notices.length + ')'",
                        )
                    ):
                        with vuetify.VExpansionPanelText():
                            html.P(
                                "{{ notice }}",
                                v_for="notice in postView.notices",
                                key="notice",
                                classes="radar-section-help",
                            )
                vuetify.VDataTable(
                    v_if="postView.fits.length",
                    items=("postView.fits",),
                    headers=(
                        [
                            {"title": "Phase / bank / branch", "key": "label"},
                            {"title": "α (K⁻¹)", "key": "alpha"},
                            {"title": "Conditional s.u.", "key": "alpha_esd"},
                            {"title": "Fit range (K)", "key": "fit_interval"},
                        ],
                    ),
                    density="compact",
                )
                vuetify.VDataTable(
                    v_if="postView.crossings.length",
                    items=("postView.crossings",),
                    headers=(
                        [
                            {"title": "Branch", "key": "branch"},
                            {"title": "Candidate interval", "key": "interval"},
                            {"title": "Bracketing scans", "key": "runs"},
                            {"title": "Threshold", "key": "threshold"},
                        ],
                    ),
                    density="compact",
                )
            with vuetify.VExpansionPanels(
                v_if="!!post_analysis_active", variant="accordion", classes="my-2"
            ):
                with vuetify.VExpansionPanel(
                    title=("'Data behind this plot (' + post_analysis_observation_rows.length + ')'",)
                ):
                    with vuetify.VExpansionPanelText():
                        vuetify.VTextField(
                            label="Search table",
                            v_model=("post_analysis_observation_search",),
                            clearable=True,
                            density="compact",
                            variant="outlined",
                            hide_details=True,
                        )
                        html.P(
                            "Includes unavailable and excluded values with their reason. The download retains full precision and all selected views.",
                            classes="radar-section-help",
                        )
                        vuetify.VDataTable(
                            items=("post_analysis_observation_rows",),
                            search=("post_analysis_observation_search",),
                            headers=(
                                [
                                    {"title": label, "key": key}
                                    for key, label in [
                                        ("scan", "Scan"),
                                        ("phase", "Phase"),
                                        ("bank", "Bank"),
                                        ("x", "Horizontal coordinate"),
                                        ("value", "Value"),
                                        ("uncertainty", "Conditional s.u."),
                                        ("reference", "Reference"),
                                        ("status", "Status / reason"),
                                    ]
                                ],
                            ),
                            density="compact",
                            items_per_page=10,
                            classes="radar-observations-table",
                        )
                with vuetify.VExpansionPanel(title="Choose and compare views"):
                    with vuetify.VExpansionPanelText():
                        self._post_analysis_setup()
                        vuetify.VCheckbox(
                            label="Show all selected views together",
                            v_model=("post_analysis_show_all",),
                            density="compact",
                            hide_details=True,
                        )
                        with html.Div(classes="radar-button-row"):
                            vuetify.VBtn(
                                "Duplicate view",
                                click=self.duplicate_post_analysis_view,
                                variant="text",
                                size="small",
                                disabled=("!post_analysis_active",),
                            )
                            vuetify.VBtn(
                                "Remove this view",
                                click=self.remove_post_analysis_view,
                                variant="text",
                                size="small",
                                disabled=("!post_analysis_active",),
                            )
            # Advanced definitions are deliberately below the scientific view.
            self._post_analysis_advanced_controls()
            with html.Div(classes="radar-button-row"):
                vuetify.VBtn(
                    "Download views and observations",
                    click=self.download_post_analysis,
                    variant="outlined",
                    size="small",
                )
                vuetify.VBtn(
                    "Save view settings",
                    click=self.save_post_analysis_settings,
                    variant="outlined",
                    size="small",
                )
                vuetify.VBtn(
                    "Choose new automatic reference",
                    v_if="post_analysis_reference_needed",
                    click=self.reset_post_analysis_reference,
                    variant="text",
                    size="small",
                )

    def _post_analysis_inspection_dialogs(self):
        with vuetify.VDialog(v_model=("post_analysis_inspector_open",), fullscreen=True):
            with vuetify.VCard(classes="radar-inspector-card"):
                with html.Div(classes="radar-inspector-toolbar"):
                    html.H3("{{ post_analysis_inspector_title }}")
                    vuetify.VBtn(
                        "Close expanded plot",
                        click="post_analysis_inspector_open = false",
                        variant="outlined",
                        size="small",
                    )
                html.P(
                    "Drag to zoom. Double-click to reset. Use the legend to hide or restore a series.",
                    classes="radar-section-help px-4",
                )
                with html.Div(
                    classes=(
                        "'radar-inspector-frame' + (post_analysis_inspector_kind === 'post' ? '' : ' radar-inspector-fit')",
                    ),
                    style=("'--radar-fit-min-height:' + post_analysis_inspector_min_height + 'px'",),
                ):
                    figure = plotly.Figure(
                        display_mode_bar=True,
                        responsive=True,
                        style="height:100%;width:100%",
                        click=(
                            self.select_post_analysis_point,
                            "[{points: ($event.points || []).map(p => ({customdata: p.customdata}))}, post_analysis_inspector_view]",
                        ),
                    )
                    figure.data = ("post_analysis_inspector_figure.data",)
                    figure.layout = ("post_analysis_inspector_figure.layout",)
        with vuetify.VDialog(v_model=("post_analysis_point_open",), max_width=900, scrollable=True):
            with vuetify.VCard():
                vuetify.VCardTitle("Observation details")
                with vuetify.VCardText():
                    with html.Dl(classes="radar-observation-details"):
                        with html.Div(
                            v_for="detail in post_analysis_point_details", key="detail.label"
                        ):
                            html.Dt("{{ detail.label }}")
                            html.Dd("{{ detail.value }}")
                with vuetify.VCardActions():
                    vuetify.VBtn(
                        "Open scan result",
                        v_if="post_analysis_point_can_open",
                        click=self.open_post_analysis_scan_async,
                        variant="outlined",
                    )
                    vuetify.VBtn(
                        "Close observation details",
                        click="post_analysis_point_open = false",
                        variant="text",
                    )

    def _post_reference_controls(self):
        with vuetify.VExpansionPanels(variant="accordion", classes="my-2",
                v_if="post_analysis_editor.kind === 'thermal_expansion' && !post_analysis_editor.lattice_series?.length && ['a','b','c','volume','phase_ratio'].includes(post_analysis_editor.metric)"):
            with vuetify.VExpansionPanel(title="Reference comparison / lattice thermometry (optional)"):
                with vuetify.VExpansionPanelText():
                    html.P("Supply a reviewed expansion curve for this material and measurement condition. CSV columns: temperature_K (or temperature_C), value, unit, source. Units: angstrom, angstrom^3 or dimensionless for a ratio. Use at least three strictly increasing temperatures. The curve is interpolated without extrapolation.", classes="radar-section-help")
                    NamedFileUpload("post_analysis_curve_path", label="Reference curve CSV",
                        help_text="Include provenance in the source column. No reference is inferred from the phase name.",
                        extensions=[".csv"], key="post-analysis-reference-curve")
                    vuetify.VBtn("Import reference curve", click=self.import_post_analysis_curve, variant="outlined", size="small", classes="my-2")
                    with html.Div(classes="radar-post-controls"):
                        self._post_control("Reference curve", "reference_curve_id", "post_analysis_curve_options")
                        self._post_control("Comparison", "reference_output", [
                            {"title": "Expansion with reference overlay", "value": "overlay"},
                            {"title": "Excess expansion over reference", "value": "residual"},
                            {"title": "Inferred sample temperature (K)", "value": "temperature"},
                            {"title": "Inferred − logged temperature (K)", "value": "temperature_offset"},
                        ])
                        vuetify.VTextField(label="Baseline temperature standard uncertainty (K, optional)",
                            type="text", inputmode="decimal", variant="outlined", density="compact",
                            v_model=("post_analysis_editor.baseline_temperature_esd",),
                            update_modelValue=(self.update_post_analysis_setting, "['baseline_temperature_esd', $event]"))
                    vuetify.VCheckbox(
                        label="I reviewed material/composition, pressure and phase range, and assume the explicit baseline temperature is correct",
                        v_model=("post_analysis_editor.reference_curve_reviewed",), density="compact",
                        update_modelValue=(self.update_post_analysis_setting, "['reference_curve_reviewed', $event]"))
                    html.P("Choose an explicit Reference scan above. Thermometry assumes the reference curve describes this specimen; strain, reaction or composition changes can invalidate it. Ambiguous inversions are withheld. Bars propagate available fit and supplied temperature uncertainty, and exclude unknown reference/model systematics.", classes="radar-section-help")

    def _post_analysis_advanced_controls(self):
        with vuetify.VExpansionPanels(variant="accordion", classes="my-2"):
            with vuetify.VExpansionPanel(title="Scientific definitions and additional inputs"):
                with vuetify.VExpansionPanelText():
                    vuetify.VCheckbox(
                        label="Include fixed model values (exploratory)",
                        v_model=("post_analysis_editor.include_fixed",),
                        density="compact",
                        update_modelValue=(
                            self.update_post_analysis_setting,
                            "['include_fixed', $event]",
                        ),
                    )
                    html.P(
                        "A mapped axis needs a reviewed CSV: axis, run_id, sample_id, value, unit, source, kind, verified. Use sample_id for sample_state; exact run_id for other axes. kind is measured, nominal_composition, preparation_history or user_supplied. verified must be true.",
                        classes="radar-section-help",
                    )
                    NamedFileUpload(
                        "post_analysis_mapping_path",
                        label="Reviewed axis mapping CSV",
                        help_text="Acquisition metadata remains the default. A run mapping must represent that scan's acquisition interval.",
                        extensions=[".csv"],
                        key="post-analysis-axis-mapping",
                    )
                    vuetify.VBtn(
                        "Import axis mapping",
                        click=self.import_post_analysis_mapping,
                        variant="outlined",
                        size="small",
                    )
                    vuetify.VBtn(
                        "Clear imported mappings",
                        click=self.clear_post_analysis_mapping,
                        variant="text",
                        size="small",
                    )
                    with html.Div(
                        v_if="post_analysis_editor.kind === 'reaction_progress'",
                        classes="radar-field-pair",
                    ):
                        for field, label in [
                            ("progress_start", "Progress start value"),
                            ("progress_end", "Progress end value"),
                        ]:
                            self._number_field(
                                label=label,
                                v_model=(f"post_analysis_editor.{field}",),
                                density="compact",
                                variant="outlined",
                                update_modelValue=(
                                    self.update_post_analysis_setting,
                                    f"['{field}', $event]",
                                ),
                            )
                        vuetify.VTextField(
                            label="Time zero (ISO timestamp with timezone)",
                            v_model=("post_analysis_editor.time_zero",),
                            density="compact",
                            variant="outlined",
                            update_modelValue=(
                                self.update_post_analysis_setting,
                                "['time_zero', $event]",
                            ),
                        )
                    self._number_field(
                        v_if="post_analysis_editor.kind === 'transition_hysteresis'",
                        label="Curve crossing level (optional)",
                        v_model=("post_analysis_editor.threshold",),
                        density="compact",
                        variant="outlined",
                        update_modelValue=(
                            self.update_post_analysis_setting,
                            "['threshold', $event]",
                        ),
                    )
                    with html.Div(
                        v_if="post_analysis_editor.kind === 'lattice_strain' && post_analysis_editor.metric === 'd_hkl'"
                    ):
                        vuetify.VTextField(
                            label="h k l (for d_hkl)",
                            v_model=("post_analysis_hkl",),
                            density="compact",
                            variant="outlined",
                            update_modelValue=(self.update_post_analysis_hkl, "[$event]"),
                        )
                    with html.Div(v_if="post_analysis_editor.kind === 'thermal_expansion'"):
                        vuetify.VCheckbox(
                            label="Fit expansion coefficient on each qualified branch",
                            v_model=("post_analysis_editor.fit_expansion",),
                            density="compact",
                            update_modelValue=(
                                self.update_post_analysis_setting,
                                "['fit_expansion', $event]",
                            ),
                        )
                        for field, label in [
                            ("fit_min", "Fit minimum temperature (K)"),
                            ("fit_max", "Fit maximum temperature (K)"),
                            (
                                "max_temperature_span",
                                "Maximum within-scan temperature range (K)",
                            ),
                        ]:
                            self._number_field(
                                label=label,
                                v_model=(f"post_analysis_editor.{field}",),
                                density="compact",
                                variant="outlined",
                                update_modelValue=(
                                    self.update_post_analysis_setting,
                                    f"['{field}', $event]",
                                ),
                            )
                    vuetify.VCombobox(
                        label="Runs excluded from this calculation",
                        v_model=("post_analysis_editor.excluded_runs",),
                        items=("post_analysis_reference_options",),
                        multiple=True,
                        chips=True,
                        density="compact",
                        variant="outlined",
                        update_modelValue=(
                            self.update_post_analysis_setting,
                            "['excluded_runs', $event]",
                        ),
                    )

    def _post_settings(self):
        return PostAnalysisSettings.model_validate(self.server.state.post_analysis)

    @staticmethod
    def _post_analysis_owner_token(owner):
        if owner is None:
            return None
        marker = getattr(owner, "_radar_post_analysis_owner", None)
        if not isinstance(marker, tuple) or len(marker) != 2 or marker[0] != id(owner):
            # The identity check also gives copy.copy(controller) a new token.
            marker = (id(owner), object())
            owner._radar_post_analysis_owner = marker
        return marker[1]

    def _remember_post_analysis_scope(self):
        scope = getattr(self, "_post_analysis_scope", "")
        if not scope:
            return
        self._post_analysis_scope_states[scope] = {
            "owner_token": self._post_analysis_owner_token(getattr(self, "_post_analysis_scope_owner", None)),
            "settings": self._post_settings().model_dump(mode="json"),
            "active": self.server.state.post_analysis_active,
        }

    def _activate_post_analysis_scope(self, scope, settings=None, *, owner=None, prefer_settings=False):
        """Switch editor and rendered data together; calculations stay scope-local."""
        if (getattr(self, "_post_analysis_scope", "") == scope
                and getattr(self, "_post_analysis_scope_owner", None) is owner):
            return False
        cache = getattr(self, "_post_analysis_scope_states", {})
        self._post_analysis_scope_states = cache
        saved = cache.get(scope, {})
        if saved.get("owner_token") is not self._post_analysis_owner_token(owner):
            saved = {}
        restored = settings if prefer_settings and settings is not None else (
            PostAnalysisSettings.model_validate(saved["settings"]) if saved else settings)
        state = self.server.state
        self._post_analysis_scope = scope
        self._post_analysis_scope_owner = owner
        self._post_analysis_scans = []
        self._post_analysis_pending = []
        self._post_analysis_result = {"views": []}
        state.post_analysis_active = saved.get("active", "")
        state.post_analysis_panels = []
        state.post_analysis_notices = []
        state.post_analysis_fit_rows = []
        state.post_analysis_observation_rows = []
        state.post_analysis_phase_options = []
        state.post_analysis_signal_options = []
        state.post_analysis_reference_options = []
        state.post_analysis_bank_options = []
        state.post_analysis_sample_options = []
        state.post_analysis_branch_options = ["all"]
        state.post_analysis_active_points = 0
        state.post_analysis_status = "Waiting for completed scans"
        state.post_analysis_inspector_open = False
        state.post_analysis_inspector_min_height = 0
        state.post_analysis_inspector_figure = {"data": [], "layout": {}}
        state.post_analysis_point_open = False
        self._set_post_settings(restored if restored is not None else PostAnalysisSettings())
        from plotly.graph_objects import Figure
        for widget in getattr(self, "_post_analysis_widgets", []):
            widget.update(Figure())
        self._remember_post_analysis_scope()
        return True

    def _activate_watch_post_analysis(self, controller):
        scope = "watch:" + (str(controller.source_directory) if controller is not None else "none")
        saved = controller.state.post_analysis if controller is not None else None
        settings = PostAnalysisSettings.model_validate(saved) if saved else None
        changed = self._activate_post_analysis_scope(scope, settings, owner=controller, prefer_settings=True)
        if changed:
            from .scan_interpretation import InterpretationSettings
            self.server.state.scan_interpretation = InterpretationSettings.model_validate(
                controller.state.scan_interpretation if controller is not None else {}
            ).model_dump(mode="json")

    def _set_post_settings(self, settings):
        state = self.server.state
        state.post_analysis = settings.model_dump(mode="json")
        state.post_analysis_selected = list(dict.fromkeys(v.kind for v in settings.views))
        if getattr(state, "post_analysis_active", None) not in {v.id for v in settings.views}:
            state.post_analysis_active = settings.views[0].id if settings.views else ""
        self._select_post_analysis_editor()

    def _post_view_title(self, view):
        if view.kind != "thermal_expansion":
            return RECIPES[view.kind][0]
        if view.lattice_series:
            return f"Lattice expansion · {len(view.lattice_series)} signals"
        if view.metric == "phase_ratio":
            signal = "two-signal ratio"
        else:
            phases = {str(r.get("phase_key")): str(r.get("phase") or "").split(" - ")[0]
                for scan in getattr(self, "_post_analysis_scans", []) for r in _phase_rows(scan)[0]}
            name = phases.get(view.phases[0], "Lattice") if len(view.phases) == 1 else "Lattice"
            signal = name + " " + (view.metric or "a")
        if view.reference_curve_id:
            prefix = {"overlay": "Expansion + reference", "residual": "Excess expansion",
                "temperature": "Inferred temperature", "temperature_offset": "Inferred − logged temperature"}[view.reference_output]
            return prefix + " · " + signal
        representation = RECIPES[view.kind][2] if view.representation == "auto" else view.representation
        prefix = {"absolute": "Cell value", "difference": "Change from reference",
            "relative": "Relative change (%)", "permille": "Fractional expansion (‰)",
            "normalized": "Normalized value"}.get(representation, "Cell change")
        return prefix + " · " + signal

    def _select_post_analysis_editor(self):
        state = self.server.state
        settings = self._post_settings()
        view = next((v for v in settings.views if v.id == state.post_analysis_active), None)
        totals = Counter(self._post_view_title(v) for v in settings.views)
        seen = Counter()
        state.post_analysis_view_options = []
        for item in settings.views:
            title = self._post_view_title(item)
            seen[title] += 1
            if totals[title] > 1:
                title += f" ({seen[title]})"
            state.post_analysis_view_options.append({"title": title, "value": item.id})
        state.post_analysis_editor = view.model_dump(mode="json") if view else {}
        if view:
            state.post_analysis_editor = {**state.post_analysis_editor, "reference_curve_id": view.reference_curve_id or ""}
        if view and not view.metric:
            state.post_analysis_editor = {
                **state.post_analysis_editor,
                "metric": RECIPES[view.kind][1],
            }
        state.post_analysis_hkl = " ".join(map(str, view.hkl)) if view else "1 0 0"
        kind = view.kind if view else "phase_evolution"
        state.post_analysis_metric_options = (
            ["weight_percent"]
            if kind == "phase_evolution"
            else (
                ["c/a", "b/a", "orthorhombicity"]
                if kind == "distortion"
                else (
                    ["a", "b", "c", "alpha", "beta", "gamma", "volume", "phase_ratio"]
                    if kind == "thermal_expansion"
                    else (
                        ["a", "b", "c", "volume", "d_hkl"]
                        if kind == "lattice_strain"
                        else ["weight_percent", "a", "b", "c", "volume", "c/a", "orthorhombicity"]
                    )
                )
            )
        )
        reps = ["auto", "absolute", "difference", "relative"]
        if kind == "reaction_progress":
            reps = ["auto", "progress"]
        if kind == "lattice_strain":
            reps += ["microstrain"]
        if kind == "thermal_expansion":
            reps += ["permille", "normalized"]
        state.post_analysis_representation_options = reps
        labels = {
            "weight_percent": "Phase fraction",
            "a": "Lattice a",
            "b": "Lattice b",
            "c": "Lattice c",
            "volume": "Cell volume",
            "alpha": "Cell angle α",
            "beta": "Cell angle β",
            "gamma": "Cell angle γ",
            "d_hkl": "d(hkl) spacing",
            "orthorhombicity": "Orthorhombicity",
            "phase_ratio": "Ratio of two lattice signals",
        }
        state.post_analysis_metric_options = [
            {"title": labels.get(metric, metric), "value": metric}
            for metric in state.post_analysis_metric_options
        ]
        state.post_analysis_representation_options = [
            {
                "title": {
                    "auto": "Recipe default",
                    "absolute": "Absolute value",
                    "difference": "Change from reference",
                    "relative": "Relative change (%)",
                    "permille": "Fractional expansion (‰) · 1000(L/L₀ − 1)",
                    "normalized": "Normalized lattice signal · L/L₀",
                    "microstrain": "Reference strain (µε)",
                    "progress": "Defined progress proxy",
                }[rep],
                "value": rep,
            }
            for rep in reps
        ]
        representation = (
            RECIPES[kind][2] if not view or view.representation == "auto" else view.representation
        )
        state.post_analysis_reference_needed = representation in {
            "difference",
            "relative",
            "microstrain",
            "permille", "normalized",
        }
        state.post_analysis_curve_options = [{"title": "None", "value": ""}, *[
            {"title": c.label, "value": c.id} for c in settings.reference_curves.values()
        ]]

    def update_post_analysis_selection(self, selected=None, **_):
        state = self.server.state
        selected = (
            selected if isinstance(selected, list) else list(state.post_analysis_selected or [])
        )
        try:
            if any(kind not in RECIPES for kind in selected):
                raise ValueError("Unknown post-analysis recipe")
            settings = self._post_settings()
            views = [v for v in settings.views if v.kind in selected]
            for kind in dict.fromkeys(selected):
                if not any(v.kind == kind for v in views):
                    views.append(ViewSettings(id=kind, kind=kind))
            self._set_post_settings(
                PostAnalysisSettings.model_validate(
                    {**settings.model_dump(), "views": [v.model_dump() for v in views]}
                )
            )
            self._refresh_post_analysis()
        except ValueError as exc:
            state.post_analysis_error = str(exc)
        state.flush()

    def select_post_analysis_view(self, value=None, **_):
        self.server.state.post_analysis_active = str(value or "")
        self.server.state.post_analysis_observation_search = ""
        self._select_post_analysis_editor()
        self._refresh_post_analysis()
        self.server.state.flush()

    def duplicate_post_analysis_view(self, **_):
        settings = self._post_settings()
        current = next(
            (v for v in settings.views if v.id == self.server.state.post_analysis_active), None
        )
        if current is None:
            return
        used = {v.id for v in settings.views}
        index = 2
        while f"{current.kind}-{index}" in used:
            index += 1
        duplicate = current.model_copy(update={"id": f"{current.kind}-{index}"})
        payload = settings.model_dump()
        payload["views"].append(duplicate.model_dump())
        try:
            validated = PostAnalysisSettings.model_validate(payload)
            self.server.state.post_analysis_active = duplicate.id
            self._set_post_settings(validated)
            self._refresh_post_analysis()
        except ValueError as exc:
            self.server.state.post_analysis_error = str(exc)
        self.server.state.flush()

    def update_post_analysis_setting(self, field, value, **_):
        state = self.server.state
        try:
            settings = self._post_settings()
            current = next(v for v in settings.views if v.id == state.post_analysis_active)
            if field not in ViewSettings.model_fields or field in {"id", "kind"}:
                raise ValueError("Unsupported setting")
            if value is None and field in {"phases", "samples", "banks", "excluded_runs", "lattice_series"}:
                value = []
            if value == "" and field in {
                "reference_run",
                "progress_start",
                "progress_end",
                "time_zero",
                "threshold",
                "fit_min",
                "fit_max",
                "reference_curve_id", "ratio_numerator", "ratio_denominator", "baseline_temperature_esd",
            }:
                value = None
            change = {**current.model_dump(), field: value}
            if field in {"metric", "phases", "samples", "banks", "reference_run", "reference_curve_id", "ratio_numerator", "ratio_denominator"}:
                change["reference_curve_reviewed"] = False
            if field == "metric":
                change.update(lattice_series=[], x_range=None, y_range=None)
                if value == "phase_ratio":
                    change.update(phases=[], fit_expansion=False)
                if value not in {"a", "b", "c", "volume", "phase_ratio"}:
                    change["reference_curve_id"] = None
            if field == "lattice_series" and value:
                change.update(reference_curve_id=None, reference_curve_reviewed=False, x_range=None, y_range=None)
            if field == "reference_curve_id" and value:
                change.update(lattice_series=[])
                if current.representation not in {"relative", "permille", "normalized"}:
                    change["representation"] = "permille"
            if field == "representation" and value not in {"relative", "permille", "normalized"}:
                change.update(reference_curve_id=None, reference_curve_reviewed=False)
            if field in {"axis", "temperature_display_unit", "representation", "reference_output",
                    "reference_curve_id", "reference_run", "ratio_numerator", "ratio_denominator"}:
                change.update(x_range=None, y_range=None)
            changed = ViewSettings.model_validate(change)
            payload = settings.model_dump()
            payload["views"] = [
                changed.model_dump() if v.id == current.id else v.model_dump()
                for v in settings.views
            ]
            self._set_post_settings(PostAnalysisSettings.model_validate(payload))
            state.post_analysis_error = ""
            self._refresh_post_analysis()
        except (ValueError, StopIteration) as exc:
            state.post_analysis_error = str(exc)
            self._select_post_analysis_editor()
        state.flush()

    def remove_post_analysis_view(self, **_):
        settings = self._post_settings()
        active = self.server.state.post_analysis_active
        payload = settings.model_dump()
        payload["views"] = [v for v in payload["views"] if v["id"] != active]
        payload["references"] = {
            key: value
            for key, value in payload["references"].items()
            if not key.startswith(active + ":")
        }
        self._set_post_settings(PostAnalysisSettings.model_validate(payload))
        self._refresh_post_analysis()
        self.server.state.flush()

    def update_post_analysis_hkl(self, value, **_):
        try:
            hkl = [int(v) for v in str(value).replace(",", " ").split()]
            if len(hkl) != 3:
                raise ValueError("Enter three integer Miller indices")
            self.update_post_analysis_setting("hkl", hkl)
        except ValueError as exc:
            self.server.state.post_analysis_error = str(exc)
            self.server.state.flush()

    def _refresh_post_analysis(self, scans=None, pending=None, *, refresh_tracking=True):
        if not hasattr(self, "_post_analysis_scans"):
            return
        if scans is not None:
            self._post_analysis_scans = list(scans)
        if pending is not None:
            self._post_analysis_pending = list(pending)
        interpretation_scans = getattr(self, "_interpretation_all_watch_scans", None)
        if not str(getattr(self, "_post_analysis_scope", "")).startswith("watch:") or interpretation_scans is None:
            interpretation_scans = self._post_analysis_scans
        # The calibrated tracker replaces the former live heuristic comparison.
        # Saved comparison readers remain available for old report replay.
        if refresh_tracking:
            self._refresh_transition_tracking(interpretation_scans, getattr(self, "_post_analysis_pending", []))
        settings = self._post_settings()
        result = calculate_views(
            self._post_analysis_scans, settings, pending=getattr(self, "_post_analysis_pending", [])
        )
        settings.references = result["references"]
        settings.phase_colors = result["phase_colors"]
        self.server.state.post_analysis = settings.model_dump(mode="json")
        result["settings"] = settings.model_dump(mode="json")
        self._post_analysis_result = result
        controller = getattr(self, "_powgen_controller", None)
        if controller is not None and str(getattr(self, "_post_analysis_scope", "")).startswith(
            "watch:"
        ):
            controller.state.post_analysis = settings.model_dump(mode="json")
        state = self.server.state
        by_id = {view.id: view for view in settings.views}
        state.post_analysis_panels = [
            {
                "id": v["id"],
                "title": self._post_view_title(by_id[v["id"]]),
                "status": v["status"].replace("_", " "),
                "review_required": bool(v.get("review_required")),
                "empty_reason": self._post_empty_reason(v),
                "notices": v["notices"],
                "point_count": sum(
                    p["value"] is not None and p["x"] is not None and not p.get("display_hidden")
                    for s in v["series"]
                    for p in s["points"]
                ),
                "figure": self._post_inline_figure(v, by_id[v["id"]]),
                "fits": [{**fit, "label": self._post_fit_label(v, fit)} for fit in v["fits"]],
                "crossings": v["crossings"],
            }
            for v in result["views"]
        ]
        selected = next((v for v in result["views"] if v["id"] == state.post_analysis_active), None)
        state.post_analysis_temperature_axis = (selected or {}).get("axis") == "temperature"
        self._select_post_analysis_editor()
        state.post_analysis_status = (
            selected["status"].replace("_", " ").capitalize()
            if selected
            else "No post-analysis view selected"
        )
        state.post_analysis_notices = selected["notices"] if selected else []
        state.post_analysis_observation_rows = self._post_observations(selected or {})
        state.post_analysis_active_points = sum(
            p["value"] is not None and p["x"] is not None and not p.get("display_hidden")
            for s in (selected or {}).get("series", [])
            for p in s["points"]
        )
        state.post_analysis_bank_options = sorted(
            {int(s["bank"]) for s in self._post_analysis_scans if s.get("bank") is not None}
        )
        state.post_analysis_sample_options = sorted(
            {
                str((s.get("metadata") or {}).get("sample_id"))
                for s in self._post_analysis_scans
                if (s.get("metadata") or {}).get("sample_id")
            }
        )
        phases = {str(row.get("phase_key") or row.get("phase_id") or row.get("phase")): str(row.get("phase") or row.get("phase_key"))
            for scan in self._post_analysis_scans for row in _phase_rows(scan)[0]}
        state.post_analysis_phase_options = [
            {"title": name, "value": key} for key, name in phases.items()
        ]
        state.post_analysis_signal_options = [
            {"title": f"{name.split(' - ')[0]} · {metric}", "value": {"phase_key": key, "metric": metric}}
            for key, name in phases.items() for metric in ["a", "b", "c", "volume"]
        ]
        state.post_analysis_reference_options = [
            str(s.get("run_id") or s.get("run_name") or s.get("run_number"))
            for s in self._post_analysis_scans
        ]
        state.post_analysis_branch_options = [
            "all",
            *dict.fromkeys(
                p["branch"] for s in (selected or {}).get("series", []) for p in s["points"]
            ),
        ]
        state.post_analysis_fit_rows = [
            {**fit, "label": self._post_fit_label(selected, fit)}
            for fit in (selected or {}).get("fits", [])
        ]
        if selected:
            view = next(v for v in settings.views if v.id == selected["id"])
            for widget in self._post_analysis_widgets:
                widget.update(view_figure(selected, view))
        else:
            import plotly.graph_objects as go

            for widget in self._post_analysis_widgets:
                widget.update(go.Figure())
        self._remember_post_analysis_scope()

    @staticmethod
    def _post_inline_figure(result, view):
        figure = view_figure(result, view)
        if result.get("review_required"):
            # The inline panel already has the review banner. Standalone
            # figures and downloads retain their own warning in view_figure.
            figure.layout.title = None
            figure.layout.margin.t = 35
        return plotly.Figure.to_data(figure)

    def import_post_analysis_curve(self, **_):
        from .thermal_reference import load_reference_csv

        state = self.server.state
        try:
            curve = load_reference_csv(state.post_analysis_curve_path or "")
            payload = self._post_settings().model_dump()
            payload["reference_curves"][curve.id] = curve.model_dump()
            for view in payload["views"]:
                if view["id"] == state.post_analysis_active:
                    view.update(reference_curve_id=curve.id, reference_curve_reviewed=False,
                        lattice_series=[], representation="permille", x_range=None, y_range=None)
            self._set_post_settings(PostAnalysisSettings.model_validate(payload))
            state.post_analysis_error = ""
            self._refresh_post_analysis()
        except (ValueError, OSError, UnicodeError) as exc:
            state.post_analysis_error = str(exc)
        state.flush()

    def import_post_analysis_mapping(self, **_):
        state = self.server.state
        try:
            path = Path(state.post_analysis_mapping_path or "")
            if not path.is_file() or path.stat().st_size > 5_000_000:
                raise ValueError("Choose a mapping CSV smaller than 5 MB")
            settings = self._post_settings()
            payload = settings.model_dump()
            mapping = {axis: dict(values) for axis, values in payload["axis_mappings"].items()}
            with path.open(encoding="utf-8-sig", newline="") as handle:
                for index, row in enumerate(csv.DictReader(handle), 2):
                    if index > 10002:
                        raise ValueError("Mapping exceeds 10,000 rows")
                    axis = str(row.get("axis") or "").strip()
                    supported = {'temperature','magnetic_field','pressure','voltage','capacity','sample_state'}
                    if axis not in supported:
                        raise ValueError(f"Mapping row {index}, column axis: {axis[:80]!r} is unsupported. Choose one of: {', '.join(sorted(supported))}.")
                    key_column = 'sample_id' if axis == 'sample_state' else 'run_id'
                    key = str(
                        row.get(key_column) or ""
                    ).strip()
                    if not key:raise ValueError(f'Mapping row {index}, column {key_column}: enter the exact identifier for this mapping.')
                    if str(row.get("verified") or "").strip().lower() != "true":
                        raise ValueError(
                            f"Mapping row {index}: review the value and set verified=true"
                        )
                    value = str(row.get("value") or "").strip()
                    try:
                        value = float(value)
                    except ValueError:
                        pass
                    uncertainty = str(row.get('standard_uncertainty') or '').strip()
                    try:uncertainty = float(uncertainty) if uncertainty else None
                    except ValueError:raise ValueError(f'Mapping row {index}, column standard_uncertainty: enter a nonnegative number or leave it blank.') from None
                    entry = {
                        "value": value,
                        "unit": str(row.get("unit") or "").strip(),
                        "source": str(row.get("source") or "").strip(),
                        "kind": str(row.get("kind") or '').strip(),
                        "verified": True,
                        "branch": str(row.get("branch") or "").strip() or None,
                        "cycle": str(row.get("cycle") or "").strip() or None,
                        "standard_uncertainty": uncertainty,
                    }
                    try:AxisMapping.model_validate(entry)
                    except ValidationError as exc:
                        first=exc.errors(include_url=False)[0]
                        field='.'.join(str(v) for v in first.get('loc',())) or 'value'
                        raise ValueError(f"Mapping row {index}, column {field}: {first.get('msg','invalid value')}. Review this field; the existing mappings were not changed.") from None
                    if key in mapping.get(axis, {}) and mapping[axis][key] != entry:
                        raise ValueError(
                            f"Mapping row {index}: conflicting duplicate; remove the previous mapping before replacing it"
                        )
                    mapping.setdefault(axis, {})[key] = entry
            payload["axis_mappings"] = mapping
            for view in payload["views"]:
                view["reference_curve_reviewed"] = False
            self._set_post_settings(PostAnalysisSettings.model_validate(payload))
            state.post_analysis_error = ""
            self._refresh_reviewed_axis_views()
        except (ValueError, OSError) as exc:
            state.post_analysis_error = str(exc)
        state.flush()

    def download_post_analysis(self, **_):
        self._refresh_post_analysis()
        self.download_file(
            "radar-pd-post-analysis.zip",
            "application/zip",
            export_bundle(
                self._post_analysis_result, self._post_settings(), self._post_analysis_scans
            ),
        )

    def clear_post_analysis_mapping(self, **_):
        settings = self._post_settings()
        settings.axis_mappings = {}
        for view in settings.views:
            view.reference_curve_reviewed = False
        self._set_post_settings(settings)
        self._refresh_reviewed_axis_views()
        self.server.state.flush()

    def _refresh_reviewed_axis_views(self):
        controller = getattr(self, "_powgen_controller", None)
        if controller is not None and str(getattr(self, "_post_analysis_scope", "")).startswith("watch:"):
            controller.state.post_analysis = self._post_settings().model_dump(mode="json")
            self._sync_powgen_rows()
        else:
            self._refresh_post_analysis()

    def reset_post_analysis_reference(self, **_):
        settings = self._post_settings()
        active = self.server.state.post_analysis_active
        settings.references = {
            key: value
            for key, value in settings.references.items()
            if not key.startswith(active + ":")
        }
        payload = settings.model_dump()
        for view in payload["views"]:
            if view["id"] == active:
                view["reference_run"] = None
                view["reference_curve_reviewed"] = False
        self._set_post_settings(PostAnalysisSettings.model_validate(payload))
        self._refresh_post_analysis()
        self.server.state.flush()

    @staticmethod
    def _post_empty_reason(view):
        reasons = Counter(
            p.get("reason") for s in view.get("series", []) for p in s["points"] if p.get("reason")
        )
        if "missing or unqualified horizontal-axis metadata" in reasons:
            axis = str(view.get("axis", "selected")).replace("_", " ")
            return f"No qualified {axis} values are available. Choose another horizontal axis or import a reviewed mapping under Scientific definitions and additional inputs."
        if reasons:
            return (
                "No eligible observations: "
                + reasons.most_common(1)[0][0]
                + ". Inspect the observations and requirements below."
            )
        return next(
            iter(view.get("notices", [])),
            "No eligible values. Inspect the observations and requirements below.",
        )

    @staticmethod
    def _post_fit_label(view, fit):
        series = next(
            (s for s in (view or {}).get("series", []) if s["key"] == fit["series"]), None
        )
        if series is None:
            return str(fit["branch"])
        metric = " · " + series["metric"] if series.get("metric") else ""
        return f"{series['phase']}{metric} · bank {series['bank']} · sample {series['sample']} · {fit['branch']}"

    @staticmethod
    def _post_observations(view):
        def value(number, unit=""):
            if number is None:
                return "Unavailable"
            try:
                text = f"{float(number):.10g}"
            except (ValueError, TypeError):
                text = str(number)  # Reviewed categorical preparation states are valid axes.
            return text + (f" {unit}" if unit else "")

        rows = []
        for series in view.get("series", []):
            for point in series["points"]:
                variance = point.get("variance")
                status = point.get("reason") or point.get("state") or "Not assessed"
                if point.get("excluded"):
                    status = "Excluded · " + status
                elif point.get("display_hidden"):
                    status = "Hidden by branch filter · " + status
                if point.get("scientific_status") == "needs_review":
                    status = "Review required · " + status
                x = display_x(view, point.get("x"))
                unit = ("°C" if view.get("temperature_display_unit") == "C" else "K") if view.get("axis") == "temperature" else point.get("axis_unit", "")
                if view.get("axis") != "start_time":
                    x = value(x, unit)
                rows.append(
                    {
                        "scan": point["run_id"],
                        "phase": series["phase"] + (f" · {point.get('metric')}" if view.get("metric") == "multiple" else ""),
                        "bank": series["bank"],
                        "x": x,
                        "value": value(point.get("value"), view.get("value_unit", "")),
                        "uncertainty": value(
                            math.sqrt(variance) if variance is not None and variance >= 0 else None
                        ),
                        "reference": point.get("reference_run") or "None",
                        "status": status,
                    }
                )
        return rows

    def open_plot_inspector(self, kind="post", view_id=None, **_):
        state = self.server.state
        if kind in {"fit", "gallery"}:
            from .results import load_plot_with_fallback

            path = state.selected_plot if kind == "fit" else state.gallery_selected_plot
            loaded = load_plot_with_fallback(state.plot_options, path)
            if loaded is None:
                state.error_message = (
                    "The selected plot is no longer available. Choose another published plot."
                )
                state.flush()
                return
            figure = loaded[2]
            title = str(figure.layout.title.text or "Published plot")
            view_id = ""
        else:
            view_id = str(view_id or state.post_analysis_active)
            view = next(
                (v for v in self._post_analysis_result["views"] if v["id"] == view_id), None
            )
            if view is None:
                return
            setting = next(v for v in self._post_settings().views if v.id == view_id)
            figure = view_figure(view, setting)
            title = view["title"]
        state.post_analysis_inspector_min_height = (
            int(figure.layout.height or 720) if kind in {"fit", "gallery"} else 0
        )
        figure.update_layout(height=None, autosize=True)
        state.post_analysis_inspector_title = title
        state.post_analysis_inspector_kind = kind
        state.post_analysis_inspector_view = view_id
        state.post_analysis_inspector_figure = plotly.Figure.to_data(figure)
        state.post_analysis_inspector_open = True
        state.flush()

    def select_post_analysis_point(self, payload, view_id=None, **_):
        points = payload.get("points") if isinstance(payload, dict) else None
        if points and isinstance(points[0].get("customdata"), (list, tuple)):
            data = points[0]["customdata"]
            if not data:
                return
            run_id = str(data[0])
            phase_key = str(data[6]) if len(data) > 6 else None
            metric = str(data[11]) if len(data) > 11 else None
            view = next(
                (
                    v
                    for v in self._post_analysis_result["views"]
                    if v["id"] == (view_id or self.server.state.post_analysis_active)
                ),
                None,
            )
            matches = [
                (s, p)
                for s in (view or {}).get("series", [])
                for p in s["points"]
                if p["run_id"] == run_id and (phase_key is None or s["phase_key"] == phase_key)
                and (metric is None or p.get("metric", (view or {}).get("metric")) == metric)
            ]
            if not matches:
                return
            series, point = matches[0]
            scan = next(
                (s for s in self._post_analysis_scans if str(s.get("run_id")) == run_id), {}
            )
            phase = next(
                (
                    p
                    for p in (scan.get("observables") or {}).get("phases", [])
                    if p.get("phase_key") == series["phase_key"]
                ),
                {},
            )
            from .post_analysis import metric_unit

            horizontal = display_x(view, point.get("x"))
            unit = ("°C" if view.get("temperature_display_unit") == "C" else "K") if view.get("axis") == "temperature" else point.get("axis_unit")
            variance = point.get("variance")
            details = [
                ("Scan", run_id),
                ("Phase", series["phase"]),
                ("Model phase ID", phase.get("phase_id")),
                ("Sample", series["sample"]),
                ("Source bank", series["bank"]),
                ("Metric", point.get("metric", view.get("metric"))),
                ("Value", point.get("value")),
                ("Value unit", view.get("value_unit")),
                ("Raw model value", point.get("raw_value")),
                ("Raw model unit", metric_unit(point.get("metric", view.get("metric")), "absolute")),
                (
                    "Conditional standard uncertainty",
                    math.sqrt(variance) if variance is not None and variance >= 0 else None,
                ),
                ("Reference scan", point.get("reference_run")),
                ("Reference curve", (view.get("reference_curve") or {}).get("source")),
                ("Uncertainty scope", point.get("uncertainty_note")),
                ("Logged temperature (K)", point.get("logged_temperature_K")),
                ("Inferred temperature (K)", point.get("inferred_temperature_K")),
                ("Horizontal coordinate", horizontal),
                ("Axis unit", unit),
                ("Axis source", point.get("axis_source")),
                ("Refinement state", point.get("state")),
                ("Scientific status", point.get("scientific_status")),
                ("Reason / limitation", point.get("reason")),
                ("GPX SHA-256", point.get("source_gpx_sha256")),
            ]
            state = self.server.state
            state.post_analysis_point_details = [
                {"label": k, "value": str(v) if v is not None and v != "" else "Not available"}
                for k, v in details
            ]
            state.post_analysis_point_can_open = str(
                getattr(self, "_post_analysis_scope", "")
            ).startswith("watch:")
            self._post_analysis_point_run_id = run_id
            state.post_analysis_point_open = True
            state.flush()

    def open_post_analysis_scan(self, **_):
        if str(getattr(self, "_post_analysis_scope", "")).startswith("watch:"):
            self.server.state.post_analysis_point_open = False
            self.server.state.post_analysis_inspector_open = False
            self.select_powgen_scan(self._post_analysis_point_run_id)
            self.open_powgen_selected_run()

    async def open_post_analysis_scan_async(self, **_):
        if str(getattr(self, "_post_analysis_scope", "")).startswith("watch:"):
            self.server.state.post_analysis_point_open = False
            self.server.state.post_analysis_inspector_open = False
            self.select_powgen_scan(self._post_analysis_point_run_id)
            await self.open_powgen_selected_run_async()

    def relayout_post_analysis(self, view_id, event, **_):
        """Persist visible ranges; link x zoom only for compatible physical axes."""
        if not isinstance(event, dict):
            return
        settings = self._post_settings()
        payload = settings.model_dump()
        current = next((v for v in payload["views"] if v["id"] == view_id), None)
        if current is None:
            return
        changed = False
        for axis, field in [("xaxis", "x_range"), ("yaxis", "y_range")]:
            value = (
                [event[axis + ".range[0]"], event[axis + ".range[1]"]]
                if axis + ".range[0]" in event and axis + ".range[1]" in event
                else event.get(axis + ".range")
            )
            if event.get(axis + ".autorange") is True:
                value = None
            elif value is None:
                continue
            if value is not None and (not isinstance(value, (list, tuple)) or len(value) != 2):
                continue
            if (
                current[field] is not None
                and value is not None
                and list(current[field]) == list(value)
            ):
                continue
            if current[field] is None and value is None:
                continue
            current[field] = value
            changed = True
            if field == "x_range":
                results = {v["id"]: v for v in self._post_analysis_result["views"]}
                source = results.get(view_id, {})
                signature = lambda v: (
                    v.get("axis"),
                    {
                        (s.get("axis_unit"), p.get("axis_kind"))
                        for s in v.get("series", [])
                        for p in s["points"]
                        if p["x"] is not None
                    },
                )
                if source.get("axis") not in {"run_number", "sample_state"}:
                    for other in payload["views"]:
                        if other["id"] != view_id and signature(
                            results.get(other["id"], {})
                        ) == signature(source):
                            linked = value
                            target = results.get(other["id"], {})
                            if value is not None and source.get("axis") == "temperature":
                                source_offset = 273.15 if source.get("temperature_display_unit") == "C" else 0.
                                target_offset = 273.15 if target.get("temperature_display_unit") == "C" else 0.
                                try:
                                    linked = [float(x) + source_offset - target_offset for x in value]
                                except (TypeError, ValueError):
                                    continue
                            other[field] = linked
        if changed:
            try:
                self._set_post_settings(PostAnalysisSettings.model_validate(payload))
                self._refresh_post_analysis()
                self.server.state.flush()
            except ValueError as exc:
                self.server.state.post_analysis_error = str(exc)
                self.server.state.flush()

    async def save_post_analysis_settings(self, **_):
        try:
            controller = getattr(self, "_powgen_controller", None)
            if controller is not None and str(getattr(self, "_post_analysis_scope", "")).startswith(
                "watch:"
            ):
                controller.state.post_analysis = self._post_settings().model_dump(mode="json")
                await asyncio.to_thread(controller.persist_state)
                self.server.state.notice = (
                    "Saved post-analysis settings and references to the watch checkpoint."
                )
            else:
                self.save_current_configuration()
        except Exception as exc:
            self.server.state.post_analysis_error = f"View settings were not saved: {exc}"
        self.server.state.flush()
