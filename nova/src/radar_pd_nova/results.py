"""Result discovery and Plotly rendering for normalized RADAR-PD outputs."""

from __future__ import annotations

import csv
import base64
import json
import mimetypes
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import plotly.graph_objects as go
from dateutil.tz import tzstr
from plotly.subplots import make_subplots
from gpx_recipe.fit_domain import NATIVE_FIT_CONVENTION, native_powder_fit_mask
from .scan_conditions import qualified_metadata, condition_display
from .phase_model_labels import lattice_display_rows
from .plot_colors import CATEGORICAL, DIFFERENCE, OBSERVED, SELECTED


_EASTERN_TIME = tzstr("EST5EDT,M3.2.0/2,M11.1.0/2")


def baseline_convergence_summary(result: dict[str, Any]) -> dict[str, Any]:
    """Present only convergence evidence bound to a published source GPX."""
    unknown = dict(schema="radar-baseline-convergence-summary/v1", status="unknown", label="Unknown", maximum=None,
        native_converged=None, aborted=None, covariance_fresh=False, last_cycle_complete=False,
        message="Native convergence is unknown: complete evidence bound to the retained GPX was not published.")
    evidence = result.get("native_convergence")
    if not isinstance(evidence, dict) or evidence.get("schema") != "radar-baseline-convergence/v1":
        return unknown
    source_hash, published_hash = evidence.get("source_sha256"), evidence.get("published_sha256")
    if not all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
               for value in (source_hash, published_hash)):
        return unknown
    matches = [row for row in result.get("gpx_projects") or [] if isinstance(row, dict)
        and (row.get("source_path") or row.get("path")) == evidence.get("source_gpx")
        and row.get("sha256") == source_hash and row.get("published_sha256") == published_hash]
    if len(matches) != 1:
        return unknown
    finite = lambda value: isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)
    count = evidence.get("independent_parameters")
    ratios = evidence.get("last_cycle_ratios")
    complete = (evidence.get("last_cycle_complete") is True and type(count) is int and count > 0
        and isinstance(ratios, dict) and len(ratios) == count
        and evidence.get("missing_last_cycle_parameters") == []
        and all(isinstance(name, str) and name and finite(value) for name, value in ratios.items()))
    maximum = max((abs(value) for value in ratios.values()), default=None) if complete else None
    claimed = evidence.get("last_cycle_max_shift_over_sigma")
    if complete and (not finite(claimed) or not np.isclose(claimed, maximum, rtol=1e-12, atol=1e-12)):
        return unknown
    native = evidence.get("native_converged")
    native = native if type(native) is bool else None
    aborted = evidence.get("aborted") is True
    fresh = evidence.get("covariance_fresh") is True
    if aborted:
        status, label, message = "needs_review", "Aborted", "The native refinement reported an abort. The retained candidate requires scientific review."
    elif native is False:
        status, label, message = "needs_review", "Not reached", "The native refinement did not reach convergence. The retained candidate requires scientific review."
    elif native is True and fresh and complete:
        status, label, message = "converged", "Reported", "The native solver reported convergence."
    elif native is True:
        status, label, message = "needs_review", "Unverified", "Native convergence is unverified for the retained candidate."
    else:
        status, label, message = "unknown", "Unknown", "Native convergence is unverified for the retained candidate."
    if not fresh:
        message += " A current covariance is unavailable."
    if not complete:
        message += " Final-cycle shifts and positive sigmas do not cover every independent parameter."
    if complete:
        message += f" Largest final-cycle shift / conditional s.u.: {maximum:.5g}."
    return dict(schema="radar-baseline-convergence-summary/v1", status=status, label=label,
        maximum=maximum, message=message, native_converged=native, aborted=aborted,
        covariance_fresh=fresh, last_cycle_complete=complete)


def experiment_convergence_notice(rows: list[dict[str, Any]]) -> str:
    """Flag the loaded baseline cohort without excluding any trend points."""
    fits = [row for row in rows if str(row.get("analysis_mode") or "").lower() != "rapid"
            and (row.get("lattice_parameters") or _as_float(row.get("rwp")) is not None
                 or _as_float(row.get("final_rwp")) is not None)]
    failed = unknown = 0
    for row in fits:
        value = row.get("native_convergence") or {}
        if not isinstance(value, dict) or value.get("schema") != "radar-baseline-convergence-summary/v1":
            unknown += 1
        elif value.get("native_converged") is False or value.get("aborted") is True:
            failed += 1
        elif not (value.get("native_converged") is True and value.get("aborted") is False
                  and value.get("covariance_fresh") is True and value.get("last_cycle_complete") is True
                  and isinstance(value.get("maximum"), (int, float)) and not isinstance(value.get("maximum"), bool)
                  and _as_float(value.get("maximum")) is not None and value["maximum"] >= 0):
            unknown += 1
    if not failed and not unknown:
        return ""
    return (f"Loaded baseline fits in this experiment: {failed} not converged or aborted; {unknown} with unknown or incomplete "
            f"convergence; {len(fits)} total. Trends and covariance uncertainties remain conditional. All values remain displayed.")


def _pipeline_decision(value: Any) -> str:
    return "Pipeline accepted" if str(value).strip().lower() == "accepted" else _humanize(str(value))


def _has_baseline(result: dict[str, Any]) -> bool:
    return (str(result.get("analysis_mode") or "full").lower() == "full"
        and bool(result.get("native_convergence") or result.get("gpx_projects")
                 or result.get("lattice_parameters") or _as_float(result.get("final_rwp")) is not None))


_FORMULA_TOKEN = r"[A-Z][a-z]?(?:\d+(?:\.\d*)?|\.\d+)?"


def _canonical_phase_name(value: Any) -> str:
    """Normalize formula typography without altering ordinary phase names."""

    text = " ".join(str(value or "").split())
    compact = re.sub(r"\s+", "", text)
    tokens = re.findall(_FORMULA_TOKEN, compact)
    if tokens and "".join(tokens) == compact:
        return re.sub(r"([A-Z][a-z]?)1(?:\.0+)?(?=[A-Z]|$)", r"\1", compact)
    return text


def _display_phase_name(value: str) -> str:
    """Shorten long formula coefficients only in the presentation label."""
    tokens = re.findall(_FORMULA_TOKEN, value)
    if not tokens or "".join(tokens) != value:
        return value

    def shorten(match: re.Match) -> str:
        element, coefficient = match.groups()
        if len(coefficient.partition('.')[2]) < 7:
            return match.group()
        rounded = format(Decimal(format(Decimal(coefficient), '.4g')), 'f')
        if '.' in rounded:
            rounded = rounded.rstrip('0').rstrip('.')
        return element + ('' if rounded == '1' else rounded)

    return re.sub(r'([A-Z][a-z]?)(\d*\.\d+)', shorten, value)


def _canonical_space_group(value: Any) -> str:
    """Compact a Hermann-Mauguin symbol while retaining its group number."""

    text = " ".join(str(value or "").split())
    if not text:
        return text
    number_match = re.match(r"^(.*?)\s*\((\d{1,3})\)\s*$", text)
    symbol = (number_match.group(1) if number_match else text).strip()
    number = number_match.group(2) if number_match else None
    compact_symbol = re.sub(r"\s+", "", symbol)
    if number and compact_symbol:
        return f"{compact_symbol} ({number})"
    return compact_symbol or (f"({number})" if number else text)


def _split_phase_label(label: str) -> tuple[str, str | None]:
    match = re.match(r"^(.*?)\s*\(SG\s+(.+)\)\s*$", label, flags=re.IGNORECASE)
    if match:
        phase = _canonical_phase_name(match.group(1).strip())
        space_group = _canonical_space_group(match.group(2).strip())
        return phase or label, space_group or None
    separated = re.match(
        r"^(.*?)\s+(?:[\u2013\u2014]|--|\|)\s+(.+?\(\d{1,3}\))\s*$",
        label,
    )
    if not separated:
        return _canonical_phase_name(label), None
    phase = _canonical_phase_name(separated.group(1).strip())
    space_group = _canonical_space_group(separated.group(2).strip())
    return phase or label, space_group or None


def _canonical_phase_label(value: Any) -> str:
    phase, space_group = _split_phase_label(str(value or "").strip())
    return f"{phase} (SG {space_group})" if space_group else phase


def _display_phase_label(phase_id: Any, label: Any = None) -> str:
    """Hide catalog storage identifiers from plot labels without changing data keys."""

    phase_text = str(phase_id or "").strip()
    label_text = str(label or "").strip()
    wrapped_prefix = f"{phase_text} ("
    if phase_text and label_text.startswith(wrapped_prefix) and label_text.endswith(")"):
        scientific_text = label_text[len(wrapped_prefix) : -1].strip()
        if scientific_text:
            return _canonical_phase_label(scientific_text)
    if label_text:
        return _canonical_phase_label(label_text)
    if len(phase_text) > 48:
        return phase_text[:45].rstrip("_-") + "..."
    return _canonical_phase_label(phase_text) or "Phase"


def _phase_axis_label(label: Any) -> str:
    """Compact a scientific phase label for the dedicated Bragg-tick axis."""

    text = _canonical_phase_label(label or "Phase")
    number_match = re.search(r"\((\d{1,3})\)\)?$", text)
    if not number_match:
        return text if len(text) <= 48 else text[:45].rstrip(" _-") + "..."
    number = number_match.group(1)
    prefix = text[: number_match.start()].rstrip(" )")
    formula = prefix
    for separator in (" - ", " | ", " / ", " -- "):
        if separator in prefix:
            formula = prefix.split(separator, 1)[0].strip()
            break
    if formula == prefix:
        formula = re.split(r"\s+[\u2013\u2014]\s+", prefix, maxsplit=1)[0].strip()
    if formula and formula != prefix:
        compact = f"{formula} (SG {number})"
        return compact if len(compact) <= 48 else compact[:45].rstrip(" _-") + "..."
    return text if len(text) <= 48 else text[:45].rstrip(" _-") + "..."


def _phase_map_tick_labels(labels: list[str]) -> list[str]:
    """Leave room for the map while keeping ambiguous model names distinct."""
    compact = []
    for label in labels:
        bank = re.search(r" · Bank [^·]+$", label)
        suffix = bank.group(0) if bank else ""
        phase, group = _split_phase_label(label[:bank.start()] if bank else label)
        formula = phase.split(" - ", 1)[0]
        candidate = f"{formula} (SG {group}){suffix}" if group and formula != phase else label
        compact.append(candidate)
    return [candidate if compact.count(candidate) == 1 else original
            for candidate, original in zip(compact, labels)]


def _eastern_iso_timestamp(value: Any) -> str | None:
    """Return a browser-stable ISO timestamp with the Eastern UTC offset."""

    text = str(value or "").strip()
    if not text:
        return None
    try:
        from .facility_metadata import parse_nexus_timestamp
        timestamp = parse_nexus_timestamp(text)
    except ValueError:
        return text
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(_EASTERN_TIME).isoformat()


def read_json(path: str | Path) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def read_plot_payload(path: str | Path) -> dict[str, Any]:
    """Load a plot sidecar and its optional compressed scientific arrays."""

    payload_path = Path(path)
    payload = read_json(payload_path)
    arrays_name = payload.get("arrays_npz")
    if isinstance(arrays_name, str) and arrays_name.strip():
        arrays_path = _resolve_plot_companion(payload_path, arrays_name, {".npz"})
        if arrays_path is not None:
            try:
                with np.load(arrays_path, allow_pickle=False) as archive:
                    payload["arrays"] = {name: archive[name].tolist() for name in archive.files}
            except Exception:
                pass
    return _attach_plot_observation_mask(payload_path, payload)


def _attach_plot_observation_mask(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Join only a verified same-job observation; never borrow its fit mask.

    Different refinement stages can share observations and use different fit
    domains. The plot's own explicit domain remains authoritative below.
    """
    arrays = payload.get("arrays") if isinstance(payload.get("arrays"), dict) else payload
    if "valid" in arrays or "weights" in arrays or "weight" in arrays:
        return payload
    result = dict(payload)
    result["_observation_validity"] = {"status": "unavailable"}
    root = next((p for p in list(path.resolve().parents)[:6]
                 if (p / ".radar-pd-cache.json").is_file() or (p / ".radar-pd-preview.json").is_file()), None)
    if root is None:
        return result
    try:
        from .scan_interpretation import Pattern, load_pattern

        binding = read_json(root / "plot_observation_binding.json")
        cache = read_json(root / ".radar-pd-cache.json")
        if not cache:
            cache = read_json(root / ".radar-pd-preview.json")
            if cache.get("schema") != "radar-pd-result-preview/v1":
                return result
        if (binding.get("schema") != "radar-pd-plot-observation-binding/v1"
                or binding.get("status") != "verified"
                or not binding.get("job_id") or binding["job_id"] != cache.get("job_id")):
            return result
        summary_path = next((p for p in (root / "summary.json", root / "ndip" / "summary.json") if p.is_file()), None)
        summary = read_json(summary_path) if summary_path else {}
        descriptor = summary.get("pattern_observation") or {}
        source = (summary.get("provenance") or {}).get("input") or {}
        source_hash = source.get("original_product_sha256") or source.get("source_sha256")
        if (not source_hash or source_hash != binding.get("source_product_sha256")
                or descriptor.get("sha256") != binding.get("sha256")
                or descriptor.get("source_gpx_sha256") != binding.get("source_gpx_sha256")
                or descriptor.get("source_gpx_sha256") != (summary.get("observables") or {}).get("source_gpx_sha256")):
            return result
        pattern_path = (root / str(binding.get("pattern_path") or "")).resolve()
        pattern_path.relative_to(root.resolve())
        packet = load_pattern(pattern_path, expected_sha256=binding["sha256"])
        pattern = Pattern.parse(packet)
        if (packet.get("source_gpx_sha256") != binding["source_gpx_sha256"]
                or (packet.get("context") or {}).get("source_product_sha256") != source_hash):
            return result
        x = np.asarray(arrays.get("x"), dtype=float)
        y = np.asarray(arrays.get("yobs", arrays.get("observed")), dtype=float)
        if x.ndim != 1 or x.size == 0 or y.shape != x.shape or not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 0):
            return result
        indices = np.searchsorted(pattern.x, x)
        if np.any(indices >= len(pattern.x)) or not np.array_equal(pattern.x[indices], x):
            return result
        if not np.array_equal(pattern.y[indices], y, equal_nan=True):
            return result
        result["_observation_validity"] = {
            "status": "verified", "valid": pattern.valid[indices].tolist(),
            "basis": "same-job checksum and source-bound observation; exact x/y identity",
        }
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        pass
    return result


def _resolve_plot_companion(
    sidecar: Path,
    declared_name: str,
    allowed_suffixes: set[str],
) -> Path | None:
    """Resolve exact or Galaxy-flattened files declared by a plot sidecar."""

    basename = Path(str(declared_name or "")).name
    if not basename or Path(basename).suffix.lower() not in allowed_suffixes:
        return None
    parent = sidecar.resolve().parent
    exact = (parent / basename).resolve()
    try:
        exact.relative_to(parent)
        if exact.is_file() and exact.stat().st_size > 0:
            return exact
    except (ValueError, OSError):
        pass
    try:
        candidates = sorted(
            candidate
            for candidate in parent.iterdir()
            if candidate.is_file()
            and candidate.name.endswith(basename)
            and candidate.suffix.lower() in allowed_suffixes
            and candidate.stat().st_size > 0
        )
    except OSError:
        return None
    return candidates[0] if candidates else None


def read_table(path: str | Path, *, limit: int = 500) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.is_file():
        return []
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for _, row in zip(range(limit), csv.DictReader(handle))]


@dataclass(frozen=True)
class PlotDescriptor:
    """Presentation metadata for one interactive scientific plot."""

    id: str
    name: str
    path: str
    kind: str
    category: str
    stage: str
    rank: int | None = None
    rwp: float | None = None
    valid: bool = True
    primary: bool = False


@dataclass(frozen=True)
class TableDescriptor:
    """Presentation metadata for one published scientific table."""

    id: str
    name: str
    path: str
    category: str
    stage: str
    primary: bool = False


@dataclass(frozen=True)
class CheckpointDescriptor:
    """A downloadable GSAS-II checkpoint with user-facing provenance."""

    id: str
    name: str
    path: str
    stage: str
    status: str
    handoff_available: bool
    local_available: bool
    galaxy_element_name: str = ""
    published_sha256: str = ""


@dataclass
class ResultView:
    """UI-ready view of the stable ``radar-pd-result/v1`` document."""

    mode: str
    status: str
    result_stage: str
    metrics: list[dict[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    phases: list[dict[str, Any]] = field(default_factory=list)
    phase_total: str = "-"
    plots: list[PlotDescriptor] = field(default_factory=list)
    tables: list[TableDescriptor] = field(default_factory=list)
    primary_plot_path: str = ""
    rapid_stages: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    top_refinements: list[dict[str, Any]] = field(default_factory=list)
    full_progression: list[dict[str, str]] = field(default_factory=list)
    full_models: list[dict[str, str]] = field(default_factory=list)
    checkpoints: list[CheckpointDescriptor] = field(default_factory=list)
    file_groups: list[dict[str, Any]] = field(default_factory=list)
    review_status: str = ""

    def to_state(self) -> dict[str, Any]:
        """Convert dataclasses into Trame-serializable dictionaries."""

        return asdict(self)


def run_status_badge(status: str, review_status: str = "") -> dict[str, str]:
    """Keep job completion distinct from the loaded result's qualification."""
    if status == "Ok":
        if review_status == "needs_review":
            return {"label": "Needs scientific review", "color": "#fff0d4"}
        if review_status == "unknown":
            return {"label": "Convergence unknown", "color": "#fff0d4"}
        return {"label": "Complete", "color": "#dff2e8"}
    return {"label": status, "color": "#fde7e7" if status in {"Error", "Cancelled"} else "#fff0d4"}


def _humanize(value: str) -> str:
    text = re.sub(r"__+", " / ", str(value or ""))
    text = re.sub(r"[_-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:1].upper() + text[1:] if text else "Result"


def _table_stage(path: Path) -> tuple[str, str, str, bool]:
    lowered = path.as_posix().lower()
    if "all_gsas_validation_summary" in lowered or "final_refinement_ranking" in lowered:
        return "Final refinement ranking", "Rapid results", "final_refinement", True
    if "reranked_512" in lowered or "lattice_aware_pattern_ranking" in lowered:
        return "Pattern scoring", "Rapid results", "pattern_scoring", False
    if "nudge_results" in lowered:
        return "Lattice nudge", "Rapid results", "lattice_nudge", False
    if "beam64" in lowered or "coarse" in lowered:
        return "Coarse search", "Rapid results", "coarse_search", False
    if "summary_fractions" in lowered or "final_phase_fractions" in lowered:
        return "Final phase fractions", "Scientific result", "phase_fractions", True
    if any(token in lowered for token in ("accepted", "best_combination", "ranking", "candidate")):
        return _humanize(path.stem), "Scientific result", "accepted_models", False
    return _humanize(path.stem), "Technical tables", "technical", False


def discover_tables(root: str | Path) -> list[dict[str, Any]]:
    """Discover tables while assigning stable, human-facing roles."""

    base = Path(root)
    options: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for index, path in enumerate(sorted(base.rglob("*.csv"))):
        try:
            signature = (path.name.lower(), path.stat().st_size)
        except OSError:
            continue
        if signature in seen:
            continue
        seen.add(signature)
        name, category, stage, primary = _table_stage(path)
        options.append(
            asdict(
                TableDescriptor(
                    id=f"table-{index}",
                    name=name,
                    path=str(path),
                    category=category,
                    stage=stage,
                    primary=primary,
                )
            )
        )
    category_order = {"Scientific result": 0, "Rapid results": 1, "Technical tables": 2}
    ordered = sorted(
        options,
        key=lambda item: (category_order.get(item["category"], 9), not item["primary"], item["name"]),
    )
    unique: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for item in ordered:
        name_key = str(item.get("name") or "").strip().casefold()
        if name_key in seen_names:
            continue
        seen_names.add(name_key)
        unique.append(item)
    return unique


def _plot_payload_has_arrays(payload: dict[str, Any]) -> bool:
    """Require the x/y curves needed to render a scientific fit."""

    arrays = payload.get("arrays") if isinstance(payload.get("arrays"), dict) else payload
    kind = str(payload.get("plot_kind") or "").lower()
    is_gsas = "gsas" in kind or any(
        key in payload for key in ("phase_ticks", "phase_weights", "rwp")
    )
    if is_gsas:
        return bool(_array(arrays, "x", "two_theta", "tof")) and bool(
            _array(arrays, "yobs", "observed")
            or _array(arrays, "ycalc", "calculated")
        )

    q = _array(payload, "q", "x") or _nested_array(payload, "data", "q", "x")
    measured = _array(payload, "target", "measured", "y") or _nested_array(
        payload, "data", "target", "measured"
    )
    fitted = _array(payload, "total_fit", "fit", "ycalc") or _nested_array(
        payload, "data", "total_fit", "fit"
    )
    return bool(q) and bool(measured or fitted)


def _plot_arrays_available(path: Path, payload: dict[str, Any]) -> bool:
    """Validate an NPZ reference without eagerly loading its numerical arrays."""

    arrays_name = payload.get("arrays_npz")
    if not isinstance(arrays_name, str) or not arrays_name.strip():
        return _plot_payload_has_arrays(payload) or _static_plot_path(path, payload) is not None
    return _resolve_plot_companion(path, arrays_name, {".npz"}) is not None or _static_plot_path(path, payload) is not None


def _static_plot_path(path: Path, payload: dict[str, Any]) -> Path | None:
    """Resolve a plot sidecar's published image without leaving its directory."""

    source_name = str(payload.get("source_plot") or "").strip()
    if not source_name:
        sidecar_suffix = ".plotdata.json"
        source_name = path.name[: -len(sidecar_suffix)] if path.name.endswith(sidecar_suffix) else ""
    if not source_name:
        return None
    return _resolve_plot_companion(path, source_name, {".png", ".jpg", ".jpeg", ".svg"})


def _static_plot_figure(path: Path, payload: dict[str, Any]) -> go.Figure:
    """Render a published static fit when interactive curve arrays are unavailable."""

    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    figure = go.Figure()
    figure.add_layout_image(
        source=f"data:{mime_type};base64,{encoded}",
        xref="paper",
        yref="paper",
        x=0,
        y=1,
        sizex=1,
        sizey=1,
        sizing="contain",
        xanchor="left",
        yanchor="top",
        layer="above",
    )
    figure.update_xaxes(visible=False, range=[0, 1])
    figure.update_yaxes(visible=False, range=[0, 1], scaleanchor="x")
    rwp = _as_float(payload.get("rwp"))
    title = "Published refinement fit" + (f" / Rwp {rwp:.2f}%" if rwp is not None else "")
    return _finish_figure(figure, title, height=720)


def _looks_like_published_fit(path: Path) -> bool:
    """Identify refinement images from older archives that lack plot sidecars."""

    lowered = path.as_posix().lower()
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".svg"}:
        return False
    if any(
        token in lowered
        for token in (
            "accepted_model",
            "accepted_fit",
            "main_phase_fit",
            "refinement_fit",
            "seq_final",
            "kept_polished",
            "final_polish",
        )
    ):
        return True
    return path.name.lower() in {"curve.png", "fit.png"} and any(
        token in lowered for token in ("/gsas/", "rank512", "refinement")
    )


def _plot_stage(path: Path, payload: dict[str, Any]) -> tuple[str, str, int | None]:
    lowered = f"{path.as_posix()} {payload.get('plot_kind', '')}".lower()
    rank_match = re.search(r"rank(?:512)?[_ -]?0*(\d+)", lowered)
    rank = int(rank_match.group(1)) if rank_match else None
    if "magnetic" in lowered:
        return "Diagnostics", "magnetic_precheck", rank
    if "rapid_refined_pattern" in lowered or "component" in lowered:
        return "Hypothesis fits", "pattern_scoring", rank
    if "main_phase" in lowered:
        return "Refinement fits", "main_phase_anchor", rank
    if "gsas" in lowered or "phase_ticks" in payload or payload.get("rwp") is not None:
        return "Refinement fits", "final_refinement", rank
    return "Diagnostics", "diagnostic", rank


def _plot_display_name(path: Path, payload: dict[str, Any], stage: str, rank: int | None) -> str:
    lowered = path.as_posix().lower()
    if stage == "magnetic_precheck":
        return "Magnetic residual precheck"
    if stage == "main_phase_anchor":
        return "Main-phase refinement fit"
    formulas = payload.get("formulas")
    if stage == "pattern_scoring" and formulas:
        label = " + ".join(part.strip() for part in str(formulas).split("|") if part.strip())
        return f"Pattern fit / {label}" if label else "Pattern fit"
    rwp = _as_float(payload.get("rwp"))
    if stage == "final_refinement":
        pass_match = re.search(r"(?:seq[_ -]?)?pass[_ -]?0*(\d+)", lowered)
        if pass_match:
            pass_number = int(pass_match.group(1))
            if "trial_blend" in lowered or "trial" in lowered:
                prefix = f"Pass {pass_number} trial model"
            elif "accepted_model" in lowered or "accepted" in lowered:
                prefix = f"Pass {pass_number} accepted model"
            else:
                prefix = f"Pass {pass_number} refinement"
        else:
            prefix = f"Refinement rank {rank}" if rank is not None else "Refinement fit"
        return f"{prefix} / Rwp {rwp:.2f}%" if rwp is not None else prefix
    title = str(payload.get("title") or "").strip()
    if title and not any(token in title.lower() for token in ("/mnt/", "\\", ".plotdata")):
        return _humanize(title)
    return _humanize(path.name.replace(".plotdata.json", ""))


def discover_plot_payloads(root: str | Path) -> list[dict[str, Any]]:
    """Index plot metadata; numerical arrays stay unloaded until selection."""

    base = Path(root)
    options: list[dict[str, Any]] = []
    represented_images: set[Path] = set()
    for index, path in enumerate(sorted(base.rglob("*.plotdata.json"))):
        payload = read_json(path)
        if not payload or not _plot_arrays_available(path, payload):
            continue
        static_path = _static_plot_path(path, payload)
        if static_path is not None:
            represented_images.add(static_path.resolve())
        category, stage, rank = _plot_stage(path, payload)
        options.append(
            asdict(
                PlotDescriptor(
                    id=f"plot-{index}",
                    name=_plot_display_name(path, payload, stage, rank),
                    path=str(path),
                    kind=str(payload.get("plot_kind") or "interactive plot"),
                    category=category,
                    stage=stage,
                    rank=rank,
                    rwp=_as_float(payload.get("rwp")),
                )
            )
        )
    for path in sorted(base.rglob("*")):
        if not path.is_file() or not _looks_like_published_fit(path):
            continue
        if path.resolve() in represented_images:
            continue
        payload = {
            "plot_kind": "gsas_static_fit_v1",
            "source_plot": path.name,
            "title": _humanize(path.stem),
        }
        category, stage, rank = _plot_stage(path, payload)
        options.append(
            asdict(
                PlotDescriptor(
                    id=f"plot-{len(options)}",
                    name=_plot_display_name(path, payload, stage, rank),
                    path=str(path),
                    kind="published static fit",
                    category=category,
                    stage=stage,
                    rank=rank,
                )
            )
        )
    return options


def _resolve_manifest_plot(root: Path, artifact: dict[str, Any]) -> Path | None:
    """Resolve one normalized plot artifact inside an extracted result archive."""

    relative_values = [artifact.get("path"), artifact.get("source_path"), artifact.get("name")]
    candidates: list[Path] = []
    for value in relative_values:
        text = str(value or "").strip().replace("\\", "/")
        if not text:
            continue
        relative = Path(text)
        if relative.is_absolute() or ".." in relative.parts:
            continue
        candidates.extend((root / relative, root / "ndip" / relative))
    for candidate in candidates:
        if candidate.suffix.lower() not in {".png", ".jpg", ".jpeg", ".svg"}:
            continue
        try:
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate
        except OSError:
            continue

    names = {
        Path(str(value)).name
        for value in relative_values
        if str(value or "").strip()
        and Path(str(value)).suffix.lower() in {".png", ".jpg", ".jpeg", ".svg"}
    }
    for name in sorted(names):
        for candidate in sorted(root.rglob(name)):
            try:
                if candidate.is_file() and candidate.stat().st_size > 0:
                    return candidate
            except OSError:
                continue
    return None


def _merge_manifest_plots(
    root: Path,
    result: dict[str, Any],
    discovered: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Add every renderable plot declared by ``radar-pd-result/v1``."""

    merged = list(discovered)
    represented: set[Path] = set()
    for item in merged:
        item_path = Path(str(item.get("path") or ""))
        if not item_path.name:
            continue
        represented.add(item_path.resolve())
        if not item_path.name.endswith(".plotdata.json"):
            continue
        payload = read_json(item_path)
        static_path = _static_plot_path(item_path, payload) if payload else None
        if static_path is not None:
            represented.add(static_path.resolve())
    artifacts = result.get("artifacts") or {}
    manifest_plots = artifacts.get("plots") if isinstance(artifacts, dict) else []
    for artifact in manifest_plots or []:
        if not isinstance(artifact, dict):
            continue
        path = _resolve_manifest_plot(root, artifact)
        if path is None or path.resolve() in represented:
            continue
        source_text = str(artifact.get("source_path") or artifact.get("path") or path.name)
        payload = {
            "plot_kind": "gsas_static_fit_v1",
            "source_plot": path.name,
            "title": _humanize(Path(source_text).stem),
        }
        category, stage, rank = _plot_stage(Path(source_text), payload)
        if stage == "diagnostic":
            category, stage = "Refinement fits", "final_refinement"
        merged.append(
            asdict(
                PlotDescriptor(
                    id=f"plot-{len(merged)}",
                    name=_plot_display_name(Path(source_text), payload, stage, rank),
                    path=str(path),
                    kind="published static fit",
                    category=category,
                    stage=stage,
                    rank=rank,
                )
            )
        )
        represented.add(path.resolve())
    return merged


def _deduplicate_named_plots(
    plots: list[dict[str, Any]],
    *,
    preferred_path: str = "",
) -> list[dict[str, Any]]:
    """Hide collection aliases that publish the same scientific plot twice.

    Galaxy may expose one fit through both the complete archive and a named
    output collection. If both copies have the same scientific label, keeping
    both makes the plot selector look broken. Prefer the scientifically ranked
    copy and otherwise keep the first renderable descriptor.
    """

    preferred = str(preferred_path or "")
    grouped: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for plot in plots:
        name = str(plot.get("name") or "Published plot").strip().casefold()
        if name not in grouped:
            grouped[name] = []
            order.append(name)
        grouped[name].append(plot)

    deduplicated: list[dict[str, Any]] = []
    for name in order:
        candidates = grouped[name]
        selected = next(
            (item for item in candidates if preferred and str(item.get("path") or "") == preferred),
            candidates[0],
        )
        deduplicated.append(selected)
    return deduplicated


def load_plot_with_fallback(
    plots: Iterable[dict[str, Any] | PlotDescriptor],
    preferred_path: str | None = None,
) -> tuple[str, dict[str, Any], go.Figure] | None:
    """Load one renderable plot, falling through ranked descriptors on failure."""

    normalized = [asdict(item) if isinstance(item, PlotDescriptor) else dict(item) for item in plots]
    ordered = sorted(
        normalized,
        key=lambda item: (
            0 if preferred_path and str(item.get("path")) == preferred_path else 1,
            0 if item.get("primary") else 1,
            _rank_value(item.get("rank")),
        ),
    )
    for item in ordered:
        path = str(item.get("path") or "")
        if not path:
            continue
        image_path = Path(path)
        if image_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".svg"}:
            try:
                payload = {
                    "plot_kind": "gsas_static_fit_v1",
                    "source_plot": image_path.name,
                }
                return path, payload, _static_plot_figure(image_path, payload)
            except Exception:
                continue
        payload = read_plot_payload(path)
        if not payload:
            continue
        if not _plot_payload_has_arrays(payload):
            static_path = _static_plot_path(Path(path), payload)
            if static_path is not None:
                try:
                    return path, payload, _static_plot_figure(static_path, payload)
                except Exception:
                    pass
            continue
        try:
            figure = figure_for_payload(payload)
        except Exception:
            continue
        def populated(value: Any) -> bool:
            try:
                return value is not None and len(value) > 0
            except TypeError:
                return False

        has_points = any(populated(getattr(trace, "x", None)) or populated(getattr(trace, "y", None)) for trace in figure.data)
        if has_points:
            return path, payload, figure
    return None


def _array(payload: dict[str, Any], *names: str) -> list[float]:
    for name in names:
        value = payload.get(name)
        if isinstance(value, list):
            try:
                return [float(item) for item in value]
            except (TypeError, ValueError):
                continue
    return []


def _nested_array(payload: dict[str, Any], section: str, *names: str) -> list[float]:
    nested = payload.get(section)
    return _array(nested, *names) if isinstance(nested, dict) else []


def _first_value(payload: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in payload and payload[name] is not None:
            return payload[name]
    return None


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _component_contribution_percent(component: dict[str, Any]) -> float | None:
    percent = _as_float(
        _first_value(
            component,
            "relative_contribution_pct",
            "contribution_pct",
            "weight_percent",
            "weight_pct",
        )
    )
    if percent is not None:
        return percent
    relative_scale = _as_float(_first_value(component, "relative_scale"))
    if relative_scale is not None:
        return relative_scale * 100.0
    contribution = _as_float(_first_value(component, "contribution"))
    if contribution is None:
        return None
    return contribution * 100.0 if abs(contribution) <= 1.0 else contribution


def component_figure(payload: dict[str, Any]) -> go.Figure:
    """Build the compact rapid 512-bin component-fit inspection plot."""

    q = _array(payload, "q", "x") or _nested_array(payload, "data", "q", "x")
    target = _array(payload, "target", "measured", "y") or _nested_array(payload, "data", "target", "measured")
    total = _array(payload, "total_fit", "fit", "ycalc") or _nested_array(payload, "data", "total_fit", "fit")
    residual = _array(payload, "residual", "difference") or _nested_array(payload, "data", "residual", "difference")
    background = _array(payload, "background", "baseline") or _nested_array(payload, "data", "background", "baseline")
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.04)
    figure.add_trace(
        go.Scatter(x=q, y=target, mode="markers", name="Measured", marker={"size": 4, "color": OBSERVED, "opacity": 0.58}),
        row=1,
        col=1,
    )
    if background:
        figure.add_trace(go.Scatter(x=q, y=background, mode="lines", name="Background", line={"color": "#9aa7b2", "dash": "dash"}), row=1, col=1)
    components = payload.get("components") or payload.get("phase_components") or payload.get("phases") or []
    colors = [color for color in CATEGORICAL if color not in {SELECTED, '#333333'}]
    if isinstance(components, dict):
        components = [{"label": key, "values": value} for key, value in components.items()]
    for index, component in enumerate(components if isinstance(components, list) else []):
        if not isinstance(component, dict):
            continue
        values = _array(component, "scaled", "component", "values", "intensity", "y")
        label = _canonical_phase_label(
            component.get("label")
            or component.get("phase")
            or component.get("formula")
            or f"Phase {index + 1}"
        )
        contribution = _component_contribution_percent(component)
        if contribution is not None:
            label = f"{label} ({float(contribution):.1f}%)"
        figure.add_trace(
            go.Scatter(x=q[: len(values)], y=values, mode="lines", name=label, line={"width": 1.7, "color": colors[index % len(colors)]}),
            row=1,
            col=1,
        )
    figure.add_trace(go.Scatter(x=q, y=total, mode="lines", name="Total hypothesis fit", line={"color": SELECTED, "width": 2.5}), row=1, col=1)
    figure.add_trace(go.Scatter(x=q, y=residual, mode="lines", name="Difference", line={"color": DIFFERENCE, "width": 1.3}), row=2, col=1)
    figure.add_hline(y=0, line={"color": "#94a3b8", "width": 1}, row=2, col=1)
    figure.update_yaxes(title_text="Scaled intensity", row=1, col=1)
    figure.update_yaxes(title_text="Difference", row=2, col=1)
    figure.update_xaxes(title_text="Q (1/Angstrom)", row=2, col=1)
    return _finish_figure(figure, str(payload.get("title") or "Pattern contribution fit"), height=560)


def gsas_figure(payload: dict[str, Any]) -> go.Figure:
    """Build an observed/calculated/difference plot with separated phase tick rows."""

    arrays = payload.get("arrays") if isinstance(payload.get("arrays"), dict) else payload
    convention = payload.get("fit_range_convention")
    native_required = payload.get("schema_version") not in (None, "1.0") or convention is not None
    if native_required:
        # Canonical 1.1 fields cannot be rescued by a contradictory legacy alias.
        x, yobs, ycalc, residual = [_array(arrays, key) for key in ("x", "yobs", "ycalc", "resid")]
    else:
        x = _array(arrays, "x", "two_theta", "tof")
        yobs = _array(arrays, "yobs", "observed")
        ycalc = _array(arrays, "ycalc", "calculated")
        residual = _array(arrays, "resid", "difference")
    def interval(value, *, allow_point=False):
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            return None
        pair = [_as_float(v) for v in value]
        return pair if all(v is not None and np.isfinite(v) for v in pair) and (pair[0] <= pair[1] if allow_point else pair[0] < pair[1]) else None
    fit_limits = interval(payload.get("fit_limits"))
    native_domain = payload.get("schema_version") == "1.1" and convention == NATIVE_FIT_CONVENTION
    raw_exclusions = payload.get("excluded_ranges", [])
    exclusion_values = raw_exclusions if isinstance(raw_exclusions, (list, tuple)) else []
    excluded_ranges = [pair for value in exclusion_values
                       if (pair := interval(value, allow_point=native_domain)) is not None]
    domain_metadata_valid = isinstance(raw_exclusions, (list, tuple)) and len(excluded_ranges) == len(raw_exclusions)
    domain_metadata_valid &= payload.get("fit_limits") is None or fit_limits is not None
    domain_metadata_valid &= not native_required or (
        native_domain and all(key in payload for key in ("fit_limits", "excluded_ranges"))
        and all(key in arrays for key in ("x", "yobs", "ycalc", "resid", "weights", "valid", "fit_valid")))
    def boolean_mask(value):
        try:
            if (isinstance(value, (list, tuple, np.ndarray)) and len(value) == len(x)
                    and all(isinstance(v, (bool, np.bool_)) for v in value)):
                return np.asarray(value, dtype=bool)
        except TypeError:
            pass
        return None

    validity = payload.get("_observation_validity") or {}
    weights = arrays.get("weights", arrays.get("weight"))
    valid = boolean_mask(arrays.get("valid"))
    if "valid" not in arrays and valid is None:
        if isinstance(weights, (list, tuple, np.ndarray)):
            try:
                weights = np.asarray(weights, dtype=float)
                if weights.shape == (len(x),):
                    valid = np.isfinite(weights) & (weights > 0)
            except (TypeError, ValueError):
                pass
        elif validity.get("status") == "verified":
            valid = boolean_mask(validity.get("valid"))
    # A nonfinite observed value claimed to be valid invalidates the metadata;
    # it is not reclassified by inspecting the sign or magnitude of intensity.
    if valid is not None and (len(yobs) != len(x) or np.any(valid & ~np.isfinite(yobs))):
        valid = None
    domain = np.asarray([
        (fit_limits is None or fit_limits[0] <= value <= fit_limits[1])
        and not any(low <= value <= high for low, high in excluded_ranges)
        for value in x
    ], dtype=bool)
    if native_domain:
        # New payloads retain the complete native grid. Apply the same index
        # convention as GSAS-II, before any invalid bins are removed.
        grid = np.asarray(x, dtype=float)
        native_grid = (len(grid) > 0 and np.all(np.isfinite(grid))
                       and np.all(np.diff(grid) > 0) and fit_limits is not None)
        domain_metadata_valid &= native_grid
        if native_grid:
            domain = native_powder_fit_mask(grid, fit_limits, excluded_ranges)
    stage_fit = boolean_mask(arrays.get("fit_valid"))
    if native_required:
        # A native declaration must carry its complete mask and weights.
        # Do not accept missing bins, reordered grids or conflicting metadata.
        fitted = None
        try:
            weight_values = np.asarray(weights, dtype=float)
            if (domain_metadata_valid and "valid" in arrays and stage_fit is not None and valid is not None
                    and weight_values.shape == (len(x),)
                    and not np.any(valid & (~np.isfinite(weight_values) | (weight_values <= 0)))
                    and np.array_equal(stage_fit, valid & domain)
                    and len(ycalc) == len(x) and np.all(np.isfinite(np.asarray(ycalc)[stage_fit]))
                    and len(residual) == len(x) and np.all(np.isfinite(np.asarray(residual)[stage_fit]))
                    and np.allclose(np.asarray(residual)[stage_fit],
                                    np.asarray(yobs)[stage_fit] - np.asarray(ycalc)[stage_fit],
                                    rtol=1e-10, atol=1e-12)):
                fitted = stage_fit
        except (TypeError, ValueError):
            pass
    elif (domain_metadata_valid and stage_fit is not None and valid is not None
            and not np.any(stage_fit & ~valid) and not np.any(stage_fit & ~domain)):
        fitted = stage_fit & domain
    elif domain_metadata_valid and "fit_valid" not in arrays and valid is not None and fit_limits is not None:
        fitted = valid & domain
    else:
        fitted = None
    observed = [value if valid is None or (valid[index] and (fitted is None or fitted[index])) else None
                for index, value in enumerate(yobs)]
    if native_required and fitted is None:
        observed = [None] * len(yobs)
    excluded_observed = [value if valid is not None and fitted is not None and valid[index] and not fitted[index] else None
                         for index, value in enumerate(yobs)]
    model_x, model_y, model_residual = [], [], []
    previous = None
    for index, value in enumerate(x):
        if previous is not None and any(previous < high and value > low
                                        for low, high in excluded_ranges):
            model_x.append(None); model_y.append(None); model_residual.append(None)
        eligible = (fitted is not None and fitted[index]) if native_required else domain[index]
        model_x.append(value)
        model_y.append(ycalc[index] if eligible and index < len(ycalc) else None)
        model_residual.append(residual[index] if fitted is not None and fitted[index] and index < len(residual) else None)
        previous = value
    phase_order = payload.get("phase_order") or []
    phase_labels = payload.get("phase_labels") or {}
    ticks = payload.get("phase_ticks") or payload.get("ticks") or {}
    major_ticks = payload.get("phase_major_ticks") or {}
    major_tick_details = payload.get("phase_major_tick_details") or {}
    if not phase_order:
        if isinstance(ticks, dict):
            phase_order = list(ticks)
        elif isinstance(phase_labels, dict):
            phase_order = list(phase_labels)
        else:
            phase_order = list(phase_labels)
    # Give every Bragg row room for its label and the longest tick marker.
    # A fixed 13% panel crowds multi-phase battery patterns even when expanded.
    tick_height = max(78, 28 * len(phase_order))
    figure_height = max(720, 570 + 28 * len(phase_order))
    figure = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        row_heights=[410, 125, tick_height],
        vertical_spacing=0.035,
    )
    figure.add_trace(go.Scatter(x=x, y=observed, mode="markers", name="Observed", marker={"size": 3, "color": OBSERVED, "opacity": 0.55}), row=1, col=1)
    figure.add_trace(go.Scatter(x=model_x, y=model_y, mode="lines", name="Calculated", connectgaps=False, line={"color": SELECTED, "width": 2}), row=1, col=1)
    figure.add_trace(go.Scatter(x=model_x, y=model_residual, mode="lines", name="Difference", connectgaps=False, line={"color": DIFFERENCE, "width": 1.2}), row=2, col=1)
    figure.add_hline(y=0, line={"color": "#94a3b8", "width": 1}, row=2, col=1)
    colors = CATEGORICAL
    if isinstance(ticks, list):
        ticks = {str(label): values for label, values in zip(phase_order, ticks)}
    axis_labels: list[str] = []
    for index, phase_name in enumerate(phase_order):
        raw_label = phase_labels.get(phase_name) if isinstance(phase_labels, dict) else None
        label = _display_phase_label(phase_name, raw_label)
        axis_labels.append(_phase_axis_label(label))
        positions = ticks.get(phase_name, []) if isinstance(ticks, dict) else []
        if isinstance(positions, dict):
            positions = positions.get("all") or positions.get("positions") or []
        color = colors[index % len(colors)]
        figure.add_trace(
            go.Scatter(
                x=positions,
                y=[index] * len(positions),
                mode="markers",
                name=str(label),
                marker={"symbol": "line-ns", "size": 11, "line": {"width": 2, "color": color}},
                hovertemplate=f"{label}<br>%{{x:.5g}}<extra></extra>",
                showlegend=False,
            ),
            row=3,
            col=1,
        )
        strongest: list[tuple[float, str]] = []
        details = major_tick_details.get(phase_name, []) if isinstance(major_tick_details, dict) else []
        for fallback_rank, item in enumerate(details if isinstance(details, list) else [], start=1):
            if not isinstance(item, dict):
                continue
            x_value = _as_float(item.get("x"))
            if x_value is None:
                continue
            rank = item.get("rank", fallback_rank)
            hkl = str(item.get("hkl") or "").strip()
            strength = _as_float(item.get("relative_strength"))
            hover = f"{label}<br>Top Bragg peak {rank}<br>x={x_value:.5g}"
            if hkl:
                hover += f"<br>HKL={hkl}"
            if strength is not None:
                hover += f"<br>Relative strength={strength:.3f}"
            strongest.append((x_value, hover))
        if not strongest:
            fallback = major_ticks.get(phase_name, []) if isinstance(major_ticks, dict) else []
            for rank, value in enumerate(fallback if isinstance(fallback, list) else [], start=1):
                x_value = _as_float(value)
                if x_value is not None:
                    strongest.append((x_value, f"{label}<br>Top Bragg peak {rank}<br>x={x_value:.5g}"))
        if strongest:
            figure.add_trace(
                go.Scatter(
                    x=[item[0] for item in strongest],
                    y=[index] * len(strongest),
                    mode="markers",
                    name=f"Key peaks: {label}",
                    marker={"symbol": "line-ns", "size": 17, "line": {"width": 3, "color": color}},
                    text=[item[1] for item in strongest],
                    hovertemplate="%{text}<extra></extra>",
                    showlegend=False,
                ),
                row=3,
                col=1,
            )
    axis_title = str(payload.get("x_label") or payload.get("xlabel") or "Diffraction coordinate")
    figure.update_yaxes(title_text="Intensity", row=1, col=1)
    figure.update_yaxes(title_text="Difference", row=2, col=1)
    figure.update_yaxes(title_text="Phases", tickmode="array", tickvals=list(range(len(axis_labels))),
                        ticktext=axis_labels, tickfont={"size": 11},
                        range=[-0.5, max(0.5, len(axis_labels) - 0.5)],
                        showgrid=False, row=3, col=1)
    figure.update_xaxes(title_text=axis_title, row=3, col=1)
    if fit_limits is not None:
        display_limits = list(fit_limits)
        if native_domain and fitted is not None and np.any(fitted):
            display_limits[1] = max(display_limits[1], float(np.asarray(x)[fitted][-1]))
        figure.update_xaxes(range=display_limits, autorange=False)
    if any(value is not None for value in excluded_observed):
        figure.add_trace(go.Scatter(
            x=x, y=excluded_observed, mode="markers", name="Outside fit (valid observations)",
            marker={"size": 5, "symbol": "circle-open", "color": "#a66a00"},
            hovertemplate="x=%{x:.5g}<br>Observed=%{y:.5g}<br>Outside fitted domain<extra></extra>",
        ), row=1, col=1)
    if valid is None or fitted is None:
        notice = ("Observation validity unavailable; difference withheld."
                  if valid is None else "Fitted-domain metadata unavailable; difference withheld.")
        figure.add_annotation(text=notice, x=0, y=1.08, xref="paper", yref="paper",
                              showarrow=False, xanchor="left", font={"size": 11, "color": "#a66a00"})
    rwp = payload.get("rwp")
    title = "Refinement fit" + (f" / Rwp {float(rwp):.2f}%" if rwp is not None else "")
    if native_domain and fitted is not None:
        title += f" / N (fit) {int(fitted.sum()):,}"
    longest_label = max((len(label) for label in axis_labels), default=0)
    left_margin = min(250, max(110, 45 + longest_label * 7))
    return _finish_figure(figure, title, height=figure_height, left_margin=left_margin)


def figure_for_payload(payload: dict[str, Any]) -> go.Figure:
    if not payload or not _plot_payload_has_arrays(payload):
        figure = go.Figure()
        figure.add_annotation(
            text="No interactive refinement-fit curves were published for this scan.",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font={"size": 16, "color": "#52635b"},
        )
        figure.update_xaxes(visible=False)
        figure.update_yaxes(visible=False)
        return _finish_figure(figure, "Refinement fit unavailable", height=420)
    kind = str(payload.get("plot_kind") or "").lower()
    if "gsas" in kind or any(key in payload for key in ("phase_ticks", "phase_weights", "rwp")):
        return gsas_figure(payload)
    return component_figure(payload)


def _finish_figure(
    figure: go.Figure,
    title: str,
    *,
    height: int,
    left_margin: int = 70,
) -> go.Figure:
    figure.update_layout(
        title={"text": title, "x": 0.01, "xanchor": "left"},
        height=height,
        margin={"l": left_margin, "r": 25, "t": 60, "b": 55},
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        hovermode="x unified",
        # Use the same explicit system font for measuring and drawing the legend.
        # Inherited font metrics can clip its final entry at compact widths.
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "right", "x": 1,
                "font": {"family": "Arial, sans-serif"}},
        font={"family": "Inter, Source Sans 3, Arial, sans-serif", "color": "#17251f"},
    )
    figure.update_xaxes(showgrid=False, zeroline=False, linecolor="#cbd5e1")
    figure.update_yaxes(gridcolor="#e8eef0", zeroline=False, linecolor="#cbd5e1")
    return figure


_COMPONENT_ROLE_LABELS = {
    'environment_only_chemistry': 'Declared environment-only chemistry',
    'sample_chemistry': 'Within declared sample chemistry',
    'overlapping_chemistry': 'Sample and environment chemistry overlap',
    'mixed_or_unassigned_chemistry': 'Mixed or unassigned chemistry',
}


def phase_fraction_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize phase fractions from full or rapid result summaries."""

    # Older libraries can carry a catalog symmetry different from the CIF
    # actually imported into GSAS-II. Prefer the final model's explicit SG,
    # joining by candidate ID. Archived compact summaries lack IDs; only a
    # unique formula-to-model match may repair their display labels.
    model_ids: dict[str, list[dict[str, Any]]] = {}
    model_names: dict[str, list[dict[str, Any]]] = {}
    for model in summary.get("lattice_parameters") or []:
        if not isinstance(model, dict) or not model.get("source_gpx") or not model.get("space_group"):
            continue
        identifier = str(model.get("phase_id") or "").strip()
        if identifier:
            model_ids.setdefault(identifier, []).append(model)
        name, _ = _split_phase_label(str(model.get("phase") or ""))
        if name:
            model_names.setdefault(name, []).append(model)

    candidates: Iterable[Any] = []
    for key in ("phase_fractions", "weighted_fractions", "phases"):
        value = summary.get(key)
        if value:
            candidates = value
            break
    if not candidates:
        candidates = _rapid_final_fractions(summary)
    rows: list[dict[str, Any]] = []
    if isinstance(candidates, dict):
        candidates = [
            {"phase": key, **value} if isinstance(value, dict) else {"phase": key, "weight_percent": value}
            for key, value in candidates.items()
        ]
    for item in candidates if isinstance(candidates, list) else []:
        if not isinstance(item, dict):
            continue
        phase_label = str(
            _first_value(item, "phase", "formula", "compound_name", "label", "phase_id")
            or "Unknown"
        )
        # GSAS-II may append underscores to a generic phase name when it
        # rebuilds a project. Do not turn that internal name into a second
        # phase in a series; only normalize explicitly identified main phases.
        if re.fullmatch(r"main_*", phase_label.strip(), re.IGNORECASE) and str(item.get("is_main", "")).strip().lower() in {
            "1",
            "true",
            "yes",
        }:
            phase_label = "Known main phase"
        phase, label_space_group = _split_phase_label(phase_label)
        space_group = _first_value(item, "space_group", "sg")
        identifier = str(item.get("phase_id") or "").strip()
        matches = model_ids.get(identifier, []) if identifier else model_names.get(phase, [])
        if len(matches) == 1:
            actual = _canonical_space_group(matches[0]["space_group"])
            catalog = _canonical_space_group(space_group if space_group is not None else label_space_group)
            def symbol(value):
                return re.sub(r"[\s_]", "", re.sub(r"\s*\(\d{1,3}\)$", "", value))
            if symbol(actual) != symbol(catalog):
                space_group = actual
        weight = _first_value(
            item,
            "weight_percent",
            "weight_pct",
            "weight_fraction_pct",
            "fraction",
        )
        rows.append(
            {
                "phase": _canonical_phase_name(phase),
                "space_group": (
                    space_group
                    if isinstance(space_group, (int, float)) and not isinstance(space_group, bool)
                    else _canonical_space_group(space_group)
                    if space_group is not None
                    else (label_space_group or "-")
                ),
                "weight_percent": weight if weight is not None else "-",
            }
        )
        role = item.get('component_role') or (matches[0].get('component_role') if len(matches)==1 else None)
        if role in _COMPONENT_ROLE_LABELS:
            rows[-1]['component_role'] = role
            rows[-1]['component_role_label'] = _COMPONENT_ROLE_LABELS[role]
    return rows


def complete_experiment_space_groups(scans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fill symbol-only SG labels from unambiguous peers in the same experiment."""

    known: dict[str, set[str]] = {}
    parsed: list[tuple[dict[str, Any], str, str | None]] = []
    for scan in scans:
        for phase in scan.get("phases") or []:
            if not isinstance(phase, dict):
                continue
            phase["phase"] = _canonical_phase_name(phase.get("phase") or "Unknown")
            value = _canonical_space_group(phase.get("space_group") or "")
            phase["space_group"] = value or "-"
            match = re.match(r"^(.*?)\s*\((\d{1,3})\)\s*$", value)
            symbol = (match.group(1) if match else value).strip()
            number = match.group(2) if match else None
            key = re.sub(r"\s+", "", symbol).lower()
            if key and number:
                known.setdefault(key, set()).add(number)
            parsed.append((phase, key, number))

    for phase, key, number in parsed:
        candidates = known.get(key, set())
        if number or len(candidates) != 1:
            continue
        symbol = _canonical_space_group(phase.get("space_group") or "")
        completed = f"{symbol} ({next(iter(candidates))})"
        phase["space_group"] = completed
    for scan in scans:
        for phase in scan.get("phases") or []:
            if not isinstance(phase, dict):
                continue
            phase_name = _canonical_phase_name(phase.get("phase") or "Unknown")
            space_group = _canonical_space_group(phase.get("space_group") or "") or "-"
            phase["phase"] = phase_name
            phase["space_group"] = space_group
            phase["label"] = (
                f"{phase_name} (SG {space_group})" if space_group != "-" else phase_name
            )
    return scans


def _rapid_final_fractions(summary: dict[str, Any]) -> list[dict[str, Any]]:
    hypotheses = summary.get("hypotheses")
    if not isinstance(hypotheses, list):
        return []
    for hypothesis in hypotheses:
        if not isinstance(hypothesis, dict):
            continue
        raw = _first_value(hypothesis, "weights_json", "phase_fractions", "weights")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
        if isinstance(raw, dict) and raw:
            return [{"phase": phase, "weight_percent": weight} for phase, weight in raw.items()]
        if isinstance(raw, list) and raw:
            return [item for item in raw if isinstance(item, dict)]
    return []


def total_elapsed_seconds(summary: dict[str, Any]) -> float | None:
    """Read total time from a direct result summary or nested Rapid summary."""

    direct = _first_value(summary, "elapsed_seconds", "total_seconds")
    value = _as_float(direct)
    if value is not None:
        return value
    timing = summary.get("timing")
    if isinstance(timing, dict):
        value = _as_float(_first_value(timing, "total", "total_seconds"))
        if value is not None:
            return value
    nested = summary.get("summary")
    if not isinstance(nested, dict):
        nested = summary
    live_run = nested.get("live_run") if isinstance(nested, dict) else None
    timings = live_run.get("timings") if isinstance(live_run, dict) else None
    value = _as_float(_first_value(timings, "total_seconds")) if isinstance(timings, dict) else None
    if value is not None:
        return value

    provenance = summary.get("provenance")
    source_manifest = provenance.get("source_manifest") if isinstance(provenance, dict) else None
    started = source_manifest.get("start_time") if isinstance(source_manifest, dict) else None
    finished = _first_value(summary, "created_utc", "completed_utc", "updated_utc")
    if started and finished:
        try:
            def parse_timestamp(value: Any) -> datetime:
                text = str(value).removesuffix("Z")
                for format_string in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
                    try:
                        return datetime.strptime(text, format_string)
                    except ValueError:
                        continue
                return datetime.fromisoformat(text)

            start_time = parse_timestamp(started)
            finish_time = parse_timestamp(finished)
            start_time = start_time.replace(tzinfo=None)
            finish_time = finish_time.replace(tzinfo=None)
            return max(0.0, (finish_time - start_time).total_seconds())
        except (TypeError, ValueError):
            pass
    return None


def _number_text(value: Any, digits: int = 3) -> str:
    number = _as_float(value)
    return "-" if number is None else f"{number:.{digits}f}"


def _rank_value(value: Any, fallback: int = 999999) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return fallback


def _hypothesis_label(row: dict[str, Any]) -> str:
    raw = _first_value(row, "hypothesis", "formulas", "formula_keys", "phases")
    formulas = [
        _canonical_phase_name(part)
        for part in str(raw or "").replace(" + ", "|").split("|")
        if part.strip()
    ]
    groups = [
        _canonical_space_group(part)
        for part in str(row.get("space_groups") or "").split("|")
        if part.strip()
    ]
    if formulas and len(formulas) == len(groups):
        return " + ".join(f"{formula} (SG {group})" for formula, group in zip(formulas, groups))
    return " + ".join(formulas) if formulas else "-"


def _weights_label(value: Any) -> str:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError, json.JSONDecodeError):
            return value or "-"
    if isinstance(value, dict):
        rendered: list[str] = []
        for label, raw in value.items():
            number = _as_float(raw)
            display_label = _canonical_phase_label(label)
            rendered.append(
                f"{display_label}: {number:.1f}%"
                if number is not None
                else f"{display_label}: {raw}"
            )
        return "; ".join(rendered) if rendered else "-"
    return str(value) if value not in (None, "") else "-"


def _peak_support_plain(value: Any) -> str:
    text = str(value or "").strip()
    if not text or text.lower() == "nan":
        return "-"

    def expand(match: re.Match[str]) -> str:
        label = (match.group("label") or "").strip()
        supported = int(match.group("supported"))
        weak = int(match.group("weak"))
        total = int(match.group("total"))
        missing = max(0, total - supported - weak)
        summary = f"{supported} supported, {weak} weak, {missing} missing/review"
        return f"{label}: {summary}" if label else summary

    return re.sub(
        r"(?:(?P<label>[^:;]+):\s*)?(?P<supported>\d+)\+(?P<weak>\d+)/(?P<total>\d+)",
        expand,
        text,
    )


def _cell_summary(row: dict[str, Any]) -> str:
    lengths = [_number_text(row.get(key), 3) for key in ("a", "b", "c")]
    angles = [_number_text(row.get(key), 2) for key in ("alpha", "beta", "gamma")]
    if all(value == "-" for value in [*lengths, *angles]):
        return "-"
    return f"a, b, c: {', '.join(lengths)}; angles: {', '.join(angles)}"


def _rapid_lattice_sampling(row: dict[str, Any]) -> dict[str, str]:
    """Render complete additive sampling receipts; legacy absence is unknown."""
    unavailable = dict(generated_proposals="Unavailable", valid_proposals="Unavailable",
                       scored_cells="Unavailable", lattice_coverage="Unavailable")
    value = row.get("sampling_json")
    if isinstance(value, str):
        if not value or len(value) > 65536:
            return unavailable
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return unavailable
    if not isinstance(value, dict):
        return unavailable
    method = value.get("method")
    if not isinstance(method, str) or method not in {"bounded-cell-sobol", "source-cell-held"}:
        return unavailable

    def count(raw: Any) -> int | None:
        if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
            return None
        try:
            number = float(raw)
        except (ValueError, OverflowError):
            return None
        if not np.isfinite(number) or not 0 <= number <= 2**53 - 1 or not number.is_integer():
            return None
        return int(number)

    generated, valid, selected, scored = [count(raw) for raw in (
        value.get("generated"), value.get("accepted"), value.get("selected"), row.get("scored_count"))]
    if any(number is None for number in (generated, valid, selected, scored)):
        return unavailable
    only_original = value.get("only_original_scored")
    if (valid > generated or not 1 <= scored <= valid + 1 or selected != scored
            or type(only_original) is not bool or only_original != (scored == 1)):
        return unavailable
    unique = count(value.get("unique_including_source"))
    if "unique_including_source" in value and (unique is None or not scored <= unique <= valid + 1):
        return unavailable
    return dict(generated_proposals=str(generated), valid_proposals=str(valid), scored_cells=str(scored),
                lattice_coverage="Only original cell tested" if only_original else "Multiple cells tested")


def curate_rapid_rows(stage: str, rows: Iterable[dict[str, Any]], *, limit: int = 100) -> list[dict[str, Any]]:
    """Project internal Rapid CSV columns into the ORC user-facing vocabulary."""

    source = [dict(row) for row in rows]
    rank_key = {
        "coarse_search": "rank64",
        "pattern_scoring": "rank512",
        "final_refinement": "gsas_rwp_rank",
    }.get(stage)
    if rank_key:
        source.sort(key=lambda row: _rank_value(row.get(rank_key, row.get("rank"))))
    projected: list[dict[str, Any]] = []
    for row in source[:limit]:
        if stage == "coarse_search":
            projected.append(
                {
                    "rank": _rank_value(row.get("rank64", row.get("rank")), len(projected) + 1),
                    "hypothesis": _hypothesis_label(row),
                    "coarse_match": _number_text(row.get("gain64")),
                    "unexplained_signal": _number_text(row.get("sse64")),
                }
            )
        elif stage == "lattice_nudge":
            formula = _canonical_phase_name(
                _first_value(row, "formula", "formula_key", "phase_id") or "-"
            )
            projected.append(
                {
                    "phase": str(formula),
                    "space_group": _canonical_space_group(row.get("space_group") or "-"),
                    "nudge_match": _number_text(row.get("best_score")),
                    "cell_adjustment": _number_text(row.get("distance_from_start"), 4),
                    **_rapid_lattice_sampling(row),
                    "best_cell": _cell_summary(row),
                    "time": f"{_number_text(row.get('seconds'), 1)} s" if _as_float(row.get("seconds")) is not None else "-",
                    "status": "Needs review" if str(row.get("error") or "").strip() else "Ready",
                }
            )
        elif stage == "pattern_scoring":
            projected.append(
                {
                    "rank": _rank_value(row.get("rank512", row.get("rank")), len(projected) + 1),
                    "hypothesis": _hypothesis_label(row),
                    "key_peak_support": _peak_support_plain(row.get("peak_support_summary")),
                    "coarse_rank": _rank_value(row.get("rank64")),
                    "pattern_match": _number_text(row.get("score512")),
                    "explained_signal": _number_text(row.get("r2_512")),
                    "unexplained_signal": _number_text(row.get("sse512")),
                }
            )
        elif stage == "final_refinement":
            status = str(row.get("status") or "").strip().lower()
            status_label = {"ok": "Converged", "refine_warning": "Needs review", "error": "Failed"}.get(
                status, status.replace("_", " ").title() or "-"
            )
            projected.append(
                {
                    "rank": _rank_value(row.get("gsas_rwp_rank", row.get("rank")), len(projected) + 1),
                    "hypothesis": _hypothesis_label(row),
                    "rwp": _number_text(_first_value(row, "rwp", "Rwp", "refinement_quality")),
                    "phase_fractions": _weights_label(
                        _first_value(row, "weights_json", "phase_fractions", "weights")
                    ),
                    "pattern_rank": _rank_value(row.get("rank512")),
                    "status": status_label,
                    "time": f"{_number_text(row.get('seconds'), 1)} s" if _as_float(row.get("seconds")) is not None else "-",
                }
            )
    return projected


def _best_rwp(result: dict[str, Any]) -> float | None:
    final = _as_float(result.get("final_rwp"))
    if final is not None:
        return final
    candidates: list[float] = []
    for row in result.get("hypotheses") or []:
        if not isinstance(row, dict):
            continue
        value = _as_float(_first_value(row, "rwp", "Rwp", "refinement_quality"))
        if value is not None:
            candidates.append(value)
    summary = result.get("summary") or {}
    if isinstance(summary, dict):
        for value in (
            summary.get("best_rwp"),
            (summary.get("live_run") or {}).get("best_rwp") if isinstance(summary.get("live_run"), dict) else None,
            (summary.get("final") or {}).get("final_rwp") if isinstance(summary.get("final"), dict) else None,
        ):
            number = _as_float(value)
            if number is not None:
                candidates.append(number)
    manifest = ((result.get("provenance") or {}).get("source_manifest") or {})
    if isinstance(manifest, dict):
        number = _as_float((manifest.get("metrics") or {}).get("final_rwp"))
        if number is not None:
            candidates.append(number)
    return min(candidates) if candidates else None


def experiment_scan_summary(result: dict[str, Any]) -> dict[str, Any]:
    """Build the small, durable scientific record used by experiment dashboards."""

    hypotheses = [row for row in (result.get("hypotheses") or []) if isinstance(row, dict)]
    successful = [
        row
        for row in hypotheses
        if str(row.get("status") or "ok").strip().lower()
        in {"ok", "complete", "converged", "success"}
    ]
    ranked = successful or hypotheses
    ranked.sort(
        key=lambda row: (
            _rank_value(row.get("gsas_rwp_rank", row.get("rank512"))),
            _as_float(row.get("rwp")) if _as_float(row.get("rwp")) is not None else float("inf"),
        )
    )
    best = ranked[0] if ranked else {}
    fractions_source = dict(result)
    if best:
        fractions_source["hypotheses"] = [best]
    phases: list[dict[str, Any]] = []
    for row in phase_fraction_rows(fractions_source):
        weight = _as_float(row.get("weight_percent"))
        if weight is None:
            continue
        phases.append(
            {
                "phase": str(row.get("phase") or "Unknown"),
                "space_group": str(row.get("space_group") or "-"),
                "weight_percent": round(weight, 6),
            }
        )
        if row.get('component_role'):
            phases[-1]['component_role'] = row['component_role']
            phases[-1]['component_role_label'] = row['component_role_label']
    phases.sort(key=lambda row: (-float(row["weight_percent"]), row["phase"]))
    elapsed = total_elapsed_seconds(result)
    best_rwp = _best_rwp(result)
    convergence = baseline_convergence_summary(result) if _has_baseline(result) else {}
    scientific_warnings = [_message_text(w)
        for w in result.get("warnings", []) if not (convergence and isinstance(w, dict)
            and w.get("code") in {"native_convergence_review", "native_convergence_unavailable"})]
    scientific_status = str(result.get("scientific_status") or "not_assessed")
    if convergence and convergence["status"] != "converged":
        scientific_status = "needs_review"
        if convergence["message"] not in scientific_warnings:
            scientific_warnings.append(convergence["message"])
    return {
        "status": str(result.get("status") or "complete"),
        "analysis_mode": str(result.get("analysis_mode") or ""),
        "run_name": str(result.get("run_name") or ""),
        "rwp": round(best_rwp, 6) if best_rwp is not None else None,
        "final_rwp": None if isinstance(result.get("final_rwp"),bool) else _as_float(result.get("final_rwp")),
        "elapsed_seconds": round(elapsed, 3) if elapsed is not None else None,
        "phases": phases,
        "lattice_parameters": lattice_display_rows(result.get("lattice_parameters", [])),
        "observables": dict(result.get("observables") or {}),
        "runtime": dict(result.get("runtime") or {}),
        "pattern_observation": dict(result.get("pattern_observation") or {}),
        "native_convergence": convergence,
        "scientific_status": scientific_status,
        "scientific_warnings": scientific_warnings,
        "hypothesis": " + ".join(
            f"{row['phase']} (SG {row['space_group']})" if row["space_group"] != "-" else row["phase"]
            for row in phases
        ),
        "warning_count": len(scientific_warnings),
        "error_count": len(result.get("errors") or []),
    }


def experiment_phase_labels(scans: list[dict[str, Any]]) -> list[str]:
    """Rank phase labels for a readable default display without hiding data."""

    statistics: dict[str, dict[str, float]] = {}
    for scan in scans:
        for phase in scan.get("phases") or []:
            if not isinstance(phase, dict):
                continue
            label = str(phase.get("label") or "Unknown")
            weight = float(phase.get("weight_percent") or 0.0)
            stats = statistics.setdefault(label, {"count": 0.0, "maximum": 0.0, "total": 0.0})
            stats["count"] += 1.0
            stats["maximum"] = max(stats["maximum"], weight)
            stats["total"] += weight
    return sorted(
        statistics,
        key=lambda label: (
            -statistics[label]["maximum"],
            -statistics[label]["total"],
            -statistics[label]["count"],
            label,
        ),
    )


def experiment_lattice_figure(scans: list[dict[str, Any]], *, parameter="a", x_key="run_number"):
    """Plot independent phase/bank/sample series with covariance ESD error bars."""
    import plotly.graph_objects as go
    if parameter not in {"a", "b", "c", "alpha", "beta", "gamma", "volume"}:
        parameter = "a"
    ordered = sorted(scans, key=lambda r: int(r.get("run_number") or 0))
    xs, title, axis_type = _experiment_axis(ordered, x_key)
    groups = {}
    for scan, x in zip(ordered, xs):
        for row in scan.get("lattice_parameters") or []:
            value = _as_float(row.get(parameter))
            if value is None:
                continue
            sample = experiment_sample_identity(scan)
            key = (str(row.get("phase") or row.get("phase_id")), scan.get("bank"), sample["key"])
            groups.setdefault(key, []).append((x, value, _as_float(row.get(parameter + "_esd")), str(scan.get("run_id") or "")))
    figure = go.Figure()
    for (phase, bank, sample), points in groups.items():
        figure.add_trace(go.Scatter(x=[p[0] for p in points], y=[p[1] for p in points],
            error_y={"type": "data", "array": [p[2] for p in points], "visible": True},
            text=[p[3] for p in points], mode="markers", connectgaps=False,
            name=f"{phase} · Bank {bank or '?'} · {sample}",
            hovertemplate="%{text}<br>%{y:.7g}<extra>%{fullData.name}</extra>"))
    unit = "Å³" if parameter == "volume" else "°" if parameter in {"alpha", "beta", "gamma"} else "Å"
    figure.update_layout(template="plotly_white", xaxis={"title": title, "type": axis_type},
        yaxis_title=f"{parameter} ({unit})", margin={"l": 65, "r": 20, "t": 25, "b": 55},
        legend={"orientation": "h"})
    return figure


def _display_metric_record(scan: dict[str, Any], key: str):
    """Use explicitly reviewed display mappings, retaining raw metadata."""
    override = (scan.get("axis_overrides") or {}).get(key)
    if isinstance(override, dict) and override.get("reviewed_mapping") is True:
        return override
    return qualified_metadata(scan.get("metadata") or {}).get(key)


def _metadata_metric(scan: dict[str, Any], key: str) -> float | None:
    value = _display_metric_record(scan, key)
    if not isinstance(value, dict):
        return None
    number = _as_float(value.get("value"))
    if key == "temperature" and number is not None:
        if str(value.get("unit") or "").strip().lower() in {"c", "°c", "degc", "celsius"}:
            number += 273.15
    return number


_EXPERIMENT_METRIC_TITLES = {
    "temperature": "Sample temperature",
    "magnetic_field": "Magnetic field",
    "wavelength": "Wavelength",
    "proton_charge": "Proton charge",
}


def _experiment_metric_unit(scans: list[dict[str, Any]], key: str) -> str:
    units = {
        ("K" if key == "temperature" and str(metric.get("unit") or "").strip().lower()
            in {"k", "kelvin", "c", "°c", "degc", "celsius"}
            else str(metric.get("unit") or "").strip())
        for scan in scans
        for metric in [_display_metric_record(scan, key)]
        if isinstance(metric, dict) and _as_float(metric.get("value")) is not None
        and str(metric.get("unit") or "").strip()
    }
    if len(units) == 1:
        return next(iter(units))
    if len(units) > 1:
        return "mixed units"
    return ""


def _experiment_metric_title(scans: list[dict[str, Any]], key: str) -> str:
    title = _EXPERIMENT_METRIC_TITLES[key]
    unit = _experiment_metric_unit(scans, key)
    return f"{title} ({unit})" if unit else f"{title} (unit not reported)"


def experiment_sample_identity(scan: dict[str, Any]) -> dict[str, str]:
    """Return a stable sample key and a readable label for one experiment row."""

    metadata = scan.get("metadata") or {}
    if not isinstance(metadata, dict):
        metadata = {}
    sample_id = str(metadata.get("sample_id") or "").strip()
    sample_name = str(metadata.get("sample_name") or "").strip()
    sample_formula = str(metadata.get("sample_formula") or "").strip()
    if sample_id:
        detail = " | ".join(value for value in (sample_name, sample_formula) if value)
        return {
            "key": f"id:{sample_id}",
            "label": f"Sample {sample_id}{f' - {detail}' if detail else ''}",
            "id": sample_id,
        }
    if sample_name:
        return {
            "key": f"name:{sample_name}",
            "label": f"{sample_name}{f' - {sample_formula}' if sample_formula else ''}",
            "id": "",
        }
    if sample_formula:
        return {"key": f"formula:{sample_formula}", "label": sample_formula, "id": ""}
    return {"key": "unassigned", "label": "Sample not identified", "id": ""}


def experiment_axis_options(scans: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Return trend axes supported by the metadata available for this experiment."""

    options = [{"title": "Scan number", "value": "run_number"}]
    if any(str((scan.get("metadata") or {}).get("start_time") or "") for scan in scans):
        options.append({"title": "Acquisition time (Eastern)", "value": "start_time"})
    for key in _EXPERIMENT_METRIC_TITLES:
        if any(_metadata_metric(scan, key) is not None for scan in scans):
            options.append({"title": _experiment_metric_title(scans, key), "value": key})
    return options


def _experiment_axis(
    scans: list[dict[str, Any]],
    x_key: str,
) -> tuple[list[Any], str, str]:
    if x_key == "start_time":
        return (
            [_eastern_iso_timestamp((scan.get("metadata") or {}).get("start_time")) for scan in scans],
            "Acquisition time (Eastern)",
            "date",
        )
    if x_key in _EXPERIMENT_METRIC_TITLES:
        values = [_metadata_metric(scan, x_key) for scan in scans]
        unit = _experiment_metric_unit(scans, x_key)
        # Missing units may be displayed explicitly for an entirely legacy
        # unitless series, but must never masquerade as the qualified units
        # of neighboring observations. Incompatible reported units cannot
        # share one numeric axis either.
        if unit == "mixed units":
            values = [None] * len(scans)
        elif unit:
            values = [value if str((_display_metric_record(scan, x_key) or {}).get("unit") or "").strip()
                else None for scan, value in zip(scans, values)]
        return (
            values,
            _experiment_metric_title(scans, x_key),
            "linear",
        )
    # Use categorical strings so Plotly never abbreviates 63714 as 63.714k.
    return ([str(scan.get("run_number") or "-") for scan in scans], "Scan number", "category")


def _scan_condition_text(scan: dict[str, Any]) -> str:
    metadata = qualified_metadata(scan.get("metadata") or {})
    if not isinstance(metadata, dict):
        return ""
    conditions: list[str] = []
    for label, key in (
        ("T", "temperature"),
        ("Field", "magnetic_field"),
        ("Wavelength", "wavelength"),
    ):
        metric = _display_metric_record(scan, key)
        if not isinstance(metric, dict) or _as_float(metric.get("value")) is None:
            continue
        conditions.append(condition_display(metric, label))
    return " | ".join(conditions)


def experiment_phase_fraction_figure(
    scans: list[dict[str, Any]],
    *,
    selected_labels: list[str] | None = None,
    x_key: str = "run_number",
) -> go.Figure:
    """Interactive phase-fraction trend with a deliberately bounded trace set."""

    banks = {row.get("bank") for row in scans}
    if len(banks) > 1:
        combined = None
        for bank in sorted(banks, key=lambda b: (b is None, b or 0)):
            part = experiment_phase_fraction_figure([r for r in scans if r.get("bank") == bank],
                selected_labels=selected_labels, x_key=x_key)
            if combined is None:
                combined = go.Figure(layout=part.layout)
            for trace in part.data:
                trace.name = f"{trace.name} · Bank {bank if bank is not None else 'unspecified'}"
                trace.legendgroup = trace.name
                combined.add_trace(trace)
        ordered = sorted(scans, key=lambda row: int(row.get("run_number") or 0))
        values, _, axis_type = _experiment_axis(ordered, x_key)
        if axis_type == "category":
            combined.update_xaxes(categoryorder="array", categoryarray=list(dict.fromkeys(values)))
        return combined
    figure = go.Figure()
    ordered = sorted(scans, key=lambda row: int(row.get("run_number") or 0))
    ranked_labels = experiment_phase_labels(ordered)
    labels = [label for label in (selected_labels or ranked_labels[:5]) if label in ranked_labels]
    x_values, x_title, x_type = _experiment_axis(ordered, x_key)
    chronological_axis = x_key in {"run_number", "start_time"}
    customdata = []
    for scan in ordered:
        sample = experiment_sample_identity(scan)
        customdata.append(
            [
                str(scan.get("run_number") or "-"),
                _scan_condition_text(scan) or "No scan conditions",
                sample["label"],
            ]
        )
    for label in labels:
        values: list[float | None] = []
        component_roles = []
        for scan in ordered:
            match = next(
                (
                    phase
                    for phase in (scan.get("phases") or [])
                    if isinstance(phase, dict) and str(phase.get("label")) == label
                ),
                None,
            )
            values.append(float(match["weight_percent"]) if match is not None else None)
            component_roles.append(match.get('component_role') if match is not None else None)
        trace_x = list(x_values)
        trace_y = list(values)
        trace_customdata = list(customdata)
        recorded_roles = {role for role in component_roles if role}
        if recorded_roles:
            trace_customdata = [row + [_COMPONENT_ROLE_LABELS.get(role,'Component role not recorded')]
                                for row,role in zip(trace_customdata,component_roles)]
        if chronological_axis:
            separated_x: list[Any] = []
            separated_y: list[float | None] = []
            separated_customdata: list[list[str]] = []
            previous_sample = ""
            for scan, x_value, y_value, hover_row in zip(
                ordered,
                trace_x,
                trace_y,
                trace_customdata,
            ):
                sample_key = experiment_sample_identity(scan)["key"]
                if previous_sample and sample_key != previous_sample:
                    separated_x.append(None)
                    separated_y.append(None)
                    separated_customdata.append([""] * (4 if recorded_roles else 3))
                separated_x.append(x_value)
                separated_y.append(y_value)
                separated_customdata.append(hover_row)
                previous_sample = sample_key
            trace_x = separated_x
            trace_y = separated_y
            trace_customdata = separated_customdata
        figure.add_trace(
            go.Scatter(
                x=trace_x,
                y=trace_y,
                customdata=trace_customdata,
                mode="lines+markers" if chronological_axis else "markers",
                name=label + (' · environment chemistry' if recorded_roles=={'environment_only_chemistry'} else ''),
                connectgaps=False,
                line=dict(width=1.5),
                marker=dict(size=9, opacity=0.86, line=dict(color="#ffffff", width=1.2)),
                hovertemplate=(
                    "Scan %{customdata[0]}<br>%{fullData.name}: %{y:.2f} wt%"
                    "<br>%{customdata[2]}<br>%{customdata[1]}"
                    + ("<br>%{customdata[3]} · fractions include all modeled components" if recorded_roles else '')
                    + "<extra></extra>"
                ),
            )
        )
    figure.update_layout(
        title=None,
        xaxis_title=x_title,
        yaxis_title="Weight fraction (wt%)",
        height=430,
        margin=dict(l=62, r=24, t=24, b=104),
        hovermode="x unified" if chronological_axis else "closest",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="left",
            x=0,
            font=dict(size=11),
            itemwidth=34,
        ),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )
    figure.update_xaxes(
        showgrid=False, linecolor="#cbd5e1", type=x_type,
        categoryorder="array" if x_type == "category" else None,
        categoryarray=list(dict.fromkeys(x_values)) if x_type == "category" else None,
    )
    figure.update_yaxes(gridcolor="#e8eef0", linecolor="#cbd5e1", rangemode="tozero")
    return figure


def experiment_phase_heatmap_figure(
    scans: list[dict[str, Any]],
    *,
    x_key: str = "run_number",
) -> go.Figure:
    """Compact scan-by-phase map that remains truthful on irregular axes."""

    if len({row.get("bank") for row in scans}) > 1:
        scans = [{**row, "phases": [{**phase, "label": f"{phase.get('label')} · Bank {row.get('bank', 'unspecified')}"}
                  for phase in row.get("phases", [])]} for row in scans]
    ordered = sorted(scans, key=lambda row: int(row.get("run_number") or 0))
    if x_key in _EXPERIMENT_METRIC_TITLES:
        # Heatmap cells use adjacent x values to determine their widths. Keep
        # numeric condition axes monotonic so an acquisition sequence that
        # heats and then cools cannot produce overlapping or hidden cells.
        ordered.sort(
            key=lambda row: (
                _metadata_metric(row, x_key) is None,
                _metadata_metric(row, x_key) or 0.0,
                int(row.get("run_number") or 0),
            )
        )
    labels = experiment_phase_labels(ordered)
    x_values, x_title, x_type = _experiment_axis(ordered, x_key)
    point_x: list[Any] = []
    point_y: list[str] = []
    point_weights: list[float] = []
    point_hover: list[str] = []
    roles_by_label = {}
    for label in labels:
        for scan, x_value in zip(ordered, x_values):
            match = next(
                (
                    phase
                    for phase in (scan.get("phases") or [])
                    if isinstance(phase, dict) and str(phase.get("label")) == label
                ),
                None,
            )
            if match is None or x_value is None:
                continue
            value = float(match["weight_percent"])
            role = match.get('component_role')
            if role:
                roles_by_label.setdefault(label,set()).add(role)
            sample_label = experiment_sample_identity(scan)["label"]
            point_x.append(x_value)
            point_y.append(label)
            point_weights.append(value)
            point_hover.append(
                f"Scan {scan.get('run_number')}<br>{label}<br>"
                + f"{value:.2f} wt%"
                + f"<br>{sample_label}"
                + ('<br>'+_COMPONENT_ROLE_LABELS[role] if role in _COMPONENT_ROLE_LABELS else '')
            )

    marker_size = max(8, min(22, round(760 / max(1, len(ordered)))))
    figure = go.Figure(
        go.Scatter(
            x=point_x,
            y=point_y,
            text=point_hover,
            mode="markers",
            hovertemplate="%{text}<extra></extra>",
            marker=dict(
                symbol="square",
                size=marker_size,
                color=point_weights,
                colorscale=[
                    # Reported trace abundances must remain distinguishable
                    # from the white background used for "not reported".
                    [0.0, "#d6ebe2"],
                    [0.25, "#a8d7c4"],
                    [0.55, "#4da989"],
                    [1.0, "#0b5138"],
                ],
                cmin=0,
                cmax=100,
                showscale=True,
                colorbar=dict(title="wt%", thickness=12),
                line=dict(color="#7aa995", width=0.6),
            ),
            showlegend=False,
        )
    )
    figure.update_layout(
        title=None,
        xaxis_title=x_title,
        yaxis_title="",
        height=max(300, min(720, 150 + 34 * max(1, len(labels)))),
        margin=dict(l=140, r=28, t=24, b=58),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )
    figure.update_xaxes(
        showgrid=False,
        linecolor="#cbd5e1",
        type=x_type,
        categoryorder="array" if x_type == "category" else None,
        categoryarray=x_values if x_type == "category" else None,
    )
    figure.update_yaxes(
        showgrid=False,
        linecolor="#cbd5e1",
        autorange="reversed",
        categoryorder="array",
        categoryarray=labels,
        tickmode="array",
        tickvals=labels,
        ticktext=[text + (' · environment chemistry' if roles_by_label.get(label)=={'environment_only_chemistry'} else '')
                  for label,text in zip(labels,_phase_map_tick_labels(labels))],
    )
    return figure


def _fit_series_key(scan: dict[str, Any]) -> tuple[str, str, str]:
    """A relative fit baseline cannot pool different samples or input setups."""
    metadata = scan.get("metadata") or {}
    if not isinstance(metadata, dict):
        metadata = {}
    setup = metadata.get("snap_setup") or metadata.get("powgen_setup") or metadata.get("nomad_setup") or metadata.get("hb2a_setup") or {}
    if not isinstance(setup, dict):
        setup = {}
    fields = ("cycle", "mode", "wavelength", "frequency", "guide", "calibration_files",
              "characterization_files", "grouping_files", "calibration", "source_family",
              "state_id", "use_lite_mode", "grouping", "product_variant", "normalization", "corrections")
    calibration = {key: setup[key] for key in fields if key in setup}
    packet = scan.get("observables") or {}
    context = (packet.get("context") or {}) if isinstance(packet, dict) else {}
    if not isinstance(context, dict):
        context = {}
    calibration["final_model_context"] = {
        key: context.get(key) for key in (
            "profile_sha256", "profile_id", "recipe_key", "configuration_sha256", "reduction_key"
        )
    }
    calibration["acquisition_context"] = {
        "instrument": context.get("instrument") or scan.get("instrument"),
        "ipts": context.get("ipts") or scan.get("ipts"),
        "analysis_mode": scan.get("analysis_mode"),
        "configuration_id": scan.get("configuration_id"),
        "candidate_library_id": scan.get("candidate_library_id"),
    }
    return (experiment_sample_identity(scan)["key"], str(scan.get("bank")),
            json.dumps(calibration, sort_keys=True, default=str))


def experiment_fit_diagnostics(scans: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Classify relative Rwp excursions using the experiment's own history.

    The labels are operational diagnostics, not scientific acceptance gates.
    A median/MAD baseline avoids imposing one arbitrary Rwp threshold across
    different instruments, samples, and acquisition conditions.
    """

    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in scans:
        groups.setdefault(_fit_series_key(row), []).append(row)
    if len(groups) > 1:
        result = {}
        for rows in groups.values():
            result.update(experiment_fit_diagnostics(rows))
        return result
    usable = [row for row in scans if _as_float(row.get("rwp")) is not None]
    if not usable:
        return {}
    values = np.asarray([float(row["rwp"]) for row in usable], dtype=float)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    scale = max(1.4826 * mad, 0.5, 0.05 * max(median, 1.0))
    diagnostics: dict[str, dict[str, Any]] = {}
    for row in usable:
        value = float(row["rwp"])
        score = (value - median) / scale
        if len(usable) < 4:
            label, color = "Collecting baseline", "#64748b"
        elif score >= 3.0:
            label, color = "Rwp outlier", "#b42318"
        elif score >= 2.0:
            label, color = "Elevated Rwp", "#b4690e"
        else:
            # This is a one-sided trend check, not model acceptance. A whole
            # series can fit poorly while showing no unusual Rwp increase.
            label, color = "No unusual Rwp increase", "#64748b"
        diagnostics[str(row.get("run_id") or row.get("run_number"))] = {
            "label": label,
            "color": color,
            "score": round(score, 4),
            "baseline_median": round(median, 6),
        }
    return diagnostics


def experiment_fit_quality_figure(
    scans: list[dict[str, Any]],
    *,
    x_key: str = "run_number",
) -> go.Figure:
    """Interactive Rwp trend for completed scans."""

    banks = {row.get("bank") for row in scans}
    if len(banks) > 1:
        combined = None
        for bank in sorted(banks, key=lambda b: (b is None, b or 0)):
            part = experiment_fit_quality_figure([r for r in scans if r.get("bank") == bank], x_key=x_key)
            if combined is None:
                combined = go.Figure(layout=part.layout)
                # A bank-specific median must not become an experiment-wide
                # reference merely because that bank was rendered first.
                combined.layout.shapes = []
                combined.layout.annotations = []
            for trace in part.data:
                trace.name = f"{trace.name} · Bank {bank if bank is not None else 'unspecified'}"
                trace.showlegend = True
                combined.add_trace(trace)
        ordered = sorted(scans, key=lambda row: int(row.get("run_number") or 0))
        values, _, axis_type = _experiment_axis(ordered, x_key)
        if axis_type == "category":
            combined.update_xaxes(categoryorder="array", categoryarray=list(dict.fromkeys(values)))
        return combined
    ordered = sorted(
        [row for row in scans if _as_float(row.get("rwp")) is not None],
        key=lambda row: int(row.get("run_number") or 0),
    )
    diagnostics = experiment_fit_diagnostics(ordered)
    x_values, x_title, x_type = _experiment_axis(ordered, x_key)
    y_values: list[float | None] = [float(row["rwp"]) for row in ordered]
    text_values: list[str] = [str(row.get("hypothesis") or "No phase summary") for row in ordered]
    customdata: list[list[str]] = [
        [
            str(row.get("run_number") or "-"),
            str(row.get("elapsed_display") or "-"),
            _scan_condition_text(row) or "No scan conditions",
            experiment_sample_identity(row)["label"],
        ]
        for row in ordered
    ]
    colors = [
        diagnostics.get(str(row.get("run_id") or row.get("run_number")), {}).get("color", "#e57c46")
        for row in ordered
    ]
    if x_key in {"run_number", "start_time"}:
        segmented_x: list[Any] = []
        segmented_y: list[float | None] = []
        segmented_text: list[str] = []
        segmented_customdata: list[list[str]] = []
        segmented_colors: list[str] = []
        previous_sample = ""
        for row, x_value, y_value, text_value, hover_row, color in zip(
            ordered,
            x_values,
            y_values,
            text_values,
            customdata,
            colors,
        ):
            sample_key = experiment_sample_identity(row)["key"]
            if previous_sample and sample_key != previous_sample:
                segmented_x.append(None)
                segmented_y.append(None)
                segmented_text.append("")
                segmented_customdata.append(["", "", "", ""])
                segmented_colors.append("rgba(0,0,0,0)")
            segmented_x.append(x_value)
            segmented_y.append(y_value)
            segmented_text.append(text_value)
            segmented_customdata.append(hover_row)
            segmented_colors.append(color)
            previous_sample = sample_key
        x_values = segmented_x
        y_values = segmented_y
        text_values = segmented_text
        customdata = segmented_customdata
        colors = segmented_colors
    figure = go.Figure(
        go.Scatter(
            x=x_values,
            y=y_values,
            text=text_values,
            customdata=customdata,
            mode="lines+markers" if x_key in {"run_number", "start_time"} else "markers",
            name="Rwp",
            line=dict(color="#15543c", width=2),
            marker=dict(color=colors, size=9, line=dict(color="#ffffff", width=1)),
            hovertemplate=(
                "Scan %{customdata[0]}<br>Rwp: %{y:.2f}%<br>%{text}"
                "<br>%{customdata[3]}<br>%{customdata[2]}"
                "<br>Runtime: %{customdata[1]}<extra></extra>"
            ),
        )
    )
    if ordered and len({_fit_series_key(row) for row in ordered}) == 1:
        median = float(np.median([float(row["rwp"]) for row in ordered]))
        figure.add_hline(
            y=median,
            line_dash="dash",
            line_color="#94a3b8",
            annotation_text=f"Experiment median {median:.2f}%",
            annotation_position="top left",
        )
    figure.update_layout(
        title=None,
        xaxis_title=x_title,
        yaxis_title="Rwp (%) - lower is better",
        height=340,
        margin=dict(l=62, r=24, t=24, b=58),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        showlegend=False,
    )
    figure.update_xaxes(
        showgrid=False, linecolor="#cbd5e1", type=x_type,
        categoryorder="array" if x_type == "category" else None,
        categoryarray=list(dict.fromkeys(x for x in x_values if x is not None)) if x_type == "category" else None,
    )
    figure.update_yaxes(gridcolor="#e8eef0", linecolor="#cbd5e1", rangemode="tozero")
    return figure


def _message_text(value: Any) -> str:
    if isinstance(value, dict):
        message = str(value.get("message") or value.get("error") or json.dumps(value, default=str))
        prefix = 'GPX acquisition metadata requires review: '
        if value.get('code') == 'acquisition_handoff_review' and message.startswith(prefix):
            explanations = {
                'product_interval_needs_review':
                    "The scan's acquisition interval is unverified, so its measured temperature was not assigned to the GPX. "
                    "Check the reduced file's start and stop times before using temperature trends.",
                'multiple_histograms_need_mapping':
                    'The GPX contains multiple histograms. Their acquisition metadata needs a per-bank mapping before temperatures can be assigned.',
                'temperature_units_need_review':
                    'The recorded temperature has unverified units or an invalid value and was not assigned to the GPX.',
                'sample_parameters_missing':
                    'The GPX has no sample-parameter record in which to save the measured temperature.',
            }
            statuses = message[len(prefix):].split(', ')
            return ' '.join(explanations.get(status, 'Acquisition metadata still needs review: ' + status + '.')
                            for status in statuses)
        return message
    return str(value)


def _primary_plot_index(plots: list[dict[str, Any]], result: dict[str, Any], mode: str) -> int | None:
    if not plots:
        return None
    hypotheses = [row for row in (result.get("hypotheses") or []) if isinstance(row, dict)]
    successful = [row for row in hypotheses if str(row.get("status") or "ok").lower() in {"ok", "complete", "converged", "success"}]
    ranked = successful or hypotheses
    ranked.sort(
        key=lambda row: (
            _rank_value(row.get("gsas_rwp_rank", row.get("rank512"))),
            _as_float(row.get("rwp")) if _as_float(row.get("rwp")) is not None else float("inf"),
        )
    )
    best = ranked[0] if ranked else {}
    curve_path = str(best.get("curve_png") or best.get("curve_csv") or "").replace("\\", "/").lower()
    curve_parts = [part for part in curve_path.split("/") if part][-3:]
    best_pattern_rank = _rank_value(best.get("rank512"))

    def priority(item: dict[str, Any]) -> tuple[Any, ...]:
        lowered = str(item.get("path") or "").replace("\\", "/").lower()
        stage = str(item.get("stage") or "")
        rwp = _as_float(item.get("rwp"))
        rank = item.get("rank")
        if mode == "rapid":
            curve_match = bool(curve_parts and all(part in lowered for part in curve_parts[:-1]))
            rank_match = rank is not None and int(rank) == best_pattern_rank
            stage_score = 0 if curve_match else 1 if stage == "final_refinement" and rank_match else 2 if stage == "final_refinement" else 4 if stage == "pattern_scoring" else 8
            return (stage_score, rwp if rwp is not None else float("inf"), _rank_value(rank))
        final_score = -2 if "seq_final_joint" in lowered else 0 if any(token in lowered for token in ("seq_final", "accepted_model", "final", "polish")) else 2 if stage == "final_refinement" else 4 if stage == "main_phase_anchor" else 8
        pass_match = re.search(r"pass[_ -]?(\d+)", lowered)
        latest_pass = -int(pass_match.group(1)) if pass_match else 0
        return (final_score, latest_pass, rwp if rwp is not None else float("inf"))

    return min(range(len(plots)), key=lambda index: priority(plots[index]))


def _phase_rows_for_view(result: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    rows = phase_fraction_rows(result)
    total = 0.0
    has_weight = False
    for row in rows:
        row['phase_display'] = _display_phase_name(row['phase'])
        number = _as_float(row.get("weight_percent"))
        row["weight_value"] = number if number is not None else 0.0
        row["weight_display"] = f"{number:.2f}%" if number is not None else "-"
        row["bar_width"] = min(100.0, max(0.0, number or 0.0))
        if number is not None:
            total += number
            has_weight = True
    return rows, (f"{total:.2f}% total" if has_weight else "-")


def _local_file_groups(root: Path) -> list[dict[str, Any]]:
    group_order = [
        "Report and archive",
        "Scientific tables",
        "Fit plots",
        "Phase CIFs",
        "GSAS-II projects",
        "Reproducibility",
        "Diagnostics and logs",
    ]
    groups: dict[str, list[dict[str, Any]]] = {name: [] for name in group_order}
    seen: set[tuple[str, int]] = set()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.name == ".radar-pd-cache.json":
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        signature = (path.name.lower(), size)
        if signature in seen:
            continue
        seen.add(signature)
        name = path.name.lower()
        suffix = path.suffix.lower()
        if name in {"report.html", "results.zip", "overview.tsv"}:
            group = "Report and archive"
        elif suffix in {".csv", ".tsv"}:
            group = "Scientific tables"
        elif suffix in {".png", ".jpg", ".jpeg", ".svg", ".html"} and name != "report.html":
            group = "Fit plots"
        elif suffix == ".cif":
            group = "Phase CIFs"
        elif suffix == ".gpx":
            group = "GSAS-II projects"
        elif name in {"resolved_config.yaml", "input_manifest.json", "summary.json", "state.json"} or "config" in name:
            group = "Reproducibility"
        else:
            group = "Diagnostics and logs"
        display = {
            "report.html": "Integrated result report",
            "results.zip": "Complete results archive",
            "overview.tsv": "Result overview",
            "resolved_config.yaml": "Resolved RADAR-PD configuration",
            "input_manifest.json": "Input provenance manifest",
        }.get(name, _humanize(path.name.replace(".plotdata.json", " interactive data")))
        groups[group].append(
            {
                "id": f"file-{len(seen)}",
                "name": display,
                "filename": path.name,
                "path": str(path),
                "size": f"{size / 1024:.1f} KB" if size < 1024 * 1024 else f"{size / (1024 * 1024):.1f} MB",
                "technical": group == "Diagnostics and logs"
                or path.name.endswith(".plotdata.json")
                or suffix == ".npz",
            }
        )
    return [{"name": name, "files": groups[name]} for name in group_order if groups[name]]


def _checkpoint_descriptors(result: dict[str, Any], root: Path) -> list[CheckpointDescriptor]:
    local = list(root.rglob("*.gpx"))
    descriptors: list[CheckpointDescriptor] = []
    for index, item in enumerate(result.get("gpx_projects") or []):
        if not isinstance(item, dict):
            continue
        collection_name = Path(str(item.get("collection_name") or item.get("collection_path") or "")).name
        candidates = [
            Path(str(item.get("path") or "")).name,
            Path(str(item.get("source_path") or "")).name,
        ]
        # Prefer the exact file published as the Galaxy collection element. The
        # archive can also contain a technical source copy with a different name;
        # selecting that copy makes a later GPX handoff impossible to map.
        path = next((candidate for candidate in local if collection_name and candidate.name == collection_name), None)
        if path is None:
            path = next((candidate for candidate in local if candidate.name in candidates), None)
        label = str(item.get("label") or (path.stem if path else "GSAS-II checkpoint"))
        display_name = _humanize(label)
        if "gpx" not in display_name.casefold():
            display_name = f"{display_name} (GPX)"
        descriptors.append(
            CheckpointDescriptor(
                id=f"checkpoint-{index}",
                name=display_name,
                path=str(path) if path else "",
                stage=_humanize(str(item.get("stage") or "Refinement checkpoint")),
                status=_pipeline_decision(item.get("status") or "Available"),
                handoff_available=bool(collection_name or path),
                local_available=path is not None,
                galaxy_element_name=Path(collection_name).stem if collection_name else (path.stem if path else ""),
                published_sha256=str(item.get('published_sha256') or ''),
            )
        )
    return descriptors


def _full_model_rows(result: dict[str, Any]) -> list[dict[str, str]]:
    """Project Full-mode decisions without exposing pipeline paths or IDs."""

    rows: list[dict[str, str]] = []
    for item in result.get("hypotheses") or []:
        if not isinstance(item, dict):
            continue
        status = _pipeline_decision(_first_value(item, "decision", "status") or "Reported")
        stage = _humanize(str(_first_value(item, "stage", "hypothesis_stage", "pipeline_pass") or "Refinement"))
        warning = str(_first_value(item, "warning", "message") or "").strip()
        rows.append(
            {
                "model": _hypothesis_label(item),
                "stage": stage,
                "rwp": _number_text(_first_value(item, "rwp", "Rwp", "refinement_quality")),
                "decision": status,
                "note": warning or "-",
            }
        )
    if rows:
        return rows

    for item in result.get("gpx_projects") or []:
        if not isinstance(item, dict):
            continue
        rwp = _first_value(item, "rwp", "Rwp")
        observables = result.get("observables")
        final_hash = observables.get("source_gpx_sha256") if isinstance(observables, dict) else None
        if (rwp is None and isinstance(final_hash, str)
                and re.fullmatch(r"[0-9a-f]{64}", final_hash)
                and item.get("sha256") == final_hash):
            # A named checkpoint may be another publication of the exact final
            # model. Do not borrow its residual for a different or unhashed GPX.
            rwp = result.get("final_rwp")
        rows.append(
            {
                "model": _humanize(str(item.get("label") or "Published model")),
                "stage": _humanize(str(item.get("stage") or "Refinement")),
                "rwp": _number_text(rwp),
                "decision": _pipeline_decision(item.get("status") or "Published"),
                "note": str(item.get("warning") or "-") or "-",
            }
        )
    return rows


def build_result_view(
    result: dict[str, Any],
    root: str | Path,
    *,
    submitted_mode: str | None = None,
) -> ResultView:
    """Build a deterministic Rapid or Full scientific presentation model."""

    base = Path(root)
    mode = str(result.get("analysis_mode") or "full").lower()
    status = str(result.get("status") or "complete").replace("_", " ").title()
    result_stage = str(result.get("hypothesis_stage") or "phase_refinement")
    if result_stage.strip().lower() in {"", "none", "null", "unknown"}:
        result_stage = "final_refinement" if mode == "full" and status == "Complete" else "phase_refinement"
    phase_rows, phase_total = _phase_rows_for_view(result)
    elapsed = total_elapsed_seconds(result)
    best_rwp = _best_rwp(result)

    plot_dicts = _merge_manifest_plots(base, result, discover_plot_payloads(base))
    original_primary_index = _primary_plot_index(plot_dicts, result, mode)
    preferred_plot_path = (
        str(plot_dicts[original_primary_index].get("path") or "")
        if original_primary_index is not None
        else ""
    )
    plot_dicts = _deduplicate_named_plots(plot_dicts, preferred_path=preferred_plot_path)
    primary_index = _primary_plot_index(plot_dicts, result, mode)
    if primary_index is not None:
        plot_dicts[primary_index]["primary"] = True
        plot_dicts[primary_index]["category"] = "Best refinement"
        original_name = str(plot_dicts[primary_index].get("name") or "Refinement fit")
        plot_dicts[primary_index]["name"] = f"Best refinement - {original_name}"
    plots = [PlotDescriptor(**item) for item in plot_dicts]
    tables = [TableDescriptor(**item) for item in discover_tables(base)]

    table_rows: dict[str, list[dict[str, Any]]] = {}
    for descriptor in tables:
        if descriptor.stage not in table_rows:
            table_rows[descriptor.stage] = read_table(descriptor.path)
    final_source = [row for row in (result.get("hypotheses") or []) if isinstance(row, dict)]
    if not final_source:
        final_source = table_rows.get("final_refinement", [])
    rapid_stages = {
        "coarse_search": curate_rapid_rows("coarse_search", table_rows.get("coarse_search", [])),
        "lattice_nudge": curate_rapid_rows("lattice_nudge", table_rows.get("lattice_nudge", [])),
        "pattern_scoring": curate_rapid_rows("pattern_scoring", table_rows.get("pattern_scoring", [])),
        "final_refinement": curate_rapid_rows("final_refinement", final_source),
    }

    convergence = baseline_convergence_summary(result) if _has_baseline(result) else None
    warning_items = [*(result.get("warnings") or []), *(result.get("errors") or [])]
    warnings = [_message_text(item) for item in warning_items if _message_text(item)
        and not (mode == "full" and isinstance(item, dict)
                 and item.get("code") in {"native_convergence_review", "native_convergence_unavailable"})]
    if convergence and convergence["status"] != "converged":
        warnings.insert(0, convergence["message"])
    if submitted_mode and submitted_mode.lower() != mode:
        warnings.insert(
            0,
            f"Mode mismatch: NOVA submitted {submitted_mode.title()}, but radar-pd-result/v1 reports {mode.title()}. The result mode is authoritative.",
        )
    if mode == "rapid" and result_stage == "pattern_scoring":
        warnings.insert(
            0,
            "Final refinement is not available. Pattern scale coefficients are comparative and are not quantitative phase fractions.",
        )

    progression: list[dict[str, str]] = []
    seen_progression: set[tuple[str, str]] = set()
    for item in result.get("gpx_projects") or []:
        if not isinstance(item, dict):
            continue
        stage = _humanize(str(item.get("stage") or "Refinement"))
        state = _pipeline_decision(item.get("status") or "Checkpoint")
        key = (stage, state)
        if key not in seen_progression:
            seen_progression.add(key)
            progression.append({"stage": stage, "status": state})

    review_status = (
        "needs_review" if result.get("scientific_status") == "needs_review"
        or (convergence and convergence["status"] == "needs_review")
        else "unknown" if convergence and convergence["status"] == "unknown" else ""
    )
    metrics = [
        {"label": "Analysis", "value": "Rapid Hypothesis" if mode == "rapid" else "Full RADAR-PD"},
        {"label": "Status", "value": (
            f"{status} · scientific review required"
            if review_status == "needs_review"
            else f"{status} · convergence unknown" if review_status == "unknown" else status
        )},
        {"label": "Best Rwp", "value": f"{best_rwp:.3f}%" if best_rwp is not None else "-"},
        {"label": "Reported phases", "value": str(len(phase_rows)) if phase_rows else "-"},
        {"label": "Analysis time", "value": f"{elapsed:.1f} s" if elapsed is not None else "-"},
        {"label": "Result stage", "value": _humanize(result_stage)},
    ]
    if convergence:
        metrics.extend([
            {"label": "Native convergence", "value": convergence["label"]},
            {"label": "Final-cycle max shift / s.u.", "value": (
                f"{convergence['maximum']:.5g}" if convergence["maximum"] is not None else "Unavailable")},
        ])
    primary_path = plots[primary_index].path if primary_index is not None else ""
    return ResultView(
        mode=mode,
        status=status,
        result_stage=result_stage,
        review_status=review_status,
        metrics=metrics,
        warnings=warnings,
        phases=phase_rows,
        phase_total=phase_total,
        plots=plots,
        tables=tables,
        primary_plot_path=primary_path,
        rapid_stages=rapid_stages,
        top_refinements=rapid_stages["final_refinement"][:5],
        full_progression=progression,
        full_models=_full_model_rows(result) if mode == "full" else [],
        checkpoints=_checkpoint_descriptors(result, base),
        file_groups=_local_file_groups(base),
    )
