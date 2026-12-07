"""Normalize RADAR-PD run folders into stable NDIP/Galaxy outputs."""
from __future__ import annotations

import csv
import html
import hashlib
import json
import os
import pickle
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any, Iterable, Mapping

try:
    from .ndip_contracts import (
        GPX_INDEX_SCHEMA,
        RESULT_SCHEMA,
        atomic_write_json,
        file_record,
        read_json,
        safe_name,
        utc_now,
    )
except ImportError:
    from ndip_contracts import (  # type: ignore
        GPX_INDEX_SCHEMA,
        RESULT_SCHEMA,
        atomic_write_json,
        file_record,
        read_json,
        safe_name,
        utc_now,
    )


COLLECTION_RULES = {
    "plots": {".png", ".jpg", ".jpeg", ".svg", ".html"},
    "tables": {".csv", ".tsv"},
    "phases": {".cif"},
    "gpx": {".gpx"},
    "diagnostics": {".json", ".yaml", ".yml", ".log", ".lst", ".txt", ".npz"},
}

SKIP_DIRS = {"inputs", "portal", "ndip_outputs", "__pycache__"}


def _git_commit(project_root: Path) -> str:
    explicit = os.environ.get("RADAR_PD_GIT_COMMIT", "").strip()
    if explicit:
        return explicit
    head = project_root / ".git" / "HEAD"
    try:
        value = head.read_text(encoding="utf-8").strip()
        if value.startswith("ref:"):
            ref = project_root / ".git" / value.split(":", 1)[1].strip()
            return ref.read_text(encoding="utf-8").strip()
        return value
    except OSError:
        return "unknown"


def _read_csv(path: Path, limit: int = 500) -> list[dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
            reader = csv.DictReader(handle)
            return [dict(row) for _, row in zip(range(limit), reader)]
    except OSError:
        return []


def _flatten_name(path: Path, root: Path) -> str:
    relative = path.relative_to(root).as_posix()
    stem = relative.replace("/", "__").replace(" ", "_")
    return safe_name(stem, path.name)


def _is_intermediate_file(path: Path) -> bool:
    name = path.name.lower()
    return any(token in name for token in (".bak", ".temp.", ".checkpoint", ".rejected."))


def _publish_gpx(path: Path, run_dir: Path) -> bool:
    """Keep only scientifically useful handoff projects in the Galaxy collection."""
    if _is_intermediate_file(path):
        return False
    relative = path.relative_to(run_dir).as_posix().lower()
    name = path.name.lower()
    if "candidate_refinements" in relative or "residual_scanning" in relative:
        return False
    if "rapid_results" in relative:
        return any(token in name for token in ("stable_", "accepted", "final"))
    if "gsas_projects" in relative:
        fallback_main_project = name.endswith("_project.gpx") and not any(
            any(token in candidate.name.lower() for token in ("seq_final_main_polished", "seq_final_accepted_model"))
            and not _is_intermediate_file(candidate)
            for candidate in path.parent.glob("*.gpx")
        )
        return (
            "pattern_project" in name
            or "seq_final_accepted_model" in name
            or "seq_final_main_polished" in name
            or "seq_final_joint_polished" in name
            or ("seq_pass" in name and "kept_polished" in name)
            or fallback_main_project
        )
    return any(token in name for token in ("accepted", "final", "kept", "polished"))


def _publish_artifact(path: Path, run_dir: Path, collection: str) -> bool:
    relative = path.relative_to(run_dir).as_posix().lower()
    if collection == "gpx":
        return _publish_gpx(path, run_dir)
    if collection == "phases":
        # Bootstrap structures initialize a native project; they are not
        # candidates or fitted phases. Retain them in the complete run archive,
        # but do not advertise them as scientific phase outputs. Use the
        # reserved directory, not a chemical name: NaCl can be a real sample.
        return not relative.startswith("technical/bootstrap/")
    if collection == "plots":
        return not any(token in relative for token in ("screening_histograms", "trial_blend", "technical__"))
    if collection == "tables":
        return not any(token in relative for token in ("technical", "diagnostics", "timing", "benchmark"))
    return True


def _published_name(path: Path, run_dir: Path, collection: str) -> str:
    """Give Galaxy collection elements short, user-facing names."""
    relative = path.relative_to(run_dir).as_posix().lower()
    suffix = path.suffix.lower()
    stem: str | None = None
    if collection == "plots":
        if "main_phase_fit" in relative:
            stem = "01_Main_phase_fit"
        else:
            pass_match = re.search(r"seq_pass(\d+)_accepted_model", relative)
            if pass_match:
                stem = f"Accepted_fit_after_pass_{pass_match.group(1)}"
    elif collection == "tables":
        if "summary_fractions" in relative:
            stem = "Final_phase_fractions"
        elif "all_gsas_validation_summary" in relative:
            stem = "Final_refinement_ranking"
        elif "reranked_512" in relative:
            stem = "Lattice_aware_pattern_ranking"
    elif collection == "gpx":
        if "seq_final_accepted_model" in relative:
            stem = "03_Final_accepted_model"
        elif "seq_final_joint_polished" in relative:
            stem = "03_Final_accepted_joint_cell_model"
        elif "pattern_project" in relative:
            stem = "01_Imported_pattern_and_main_phase"
        elif "seq_final_main_polished" in relative:
            stem = "02_Refinement_snapshot"
        elif path.name.lower().endswith("_project.gpx"):
            stem = "02_Refinement_snapshot"
        else:
            pass_match = re.search(r"seq_pass(\d+)_kept_polished", relative)
            if pass_match:
                stem = f"Accepted_model_after_pass_{pass_match.group(1)}"
    if stem is None:
        return _flatten_name(path, run_dir)
    return safe_name(f"{stem}{suffix}", path.name)


def _read_gpx_records(path: Path) -> list[list[list[Any]]]:
    """Read the sequential pickle records used by a GSAS-II project file."""

    records: list[list[list[Any]]] = []
    with path.open("rb") as handle:
        while True:
            try:
                record = pickle.load(handle)
            except EOFError:
                break
            if not isinstance(record, list):
                raise ValueError(f"Unexpected GPX record in {path.name}")
            records.append(record)
    return records


def _gpx_phase_names(records: Iterable[list[list[Any]]]) -> list[str]:
    for record in records:
        if record and record[0][0] == "Phases":
            return [str(item[0]) for item in record[1:] if item]
    return []


def _phase_label_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def _compact_formula(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "").strip())


def _catalog_phase_labels(catalog_csv: Path | None, phase_ids: set[str]) -> dict[str, str]:
    """Resolve only the GPX phase IDs needed for the published checkpoints."""

    if not catalog_csv or not catalog_csv.is_file() or not phase_ids:
        return {}
    labels: dict[str, str] = {}
    with catalog_csv.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            phase_id = str(row.get("id") or row.get("material_id") or "").strip()
            if phase_id not in phase_ids:
                continue
            formula = _compact_formula(row.get("pretty_formula") or row.get("formula_pretty"))
            declared = str(row.get("display_name") or "").strip()
            if formula and _phase_label_key(formula) == _phase_label_key(declared):
                base = formula
            else:
                base = declared or formula or phase_id
            symbol = re.sub(
                r"\s+",
                "",
                str(row.get("SG_symbol") or row.get("spacegroup_symbol") or "").strip(),
            )
            number = str(row.get("space_group") or row.get("spacegroup_number") or "").strip()
            if number.endswith(".0"):
                number = number[:-2]
            if symbol and number:
                label = f"{base} (SG {symbol}, {number})"
            elif symbol or number:
                label = f"{base} (SG {symbol or number})"
            else:
                label = base
            labels[phase_id] = label[:120]
            if len(labels) == len(phase_ids):
                break
    return labels


def _unique_phase_name_map(old_names: Iterable[str], labels: Mapping[str, str]) -> dict[str, str]:
    result: dict[str, str] = {}
    used: set[str] = set()
    for old_name in old_names:
        preferred = str(labels.get(old_name) or old_name).strip() or old_name
        candidate = preferred
        index = 2
        while candidate.casefold() in used:
            candidate = f"{preferred} [{index}]"
            index += 1
        used.add(candidate.casefold())
        result[old_name] = candidate
    return result


def _rename_mapping_keys(value: Any, name_map: Mapping[str, str]) -> None:
    if not isinstance(value, dict):
        return
    for old_name, new_name in name_map.items():
        if old_name in value and new_name != old_name:
            value[new_name] = value.pop(old_name)


def _rewrite_gpx_phase_names(path: Path, labels: Mapping[str, str]) -> bool:
    """Rewrite one published GPX with names suitable for the native GSAS-II GUI."""

    if not labels:
        return False
    records = _read_gpx_records(path)
    from radar_pd_nova.phase_model_labels import native_phase_label
    native_labels = dict(labels)
    for record in records:
        if record and record[0][0] == "Phases":
            for name, phase in record[1:]:
                native = ((phase.get("General") or {}).get("SGData") or {}).get("SpGrp")
                native_labels[str(name)] = native_phase_label(labels.get(str(name), str(name)), native)[0]
    name_map = _unique_phase_name_map(_gpx_phase_names(records), native_labels)
    if not any(old != new for old, new in name_map.items()):
        return False

    for record in records:
        if not record:
            continue
        tree_name = str(record[0][0])
        if tree_name == "Phases":
            for item in record[1:]:
                old_name = str(item[0])
                new_name = name_map.get(old_name, old_name)
                item[0] = new_name
                phase_data = item[1]
                if isinstance(phase_data, dict):
                    general = phase_data.get("General")
                    if isinstance(general, dict):
                        general["Name"] = new_name
        elif tree_name == "Restraints":
            _rename_mapping_keys(record[0][1], name_map)
        else:
            for item in record[1:]:
                if item and item[0] == "Reflection Lists":
                    _rename_mapping_keys(item[1], name_map)

    temporary = path.with_name(f".{path.name}.friendly.tmp")
    try:
        with temporary.open("wb") as handle:
            for record in records:
                pickle.dump(record, handle, protocol=1)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return True


def _rewrite_gpx_acquisition(path, acquisition):
    try:
        from .ndip_acquisition import annotate_gpx_records
    except ImportError:
        from ndip_acquisition import annotate_gpx_records
    records = _read_gpx_records(path)
    receipt = annotate_gpx_records(records, acquisition)
    temporary = path.with_name(f'.{path.name}.acquisition.tmp')
    try:
        with temporary.open('wb') as handle:
            for record in records:
                pickle.dump(record, handle, protocol=1)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return receipt


def _iter_artifacts(run_dir: Path) -> Iterable[Path]:
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file():
            continue
        relative_parts = path.relative_to(run_dir).parts
        if any(part in SKIP_DIRS for part in relative_parts[:-1]):
            continue
        yield path


def _gpx_stage(relative: str) -> str:
    lowered = relative.lower()
    if "seq_final_accepted_model" in lowered or "seq_final_joint_polished" in lowered:
        return "final_refinement"
    if "seq_final_main_polished" in lowered:
        # This is a later working snapshot and can include accepted secondary
        # phases. Its filename does not prove a single-parent anchor model.
        return "refinement_checkpoint"
    if "gsas_projects" in lowered and lowered.endswith("_project.gpx"):
        return "refinement_checkpoint"
    if "main" in lowered and ("anchor" in lowered or "phase" in lowered):
        return "main_phase_anchor"
    if "target" in lowered:
        return "targeted_refinement"
    if "hypothesis" in lowered or "gsas" in lowered or "validation" in lowered:
        return "hypothesis_refinement"
    if "pass" in lowered:
        return "full_pipeline_pass"
    if "final" in lowered or "polish" in lowered:
        return "final_refinement"
    return "refinement_checkpoint"


def build_gpx_index(
    run_dir: str | Path,
    *,
    source_paths: set[str] | None = None,
) -> dict[str, Any]:
    root = Path(run_dir).resolve()
    projects: list[dict[str, Any]] = []
    for index, path in enumerate(sorted(root.rglob("*.gpx")), start=1):
        relative = path.resolve().relative_to(root).as_posix()
        if source_paths is not None and relative not in source_paths:
            continue
        lowered = relative.lower()
        if "rollback" in lowered:
            status = "rollback"
        elif any(token in lowered for token in ("failed", "error", "bad")):
            status = "failed"
        elif "gsas_projects" in lowered and lowered.endswith("_project.gpx"):
            status = "accepted"
        elif any(token in lowered for token in ("accepted", "final", "polish")):
            status = "accepted"
        else:
            status = "checkpoint"
        record = file_record(path, role="gsas2_project", root=root)
        record.update(
            {
                "index": index,
                "label": path.stem,
                "stage": _gpx_stage(relative),
                "status": status,
                "parent": None,
            }
        )
        projects.append(record)
    return {
        "$schema": GPX_INDEX_SCHEMA,
        "created_utc": utc_now(),
        "run_root": root.name,
        "project_count": len(projects),
        "projects": projects,
    }


def _attach_recipe_model(index: dict, portal: Path, final_source: str) -> None:
    """Publish one source-bound model preview alongside the final checkpoint.

    This reuses the running Analyze worker instead of launching a new Galaxy
    inspection per scan. Other checkpoints and legacy results stay unverified.
    An unavailable recipe preview must not discard valid scientific outputs.
    """
    selected = next((p for p in index['projects'] if p.get('source_path') == final_source), None)
    if not selected or not selected.get('collection_path') or not selected.get('published_sha256'):
        return
    try:
        from gpx_recipe.compatibility import capture
        value = capture(portal / selected['collection_path'], expected_sha256=selected['published_sha256'])
    except Exception as exc:
        selected['recipe_model_status'] = 'unavailable'
        selected['recipe_model_reason'] = str(exc)
        return
    for project in index['projects']:
        if project.get('published_sha256') == value['source_sha256']:
            project['recipe_model'] = value
            project['recipe_model_status'] = 'inspected'


def _copy_collections(
    run_dir: Path,
    portal: Path,
    *,
    gpx_phase_labels: Mapping[str, str] | None = None,
    acquisition_metadata=None,
) -> dict[str, list[dict[str, Any]]]:
    records: dict[str, list[dict[str, Any]]] = {name: [] for name in COLLECTION_RULES}
    destinations: set[Path] = set()
    suppressed_phase_copies: list[tuple[Path, Path]] = []
    for source in _iter_artifacts(run_dir):
        suffix = source.suffix.lower()
        collection = next((name for name, suffixes in COLLECTION_RULES.items() if suffix in suffixes), None)
        if collection is None:
            continue
        if not _publish_artifact(source, run_dir, collection):
            if collection == "phases":
                suppressed_phase_copies.append(
                    (portal / collection / _published_name(source, run_dir, collection), source)
                )
            continue
        destination_dir = portal / collection
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / _published_name(source, run_dir, collection)
        if destination in destinations:
            # A real within-run naming collision needs a stable suffix. Files
            # left by an earlier collection are the same publication targets,
            # not new collisions: overwrite them so JSON/NPZ links stay current.
            identity = hashlib.sha256(source.relative_to(run_dir).as_posix().encode()).hexdigest()[:12]
            destination = destination.with_name(f"{destination.stem}_{identity}{destination.suffix}")
        destinations.add(destination)
        if destination.resolve() != source.resolve():
            shutil.copy2(source, destination)
        if collection == "gpx" and gpx_phase_labels:
            try:
                _rewrite_gpx_phase_names(destination, gpx_phase_labels)
            except Exception as exc:
                print(f"[WARN] Could not apply scientific phase names to {destination.name}: {exc}")
        acquisition_receipt = None
        if collection == 'gpx' and acquisition_metadata is not None:
            try:
                acquisition_receipt = _rewrite_gpx_acquisition(destination, acquisition_metadata)
            except Exception as exc:
                acquisition_receipt = {'status':'failed', 'temperature_written':False, 'message':str(exc)}
        record = file_record(destination, role=collection.rstrip("s"), root=portal)
        if acquisition_receipt is not None:
            record['acquisition_handoff'] = acquisition_receipt
        record["source_path"] = source.relative_to(run_dir).as_posix()
        records[collection].append(record)
    for stale, source in suppressed_phase_copies:
        # A reused output folder may contain an earlier published copy.
        # Never remove the original or another current artifact whose flattened
        # name happens to collide with this internal source.
        if stale not in destinations and stale.resolve() != source.resolve():
            if not stale.parent.resolve().is_relative_to(portal.resolve()):
                raise ValueError("Refusing to remove a phase output outside the output folder")
            stale.unlink(missing_ok=True)
    return records


def _zip_run(run_dir: Path, archive: Path, portal: Path) -> None:
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as handle:
        for path in _iter_artifacts(run_dir):
            handle.write(path, arcname=path.relative_to(run_dir).as_posix())
        for path in sorted(portal.rglob("*")):
            if not path.is_file() or path.resolve() == archive.resolve():
                continue
            handle.write(path, arcname=f"ndip/{path.relative_to(portal).as_posix()}")


def _find_suffix(root: Path, suffix: str) -> Path | None:
    direct = root / suffix
    if direct.is_file():
        return direct
    expected = Path(suffix).as_posix()
    for path in sorted(root.rglob(Path(suffix).name)):
        if path.relative_to(root).as_posix().endswith(expected):
            return path
    return None


def _declared_final_project(root: Path) -> Path | None:
    """Verify the pipeline's retained handoff before publishing derived values."""
    manifest_path = _find_suffix(root, "run_manifest.json")
    manifest = read_json(manifest_path) if manifest_path else {}
    record = (manifest.get("metrics") or {}).get("accepted_final_project")
    if record is None:
        return None  # Historical runs retain their established fallback rules.
    if not isinstance(record, dict) or not isinstance(record.get("path"), str):
        raise ValueError("Invalid retained final-project receipt")
    relative = Path(record["path"])
    path = (root / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root) or path.suffix.lower() != ".gpx" or _is_intermediate_file(path):
        raise ValueError("Retained final project must be a run-confined accepted GPX")
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != record.get("sha256"):
        raise ValueError("Retained final-project handoff is missing or changed; no substitute project was selected")
    return path


def _summary_sources(
    run_dir: Path,
    mode: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], str]:
    if mode == "rapid":
        summary_path = _find_suffix(run_dir, "rapid_results/summary.json")
        summary = read_json(summary_path, {}) if summary_path else {}
        hypothesis_path = _find_suffix(run_dir, "rapid_results/all_gsas_validation_summary.csv")
        hypotheses = _read_csv(hypothesis_path) if hypothesis_path else []
        hypothesis_stage = "final_refinement"
        if not hypotheses:
            hypothesis_path = _find_suffix(
                run_dir,
                "rapid_results/nudge/live_run/reranked_512_after_radar_nudge.csv",
            )
            hypotheses = _read_csv(hypothesis_path) if hypothesis_path else []
            hypothesis_stage = "pattern_scoring" if hypotheses else "none"
        phases: list[dict[str, Any]] = []
    else:
        summary_path = _find_suffix(run_dir, "pipeline_summary.json")
        summary = read_json(summary_path, {}) if summary_path else {}
        hypotheses = []
        hypothesis_stage = "none"
        phase_path = next(iter(run_dir.rglob("Summary_Fractions.csv")), None)
        phases = _read_csv(phase_path) if phase_path else []
    return summary, hypotheses, phases, hypothesis_stage


def _native_phase_summaries(phases, lattice, *, source):
    """Join retained native symmetry by exact, unique phase ID, never formula.

    Summary_Fractions.csv inherits catalog symmetry. Keep that provenance while
    reporting the actual retained model; an absent or ambiguous native row must
    not borrow symmetry from a chemically identical phase or another checkpoint.
    """
    summary_ids = {}
    native_ids = {}
    for row in phases:
        identifier = row.get("phase_id")
        if isinstance(identifier, str) and identifier:
            summary_ids[identifier] = summary_ids.get(identifier, 0) + 1
    for row in lattice:
        identifier = row.get("phase_id")
        if isinstance(identifier, str) and identifier:
            native_ids.setdefault(identifier, []).append(row)
    result = []
    for original in phases:
        row = dict(original)
        identifier = row.get("phase_id")
        matches = native_ids.get(identifier, [])
        if summary_ids.get(identifier) == 1 and len(matches) == 1:
            native = matches[0]
            group = native.get("space_group")
            if (native.get("source_gpx") == source and isinstance(group, str)
                    and group.strip() and group.strip().lower() not in {"unknown", "-", "?"}):
                if row.get("space_group") not in (None, ""):
                    row.setdefault("catalog_space_group", row["space_group"])
                row.update(space_group=group, native_space_group=group,
                           space_group_source="retained_native_gpx", source_gpx=source)
        result.append(row)
    return result


def _artifact_href(item: dict[str, Any]) -> str:
    return html.escape(str(item.get("path") or "#"), quote=True)


def _artifact_label(item: dict[str, Any]) -> str:
    return html.escape(str(item.get("source_path") or item.get("name") or "artifact"))


def _artifact_title(item: dict[str, Any]) -> str:
    raw = str(item.get("source_path") or item.get("name") or "artifact")
    name = Path(raw).stem.replace("__", " / ").replace("_", " ")
    return html.escape(" ".join(name.split()))


def _artifact_links(items: list[dict[str, Any]], *, limit: int = 80) -> str:
    if not items:
        return "<p class='empty'>No files were produced for this collection.</p>"
    links = "".join(
        f"<li><a href='{_artifact_href(item)}' target='_blank' rel='noopener'>{_artifact_label(item)}</a></li>"
        for item in items[:limit]
    )
    remaining = len(items) - limit
    suffix = f"<li class='muted'>and {remaining} more file(s)</li>" if remaining > 0 else ""
    return f"<ul class='file-list'>{links}{suffix}</ul>"


def _plot_gallery(items: list[dict[str, Any]], *, limit: int = 24) -> str:
    if not items:
        return "<p class='empty'>No plot artifacts were produced.</p>"
    figures: list[str] = []
    links: list[dict[str, Any]] = []
    def priority(item: dict[str, Any]) -> tuple[int, str]:
        label = str(item.get("source_path") or item.get("name") or "").lower()
        if any(token in label for token in ("final", "accepted_model", "best_fit", "curve")):
            return (0, label)
        if any(token in label for token in ("fit", "refine", "hypothesis")):
            return (1, label)
        return (2, label)

    for item in sorted(items, key=priority):
        suffix = Path(str(item.get("name") or item.get("path") or "")).suffix.lower()
        if suffix in {".png", ".jpg", ".jpeg", ".svg"} and len(figures) < limit:
            href = _artifact_href(item)
            figures.append(
                f"<figure><a href='{href}' target='_blank' rel='noopener'>"
                f"<img src='{href}' loading='lazy' alt='{_artifact_label(item)}'></a>"
                f"<figcaption><strong>{_artifact_title(item)}</strong>"
                f"<span>{_artifact_label(item)}</span></figcaption></figure>"
            )
        else:
            links.append(item)
    gallery = f"<div class='gallery'>{''.join(figures)}</div>" if figures else ""
    extra = _artifact_links(links) if links else ""
    return gallery + extra


def _as_float(value: Any) -> float | None:
    try:
        number = float(value)
        return number if number == number else None
    except (TypeError, ValueError):
        return None


def _fmt_number(value: Any, digits: int = 2) -> str:
    number = _as_float(value)
    return "-" if number is None else f"{number:.{digits}f}"


def _best_refinement_metric(result: dict[str, Any]) -> float | None:
    hypotheses = list(result.get("hypotheses") or [])
    candidates = [
        _as_float(item.get("rwp") or item.get("Rwp") or item.get("refinement_quality"))
        for item in hypotheses
    ]
    summary = result.get("summary") or {}
    if isinstance(summary, dict):
        candidates.extend(
            [
                _as_float(summary.get("best_rwp")),
                _as_float((summary.get("live_run") or {}).get("best_rwp")),
                _as_float((summary.get("final") or {}).get("final_rwp")),
            ]
        )
    manifest = ((result.get("provenance") or {}).get("source_manifest") or {})
    if isinstance(manifest, dict):
        candidates.append(_as_float((manifest.get("metrics") or {}).get("final_rwp")))
    valid = [value for value in candidates if value is not None]
    return min(valid) if valid else None


def _timing_values(summary: dict[str, Any]) -> list[tuple[str, float]]:
    timings = ((summary.get("live_run") or {}).get("timings") or {}) if isinstance(summary, dict) else {}
    labels = {
        "signal_seconds": "Input preparation",
        "search64_seconds": "Coarse search",
        "nudge_seconds": "Lattice nudge",
        "rerank512_seconds": "Pattern scoring",
        "gsas_wall_seconds": "Final refinement wall time",
        "gsas_total_seconds": "Summed refinement time",
        "total_seconds": "Total",
    }
    values: list[tuple[str, float]] = []
    for key, label in labels.items():
        value = _as_float(timings.get(key))
        if value is not None:
            values.append((label, value))
    if not any(label == "Total" for label, _ in values):
        stage_values = [value for label, value in values if "Summed" not in label]
        if stage_values:
            values.append(("Reported stages", sum(stage_values)))
    return values


def _hypothesis_label(item: dict[str, Any]) -> str:
    raw = item.get("hypothesis") or item.get("formulas") or item.get("formula_keys") or "-"
    formulas = [part.strip() for part in str(raw).replace(" + ", "|").split("|") if part.strip()]
    groups = [part.strip() for part in str(item.get("space_groups") or "").split("|") if part.strip()]
    if formulas and len(formulas) == len(groups):
        return " + ".join(f"{formula} (SG {group})" for formula, group in zip(formulas, groups))
    return " + ".join(formulas) if formulas else "-"


def _hypothesis_table(
    items: list[dict[str, Any]],
    *,
    stage: str = "final_refinement",
    limit: int = 20,
) -> str:
    if not items:
        return "<p class='empty'>No ranked hypothesis table was produced for this run.</p>"
    pattern_stage = stage == "pattern_scoring"
    metric_heading = "Pattern score" if pattern_stage else "Rwp / fit metric"
    fraction_heading = "Relative scale coefficients" if pattern_stage else "Refined phase fractions"
    rows: list[str] = []
    for index, item in enumerate(items[:limit], start=1):
        rank = item.get("gsas_rwp_rank") or item.get("rank512") or item.get("rank") or index
        hypothesis = _hypothesis_label(item)
        quality = (
            item.get("rwp")
            or item.get("Rwp")
            or item.get("refinement_quality")
            or item.get("score512")
            or item.get("r2_512")
        )
        fractions = (
            item.get("weights_json")
            or item.get("phase_fractions")
            or item.get("weights")
            or item.get("phase_coefs512")
            or "-"
        )
        status = item.get("status") or ("pattern ranked" if pattern_stage else "complete")
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(rank))}</td>"
            f"<td class='scientific'>{html.escape(str(hypothesis))}</td>"
            f"<td>{_fmt_number(quality, 3)}</td>"
            f"<td class='scientific'>{html.escape(str(fractions))}</td>"
            f"<td>{html.escape(str(status).replace('_', ' ').title())}</td>"
            "</tr>"
        )
    return (
        "<div class='table-scroll'><table><thead><tr><th>Rank</th><th>Phase hypothesis</th>"
        f"<th>{metric_heading}</th><th>{fraction_heading}</th><th>Status</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _phase_table(items: list[dict[str, Any]], *, limit: int = 30) -> str:
    if not items:
        return ""
    columns = list(items[0].keys())[:8]
    head = "".join(f"<th>{html.escape(str(column).replace('_', ' ').title())}</th>" for column in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(item.get(column, '')))}</td>" for column in columns) + "</tr>"
        for item in items[:limit]
    )
    return f"<div class='table-scroll'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def _message_text(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("message") or item.get("error") or json.dumps(item, default=str))
    return str(item)


def _phase_summary_text(items: list[dict[str, Any]]) -> str:
    values: list[str] = []
    for item in items[:12]:
        label = next(
            (
                str(item[key]).strip()
                for key in (
                    "compound_name",
                    "Phase",
                    "phase",
                    "Formula",
                    "formula",
                    "Name",
                    "name",
                    "phase_id",
                )
                if item.get(key) not in (None, "")
            ),
            "phase",
        )
        space_group = item.get("space_group") or item.get("Space group") or item.get("SG")
        if space_group not in (None, "", "unknown"):
            label = f"{label} (SG {space_group})"
        fraction_key = next(
            (
                key
                for key in item
                if any(token in key.lower() for token in ("weight", "fraction", "wt%", "percent"))
            ),
            None,
        )
        fraction = _as_float(item.get(fraction_key)) if fraction_key else None
        values.append(f"{label}: {fraction:.2f}%" if fraction is not None else label)
    return "; ".join(values) if values else "-"


def _write_overview(path: Path, result: dict[str, Any]) -> None:
    hypotheses = list(result.get("hypotheses") or [])
    phases = list(result.get("phases") or [])
    first_hypothesis = _hypothesis_label(hypotheses[0]) if hypotheses else "-"
    best_metric = _best_refinement_metric(result)
    artifacts = result.get("artifacts") or {}
    rows = [
        ("Run", result.get("run_name") or "-"),
        ("Analysis", "Rapid Hypothesis Mode" if result.get("analysis_mode") == "rapid" else "Full RADAR-PD"),
        ("Status", str(result.get("status") or "unknown").title()),
        ("Result stage", str(result.get("hypothesis_stage") or "phase refinement").replace("_", " ").title()),
        ("Best hypothesis", first_hypothesis),
        ("Best Rwp / refinement metric", _fmt_number(best_metric, 3)),
        ("Final phase summary", _phase_summary_text(phases)),
        ("Fit and diagnostic plots", len(artifacts.get("plots") or [])),
        ("Scientific tables", len(artifacts.get("tables") or [])),
        ("Phase CIF files", len(artifacts.get("phases") or [])),
        ("GSAS-II handoff projects", len(result.get("gpx_projects") or [])),
    ]
    if result.get("analysis_mode") == "full":
        convergence = result.get("native_convergence") or {}
        rows.extend([
            ("Native convergence", str(convergence.get("status") or "unknown").replace("_", " ")),
            ("Final-cycle max shift / conditional s.u.", _fmt_number(convergence.get("last_cycle_max_shift_over_sigma"), 5)),
            ("Historical total-run max shift / s.u.", _fmt_number(convergence.get("total_run_max_shift_over_sigma"), 5)),
        ])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("Result", "Value"))
        writer.writerows(rows)

def _render_report(result: dict[str, Any]) -> str:
    summary = result.get("summary") or {}
    projects = result.get("gpx_projects") or []
    collections = result.get("artifacts") or {}
    warnings = result.get("warnings") or []
    errors = result.get("errors") or []
    rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(item.get('index', '')))}</td>"
        f"<td><a href='{html.escape(str(item.get('collection_path') or '#'), quote=True)}' target='_blank' rel='noopener'>{html.escape(str(item.get('label', '')))}</a></td>"
        f"<td>{html.escape(str(item.get('stage', '')))}</td>"
        f"<td>{html.escape('Pipeline accepted' if item.get('status') == 'accepted' else str(item.get('status', '')))}</td>"
        "</tr>"
        for item in projects
    ) or "<tr><td colspan='4'>No GPX project was produced.</td></tr>"
    collection_rows = "".join(
        f"<tr><td>{html.escape(name.title())}</td><td>{len(items)}</td></tr>"
        for name, items in collections.items()
        if isinstance(items, list)
    )
    messages = "".join(f"<li>{html.escape(_message_text(item))}</li>" for item in [*warnings, *errors])
    plots = list(collections.get("plots") or [])
    tables = list(collections.get("tables") or [])
    phases = list(collections.get("phases") or [])
    diagnostics = list(collections.get("diagnostics") or [])
    hypotheses = list(result.get("hypotheses") or [])
    hypothesis_stage = str(result.get("hypothesis_stage") or "final_refinement")
    phases_summary = list(result.get("phases") or [])
    timings = _timing_values(summary)
    best_rwp = _best_refinement_metric(result)
    cards = [
        ("Analysis", "Rapid hypothesis" if str(result.get("analysis_mode")) == "rapid" else "Full RADAR-PD"),
        ("Status", str(result.get("status") or "unknown").title()),
        (
            "Pattern hypotheses" if hypothesis_stage == "pattern_scoring" else "Final hypotheses",
            str(len(hypotheses)) if hypotheses else "-",
        ),
        ("Reported phases", str(len(phases_summary)) if phases_summary else "-"),
        ("Best Rwp", _fmt_number(best_rwp, 3)),
    ]
    convergence_note = ""
    if result.get("analysis_mode") == "full":
        convergence = result.get("native_convergence") or {}
        cards.extend([
            ("Native convergence", str(convergence.get("status") or "unknown").replace("_", " ").title()),
            ("Final-cycle max shift / s.u.", _fmt_number(convergence.get("last_cycle_max_shift_over_sigma"), 5)),
        ])
        convergence_note = (
            "<p class='notice'>Pipeline acceptance records model selection. Covariance-derived uncertainties "
            "are conditional on the fitted model and recorded convergence; they do not establish model "
            "adequacy or calibration accuracy. Historical total-run shifts are not final-cycle convergence evidence.</p>"
        )
    timing_cards = "".join(
        f"<div class='metric'><span>{html.escape(label)}</span><strong>{value:.1f} s</strong></div>"
        for label, value in timings
    )
    overview_cards = "".join(
        f"<div class='metric'><span>{html.escape(label)}</span><strong>{html.escape(value)}</strong></div>"
        for label, value in cards
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RADAR-PD result: {html.escape(str(result.get('run_name', 'run')))}</title>
<style>
:root{{--ink:#14231d;--muted:#66756e;--green:#125b42;--green2:#e8f3ed;--line:#d4e0d9;--panel:#f7faf8;--warn:#fff4d6}}
*{{box-sizing:border-box}} body{{font-family:Inter,Segoe UI,Arial,sans-serif;max-width:1240px;margin:0 auto;padding:2.25rem 1.4rem 5rem;color:var(--ink);background:#fff;line-height:1.5}}
h1{{font-size:2rem;letter-spacing:0;margin:.25rem 0}} h2{{color:#103f31;margin:2.35rem 0 .45rem;font-size:1.3rem}} h3{{margin:1.25rem 0 .35rem}}
.eyebrow{{color:var(--green);font-size:.78rem;font-weight:800;text-transform:uppercase}} .lede{{color:var(--muted);max-width:780px;margin:.4rem 0 1.3rem}}
.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:.7rem;margin:1rem 0}}
.metric{{border:1px solid var(--line);border-left:4px solid var(--green);padding:.75rem .85rem;background:#fff;min-height:74px}}
.metric span{{display:block;color:var(--muted);font-size:.75rem;font-weight:700}} .metric strong{{display:block;font-size:1.05rem;margin-top:.2rem;overflow-wrap:anywhere}}
.notice{{border:1px solid #ecd58e;background:var(--warn);padding:.8rem 1rem;margin:1rem 0}}
table{{border-collapse:collapse;width:100%;margin:.8rem 0}} th,td{{border:1px solid var(--line);padding:.58rem;text-align:left;vertical-align:top}} th{{background:var(--green2);font-size:.8rem}}
.table-scroll{{overflow-x:auto}} .scientific{{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:.86rem}}
a{{color:#126b4e}} pre{{background:#f5f7f6;border:1px solid var(--line);padding:1rem;overflow:auto;max-height:34rem;font-size:.8rem}}
.empty,.muted{{color:var(--muted)}} .file-list{{columns:2;column-gap:2rem;padding-left:1.2rem}} .file-list li{{break-inside:avoid;margin:.22rem 0}}
.gallery{{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:1rem}}
figure{{margin:0;border:1px solid var(--line);padding:.7rem;background:var(--panel)}} figure img{{display:block;width:100%;height:280px;object-fit:contain;background:#fff}}
figcaption{{font-size:.82rem;color:var(--muted);margin-top:.55rem;overflow-wrap:anywhere}} figcaption strong,figcaption span{{display:block}} figcaption strong{{color:var(--ink);font-size:.9rem}}
details{{border:1px solid var(--line);padding:.7rem .9rem;margin:.8rem 0}} summary{{cursor:pointer;font-weight:700}}
@media(max-width:700px){{body{{padding:1rem}}.file-list{{columns:1}}figure img{{height:auto}}.gallery{{grid-template-columns:1fr}}}}
</style></head><body>
<div class="eyebrow">RADAR-PD scientific analysis</div><h1>{html.escape(str(result.get('run_name')))}</h1>
<p class="lede">Candidate phases, lattice-aware pattern matching, and GSAS-II refinement outputs collected into one inspectable NDIP result.</p>
<div class="metrics">{overview_cards}</div>
{convergence_note}
{f'<h2>Stage timing</h2><div class="metrics">{timing_cards}</div>' if timing_cards else ''}
{f'<div class="notice"><strong>Run messages</strong><ul>{messages}</ul></div>' if messages else ''}
<h2>Scientific result</h2>
<p class="muted">{html.escape('Final GSAS-II refinement was not requested or did not produce a ranking, so this table shows the best lattice-aware pattern-scoring hypotheses. Scale coefficients are comparative pattern weights, not quantitative phase fractions.' if hypothesis_stage == 'pattern_scoring' else 'For Rapid mode, pattern ranking narrows hypotheses and final GSAS-II refinement supplies the fit metric and phase fractions. Treat a low-ranked or zero-weight phase as unsupported by that refinement, not as proof of absence.')}</p>
{_hypothesis_table(hypotheses, stage=hypothesis_stage)}
{f'<h3>Final phase summary</h3>{_phase_table(phases_summary)}' if phases_summary else ''}
<h2>Fit and diagnostic plots</h2><p class="muted">Final and accepted fit plots are shown first. Open any plot at full size to inspect residuals and Bragg positions.</p>{_plot_gallery(plots)}
<h2>Continue in GSAS-II</h2><p>Each refinement checkpoint is preserved with provenance. Select a GPX project with the RADAR-PD GPX handoff tool, then open it in the hosted GSAS-II interface for manual inspection or continued refinement.</p>
<table><tr><th>#</th><th>Project</th><th>Stage</th><th>Status</th></tr>{rows}</table>
<h2>Downloads and reproducibility</h2>
<details open><summary>Result tables ({len(tables)})</summary>{_artifact_links(tables)}</details>
<details><summary>Phase CIF files ({len(phases)})</summary>{_artifact_links(phases)}</details>
<details><summary>Diagnostics and logs ({len(diagnostics)})</summary>{_artifact_links(diagnostics)}</details>
<details><summary>Output inventory</summary><table><tr><th>Collection</th><th>Files</th></tr>{collection_rows}</table></details>
<details><summary>Machine-readable pipeline summary</summary><pre>{html.escape(json.dumps(summary, indent=2, default=str))}</pre></details>
</body></html>"""


def collect_outputs(
    run_dir: str | Path,
    output_dir: str | Path,
    *,
    mode: str,
    run_name: str | None = None,
    project_root: str | Path | None = None,
    include_archive: bool = True,
    status: str = "complete",
    errors: list[dict[str, Any]] | None = None,
    phase_catalog_csv: str | Path | None = None,
    component_chemistry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    run_root = Path(run_dir).resolve()
    portal = Path(output_dir).resolve()
    portal.mkdir(parents=True, exist_ok=True)
    if not run_root.exists():
        raise FileNotFoundError(f"RADAR-PD run directory does not exist: {run_root}")

    declared_final = _declared_final_project(run_root) if mode == "full" else None

    published_gpx_sources = [
        path
        for path in _iter_artifacts(run_root)
        if path.suffix.casefold() == ".gpx" and _publish_gpx(path, run_root)
    ]
    if declared_final is not None and declared_final not in published_gpx_sources:
        raise ValueError("The retained final project is not eligible for the handoff collection")
    gpx_phase_ids: set[str] = set()
    for source in published_gpx_sources:
        try:
            gpx_phase_ids.update(_gpx_phase_names(_read_gpx_records(source)))
        except Exception as exc:
            print(f"[WARN] Could not inspect GPX phase names in {source.name}: {exc}")
    catalog = Path(phase_catalog_csv).resolve() if phase_catalog_csv else None
    input_provenance_path = _find_suffix(run_root, "input_provenance.json")
    input_provenance = read_json(input_provenance_path) if input_provenance_path else {}
    acquisition = input_provenance.get('acquisition') if isinstance(input_provenance, dict) else None
    try:
        gpx_phase_labels = _catalog_phase_labels(catalog, gpx_phase_ids)
    except Exception as exc:
        print(f"[WARN] Could not resolve scientific GPX phase names from {catalog}: {exc}")
        gpx_phase_labels = {}

    collection_records = _copy_collections(
        run_root,
        portal,
        gpx_phase_labels=gpx_phase_labels,
        acquisition_metadata=acquisition,
    )
    published_gpx_paths = {
        str(item.get("source_path"))
        for item in collection_records.get("gpx", [])
        if item.get("source_path")
    }
    gpx_index = build_gpx_index(run_root, source_paths=published_gpx_paths)
    gpx_outputs = {item.get("source_path"): item for item in collection_records.get("gpx", [])}
    for project in gpx_index["projects"]:
        source_path = project.get("path")
        project["source_path"] = source_path
        output_record = gpx_outputs.get(source_path)
        if output_record:
            project["collection_path"] = output_record.get("path")
            project["collection_name"] = output_record.get("name")
            project["published_sha256"] = output_record.get("sha256")
            project["published_size_bytes"] = output_record.get("size_bytes")
            if output_record.get('acquisition_handoff') is not None:
                project['acquisition_handoff'] = output_record['acquisition_handoff']
    summary, hypotheses, phases, hypothesis_stage = _summary_sources(run_root, mode)
    lattice, final_rwp, scientific_warnings = [], None, []
    convergence = {}
    component_context = {}
    final_gpx = None
    if mode == "full" and published_gpx_sources:
        try:
            try:
                from .ndip_lattice import extract_lattice, final_project_key, lattice_quality
            except ImportError:
                from ndip_lattice import extract_lattice, final_project_key, lattice_quality
            final_gpx = declared_final or max(published_gpx_sources, key=final_project_key)
            final_records = _read_gpx_records(final_gpx)
            lattice, final_rwp = extract_lattice(final_gpx, final_records,
                source=final_gpx.relative_to(run_root).as_posix(), labels=gpx_phase_labels)
            phases = _native_phase_summaries(phases, lattice,
                source=final_gpx.relative_to(run_root).as_posix())
            scientific_warnings = lattice_quality(lattice)
        except Exception as exc:
            scientific_warnings.append({"code": "lattice_unavailable", "message": f"Could not inspect final lattice parameters: {exc}"})
    if final_gpx is not None:
        composition_labels = dict(gpx_phase_labels)
        try:
            try:
                from .ndip_convergence import native_convergence, convergence_warnings
            except ImportError:
                from ndip_convergence import native_convergence, convergence_warnings
            relative = final_gpx.relative_to(run_root).as_posix()
            project = next(item for item in gpx_index["projects"] if item["source_path"] == relative)
            published = portal / project["collection_path"]
            records = _read_gpx_records(published)
            if (hashlib.sha256(final_gpx.read_bytes()).hexdigest() != project["sha256"]
                    or hashlib.sha256(published.read_bytes()).hexdigest() != project["published_sha256"]):
                raise ValueError("Retained or published GPX changed during result publication")
            convergence = native_convergence(records, source_gpx=relative,
                source_sha256=project["sha256"], published_sha256=project.get("published_sha256"))
            scientific_warnings.extend(convergence_warnings(convergence))
        except Exception as exc:
            scientific_warnings.append({"code": "native_convergence_unavailable",
                "message": f"Could not inspect native convergence for the retained candidate: {exc}"})
        try:
            try:
                from .ndip_phase_models import same_composition_warnings
            except ImportError:
                from ndip_phase_models import same_composition_warnings
            composition_labels = {
                str(row['phase_id']): str(row.get('compound_name') or row['phase_id'])
                + (f" ({row['space_group']})" if row.get('space_group') else '')
                for row in phases if row.get('phase_id')
            }
            composition_labels.update(gpx_phase_labels)
            scientific_warnings.extend(same_composition_warnings(_read_gpx_records(final_gpx), labels=composition_labels))
        except Exception as exc:
            scientific_warnings.append({'code': 'phase_composition_review_unavailable',
                'message': f'Could not compare the fitted phase compositions: {exc}'})
        _attach_recipe_model(gpx_index, portal, final_gpx.relative_to(run_root).as_posix())
        try:
            try:
                from .ndip_phase_models import component_chemistry_context
            except ImportError:
                from ndip_phase_models import component_chemistry_context
            component_context, component_warnings = component_chemistry_context(
                _read_gpx_records(final_gpx), component_chemistry, labels=composition_labels)
            scientific_warnings.extend(component_warnings)
            roles = {row['phase_id']:row['component_role'] for row in component_context.get('phase_roles', [])}
            for row in [*phases, *lattice]:
                if str(row.get('phase_id')) in roles:
                    row['component_role'] = roles[str(row['phase_id'])]
                    row['component_role_basis'] = 'declared analysis chemistry'
        except Exception as exc:
            scientific_warnings.append(dict(code='component_chemistry_unavailable',
                message=f'Could not compare component roles with the declared chemistry: {exc}'))
    atomic_write_json(portal / "gpx_index.json", gpx_index)
    if lattice:
        lattice_path = portal / "tables" / "Final_lattice_parameters.csv"
        lattice_path.parent.mkdir(parents=True, exist_ok=True)
        with lattice_path.open("w", encoding="utf-8", newline="") as handle:
            # Fixed/unavailable cells and covariance-backed cells carry
            # different optional metadata. Preserve their union regardless of
            # which phase was selected first; never discard uncertainty fields.
            fields = list(dict.fromkeys(key for row in lattice for key in row))
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(lattice)
        collection_records["tables"].append(file_record(lattice_path, role="table", root=portal))
    manifest_path = _find_suffix(run_root, "run_manifest.json")
    manifest = read_json(manifest_path) if manifest_path else {}
    reduction = (manifest.get('metrics') or {}).get('blind_main_reduction') or {}
    if reduction.get('attempted'):
        if reduction.get('adopted'):
            message = ('The blind main-phase guess was replaced after an independently checked reduced-model fit: '
                       f"{reduction.get('main_before')} -> {reduction.get('main_after')}. "
                       'This model change requires scientific review; it does not establish phase identity.')
            if reduction.get('cell_refined') is False:
                message += ' The cell trial did not qualify; the retained fit refines scale/background with the cell held fixed.'
        else:
            message = ('The blind main-phase guess vanished in a trial, but the independent reduced-model check '
                       'did not qualify. The earlier checkpoint was retained; review the phase hypothesis.')
        scientific_warnings.append({'code': 'blind_main_hypothesis_review', 'message': message,
                                    'adopted': bool(reduction.get('adopted')),
                                    'retained_stage': reduction.get('retained_stage'),
                                    'cell_refined': reduction.get('cell_refined'),
                                    'reason': reduction.get('reason')})
    if isinstance(input_provenance, dict):
        scientific_warnings.extend(input_provenance.get("warnings") or [])
    handoff_issues = sorted({item['acquisition_handoff']['status']
        for item in collection_records.get('gpx', [])
        if item.get('acquisition_handoff', {}).get('status') not in {None, 'applied', 'recorded_context_only'}})
    if handoff_issues:
        scientific_warnings.append({'code':'acquisition_handoff_review',
            'message':'GPX acquisition metadata requires review: ' + ', '.join(handoff_issues)})
    observables = {}
    if final_gpx is not None and lattice:
        try:
            try:
                from .ndip_observables import observations_from_project
            except ImportError:
                from ndip_observables import observations_from_project
            observables = observations_from_project(final_gpx, lattice, _read_gpx_records(final_gpx),
                mode=mode, input_provenance=input_provenance if isinstance(input_provenance,dict) else {})
            observations_path = portal / "tables" / "Scientific_observables.json"
            atomic_write_json(observations_path, observables)
            collection_records["tables"].append(file_record(observations_path, role="table", root=portal))
        except Exception as exc:
            scientific_warnings.append({"code":"observables_unavailable","message":f"Could not extract scientific observables: {exc}"})
    pattern_observation = {}
    if final_gpx is not None:
        try:
            try:
                from .ndip_pattern_observation import publish_pattern
            except ImportError:
                from ndip_pattern_observation import publish_pattern
            pattern_path = portal / "tables" / "Pattern_observation.json"
            pattern_observation = publish_pattern(final_gpx, _read_gpx_records(final_gpx), pattern_path,
                input_provenance=input_provenance if isinstance(input_provenance, dict) else {}, mode=mode)
            collection_records["tables"].append(file_record(pattern_path, role="table", root=portal))
            signal_quality = pattern_observation.get("signal_quality") or {}
            if signal_quality.get("needs_review"):
                norm = signal_quality.get("total_norm_squared")
                detail = (f" Total squared signal/error ratio: {norm:.4g} over {signal_quality['point_count']} fitted bins."
                          if isinstance(norm, (int, float)) else "")
                scientific_warnings.insert(0, {
                    "code": "signal_unresolved" if signal_quality.get("unresolved") else "signal_quality_unavailable",
                    "message": str(signal_quality.get("message") or "Signal quality needs review.") + detail,
                })
        except Exception as exc:
            scientific_warnings.append({"code": "pattern_observation_unavailable", "message": f"Curve-comparison observation unavailable: {exc}"})
    effective_status = "failed" if status == "failed" else ("complete" if manifest.get("status", status) == "complete" else status)
    root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[1]
    result: dict[str, Any] = {
        "$schema": RESULT_SCHEMA,
        "created_utc": utc_now(),
        "run_name": safe_name(run_name or run_root.name),
        "analysis_mode": mode,
        "status": effective_status,
        "summary": summary,
        "phases": phases,
        "lattice_parameters": lattice,
        "observables": observables,
        "pattern_observation": pattern_observation,
        "acquisition": acquisition or {},
        "runtime": read_json(run_root/'Technical'/'Logs'/'runtime_resources.json') if (run_root/'Technical'/'Logs'/'runtime_resources.json').is_file() else {},
        "final_rwp": final_rwp,
        "native_convergence": convergence,
        "scientific_status": ("needs_review" if lattice else "not_assessed") if effective_status == "failed"
            else "needs_review" if scientific_warnings else "not_assessed" if not lattice else "checks_passed",
        "hypotheses": hypotheses,
        "hypothesis_stage": hypothesis_stage,
        "gpx_projects": gpx_index["projects"],
        "component_chemistry": component_context,
        "provenance": {
            "radar_pd_git_commit": _git_commit(root),
            "container_digest": os.environ.get("RADAR_PD_CONTAINER_DIGEST", "unknown"),
            "database_version": os.environ.get("RADAR_PD_DATABASE_VERSION", "unknown"),
            "source_manifest": manifest,
            "input": input_provenance,
        },
        "artifacts": collection_records,
        "warnings": scientific_warnings,
        "errors": list(errors or []),
    }
    atomic_write_json(portal / "summary.json", result)
    _write_overview(portal / "overview.tsv", result)
    (portal / "report.html").write_text(_render_report(result), encoding="utf-8")
    if include_archive:
        _zip_run(run_root, portal / "results.zip", portal)
    return result


__all__ = ["build_gpx_index", "collect_outputs"]
