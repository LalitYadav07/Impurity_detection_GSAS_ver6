#!/usr/bin/env python3
"""NDIP/Galaxy adapter for the RADAR-PD scientific pipelines.

The adapter owns path materialization and output normalization.  It does not
reimplement candidate search, lattice nudging or GSAS-II refinement.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import traceback
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Iterable

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
for item in (str(PROJECT_ROOT), str(SCRIPT_DIR)):
    if item not in sys.path:
        sys.path.insert(0, item)

from ndip_contracts import (  # noqa: E402
    CONFIG_SCHEMA,
    LIBRARY_SCHEMA,
    atomic_write_json,
    initial_state,
    input_manifest,
    safe_name,
    sha256_file,
    update_state,
    utc_now,
)
from ndip_outputs import collect_outputs  # noqa: E402
from ndip_input_provenance import read_input_provenance  # noqa: E402
from ndip_runtime import runtime_limits, process_usage, usage_delta  # noqa: E402


PLACEHOLDER_DATA = "RADAR_PD_NDIP_WILL_REWRITE_DATA"
PLACEHOLDER_INSTRUMENT = "RADAR_PD_NDIP_WILL_REWRITE_INSTRUMENT"


FULL_RUNTIME_PROFILES: dict[str, dict[str, Any]] = {
    "quick": {
        "max_passes": 1,
        "min_phase_percent": 1.0,
        "top_n_ml": 12,
        "nudge_candidates": 3,
        "cell_length_tolerance_pct": 0.6,
        "cell_angle_tolerance_deg": 1.5,
        "nudge_samples": 800,
        "nudge_representatives": 10,
        "compare_candidates": 1,
        "compare_cycles": 4,
        "rwp_improvement_threshold": 0.12,
        "knee_keep_if_no_knee": 1,
        "knee_keep_at_most": 3,
    },
    "balanced": {
        "max_passes": 2,
        "min_phase_percent": 0.5,
        "top_n_ml": 35,
        "nudge_candidates": 7,
        "cell_length_tolerance_pct": 1.0,
        "cell_angle_tolerance_deg": 3.0,
        "nudge_samples": 5000,
        "nudge_representatives": 50,
        "compare_candidates": 2,
        "compare_cycles": 6,
        "rwp_improvement_threshold": 0.06,
        "knee_keep_if_no_knee": 2,
        "knee_keep_at_most": 5,
    },
    "thorough": {
        "max_passes": 3,
        "min_phase_percent": 0.25,
        "top_n_ml": 75,
        "nudge_candidates": 12,
        "cell_length_tolerance_pct": 2.0,
        "cell_angle_tolerance_deg": 5.0,
        "nudge_samples": 20000,
        "nudge_representatives": 150,
        "compare_candidates": 3,
        "compare_cycles": 8,
        # Thorough search must not stop solely because one accepted impurity
        # produces a small global Rwp change. Later residual passes can still
        # recover scientifically meaningful weak phases.
        "rwp_improvement_threshold": 0.0,
        "knee_keep_if_no_knee": 3,
        "knee_keep_at_most": 8,
    },
}


def _parse_positive_integers(value: str | Iterable[int] | None, *, minimum: int = 1) -> list[int]:
    if value is None:
        return []
    values = value if not isinstance(value, str) else re.split(r"[\s,;]+", value.strip())
    result: list[int] = []
    for item in values:
        if item in (None, ""):
            continue
        number = int(item)
        if number < minimum:
            raise ValueError(f"Expected an integer >= {minimum}, received {item!r}")
        if number not in result:
            result.append(number)
    return result


def _full_runtime_settings(args: argparse.Namespace) -> dict[str, Any]:
    profile = str(args.runtime_profile or "balanced").lower()
    if profile in FULL_RUNTIME_PROFILES:
        return {"profile": profile, **FULL_RUNTIME_PROFILES[profile]}
    if profile != "custom":
        raise ValueError(f"Unknown Full RADAR-PD runtime profile: {profile}")
    settings = {
        "profile": "custom",
        "max_passes": int(args.max_passes),
        "min_phase_percent": float(args.min_phase_percent),
        "top_n_ml": int(args.full_top_n_ml),
        "nudge_candidates": int(args.full_nudge_candidates),
        "cell_length_tolerance_pct": float(args.full_cell_length_tolerance),
        "cell_angle_tolerance_deg": float(args.full_cell_angle_tolerance),
        "nudge_samples": int(args.full_nudge_samples),
        "nudge_representatives": int(args.full_nudge_representatives),
        "compare_candidates": int(args.full_compare_candidates),
        "compare_cycles": int(args.full_compare_cycles),
        "rwp_improvement_threshold": float(args.full_rwp_improvement_threshold),
        "knee_keep_if_no_knee": min(2, int(args.full_nudge_candidates)),
        "knee_keep_at_most": max(2, min(8, int(args.full_nudge_candidates))),
    }
    positive_keys = (
        "max_passes",
        "top_n_ml",
        "nudge_candidates",
        "nudge_samples",
        "nudge_representatives",
        "compare_candidates",
        "compare_cycles",
    )
    if any(int(settings[key]) < 1 for key in positive_keys):
        raise ValueError("Custom Full RADAR-PD search counts must be positive")
    if float(settings["min_phase_percent"]) < 0:
        raise ValueError("Minimum phase fraction cannot be negative")
    if float(settings["cell_length_tolerance_pct"]) <= 0 or float(settings["cell_angle_tolerance_deg"]) <= 0:
        raise ValueError("Custom lattice-search tolerances must be positive")
    return settings


def _load_yaml(path: str | Path) -> dict[str, Any]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError("RADAR-PD configuration must be a YAML mapping")
    return payload


def _write_yaml(path: str | Path, payload: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return target


def _split_elements(value: str | Iterable[str] | None) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, str):
        parts = [str(item) for item in value]
    else:
        parts = re.split(r"[\s,;]+", value.strip())
    result: list[str] = []
    for part in parts:
        token = part.strip()
        if not token:
            continue
        normalized = token[:1].upper() + token[1:].lower()
        if not re.fullmatch(r"[A-Z][a-z]?", normalized):
            raise ValueError(f"Invalid element symbol: {token!r}")
        if normalized not in result:
            result.append(normalized)
    return result


def _instrument_mode_from_instprm(path: str | Path) -> str | None:
    """Infer CW/TOF from a GSAS-II instrument parameter file.

    GSAS-II powder instrument types use ``T`` for time-of-flight (for
    example PNT). Constant-wavelength profiles use types such as PXC or PNC.
    Parameter-name fallbacks cover older profiles that omit the Type line.
    """
    instrument_path = Path(path)
    text = instrument_path.read_text(encoding="utf-8", errors="replace")
    type_tokens = re.findall(r"^\s*Type\s*:\s*([^\s#;]+)", text, flags=re.MULTILINE | re.IGNORECASE)
    type_modes = {"tof" if "T" in token.upper() else "cw" for token in type_tokens if token.strip()}
    if len(type_modes) > 1:
        raise ValueError(f"Conflicting GSAS-II instrument Type entries in {instrument_path.name}")
    if type_modes:
        return next(iter(type_modes))

    has_tof_terms = bool(re.search(r"^\s*(?:dif[ABC]|fltPath|2-theta)\s*:", text, flags=re.MULTILINE | re.IGNORECASE))
    has_cw_terms = bool(re.search(r"^\s*Lam\s*:", text, flags=re.MULTILINE | re.IGNORECASE))
    if has_tof_terms and has_cw_terms:
        raise ValueError(f"Ambiguous CW/TOF parameters in {instrument_path.name}")
    if has_tof_terms:
        return "tof"
    if has_cw_terms:
        return "cw"
    return None


def _resolve_instrument_mode(requested: Any, instrument_path: str | Path) -> tuple[str, str]:
    normalized = str(requested or "auto").strip().lower()
    if normalized not in {"auto", "cw", "tof"}:
        raise ValueError(f"Unsupported instrument mode: {requested!r}")
    detected = _instrument_mode_from_instprm(instrument_path)
    if normalized == "auto":
        if detected is None:
            raise ValueError(
                "Could not infer CW or TOF from the GSAS-II instrument parameter file. "
                "Select Pattern geometry explicitly or provide a profile containing a Type entry."
            )
        return detected, "instrument profile"
    if detected is not None and detected != normalized:
        raise ValueError(
            f"Selected instrument mode {normalized.upper()} conflicts with "
            f"{Path(instrument_path).name}, which is {detected.upper()}."
        )
    return normalized, "user selection"


def _requested_instrument_mode(config: dict[str, Any]) -> str:
    analysis = config.get("analysis")
    if isinstance(analysis, dict) and analysis.get("instrument_mode"):
        return str(analysis["instrument_mode"])
    if config.get("instrument_mode"):
        return str(config["instrument_mode"])
    datasets = config.get("datasets")
    if isinstance(datasets, list) and datasets and isinstance(datasets[0], dict):
        return str(datasets[0].get("mode") or "auto")
    return "auto"


def _parse_regions(values: list[str] | None) -> list[list[float]]:
    regions: list[list[float]] = []
    for value in values or []:
        parts = [part for part in re.split(r"[:,\s]+", str(value).strip()) if part]
        if len(parts) != 2:
            raise ValueError(f"Region must have start and end values: {value!r}")
        start, end = float(parts[0]), float(parts[1])
        if end <= start:
            raise ValueError(f"Region end must be greater than start: {value!r}")
        regions.append([start, end])
    return regions


def _contract_config(args: argparse.Namespace) -> dict[str, Any]:
    mode = "rapid" if args.mode == "rapid" else "full"
    full_settings = _full_runtime_settings(args)
    allowed = _split_elements(args.allowed_elements)
    if not allowed:
        raise ValueError("At least one sample element is required")
    bounded_values = (
        ("background terms", int(args.background_terms), 1, 36),
        ("rapid phases per hypothesis", int(args.phases_per_hypothesis), 1, 5),
        ("rapid stage output limit", int(args.rapid_stage_output_limit), 3, 50),
        ("rapid refinement limit", int(args.gsas_validation_limit), 0, 100),
        ("rapid workers", int(args.rapid_workers), 1, 16),
    )
    for label, value, lower, upper in bounded_values:
        if not lower <= value <= upper:
            raise ValueError(f"{label} must be between {lower} and {upper}")
    if float(args.magnetic_q_max) <= 0:
        raise ValueError("Magnetic precheck Q maximum must be positive")
    limits = None
    if args.limit_start is not None or args.limit_end is not None:
        if args.limit_start is None or args.limit_end is None or args.limit_end <= args.limit_start:
            raise ValueError("Both pattern limits are required and the upper limit must be larger")
        limits = [float(args.limit_start), float(args.limit_end)]
    payload: dict[str, Any] = {
        "$schema": CONFIG_SCHEMA,
        "created_utc": utc_now(),
        "analysis": {
            "mode": mode,
            "radiation": args.radiation,
            "instrument_mode": args.instrument_mode,
        },
        "chemistry": {
            "sample_elements": allowed,
            "environment_elements": _split_elements(args.environment_elements),
        },
        "pattern": {
            "limits": limits,
            "exclude_regions": _parse_regions(args.exclude_region),
            "reference_phase_exclusions": {
                "enabled": bool(args.reference_mask_preset),
                "presets": list(dict.fromkeys(args.reference_mask_preset)),
                "window_mode": "auto",
                "include_cu_kbeta": bool(args.reference_mask_include_kbeta),
            },
        },
        "background": {
            "mode": args.background_mode,
            "type": args.background_type,
            "terms": int(args.background_terms),
        },
        "main_phase": {
            "prenudge": bool(args.main_prenudge),
            "shadow_filter": bool(args.main_shadow_filter),
            "cleanup": {
                "enabled": bool(args.main_cleanup),
                "refine_u_iso": bool(args.refine_uiso),
                "refine_positions": bool(args.refine_positions),
            },
        },
        "magnetic_precheck": {
            "enabled": bool(args.magnetic_precheck),
            "q_max": float(args.magnetic_q_max),
            "denominators": _parse_positive_integers(args.magnetic_denominators, minimum=2) or [2, 3],
        },
        "full": full_settings,
        "rapid": {
            "phases_per_hypothesis": int(args.phases_per_hypothesis),
            "stage_output_limit": int(args.rapid_stage_output_limit),
            "gsas_validation_limit": int(args.gsas_validation_limit),
            "parallel_workers": int(args.rapid_workers),
            "show_family_variants": bool(args.rapid_family_variants),
            "final_polish_enabled": bool(args.rapid_final_polish),
        },
    }
    return payload


def command_configure(args: argparse.Namespace) -> int:
    config = _contract_config(args)
    _write_yaml(args.output, config)
    if args.report:
        atomic_write_json(
            args.report,
            {
                "$schema": CONFIG_SCHEMA,
                "status": "valid",
                "output": str(Path(args.output).resolve()),
                "analysis": config["analysis"],
                "chemistry": config["chemistry"],
            },
        )
    print(f"Wrote RADAR-PD NDIP configuration: {args.output}")
    return 0


def _db_root_for(radiation: str, explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    environment = os.environ.get("RADAR_PD_DB_ROOT", "").strip()
    if environment:
        candidate = Path(environment).resolve()
        # A flat explicit catalog remains supported; an empty parent must not
        # be silently mistaken for a usable radiation-specific database.
        if (candidate / 'catalog_deduplicated.csv').is_file():
            return candidate
        return candidate / f"database_{radiation}"
    return (PROJECT_ROOT / "data" / f"database_{radiation}").resolve()


def _materialize_contract_config(
    contract: dict[str, Any],
    *,
    run_name: str,
    data: Path,
    instrument: Path,
    main_cif: Path | None,
    work_root: Path,
    db_root: Path,
    original_json_override: Path | None = None,
) -> dict[str, Any]:
    from config_builder import build_pipeline_config

    analysis = dict(contract.get("analysis") or {})
    chemistry = dict(contract.get("chemistry") or {})
    pattern = dict(contract.get("pattern") or {})
    background = dict(contract.get("background") or {})
    main_phase = dict(contract.get("main_phase") or {})
    cleanup = dict(main_phase.get("cleanup") or {})
    light_calibration = dict(contract.get("light_calibration") or {})
    tof_profile = dict(contract.get('tof_profile') or {'mode':'fixed','terms':['X']})
    if (set(tof_profile)-{'mode','terms'} or tof_profile.get('mode') not in {'fixed','per_scan'}
            or not isinstance(tof_profile.get('terms'),list)
            or any(t not in {'X','Y','Z'} for t in tof_profile['terms'])
            or len(set(tof_profile['terms'])) != len(tof_profile['terms'])):
        raise ValueError('Invalid explicit TOF profile treatment')
    if tof_profile['mode']=='per_scan' and (not main_cif or not tof_profile['terms']):
        raise ValueError('Per-scan TOF width adjustment requires a supplied main-phase CIF and selected coefficients')
    rapid = dict(contract.get("rapid") or {})
    full = dict(contract.get("full") or {})
    mode = "rapid" if analysis.get("mode") == "rapid" else "full"
    radiation = str(analysis.get("radiation") or "neutron").lower()
    nudge_candidates = int(full.get("nudge_candidates", 7))
    compare_candidates = int(full.get("compare_candidates", 2))
    advanced = {
        "runtime_profile": str(full.get("profile", "custom")),
        "analysis_mode": "rapid_hypothesis" if mode == "rapid" else "full_radar_pd",
        "rapid_hypothesis": {
            "enabled": mode == "rapid",
            "beam_depth": int(rapid.get("phases_per_hypothesis", 3)),
            "beam_width": 40,
            "branch_top": 160,
            "nudge_unique_phases": 0,
            "parallel_nudge": True,
            "stage_output_limit": int(rapid.get("stage_output_limit", 10)),
            "gsas_validation_limit": int(rapid.get("gsas_validation_limit", 10)),
            "gsas_parallel_workers": int(rapid.get("parallel_workers", 4)),
            "show_family_variants": bool(rapid.get("show_family_variants", True)),
            "final_polish_enabled": bool(rapid.get("final_polish_enabled", False)),
            "final_polish_strategy": "adaptive" if bool(rapid.get("final_polish_enabled", False)) else "quick",
            "low_weight_prune_pct": 0.2,
            "low_weight_skip_min_phases": 2,
            "workflow": "64_bin_to_radar_nudge_to_512_bin_to_final_refinement_ranking",
        },
        "hist_filter": {"topN": int(full.get("top_n_ml", 35))},
        "top_candidates": nudge_candidates,
        "joint_top_k": compare_candidates,
        "max_joint_cycles": int(full.get("compare_cycles", 6)),
        "adaptive_compare_enabled": True,
        "adaptive_compare_keep": max(1, min(2, compare_candidates)),
        "adaptive_compare_cycles": 1,
        "rwp_improve_eps": float(full.get("rwp_improvement_threshold", 0.06)),
        "corr_threshold": float(full.get("dedup_threshold", 0.95)),
        "exclude_sg": [int(value) for value in full.get("excluded_space_groups", [1, 2])],
        "knee_filter": {
            "enable_hist": True,
            "enable_nudge": bool(full.get("candidate_pruning", True)),
            "enable_pearson": bool(full.get("candidate_pruning", True)),
            "min_points_hist": int(full.get("knee_min_points_hist", 5)),
            "min_points_nudge": 3,
            "min_points_pearson": 2,
            "min_rel_span": float(full.get("knee_min_relative_span", 0.03)),
            "guard_frac": 0.05,
            "max_keep_if_no_knee": int(full.get("knee_keep_if_no_knee", 2)),
            "min_keep_at_least": 1 if bool(full.get("candidate_pruning", True)) else 0,
            "max_keep_at_most": int(full.get("knee_keep_at_most", 5)),
        },
        "background": {
            "mode": background.get("mode", "auto_fixed_points"),
            "type": background.get("type", "chebyschev-1"),
            "terms": int(background.get("terms", 6)),
        },
        "main_phase_prenudge": {
            "enabled": bool(main_phase.get("prenudge", True)),
            "apply_only_user_main": True,
        },
        "main_phase_shadow": {
            "enabled": bool(main_phase.get("shadow_filter", True)),
            "nudge_filter_enabled": bool(main_phase.get("shadow_filter", True)),
            "refill_attempts": 2,
        },
        "main_phase_cleanup": {
            "enabled": bool(cleanup.get("enabled", False)),
            "apply_only_user_main": True,
            "refine_u_iso": bool(cleanup.get("refine_u_iso", False)),
            "refine_positions": bool(cleanup.get("refine_positions", False)),
        },
        "magnetic_precheck": dict(contract.get("magnetic_precheck") or {"enabled": False}),
        "tof_profile": dict(contract.get("tof_profile") or {"mode": "fixed", "terms": ["X"]}),
        "light_calibration": {
            "enabled": bool(light_calibration.get("enabled", False)),
            "zero_cycles": int(light_calibration.get("zero_cycles", 1)),
            "profile_cycles": int(light_calibration.get("profile_cycles", 2)),
            "accept_rwp_worsen": float(light_calibration.get("accept_rwp_worsen", 0.15)),
            "terms": list(light_calibration.get("terms") or ["Zero", "U", "V", "W"]),
        },
        "stage4": {
            "radiation": radiation,
            "samples": int(full.get("nudge_samples", 5000)),
            "reps": int(full.get("nudge_representatives", 50)),
            "len_tol_pct": float(full.get("cell_length_tolerance_pct", 1.0)),
            "ang_tol_deg": float(full.get("cell_angle_tolerance_deg", 3.0)),
            "score_q_max": float(full.get("score_q_max", 8.0)),
            "pearson_q_max": float(full.get("score_q_max", 8.0)),
            "pearson_defer_export": True,
            "lattice_tiebreak_score_tol": float(full.get("lattice_tiebreak_score_tol", 0.0005)),
            "pearson_cell_refine_min_r": float(full.get("pearson_cell_min_r", 0.50)),
        },
        "final_joint_cell_cycles": max(0, min(50, int(full.get("final_joint_cell_cycles", 12)))),
        "db_source": radiation,
    }
    reference_exclusions = dict(pattern.get("reference_phase_exclusions") or {})
    text = build_pipeline_config(
        run_name=run_name,
        data_file=str(data),
        instprm_file=str(instrument),
        allowed_elements=_split_elements(chemistry.get("sample_elements")),
        main_cif=str(main_cif) if main_cif else None,
        work_root=str(work_root),
        project_root=str(PROJECT_ROOT),
        db_root=str(db_root),
        original_json_override=(
            str(original_json_override) if original_json_override is not None else None
        ),
        min_impurity_percent=float(full.get("min_phase_percent", 0.5)),
        max_passes=int(full.get("max_passes", 2)),
        sample_env_elements=_split_elements(chemistry.get("environment_elements")),
        instrument_mode=str(analysis.get("instrument_mode") or "auto"),
        advanced_params=advanced,
        limits=pattern.get("limits"),
        exclude_regions=pattern.get("exclude_regions") or [],
        reference_phase_exclusions=reference_exclusions,
    )
    return yaml.safe_load(text)


def _materialize_legacy_config(
    config: dict[str, Any],
    *,
    run_name: str,
    data: Path,
    instrument: Path,
    main_cif: Path | None,
    work_root: Path,
    mode: str,
) -> dict[str, Any]:
    from radar_api_server import _rewrite_config_for_job

    job_dir = work_root.parent
    resolved, _ = _rewrite_config_for_job(
        config,
        job_dir=job_dir,
        run_dir=work_root,
        dataset_name=None,
        run_name=run_name,
        data_path=data,
        instprm_path=instrument,
        main_cif_path=main_cif,
        mode=mode,
    )
    resolved.pop("api_job", None)
    return resolved


def _extract_db_pack(archive: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    if archive.is_dir():
        return archive.resolve()
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as handle:
            root = destination.resolve()
            for member in handle.infolist():
                target = (destination / member.filename).resolve()
                if not target.is_relative_to(root):
                    raise ValueError(f"Unsafe path in custom database archive: {member.filename}")
            handle.extractall(destination)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as handle:
            handle.extractall(destination, filter="data")
    else:
        raise ValueError(f"Unsupported custom database archive: {archive}")
    catalog_name = "catalog_deduplicated.csv"
    candidates = [
        catalog.parent
        for catalog in destination.rglob(catalog_name)
        if catalog.is_file()
    ]
    for candidate in sorted(candidates, key=lambda path: len(path.parts)):
        if (
            (candidate / "mp_experimental_stable.csv").is_file()
            and (candidate / "profiles64").is_dir()
        ):
            return candidate.resolve()

    if (destination / "cifs").is_dir() or any(destination.rglob("*.cif")):
        raise ValueError(
            "The selected ZIP contains source CIF files, not a built RADAR-PD "
            "candidate library. Select the 'RADAR-PD portable custom library' "
            "output produced by Build CIF Library."
        )
    raise ValueError(
        "The selected custom-library archive is not a complete portable RADAR-PD "
        "library. It must contain catalog_deduplicated.csv, "
        "mp_experimental_stable.csv, and profiles64/. Select the portable library "
        "output produced by Build CIF Library, not a CIF source ZIP."
    )


def _resolve_db_pack_original_json(
    db_root: Path,
    *,
    builtin_db_root: Path,
    radiation: str,
) -> Path:
    """Resolve structure metadata for a mini or augmented database archive.

    Mini packs carry their own metadata JSON. Augmented packs deliberately keep
    the immutable base structures in the mounted built-in catalog and carry a
    CIF map only for user-added phases.
    """
    local_original = (db_root / "highsymm_metadata.json").resolve()
    if local_original.is_file():
        return local_original

    manifest_path = db_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            "The selected custom library is missing highsymm_metadata.json and "
            "does not declare itself as an augmented library. Rebuild it with "
            "RADAR-PD CIF Library Builder."
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid custom-library manifest: {manifest_path}") from exc

    library_mode = str(
        manifest.get("library_mode") or manifest.get("kind") or ""
    ).strip().lower()
    if library_mode != "augmented":
        raise FileNotFoundError(
            "The selected mini library is incomplete: highsymm_metadata.json "
            "is missing. Rebuild the library before running RADAR-PD."
        )

    pack_radiation = str(
        manifest.get("radiation") or manifest.get("source_type") or ""
    ).strip().lower()
    requested_radiation = str(radiation or "").strip().lower()
    if pack_radiation and pack_radiation != requested_radiation:
        raise ValueError(
            f"The augmented library was built for {pack_radiation}, but this "
            f"analysis uses {requested_radiation}. Build or select a matching library."
        )

    builtin_original = (builtin_db_root / "highsymm_metadata.json").resolve()
    if not builtin_original.is_file():
        raise FileNotFoundError(
            "The augmented library requires the mounted built-in "
            f"{requested_radiation} structure metadata, but it was not found at "
            f"{builtin_original}."
        )
    return builtin_original


def _pipeline_command(config: Path, dataset: str, mode: str) -> list[str]:
    script = "rapid_hypothesis_pipeline.py" if mode == "rapid" else "gsas_complete_pipeline_nomain.py"
    return [sys.executable, str(SCRIPT_DIR / script), "--config", str(config), "--dataset", dataset]


def _stage_from_log(line: str, mode: str) -> tuple[str, str] | None:
    """Map stable pipeline log phrases to portable NDIP stage names."""
    lowered = line.lower()
    if mode == "rapid":
        patterns = (
            (("setup", "load", "input", "background"), "input_preparation", "Preparing signal and inputs"),
            (("coarse", "beam64", "64-bin"), "coarse_search", "Searching coarse hypotheses"),
            (("nudge", "lattice"), "lattice_nudge", "Optimizing candidate cells"),
            (("512", "pattern scoring", "refined shortlist"), "pattern_scoring", "Scoring lattice-aware patterns"),
            (("gsas", "validation", "final refinement"), "final_refinement", "Refining shortlisted hypotheses"),
            (("report", "summary.json"), "report", "Writing normalized results"),
        )
    else:
        patterns = (
            (("stage-0", "stage 0", "main phase"), "main_phase", "Preparing and anchoring the main phase"),
            (("stage-1", "stage 1", "ml"), "candidate_screening", "Screening phase candidates"),
            (("stage-4", "stage 4", "pearson", "nudge"), "lattice_nudge", "Scoring and nudging candidates"),
            (("joint refinement", "polish", "commit"), "refinement", "Refining accepted phases"),
            (("pipeline_summary", "pipeline complete", "final report"), "report", "Writing final results"),
        )
    for needles, stage, message in patterns:
        if any(needle in lowered for needle in needles):
            return stage, message
    return None


def _finalize_successful_stages(state: Mapping[str, Any], mode: str) -> dict[str, Any]:
    """Close every expected stage after the pipeline exits successfully.

    Log parsing is intentionally best-effort and may not observe a unique phrase
    for every transition. A zero pipeline exit code is the authoritative signal
    that all required stages finished, so portable state must not retain stale
    ``running`` labels for Galaxy or NOVA to display.
    """

    stage_names = (
        (
            "input_preparation",
            "coarse_search",
            "lattice_nudge",
            "pattern_scoring",
            "final_refinement",
            "report",
        )
        if mode == "rapid"
        else (
            "main_phase",
            "candidate_screening",
            "lattice_nudge",
            "refinement",
            "report",
        )
    )
    finalized = json.loads(json.dumps(state, default=str))
    stages = finalized.setdefault("stages", {})
    completed_at = utc_now()
    for stage_name in stage_names:
        block = stages.setdefault(stage_name, {})
        block["status"] = "complete"
        block.setdefault("message", "Stage completed")
        block["updated_utc"] = completed_at
    finalized["updated_utc"] = completed_at
    return finalized


def _read_pipeline_diagnostic(path: Path) -> dict[str, str] | None:
    """Accept only the bounded, typed failure emitted by this pipeline run."""
    try:
        if not path.is_file() or path.stat().st_size > 16384:
            return None
        document = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, UnicodeError):
        return None
    stages = {'main_phase_cif_import': 'main_phase', 'lattice_worker_pool_stopped': 'lattice_nudge'}
    if not isinstance(document, dict) or document.get('schema') != 'radar-pd-pipeline-diagnostic/v1':
        return None
    code = document.get('code');stage = document.get('stage')
    message = document.get('message');action = document.get('action')
    if not isinstance(code, str) or stages.get(code) != stage or not all(isinstance(v, str) and 0 < len(v) <= 1500 for v in (message, action)):
        return None
    return {'code': code, 'stage': stage, 'message': message + ' ' + action}


def command_analyze(args: argparse.Namespace) -> int:
    adapter_started = time.monotonic()
    usage_before = process_usage()
    data = Path(args.data).resolve()
    main_cif = Path(args.main_cif).resolve() if args.main_cif else None
    if not data.is_file():
        raise FileNotFoundError(f"Missing diffraction data: {data}")
    input_provenance = read_input_provenance(data)
    if main_cif and not main_cif.is_file():
        raise FileNotFoundError(f"Missing main-phase CIF: {main_cif}")

    run_name = safe_name(args.run_name or Path(args.data).stem)
    work = Path(args.work_dir).resolve()
    run_dir = work / "run"
    input_dir = work / "inputs"
    portal = Path(args.output_dir).resolve()
    for directory in (run_dir, input_dir, portal):
        directory.mkdir(parents=True, exist_ok=True)

    copied_data = input_dir / data.name
    shutil.copy2(data, copied_data)
    if args.instrument:
        instrument = Path(args.instrument).resolve()
        if not instrument.is_file():
            raise FileNotFoundError(f"Missing instrument profile: {instrument}")
        copied_instrument = input_dir / instrument.name
        shutil.copy2(instrument, copied_instrument)
    elif args.instrument_preset:
        from instprm_presets import write_builtin_instprm_file
        copied_instrument = write_builtin_instprm_file(args.instrument_preset, input_dir / "generated_CuKa_lab.instprm")
    else:
        raise ValueError("Supply --instrument or select --instrument-preset")
    copied_main = None
    if main_cif:
        copied_main = input_dir / main_cif.name
        shutil.copy2(main_cif, copied_main)

    raw_config = _load_yaml(args.config)
    review_path = getattr(args, 'library_review_activation', None)
    if review_path:
        explicit_review = json.loads(Path(review_path).read_text(encoding='utf-8'))
        from cif_occupancy import canonical_activation
        explicit_review = canonical_activation(explicit_review)
        if raw_config.get('library_review') and canonical_activation(raw_config['library_review']) != explicit_review:
            raise ValueError('Configuration and explicit library review activation disagree')
        raw_config['library_review'] = explicit_review
    instrument_mode, mode_source = _resolve_instrument_mode(
        _requested_instrument_mode(raw_config),
        copied_instrument,
    )
    if raw_config.get("$schema") == CONFIG_SCHEMA:
        contract_analysis = dict(raw_config.get("analysis") or {})
        contract_analysis["instrument_mode"] = instrument_mode
        raw_config["analysis"] = contract_analysis
    print(f"[INFO] Instrument mode: {instrument_mode.upper()} ({mode_source}: {copied_instrument.name})")
    contract_mode = str((raw_config.get("analysis") or {}).get("mode") or "full")
    mode = args.mode if args.mode != "auto" else ("rapid" if contract_mode == "rapid" else "full")
    input_doc = input_manifest(
        run_name=run_name,
        mode=mode,
        data=copied_data,
        instrument=copied_instrument,
        main_cif=copied_main,
        source=args.input_source,
    )
    atomic_write_json(portal / "input_manifest.json", input_doc)
    state = initial_state(run_name=run_name, mode=mode, input_doc=input_doc)
    state_path = portal / "state.json"
    atomic_write_json(state_path, state)

    radiation = str((raw_config.get("analysis") or {}).get("radiation") or args.radiation or "neutron").lower()
    builtin_db_root = _db_root_for(radiation, args.db_root)
    if not args.db_pack and not args.dry_run:
        from ndip_catalog_bundle import BuiltinCatalogUnavailable, require_runtime_catalog
        try:
            require_runtime_catalog(builtin_db_root, radiation)
        except BuiltinCatalogUnavailable as exc:
            atomic_write_json(portal / 'diagnostics' / 'catalog-readiness.json', exc.catalog_diagnostic)
            (portal / 'console.log').write_text(json.dumps(exc.catalog_diagnostic, indent=2) + '\n')
            raise
    db_root = builtin_db_root
    original_json_override = None
    if args.db_pack:
        db_root = _extract_db_pack(Path(args.db_pack).resolve(), work / "custom_database")
        original_json_override = _resolve_db_pack_original_json(
            db_root,
            builtin_db_root=builtin_db_root,
            radiation=radiation,
        )
        if original_json_override.parent != db_root:
            print(
                "[DB] augmented library base metadata: "
                f"{original_json_override}"
            )
        from cif_occupancy import activate_archive
        occupancy_activation=activate_archive(args.db_pack,db_root,work,raw_config.get('library_review'))
        if occupancy_activation:
            input_doc['library_review']=occupancy_activation
            input_provenance['library_review']=occupancy_activation
            input_provenance.setdefault('warnings',[]).append({'code':'cif_occupancy_review',
                'message':occupancy_activation['warning'],'policy_set_sha256':occupancy_activation['policy_set_sha256']})
            atomic_write_json(portal/'input_manifest.json',input_doc)
            print('[WARN] '+occupancy_activation['warning'])
    elif raw_config.get('library_review'):
        raise ValueError('A library review cannot be activated without its selected archive')
    else:
        from cif_occupancy import AUTH_ENV
        os.environ.pop(AUTH_ENV,None)

    if raw_config.get("$schema") == CONFIG_SCHEMA:
        resolved = _materialize_contract_config(
            raw_config,
            run_name=run_name,
            data=copied_data,
            instrument=copied_instrument,
            main_cif=copied_main,
            work_root=run_dir,
            db_root=db_root,
            original_json_override=original_json_override,
        )
    else:
        resolved = _materialize_legacy_config(
            raw_config,
            run_name=run_name,
            data=copied_data,
            instrument=copied_instrument,
            main_cif=copied_main,
            work_root=run_dir,
            mode=mode,
        )
    if args.db_pack and radiation == 'neutron':
        from library_fingerprint_guard import validate_custom_neutron_library
        fingerprint_check = validate_custom_neutron_library(
            db_root, resolved, original_json=original_json_override,
            pipeline_mode=mode, config_directory=work)
        input_doc['custom_isotope_fingerprint_validation'] = fingerprint_check
        atomic_write_json(portal / 'input_manifest.json', input_doc)
    resolved["instrument_mode"] = instrument_mode
    for dataset in resolved.get("datasets") or []:
        if isinstance(dataset, dict):
            dataset["mode"] = instrument_mode
    resolved["ndip_job"] = {
        "schema": "radar-pd-state/v1",
        "created_utc": utc_now(),
        "input_source": args.input_source,
        "ephemeral_work_dir": str(work),
    }
    resolved_path = work / "resolved_config.yaml"
    _write_yaml(resolved_path, resolved)
    shutil.copy2(resolved_path, portal / "resolved_config.yaml")

    state = update_state(state, status="running", stage="analysis", stage_status="running", message="RADAR-PD pipeline started")
    atomic_write_json(state_path, state)
    command = _pipeline_command(resolved_path, run_name, mode)
    log_path = portal / "console.log"
    return_code = 0
    if args.dry_run:
        (portal / "command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
        state = update_state(state, status="complete", stage="analysis", stage_status="skipped", message="Dry run completed")
        atomic_write_json(state_path, state)
        print("Dry run command:", " ".join(command))
        return 0

    preparation_seconds = time.monotonic()-adapter_started
    runtime = dict(schema='radar-pd-runtime/v1', started_utc=utc_now(), limits=runtime_limits(),
                   timing_seconds={'adapter_preparation':preparation_seconds})
    print('[NDIP RUNTIME] '+json.dumps(runtime), flush=True)
    pipeline_started = time.monotonic()
    env = os.environ.copy()
    env['RADAR_PD_EXECUTION_CONTEXT'] = 'galaxy'
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[name] = '1'
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(SCRIPT_DIR), env.get("PYTHONPATH", "")]))
    diagnostic_path = work / ('pipeline-failure-' + uuid.uuid4().hex + '.json')
    env['RADAR_PD_FAILURE_DIAGNOSTIC'] = str(diagnostic_path)
    current_stage = "analysis"
    try:
        with log_path.open("w", encoding="utf-8", errors="replace") as log_handle:
            process = subprocess.Popen(
                command,
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log_handle.write(line)
                log_handle.flush()
                stage_update = _stage_from_log(line, mode)
                if stage_update and stage_update[0] != current_stage:
                    current_stage = stage_update[0]
                    state = update_state(
                        state,
                        status="running",
                        stage=current_stage,
                        stage_status="running",
                        message=stage_update[1],
                    )
                    atomic_write_json(state_path, state)
            return_code = process.wait()
    except Exception as exc:
        return_code = 1
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(traceback.format_exc())
        state = update_state(state, status="failed", stage="analysis", stage_status="failed", error=str(exc))
        atomic_write_json(state_path, state)

    runtime['timing_seconds']['scientific_subprocess'] = time.monotonic()-pipeline_started
    runtime['usage'] = usage_delta(usage_before)
    runtime['limits'] = runtime_limits()
    pipeline_run_dir = run_dir
    nested = run_dir / run_name
    if nested.exists() and any(nested.iterdir()):
        pipeline_run_dir = nested
    if input_provenance:
        atomic_write_json(pipeline_run_dir / "input_provenance.json", input_provenance)
    if return_code:
        diagnostic = _read_pipeline_diagnostic(diagnostic_path)
        if diagnostic:
            state = update_state(state, status='failed', stage=diagnostic['stage'],
                                 stage_status='failed', message=diagnostic['message'],
                                 error=diagnostic['message'])
            state['errors'][-1]['code'] = diagnostic['code']
        else:
            state = update_state(state, status='failed', stage='analysis', stage_status='failed',
                                 error=f'Pipeline exited with code {return_code}. Inspect the Galaxy job log for details.')
    errors = list(state.get("errors") or [])
    atomic_write_json(pipeline_run_dir/'Technical'/'Logs'/'runtime_resources.json', runtime)
    collection_started = time.monotonic()
    try:
        from .ndip_phase_models import resolved_component_chemistry
    except ImportError:
        from ndip_phase_models import resolved_component_chemistry
    collect_outputs(
        pipeline_run_dir,
        portal,
        mode=mode,
        run_name=run_name,
        project_root=PROJECT_ROOT,
        include_archive=not args.no_archive,
        status="failed" if return_code else "complete",
        errors=errors,
        phase_catalog_csv=db_root / "catalog_deduplicated.csv",
        component_chemistry=resolved_component_chemistry(resolved),
    )
    runtime['timing_seconds']['output_collection'] = time.monotonic()-collection_started
    runtime['timing_seconds']['adapter_total'] = time.monotonic()-adapter_started
    runtime['usage'] = usage_delta(usage_before)
    print('[NDIP RUNTIME FINAL] '+json.dumps(runtime), flush=True)
    final_status = "failed" if return_code else "complete"
    if not return_code:
        state = _finalize_successful_stages(state, mode)
    state = update_state(
        state,
        status=final_status,
        stage="analysis",
        stage_status=final_status,
        message="RADAR-PD pipeline finished" if not return_code else "RADAR-PD pipeline failed",
        artifacts={"portal": str(portal)},
    )
    atomic_write_json(state_path, state)
    return return_code


def _decode_h5_value(value: Any) -> str:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list) and value:
        value = value[0]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _event_metadata(event_file: Path) -> dict[str, str]:
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("h5py is required to read NeXus metadata") from exc
    mapping = {
        "run": ("/entry/run_number", "/entry/run_number/value"),
        "instrument": ("/entry/instrument/name", "/entry/instrument/name/value"),
        "ipts": ("/entry/experiment_identifier", "/entry/experiment_identifier/value"),
    }
    result: dict[str, str] = {}
    with h5py.File(event_file, "r") as handle:
        for key, candidates in mapping.items():
            for candidate in candidates:
                if candidate in handle:
                    result[key] = _decode_h5_value(handle[candidate][()]).strip()
                    break
    return result


def _safe_facility_component(value: str, label: str) -> str:
    normalized = str(value or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", normalized):
        raise ValueError(f"Invalid {label}: {value!r}")
    return normalized


def _select_match(root: Path, patterns: list[str], replacements: dict[str, str], label: str) -> Path:
    matches: list[Path] = []
    for pattern in patterns:
        expanded = pattern.format(**replacements)
        matches.extend(path for path in root.glob(expanded) if path.is_file())
    unique = sorted({path.resolve() for path in matches}, key=lambda item: item.stat().st_mtime, reverse=True)
    if not unique:
        raise FileNotFoundError(f"No {label} matched under {root}")
    if len(unique) > 1:
        preview = ", ".join(str(path) for path in unique[:8])
        raise RuntimeError(f"Multiple {label} files matched; narrow the run/bank pattern: {preview}")
    return unique[0]


def command_resolve_ipts(args: argparse.Namespace) -> int:
    metadata = _event_metadata(Path(args.event_file).resolve()) if args.event_file else {}
    instrument = _safe_facility_component(args.instrument or metadata.get("instrument", ""), "instrument").upper()
    ipts_raw = args.ipts or metadata.get("ipts", "")
    ipts_match = re.search(r"IPTS[-_ ]?(\d+)", str(ipts_raw), re.IGNORECASE)
    ipts = f"IPTS-{ipts_match.group(1)}" if ipts_match else _safe_facility_component(str(ipts_raw), "IPTS")
    run = _safe_facility_component(args.run or metadata.get("run", ""), "run")
    bank = _safe_facility_component(args.bank, "bank") if args.bank else ""
    root = Path(args.facility_root).resolve() / instrument / ipts
    if not root.is_dir():
        raise FileNotFoundError(f"IPTS directory is not mounted or does not exist: {root}")
    replacements = {"instrument": instrument, "ipts": ipts, "run": run, "bank": bank}
    pattern = _select_match(root, args.pattern_glob, replacements, "reduced powder pattern")
    instrument_file = _select_match(root, args.instrument_glob, replacements, "instrument profile")
    shutil.copy2(pattern, args.pattern_output)
    shutil.copy2(instrument_file, args.instrument_output)
    result = {
        "$schema": "radar-pd-input/v1",
        "source": "ipts",
        "instrument": instrument,
        "ipts": ipts,
        "run": run,
        "bank": bank or None,
        "facility_root": str(Path(args.facility_root).resolve()),
        "resolved_pattern": str(pattern),
        "resolved_instrument": str(instrument_file),
    }
    atomic_write_json(args.metadata_output, result)
    print(json.dumps(result, indent=2))
    return 0


def _archive_directory(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as handle:
        for path in sorted(source.rglob("*")):
            if path.is_file():
                handle.write(path, arcname=(Path(source.name) / path.relative_to(source)).as_posix())


def command_build_library(args: argparse.Namespace) -> int:
    from db_pack_builder import build_augmented_db_pack, build_mini_db_pack

    cif_paths = [Path(path).resolve() for path in args.cif]
    if args.cif_dir:
        # Match the wrapper's case-insensitive CIF intake without renaming
        # sources or silently dropping uppercase extensions on Linux.
        cif_paths.extend(sorted(path for path in Path(args.cif_dir).resolve().iterdir()
                                if path.suffix.lower() == ".cif"))
    if not cif_paths:
        raise ValueError("At least one CIF file is required")
    output_root = Path(args.output_root).resolve()
    if args.library_mode == "augmented":
        if not args.base_db_root:
            raise ValueError("Augmented libraries require --base-db-root")
        from ndip_catalog_bundle import require_runtime_catalog
        require_runtime_catalog(Path(args.base_db_root).resolve(), args.radiation)
        result = build_augmented_db_pack(
            cif_paths,
            output_root,
            source_type=args.radiation,
            base_db_root=Path(args.base_db_root).resolve(),
            overwrite=args.overwrite,
            reviewed_occupancy_excess=getattr(args,'reviewed_occupancy_excess',0.0),
            occupancy_review_note=getattr(args,'occupancy_review_note',''),
        )
    else:
        result = build_mini_db_pack(
            cif_paths,
            output_root,
            source_type=args.radiation,
            reference_db_root=Path(args.base_db_root).resolve() if args.base_db_root else None,
            overwrite=args.overwrite,
            reviewed_occupancy_excess=getattr(args,'reviewed_occupancy_excess',0.0),
            occupancy_review_note=getattr(args,'occupancy_review_note',''),
        )
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    manifest["$schema"] = LIBRARY_SCHEMA
    portable_db: dict[str, str] = {}
    for key, value in result.db_config.items():
        try:
            relative = Path(value).resolve().relative_to(result.pack_root.resolve()).as_posix()
        except ValueError:
            relative = Path(value).name
        portable_db[key] = relative
    manifest.update(
        {
            "library_mode": args.library_mode,
            "radiation": args.radiation,
            "phase_count": len(result.phase_ids),
            "archive_root": result.pack_root.name,
            "phase_ids": list(result.phase_ids),
            "failures": list(result.failures),
            "database_config": portable_db,
        }
    )
    atomic_write_json(args.manifest_output, manifest)
    atomic_write_json(result.manifest_path, manifest)
    if args.archive:
        _archive_directory(result.pack_root, Path(args.archive).resolve())
        import hashlib
        manifest['archive_sha256']=sha256_file(args.archive)
        atomic_write_json(args.manifest_output,manifest)
    print(f"Built {args.library_mode} library with {len(result.phase_ids)} phase(s)")
    return 0


def _summary_metrics(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    summary = payload.get("summary") or {}
    live = summary.get("live_run") or {}
    timings = live.get("timings") or {}
    return {
        "run_name": payload.get("run_name", path.stem),
        "analysis_mode": payload.get("analysis_mode", "unknown"),
        "status": payload.get("status", "unknown"),
        "best_rwp": (payload.get("provenance") or {}).get("source_manifest", {}).get("metrics", {}).get("best_rwp"),
        "total_seconds": timings.get("total_seconds"),
        "phase_count": len(payload.get("phases") or []),
        "hypothesis_count": len(payload.get("hypotheses") or []),
        "gpx_count": len(payload.get("gpx_projects") or []),
        "source": str(path),
    }


def command_compare(args: argparse.Namespace) -> int:
    paths = [Path(path).resolve() for path in args.summary]
    if args.summary_dir:
        paths.extend(sorted(Path(args.summary_dir).resolve().glob("*.json")))
    rows = [_summary_metrics(path) for path in paths]
    if not rows:
        raise ValueError("No RADAR-PD result summaries were supplied")
    fields = list(rows[0])
    with Path(args.csv_output).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    table_rows = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(row.get(field, '')))}</td>" for field in fields) + "</tr>"
        for row in rows
    )
    headers = "".join(f"<th>{html.escape(field.replace('_', ' ').title())}</th>" for field in fields)
    Path(args.html_output).write_text(
        f"<!doctype html><html><head><meta charset='utf-8'><title>RADAR-PD series</title>"
        "<style>body{font-family:Arial;margin:2rem}table{border-collapse:collapse;width:100%}"
        "th,td{border:1px solid #ccd8d1;padding:.5rem}th{background:#e9f3ee}</style></head>"
        f"<body><h1>RADAR-PD series comparison</h1><table><tr>{headers}</tr>{table_rows}</table></body></html>",
        encoding="utf-8",
    )
    return 0


def command_collect(args: argparse.Namespace) -> int:
    collect_outputs(
        args.run_dir,
        args.output_dir,
        mode=args.mode,
        run_name=args.run_name,
        project_root=PROJECT_ROOT,
        include_archive=not args.no_archive,
        status=args.status,
    )
    return 0


def _add_config_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mode", choices=("rapid", "full"), default="rapid")
    parser.add_argument("--radiation", choices=("neutron", "xray"), default="neutron")
    parser.add_argument("--instrument-mode", choices=("auto", "cw", "tof"), default="auto")
    parser.add_argument("--allowed-elements", required=True)
    parser.add_argument("--environment-elements", default="")
    parser.add_argument("--limit-start", type=float)
    parser.add_argument("--limit-end", type=float)
    parser.add_argument("--exclude-region", action="append", default=[])
    parser.add_argument(
        "--reference-mask-preset",
        action="append",
        choices=("Al_fcc", "Cu_fcc", "V_bcc"),
        default=[],
    )
    parser.add_argument("--reference-mask-include-kbeta", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--background-mode", default="auto_fixed_points")
    parser.add_argument("--background-type", default="chebyschev-1")
    parser.add_argument("--background-terms", type=int, default=6)
    parser.add_argument("--max-passes", type=int, default=3)
    parser.add_argument("--min-phase-percent", type=float, default=0.5)
    parser.add_argument("--runtime-profile", choices=("quick", "balanced", "thorough", "custom"), default="balanced")
    parser.add_argument("--full-top-n-ml", type=int, default=35)
    parser.add_argument("--full-nudge-candidates", type=int, default=7)
    parser.add_argument("--full-cell-length-tolerance", type=float, default=1.0)
    parser.add_argument("--full-cell-angle-tolerance", type=float, default=3.0)
    parser.add_argument("--full-nudge-samples", type=int, default=5000)
    parser.add_argument("--full-nudge-representatives", type=int, default=50)
    parser.add_argument("--full-compare-candidates", type=int, default=2)
    parser.add_argument("--full-compare-cycles", type=int, default=6)
    parser.add_argument("--full-rwp-improvement-threshold", type=float, default=0.06)
    parser.add_argument("--phases-per-hypothesis", type=int, default=3)
    parser.add_argument("--rapid-stage-output-limit", type=int, default=10)
    parser.add_argument("--gsas-validation-limit", type=int, default=10)
    parser.add_argument("--rapid-workers", type=int, default=4)
    parser.add_argument("--rapid-family-variants", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--rapid-final-polish", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--magnetic-precheck", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--magnetic-q-max", type=float, default=6.0)
    parser.add_argument("--magnetic-denominators", default="2,3")
    parser.add_argument("--main-prenudge", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--main-shadow-filter", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--main-cleanup", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--refine-uiso", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--refine-positions", action=argparse.BooleanOptionalAction, default=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    configure = sub.add_parser("configure", help="Create a reusable path-independent NDIP config")
    _add_config_options(configure)
    configure.add_argument("--output", required=True)
    configure.add_argument("--report")
    configure.set_defaults(handler=command_configure)

    analyze = sub.add_parser("analyze", help="Run RADAR-PD and normalize outputs for Galaxy")
    analyze.add_argument("--config", required=True)
    analyze.add_argument("--data", required=True)
    analyze.add_argument("--instrument")
    analyze.add_argument("--instrument-preset", choices=("xray_lab_cuka",))
    analyze.add_argument("--main-cif")
    analyze.add_argument("--db-root")
    analyze.add_argument("--db-pack")
    analyze.add_argument("--library-review-activation", help="Explicit archive/policy-bound review JSON; never inferred from the archive")
    analyze.add_argument("--mode", choices=("auto", "rapid", "full"), default="auto")
    analyze.add_argument("--radiation", choices=("neutron", "xray"), default="neutron")
    analyze.add_argument("--run-name")
    analyze.add_argument("--input-source", choices=("history", "ipts", "collection", "previous_run", "api"), default="history")
    analyze.add_argument("--work-dir", required=True)
    analyze.add_argument("--output-dir", required=True)
    analyze.add_argument("--dry-run", action="store_true")
    analyze.add_argument("--no-archive", action="store_true")
    analyze.set_defaults(handler=command_analyze)

    resolve = sub.add_parser("resolve-ipts", help="Resolve a reduced powder input from IPTS metadata")
    resolve.add_argument("--event-file")
    resolve.add_argument("--instrument")
    resolve.add_argument("--ipts")
    resolve.add_argument("--run")
    resolve.add_argument("--bank")
    resolve.add_argument("--facility-root", default="/SNS")
    resolve.add_argument("--pattern-glob", action="append", default=["shared/**/*{run}*{bank}*.gsa", "shared/**/*{run}*{bank}*.xye", "shared/**/*{run}*{bank}*.dat"])
    resolve.add_argument("--instrument-glob", action="append", default=["shared/**/*{run}*{bank}*.instprm", "shared/**/*{instrument}*.instprm"])
    resolve.add_argument("--pattern-output", required=True)
    resolve.add_argument("--instrument-output", required=True)
    resolve.add_argument("--metadata-output", required=True)
    resolve.set_defaults(handler=command_resolve_ipts)

    library = sub.add_parser("build-library", help="Build a custom RADAR-PD CIF library")
    library.add_argument("--cif", action="append", default=[])
    library.add_argument("--cif-dir")
    library.add_argument("--library-mode", choices=("mini", "augmented"), default="mini")
    library.add_argument("--radiation", choices=("neutron", "xray"), default="neutron")
    library.add_argument("--base-db-root")
    library.add_argument("--output-root", required=True)
    library.add_argument("--manifest-output", required=True)
    library.add_argument("--archive")
    library.add_argument("--overwrite", action="store_true")
    library.add_argument('--reviewed-occupancy-excess',type=float,default=0.0)
    library.add_argument('--occupancy-review-note',default='')
    library.set_defaults(handler=command_build_library)

    compare = sub.add_parser("compare-series", help="Compare a collection of normalized RADAR-PD results")
    compare.add_argument("--summary", action="append", default=[])
    compare.add_argument("--summary-dir")
    compare.add_argument("--csv-output", required=True)
    compare.add_argument("--html-output", required=True)
    compare.set_defaults(handler=command_compare)

    collect = sub.add_parser("collect", help="Normalize an existing RADAR-PD run folder")
    collect.add_argument("--run-dir", required=True)
    collect.add_argument("--output-dir", required=True)
    collect.add_argument("--mode", choices=("rapid", "full"), required=True)
    collect.add_argument("--run-name")
    collect.add_argument("--status", choices=("complete", "partial", "failed"), default="complete")
    collect.add_argument("--no-archive", action="store_true")
    collect.set_defaults(handler=command_collect)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except Exception as exc:
        print(f"[NDIP ERROR] {exc}", file=sys.stderr)
        from ndip_catalog_bundle import BuiltinCatalogUnavailable
        if not isinstance(exc, BuiltinCatalogUnavailable):
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
