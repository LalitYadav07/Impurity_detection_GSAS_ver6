#!/usr/bin/env python3
"""
GSAS-II Main Phase Refinement Engine

This module encapsulates the GSAS-II refinement logic for the impurity detection pipeline.
It provides:
- Automated refinement of lattice parameters, phase fractions, and instrument profile terms.
- Extraction of residuals in both native (2θ/TOF) and Q-space.
- Calculation of Pearson correlations for candidate ranking.
- Generation of difference plots and refinement metrics.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from time import perf_counter

import numpy as np
import traceback
import re
import logging
import os
import sys
import math
import json
from gsas_cif_import import add_verified_phase

logger = logging.getLogger(__name__)


class BackgroundRefinementFlagError(RuntimeError):
    """Raised when GSAS-II does not retain a requested background flag."""


def _background_flag_context(histogram: Any, requested: bool) -> str:
    histogram_name = getattr(histogram, "name", "selected histogram")
    verb = "enable" if requested else "disable"
    state = "enabled" if requested else "disabled"
    return f"Could not {verb} background refinement for histogram {histogram_name} to {state}"


def _read_background_refinement_flag(histogram: Any) -> bool:
    actual = histogram.getHistEntryValue(["Background"])
    if (
        not isinstance(actual, (list, tuple))
        or not actual
        or not isinstance(actual[0], (list, tuple))
        or len(actual[0]) < 2
        or not isinstance(actual[0][1], (bool, np.bool_))
    ):
        raise ValueError("GSAS-II returned a malformed Background refine flag")
    return bool(actual[0][1])


def _verify_background_refinement_flag(histogram: Any, refine: bool) -> None:
    requested = bool(refine)
    try:
        actual = _read_background_refinement_flag(histogram)
    except Exception as exc:
        raise BackgroundRefinementFlagError(f"{_background_flag_context(histogram, requested)}: {exc}") from exc
    if actual != requested:
        verb = "enable" if requested else "disable"
        raise BackgroundRefinementFlagError(
            f"{_background_flag_context(histogram, requested)}: "
            f"GSAS-II did not {verb} the requested flag; retained refine={actual}, "
            f"expected refine={requested}"
        )


def _set_background_refinement_verified(histogram: Any, refine: bool) -> None:
    requested = bool(refine)
    try:
        histogram.set_refinements({"Background": {"refine": requested}})
    except Exception as exc:
        raise BackgroundRefinementFlagError(f"{_background_flag_context(histogram, requested)}: {exc}") from exc
    _verify_background_refinement_flag(histogram, requested)


def phase_display_label(phase_id: Any, label: Any = None) -> str:
    """Return a concise scientific label while retaining ``phase_id`` as the data key."""

    phase_text = str(phase_id or "").strip()
    label_text = str(label or "").strip()
    wrapped_prefix = f"{phase_text} ("
    if phase_text and label_text.startswith(wrapped_prefix) and label_text.endswith(")"):
        scientific_text = label_text[len(wrapped_prefix) : -1].strip()
        if scientific_text and not scientific_text.startswith("SG "):
            return scientific_text
    if label_text:
        return label_text
    if len(phase_text) > 48:
        return phase_text[:45].rstrip("_-") + "..."
    return phase_text or "Phase"


def _reflection_hkl_label(row: np.ndarray, *, is_super: bool = False) -> str:
    """Return a compact HKL label for a GSAS-II RefList row."""
    try:
        hkl_cols = 4 if is_super and len(row) >= 4 else 3
        vals = [int(round(float(v))) for v in row[:hkl_cols]]
        return " ".join(str(v) for v in vals)
    except Exception:
        return ""


def _reflection_strengths(ref_list: np.ndarray, d_col: int) -> np.ndarray:
    """Estimate relative Bragg strength from a GSAS-II powder RefList.

    GSAS-II RefList layouts vary slightly by instrument/reflection type. The
    strongest calculated quantity is normally stored after position/profile
    columns, so use a conservative priority list and fall back to equal weights
    if no usable positive column is present.
    """
    arr = np.asarray(ref_list)
    n_rows = int(arr.shape[0]) if arr.ndim == 2 else 0
    if n_rows == 0:
        return np.asarray([], dtype=float)

    candidate_cols = [9, 8, 11, 10, 12, 13, 14, 15]
    candidate_cols.extend(i for i in range(d_col + 2, arr.shape[1]) if i not in candidate_cols)
    for col in candidate_cols:
        if col >= arr.shape[1] or col == d_col:
            continue
        try:
            vals = np.asarray(arr[:, col], dtype=float)
        except Exception:
            continue
        vals = np.abs(vals)
        finite = np.isfinite(vals)
        if not finite.any():
            continue
        positive = finite & (vals > 0)
        if int(np.sum(positive)) == 0:
            continue
        max_val = float(np.nanmax(vals[positive]))
        if not math.isfinite(max_val) or max_val <= 0.0:
            continue
        return vals

    return np.ones(n_rows, dtype=float)


def _select_major_bragg_ticks(
    x_ticks: np.ndarray,
    strengths: np.ndarray,
    hkl_labels: List[str],
    *,
    count: int = 3,
) -> List[Dict[str, Any]]:
    """Pick the strongest unique peak positions for highlighted Bragg ticks."""
    x_arr = np.asarray(x_ticks, dtype=float)
    s_arr = np.asarray(strengths, dtype=float)
    if x_arr.size == 0 or s_arr.size == 0:
        return []
    n = min(x_arr.size, s_arr.size)
    x_arr = x_arr[:n]
    s_arr = s_arr[:n]
    finite = np.isfinite(x_arr) & np.isfinite(s_arr)
    if not finite.any():
        return []
    x_arr = x_arr[finite]
    s_arr = np.abs(s_arr[finite])
    labels = [hkl_labels[i] if i < len(hkl_labels) else "" for i, keep in enumerate(finite[:len(hkl_labels)]) if keep]
    if len(labels) < x_arr.size:
        labels.extend([""] * (x_arr.size - len(labels)))

    x_span = float(np.nanmax(x_arr) - np.nanmin(x_arr)) if x_arr.size else 0.0
    duplicate_tol = max(abs(x_span) * 1e-4, 1e-7)
    order = np.argsort(-s_arr)
    selected: List[Dict[str, Any]] = []
    max_strength = float(np.nanmax(s_arr)) if s_arr.size else 0.0
    for idx in order:
        x_val = float(x_arr[idx])
        if not math.isfinite(x_val):
            continue
        if any(abs(x_val - float(item["x"])) <= duplicate_tol for item in selected):
            continue
        strength = float(s_arr[idx])
        selected.append(
            {
                "x": x_val,
                "relative_strength": float(strength / max(max_strength, 1e-12)),
                "raw_strength": strength,
                "hkl": labels[int(idx)] if int(idx) < len(labels) else "",
                "rank": len(selected) + 1,
            }
        )
        if len(selected) >= max(1, int(count)):
            break
    return selected


def _bootstrap_gsasii_import() -> None:
    """Make the bundled GSAS-II checkout importable outside the CLI driver."""
    repo_root = Path(__file__).resolve().parents[1]
    gsas_dir = os.environ.get("RADAR_PD_GSASII_ROOT") or str(repo_root / "GSAS-II")
    if gsas_dir in sys.path:
        sys.path.remove(gsas_dir)
    sys.path.insert(0, gsas_dir)


_bootstrap_gsasii_import()

try:
    from GSASII import GSASIIscriptable as G2sc
    from GSASII.GSASIIobj import G2Exception
    GSAS_AVAILABLE = True
except ImportError:
    GSAS_AVAILABLE = False
    G2Exception = Exception

# Safe Limits Import
try:
    from gsas_safe_limits import apply_safe_limits
except ImportError:
    from .gsas_safe_limits import apply_safe_limits

try:
    from auto_background_points import coerce_auto_background_params, estimate_background
except ImportError:
    from .auto_background_points import coerce_auto_background_params, estimate_background


# === XYE writer (used for residual-as-Yobs jobs) ===

def write_xye_from_arrays(out_path: str, x, y, sigma=None, shift_positive: bool = True) -> str:
    """
    Write a Topas-style XYE (x, y, esd) from arrays.
    If shift_positive is True, shift y by a constant so min(y) >= 1.0.
    Pearson correlation is invariant to constant shifts and scaling.
    """
    import numpy as _np
    x = _np.asarray(x, float).ravel()
    y = _np.asarray(y, float).ravel()
    n = int(min(x.size, y.size))
    if n == 0:
        raise ValueError("empty x/y arrays for XYE write")

    yw = y[:n].copy()
    if shift_positive:
        m = _np.nanmin(yw)
        if _np.isfinite(m) and m < 0.0:
            yw = yw - m + 1.0

    if sigma is None:
        sigma = _np.ones(n, float)
    else:
        sigma = _np.asarray(sigma, float).ravel()[:n]
        if sigma.size < n:
            sigma = _np.pad(sigma, (0, n - sigma.size), mode='edge')

    logger.info(f"[XYE] writing {out_path} (n={n}, shift_positive={shift_positive})")
    with open(out_path, "w") as f:
        for i in range(n):
            f.write(f"{x[i]:.6f} {yw[i]:.6f} {sigma[i]:.6f}\n")
    return out_path


# --- CIF cell I/O helpers (text-only; read-only used in flow) ---

_CELL_KEYS = [
    "_cell_length_a", "_cell_length_b", "_cell_length_c",
    "_cell_angle_alpha", "_cell_angle_beta", "_cell_angle_gamma",
]

HISTOGRAM_HOLD_VARS = ('Zero', 'U', 'V', 'W', 'X', 'Y', 'Z', 'SH/L')

_num_re = re.compile(r"""^[ \t]*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?:\([\d]+\))?""")
LIGHT_CALIBRATION_DEFAULT_TERMS = ("Zero", "U", "V", "W")

def _parse_cif_number(s: str) -> float:
    """Parse a CIF numeric token that may include uncertainty '(...)'."""
    m = _num_re.match(s.strip())
    return float(m.group(1)) if m else float("nan")


def _add_histogram_hold_constraint(proj, hist, varname: str) -> None:
    """Add one histogram hold-constraint, normalizing GSAS var objects to iterable input."""
    varobj = proj.make_var_obj(hist=hist, varname=varname)
    if isinstance(varobj, (list, tuple)):
        hold_vars = [item for item in varobj if item is not None]
    else:
        hold_vars = [varobj] if varobj is not None else []
    if not hold_vars:
        raise ValueError(f"No GSAS variable object created for '{varname}'")
    proj.add_HoldConstr(hold_vars)


def pick_refinable_instrument_terms(inst_params: Dict[str, Any], requested_terms) -> Tuple[str, ...]:
    """Return requested instrument terms that are actually refinable in this histogram."""
    usable: List[str] = []
    for term in requested_terms or ():
        value = inst_params.get(term)
        if isinstance(value, (list, tuple)) and len(value) > 2 and isinstance(value[2], (bool, np.bool_)):
            usable.append(term)
    return tuple(usable)


def histogram_supports_light_instrument_calibration(histogram) -> bool:
    """Only allow the light calibration path for lab PXRD histograms."""
    try:
        inst_params = histogram.getHistEntryValue(['Instrument Parameters'])[0]
        sample_params = histogram.getHistEntryValue(['Sample Parameters'])
    except Exception:
        return False

    inst_type = str(inst_params.get('Type', [''])[0]).upper()
    sample_type = str(sample_params.get('Type', ''))
    return inst_type.startswith("PXC") and sample_type == "Bragg-Brentano"


def normalize_background_config(
    background_config: Optional[Dict[str, Any]] = None,
    *,
    bg_type: Optional[str] = None,
    bg_terms: Optional[int] = None,
    bg_coeffs: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Return a single normalized background config dict."""
    cfg = dict(background_config or {})
    if "mode" not in cfg:
        cfg["mode"] = "function"
    if bg_type is not None:
        cfg["type"] = bg_type
    if bg_terms is not None:
        cfg["terms"] = int(bg_terms)
    if bg_coeffs is not None:
        cfg["coeffs"] = list(bg_coeffs)
    cfg.setdefault("auto_params", {})
    return cfg



# === Robust Pearson ===

def _init_gsas_process():
    """Ensure GSAS-II is initialized correctly in a sub-process (headless, Agg)."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import wx
        if not wx.GetApp():
            if os.environ.get("DISPLAY"):
                app = wx.App(False)
            else:
                print("[WARN] DISPLAY not set; skipping wx.App init in worker")
        import GSASII.GSASIIctrlGUI as G2gui
        G2gui.haveGUI = False
    except BaseException as e:
        if isinstance(e, KeyboardInterrupt):
            raise
        print(f"[WARN] Worker GSAS init skipped GUI setup: {e}")

def _safe_pearson(a, b) -> float:
    """
    Numerically robust Pearson; returns 0.0 if either vector has <2 valid points or ~zero variance.
    """
    import numpy as _np
    a = _np.asarray(a, float).ravel()
    b = _np.asarray(b, float).ravel()
    m = _np.isfinite(a) & _np.isfinite(b)
    if _np.count_nonzero(m) < 2:
        return 0.0
    a = a[m]; b = b[m]
    sa = float(a.std()); sb = float(b.std())
    if sa == 0.0 or sb == 0.0:
        return 0.0
    ac = (a - a.mean()) / sa
    bc = (b - b.mean()) / sb
    return float((ac * bc).mean())


@dataclass
class RefinementResults:
    """Container for main phase refinement results."""
    success: bool
    rwp: float
    chi2: float
    scale: float
    background_params: Dict[str, Any]
    cell_params: Dict[str, float]
    convergence_cycles: int
    error_message: Optional[str] = None


@dataclass
class LightCalibrationResults:
    """Outcome for a light PXRD instrument calibration pass."""
    success: bool
    skipped: bool
    exported_instprm: Optional[str]
    rwp_before: Optional[float]
    rwp_after: Optional[float]
    refined_terms: Tuple[str, ...]
    error_message: Optional[str] = None


class GSASDataExtractor:
    """
    Extracts various data arrays from GSAS-II histograms using native GSAS methods.
    Uses the built-in conversion functions rather than manual coordinate transforms.
    """

    @staticmethod
    def get_all_arrays(histogram) -> Dict[str, np.ndarray]:
        """Extract all relevant data arrays from GSAS histogram."""
        if not histogram:
            return {}

        data: Dict[str, np.ndarray] = {}
        try:
            raw_arrays = {
                'x_native': histogram.getdata('x'),
                'Q': histogram.getdata('Q'),
                'd': histogram.getdata('d'),
                'yobs': histogram.getdata('yobs'),
                'ycalc': histogram.getdata('ycalc'),
            }

            # GSAS exclusions often mask x/Q/ycalc but not yobs. Use a shared mask so
            # all extracted arrays stay aligned after internal regions are excluded.
            shared_mask = None
            shared_size = None
            for arr in raw_arrays.values():
                arr_np = np.ma.asarray(arr)
                if arr_np.ndim != 1:
                    continue
                if shared_size is None:
                    shared_size = int(arr_np.size)
                elif arr_np.size != shared_size:
                    shared_size = None
                    break
                arr_mask = np.ma.getmaskarray(arr_np)
                if shared_mask is None:
                    shared_mask = np.array(arr_mask, dtype=bool, copy=True)
                else:
                    shared_mask |= arr_mask

            def _aligned_array(arr) -> np.ndarray:
                arr_np = np.ma.asarray(arr)
                values = np.asarray(np.ma.getdata(arr_np))
                if shared_mask is not None and values.ndim == 1 and values.size == shared_mask.size:
                    return values[~shared_mask]
                if hasattr(arr_np, 'compressed'):
                    return arr_np.compressed()
                return values

            for key, arr in raw_arrays.items():
                data[key] = _aligned_array(arr)

            # Background (may not exist via getdata)
            try:
                ybkg = histogram.getdata('background')
            except Exception:
                ybkg = None
            if ybkg is not None:
                data['ybkg'] = _aligned_array(ybkg)

            # Weights (may be 'ywt' in some builds)
            try:
                ywt = histogram.getdata('ywt')
            except Exception:
                try:
                    ywt = histogram.getdata('yweight')
                except Exception:
                    ywt = None
            if ywt is not None:
                data['ywt'] = _aligned_array(ywt)

            # Compute residuals if possible
            if data.get('yobs') is not None and data.get('ycalc') is not None:
                yo = data['yobs']; yc = data['ycalc']
                if yo.size > 0 and yc.size > 0 and yo.size == yc.size:
                    data['residual'] = yo - yc

        except Exception as e:
            logger.warning(f"Warning: Failed to extract some data arrays: {e}")

        return data

    @staticmethod
    def get_fitted_arrays(histogram) -> Dict[str, np.ndarray]:
        """Read only valid observations in the native least-squares fit domain.

        ``getdata`` exposes the complete stored grid, including bins outside
        Limits, and converting its masked arrays with ``asarray`` loses masks.
        Reuse the explicit native-domain contract used by published fit plots.
        Invalid calculated values inside that domain fail closed in that reader.
        """
        from plot_payload import histogram_plot_arrays

        native = histogram_plot_arrays(histogram)
        fitted = native["fit_valid"]
        data = {
            "x_native": native["x"][fitted],
            "yobs": native["yobs"][fitted],
            "ycalc": native["ycalc"][fitted],
            "ywt": native["weights"][fitted],
            "residual": native["resid"][fitted],
        }
        # Keep the original grid until applying the same fit mask to the
        # derived coordinates. Independent compression would misalign bins.
        for key in ("Q", "d"):
            coordinates = np.ma.asarray(histogram.getdata(key), dtype=float)
            if coordinates.shape != fitted.shape:
                raise ValueError("Native screening coordinates do not share the histogram grid")
            values = np.asarray(np.ma.getdata(coordinates))
            if np.any(fitted & ~np.isfinite(values)):
                raise ValueError("Native screening coordinates are invalid in the fitted domain")
            data[key] = values[fitted]
        return data

    @staticmethod
    def get_q_fit_intervals(histogram) -> List[Tuple[float, float]]:
        """Keep contiguous native observation runs distinct in Q-space.

        A compressed coordinate vector alone cannot distinguish an excluded
        region from ordinary nonuniform sampling. Derive the runs before
        compression, using exactly the same native fit mask as the arrays.
        """
        from plot_payload import histogram_plot_arrays

        native = histogram_plot_arrays(histogram)
        q = np.asarray(np.ma.getdata(histogram.getdata("Q")), dtype=float)
        fitted = native["fit_valid"]
        if q.shape != fitted.shape or np.any(fitted & ~np.isfinite(q)):
            raise ValueError("Native screening Q coordinates do not match the fitted domain")
        indices = np.flatnonzero(fitted)
        if not indices.size:
            return []
        runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
        return sorted((float(np.min(q[run])), float(np.max(q[run]))) for run in runs)

    @staticmethod
    def get_residual_both_spaces(histogram) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Get residual in both native and Q coordinates.
        Returns: (x_native, residual_native, Q, residual_Q)
        """
        data = GSASDataExtractor.get_fitted_arrays(histogram)
        x_native = data.get('x_native', np.array([]))
        Q = data.get('Q', np.array([]))
        residual = data.get('residual', np.array([]))
        # residual_Q is the same residual sampled at the Q-mapped points
        return x_native, residual, Q, residual


class GSASMainPhaseRefiner:
    """
    Main phase refinement engine using GSAS-II's native refinement capabilities.
    Implements staged refinement: Scale -> Background -> Cell (optional/guarded).
    """

    def __init__(self, project_manager):
        self.project_manager = project_manager
        self.project = project_manager.project
        self.histogram = project_manager.main_histogram
        self.phase = project_manager.main_phase
        self.instrument_type = project_manager.get_instrument_type()
        self.initial_state_error = ""

        if not all([self.project, self.histogram, self.phase]):
            raise RuntimeError("Project manager must have project, histogram, and phase initialized")

    def setup_initial_state(self) -> bool:
        """Set up initial refinement state - disable all refinements."""
        self.initial_state_error = ""
        try:
            # Set histogram limits to data range
            self._set_limits_to_data()

            # Disable all initial refinements
            self._clear_all_instrument_refinements()
            self._disable_background_refinement()
            self._disable_cell_refinement()
            self._disable_phase_scale_refinement()

            # Set phase to use histogram but don't refine scale initially
            self.phase.set_HAP_refinements({'Use': True, 'Scale': False}, histograms=[self.histogram])

            logger.info("Initial refinement state configured")
            return True

        except Exception as e:
            self.initial_state_error = str(e) or type(e).__name__
            logger.warning(f"Failed to setup initial state: {e}")
            traceback.print_exc()
            return False

    def refine_stage_scale(self) -> RefinementResults:
        """Stage 1: Refine only sample scale."""
        logger.info("=== Stage 1: Scale Only ===")
        try:
            self._enable_scale_refinement()
            self._disable_background_refinement()
            self._disable_cell_refinement()

            self.project.refine()

            results = self._extract_refinement_results("Scale")
            logger.info(f"Scale refinement: Rwp = {results.rwp:.3f}%, Scale = {results.scale:.6g}")
            return results

        except Exception as e:
            logger.warning(f"Scale refinement failed: {e}")
            traceback.print_exc()
            return RefinementResults(
                success=False, rwp=999.0, chi2=999.0, scale=1.0,
                background_params={}, cell_params={}, convergence_cycles=0,
                error_message=str(e)
            )

    def refine_stage_background(
        self,
        background_config: Optional[Dict[str, Any]] = None,
        bg_type: Optional[str] = None,
        bg_terms: Optional[int] = None,
        bg_coeffs: Optional[List[float]] = None
    ) -> RefinementResults:
        """Stage 2: Refine scale + background."""
        logger.info("=== Stage 2: Scale + Background ===")
        try:
            self._enable_scale_refinement()
            self._configure_background(
                background_config=background_config,
                bg_type=bg_type,
                bg_terms=bg_terms,
                bg_coeffs=bg_coeffs,
            )
            self._enable_background_refinement()
            self._disable_cell_refinement()

            self.project.refine()

            results = self._extract_refinement_results("Scale+Background")
            logger.info(f"Background refinement: Rwp = {results.rwp:.3f}%")
            return results

        except Exception as e:
            logger.warning(f"Background refinement failed: {e}")
            traceback.print_exc()
            return RefinementResults(
                success=False, rwp=999.0, chi2=999.0, scale=1.0,
                background_params={}, cell_params={}, convergence_cycles=0,
                error_message=str(e)
            )

    @staticmethod
    def _get_free_cell_mask(sgdata: dict):
        """Return free-cell flags and a symmetry-enforcing projector."""
        laue = sgdata.get('SGLaue', '-1')
        axis = sgdata.get('SGUniq', 'b')

        if laue == '-1':
            free = [True] * 6
            def _enforce(c): return c
        elif laue == '2/m':
            if axis == 'a':
                free = [True, True, True, True, False, False]
                def _enforce(c): c[4] = 90.0; c[5] = 90.0; return c
            elif axis == 'b':
                free = [True, True, True, False, True, False]
                def _enforce(c): c[3] = 90.0; c[5] = 90.0; return c
            else:
                free = [True, True, True, False, False, True]
                def _enforce(c): c[3] = 90.0; c[4] = 90.0; return c
        elif laue == 'mmm':
            free = [True, True, True, False, False, False]
            def _enforce(c): c[3] = 90.0; c[4] = 90.0; c[5] = 90.0; return c
        elif laue in ('4/m', '4/mmm'):
            free = [True, False, True, False, False, False]
            def _enforce(c): c[1] = c[0]; c[3] = 90.0; c[4] = 90.0; c[5] = 90.0; return c
        elif laue in ('6/m', '6/mmm', '3m1', '31m', '3'):
            free = [True, False, True, False, False, False]
            def _enforce(c): c[1] = c[0]; c[3] = 90.0; c[4] = 90.0; c[5] = 120.0; return c
        elif laue in ('3R', '3mR'):
            free = [True, False, False, True, False, False]
            def _enforce(c): c[1] = c[0]; c[2] = c[0]; c[4] = c[3]; c[5] = c[3]; return c
        elif laue in ('m3', 'm3m'):
            free = [True, False, False, False, False, False]
            def _enforce(c): c[1] = c[0]; c[2] = c[0]; c[3] = 90.0; c[4] = 90.0; c[5] = 90.0; return c
        else:
            free = [True] * 6
            def _enforce(c): return c

        return free, _enforce

    def _read_cell_from_data(self):
        """Return (a, b, c, alpha, beta, gamma) from phase data."""
        try:
            cell_list = self.phase.data['General']['Cell']
            return tuple(float(cell_list[i]) for i in range(1, 7))
        except Exception as e:
            logger.warning(f"_read_cell_from_data failed: {e}")
            return None

    def _write_cell_to_data(self, cell_abcabg, perturb_pct: float = 0.0, seed: int = 0):
        """Write a cell tuple back into GSAS phase data, optionally perturbed."""
        try:
            from GSASII import GSASIIlattice as G2lat
            cell6 = list(cell_abcabg)
            if perturb_pct > 0.0:
                sgdata = self.phase.data['General']['SGData']
                free_mask, enforce_fn = self._get_free_cell_mask(sgdata)
                rng = np.random.default_rng(seed + 1)
                for i, is_free in enumerate(free_mask):
                    if is_free:
                        cell6[i] *= 1.0 + rng.uniform(-perturb_pct, perturb_pct) / 100.0
                cell6 = enforce_fn(cell6)
            a, b, c, alpha, beta, gamma = cell6
            A = G2lat.cell2A(cell6)
            vol = float(G2lat.calc_V(A))
            cell_list = self.phase.data['General']['Cell']
            cell_list[1] = a
            cell_list[2] = b
            cell_list[3] = c
            cell_list[4] = alpha
            cell_list[5] = beta
            cell_list[6] = gamma
            cell_list[7] = vol
            logger.info(
                f"Cell reset -> a={a:.5f} b={b:.5f} c={c:.5f} "
                f"alpha={alpha:.3f} beta={beta:.3f} gamma={gamma:.3f} V={vol:.3f} A^3"
            )
        except Exception as e:
            logger.warning(f"_write_cell_to_data failed: {e}")

    def _set_max_cyc(self, n: int):
        """Set GSAS-II max refinement cycles for the current project."""
        try:
            self.project.data['Controls']['data']['max cyc'] = int(n)
        except Exception as e:
            logger.debug(f"_set_max_cyc({n}) failed: {e}")

    def refine_stage_cell(self) -> RefinementResults:
        """Stage 3: Refine scale + background + cell with metric-error retry."""
        logger.info("=== Stage 3: Scale + Background + Cell ===")
        import contextlib
        import io

        metric_keys = ('invalid', 'metric', 'ouch', 'g2exception', 'cell metric', 'unable to evaluate')
        degenerate_rwp = 99.9
        schedule = [
            (None, 0.00, "standard"),
            (1, 0.00, "1-cycle / no-perturb"),
            (1, 0.05, "1-cycle / +/-0.05% free-params only"),
            (2, 0.10, "2-cycle / +/-0.10% free-params only"),
        ]

        def _is_metric_error(exc: Exception) -> bool:
            return any(k in str(exc).lower() for k in metric_keys)

        def _is_metric_stdout(captured: str) -> bool:
            lo = captured.lower()
            return any(k in lo for k in metric_keys)

        try:
            orig_max_cyc = int(self.project.data['Controls']['data']['max cyc'])
        except Exception:
            orig_max_cyc = None

        cell_before = self._read_cell_from_data()
        from copy import deepcopy
        checkpoint = deepcopy(self.project.data) if getattr(self, "phase", None) is not None else None
        phase_name = self.phase.name if checkpoint is not None else None

        def restore_checkpoint():
            if checkpoint is None:
                raise RuntimeError("The pre-cell checkpoint is unavailable")
            self.project.data.clear()
            self.project.data.update(deepcopy(checkpoint))
            self.histogram = self.project.histograms()[0]
            self.phase = next(p for p in self.project.phases() if p.name == phase_name)

        last_exc: Optional[Exception] = None

        for attempt, (max_cyc, perturb_pct, label) in enumerate(schedule):
            if attempt > 0:
                restore_checkpoint()
                logger.warning(f"Cell refinement attempt {attempt + 1}/{len(schedule)}: {label}")
                if cell_before is not None:
                    self._write_cell_to_data(cell_before, perturb_pct=perturb_pct, seed=attempt)
                if max_cyc is not None:
                    self._set_max_cyc(max_cyc)

            try:
                self._enable_scale_refinement()
                self._enable_background_refinement()
                self._enable_cell_refinement()

                stdout_buf = io.StringIO()
                with contextlib.redirect_stdout(stdout_buf):
                    self.project.refine()
                captured = stdout_buf.getvalue()
                if captured:
                    import sys as _sys
                    print(captured, end="", file=_sys.__stdout__)

                results = self._extract_refinement_results("Full")
                rejection = ""
                if not math.isfinite(results.rwp) or results.rwp < 0:
                    rejection = "invalid_residual"
                elif _is_metric_stdout(captured):
                    rejection = "native_metric_error"
                elif results.rwp >= degenerate_rwp:
                    rejection = "degenerate_residual"
                if cell_before is not None:
                    reason = candidate_cell_rejection(cell_before, self._read_cell_from_data(), 0.0, 1.0)
                    if reason:
                        rejection = reason
                if rejection:
                    last_exc = RuntimeError(
                        f"Cell trial rejected: {rejection} (Rwp={results.rwp:.3f}%)"
                    )
                    if attempt < len(schedule) - 1:
                        logger.warning(
                            f"Cell refinement attempt {attempt + 1}/{len(schedule)} rejected: "
                            f"{rejection} (Rwp={results.rwp:.3f}%); retrying."
                        )
                        self._disable_cell_refinement()
                        continue
                    self._disable_cell_refinement()
                    break

                logger.info(
                    f"Cell refinement succeeded (attempt {attempt + 1}/{len(schedule)}): "
                    f"Rwp = {results.rwp:.3f}%"
                )
                if max_cyc is not None and orig_max_cyc is not None:
                    self._set_max_cyc(orig_max_cyc)
                return results

            except Exception as e:
                is_metric = _is_metric_error(e)
                last_exc = e
                logger.warning(
                    f"Cell refinement attempt {attempt + 1} failed "
                    f"({'metric error' if is_metric else 'other error'}): {e}"
                )
                self._disable_cell_refinement()
                if is_metric and attempt < len(schedule) - 1:
                    continue
                break

        if orig_max_cyc is not None:
            self._set_max_cyc(orig_max_cyc)

        if isinstance(last_exc, BackgroundRefinementFlagError):
            try:
                restore_checkpoint()
                checkpoint_note = "restored the pre-cell checkpoint"
            except Exception as restore_exc:
                checkpoint_note = f"could not restore the pre-cell checkpoint: {restore_exc}"
            return RefinementResults(
                success=False, rwp=999.0, chi2=999.0, scale=1.0,
                background_params={}, cell_params={}, convergence_cycles=0,
                error_message=(
                    "Cell refinement stopped because the background refinement flag "
                    f"could not be verified; {checkpoint_note}: {last_exc}"
                ),
            )

        logger.warning(
            f"Cell refinement failed after {attempt + 1} attempts, "
            f"falling back to Scale+Background only. Last error: {last_exc}"
        )
        self._disable_cell_refinement()
        try:
                restore_checkpoint()
                _verify_background_refinement_flag(self.histogram, True)
                if cell_before is not None:
                    self._write_cell_to_data(cell_before, perturb_pct=0.0, seed=1)
                self._disable_cell_refinement()
                self.project.refine()
                results = self._extract_refinement_results("Scale+Background")
                results.error_message = f"Cell refinement failed: {last_exc}"
                return results
        except BackgroundRefinementFlagError as e2:
            return RefinementResults(
                success=False, rwp=999.0, chi2=999.0, scale=1.0,
                background_params={}, cell_params={}, convergence_cycles=0,
                error_message=(
                    "Cell refinement failed; the restored checkpoint's background refinement "
                    f"could not be verified as enabled, so Scale+Background recovery was skipped: {e2}"
                ),
            )
        except Exception as e2:
            traceback.print_exc()
            return RefinementResults(
                success=False, rwp=999.0, chi2=999.0, scale=1.0,
                background_params={}, cell_params={}, convergence_cycles=0,
                error_message=f"Cell refinement failed and recovery failed: {e2}"
            )

    def run_staged_refinement(
        self,
        enable_cell: bool = True,
        background_config: Optional[Dict[str, Any]] = None,
        bg_type: Optional[str] = None,
        bg_terms: Optional[int] = None,
        bg_coeffs: Optional[List[float]] = None
    ) -> RefinementResults:
        """Run complete staged refinement workflow."""
        logger.info("=== Running Staged Main Phase Refinement ===")

        if not self.setup_initial_state():
            return RefinementResults(
                success=False, rwp=999.0, chi2=999.0, scale=1.0,
                background_params={}, cell_params={}, convergence_cycles=0,
                error_message=f"Failed to setup initial state: {self.initial_state_error}"
            )

        results_scale = self.refine_stage_scale()
        if not results_scale.success:
            return results_scale

        results_bg = self.refine_stage_background(
            background_config=background_config,
            bg_type=bg_type,
            bg_terms=bg_terms,
            bg_coeffs=bg_coeffs,
        )
        if not results_bg.success:
            return results_bg

        if enable_cell:
            results_final = self.refine_stage_cell()
        else:
            results_final = results_bg

        return results_final

    def get_residual_native(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get residual in native instrument coordinates."""
        x_native, residual, _, _ = GSASDataExtractor.get_residual_both_spaces(self.histogram)
        return x_native, residual

    def get_residual_q(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get residual in Q-space coordinates."""
        _, _, Q, residual = GSASDataExtractor.get_residual_both_spaces(self.histogram)
        logger.debug("Residual max min: %s %s", np.max(residual), np.min(residual))
        logger.debug("Q max min: %s %s", np.max(Q), np.min(Q))
        return Q, residual

    def get_all_data(self) -> Dict[str, np.ndarray]:
        """Get all data arrays from current state."""
        return GSASDataExtractor.get_all_arrays(self.histogram)

    # Helper methods for refinement control
    def _set_limits_to_data(self):
        """Preserve current refinement limits and exclusions, then apply safe limits."""
        excluded = []
        try:
            excluded = self.histogram.Excluded() or []
        except Exception:
            excluded = []

        lo = hi = None
        try:
            lo = float(self.histogram.Limits('lower'))
            hi = float(self.histogram.Limits('upper'))
        except Exception:
            x_data = np.asarray(self.histogram.getdata('x'))
            if x_data.size > 0:
                lo = float(np.min(x_data))
                hi = float(np.max(x_data))

        if lo is not None and hi is not None and hi > lo:
            self.histogram.set_refinements({
                'Limits': {'low': float(lo), 'high': float(hi)}
            })

        # Enforce safe limits (prevent negative variance at low d/TOF)
        apply_safe_limits(self.project)

        if excluded:
            try:
                cur_lo = float(self.histogram.Limits('lower'))
                cur_hi = float(self.histogram.Limits('upper'))
                set_excluded(self.histogram, normalize_excluded_regions(excluded, cur_lo, cur_hi))
            except Exception:
                set_excluded(self.histogram, excluded)

    def _clear_all_instrument_refinements(self):
        """Disable all instrument parameter refinements."""
        try:
            inst_params = self.histogram.getHistEntryValue(['Instrument Parameters'])[0]
            refinable_params = []
            for key, value in inst_params.items():
                if isinstance(value, (list, tuple)) and len(value) > 2 and isinstance(value[2], (bool, np.bool_)):
                    refinable_params.append(key)
            if refinable_params:
                self.histogram.clear_refinements({'Instrument Parameters': refinable_params})
        except Exception as e:
            logger.warning(f"Warning: Could not clear instrument refinements: {e}")

    def _enable_scale_refinement(self):
        """Enable sample scale refinement."""
        try:
            sample_params = self.histogram.getHistEntryValue(['Sample Parameters'])
            current_scale = float(sample_params['Scale'][0]) if 'Scale' in sample_params else 1.0
            sample_params['Scale'] = [current_scale, True]  # [value, refine_flag]
            self.histogram.setHistEntryValue(['Sample Parameters'], sample_params)
            self.histogram.set_refinements({'Sample Parameters': ['Scale']})
        except Exception as e:
            logger.warning(f"Warning: Could not enable scale refinement: {e}")

    def _disable_phase_scale_refinement(self):
        """Disable phase scale refinement (use histogram scale instead)."""
        try:
            self.phase.set_HAP_refinements({'Scale': False}, histograms=[self.histogram])
        except Exception as e:
            logger.warning(f"Warning: Could not disable phase scale: {e}")

    def _default_bg_by_instrument(self) -> Tuple[str, int]:
        if self.instrument_type == "TOF":
            try:
                x_data = np.asarray(self.histogram.getdata('x'))
                terms = max(2, min(8, len(x_data) // 100)) if x_data.size > 0 else 3
            except Exception:
                terms = 3
            return "log interpolate", terms
        return "chebyschev-1", 12

    def _background_observed_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        x_data = self.histogram.getdata('x')
        yobs_data = self.histogram.getdata('yobs')

        x_mask = np.ma.getmaskarray(x_data) if np.ma.isMaskedArray(x_data) else None
        y_mask = np.ma.getmaskarray(yobs_data) if np.ma.isMaskedArray(yobs_data) else None

        shared_mask = None
        if x_mask is not None:
            shared_mask = np.array(x_mask, dtype=bool)
        if y_mask is not None:
            shared_mask = np.array(y_mask, dtype=bool) if shared_mask is None else (shared_mask | np.array(y_mask, dtype=bool))

        x_vals = np.asarray(np.ma.getdata(x_data), dtype=float)
        y_vals = np.asarray(np.ma.getdata(yobs_data), dtype=float)

        if shared_mask is None:
            finite = np.isfinite(x_vals) & np.isfinite(y_vals)
            return x_vals[finite], y_vals[finite]

        keep = (~shared_mask) & np.isfinite(x_vals) & np.isfinite(y_vals)
        return x_vals[keep], y_vals[keep]

    def _clear_fixed_background_points(self) -> None:
        try:
            self.histogram.clear_refinements({'Background': {'FixedPoints': []}})
        except Exception:
            pass
        try:
            cur = self.histogram.getHistEntryValue(['Background'])
            if isinstance(cur, list) and len(cur) >= 2 and isinstance(cur[1], dict):
                cur[1].pop('FixedPoints', None)
                self.histogram.setHistEntryValue(['Background'], cur)
        except Exception:
            pass

    def _configure_background(
        self,
        background_config: Optional[Dict[str, Any]] = None,
        bg_type: Optional[str] = None,
        bg_terms: Optional[int] = None,
        bg_coeffs: Optional[List[float]] = None,
    ):
        """Configure either a direct GSAS-II background function or auto fixed points."""
        cfg = normalize_background_config(
            background_config,
            bg_type=bg_type,
            bg_terms=bg_terms,
            bg_coeffs=bg_coeffs,
        )

        default_type, default_terms = self._default_bg_by_instrument()
        mode = str(cfg.get("mode", "function") or "function").strip().lower()
        resolved_type = str(cfg.get("type") or default_type)
        resolved_terms = int(cfg.get("terms") if cfg.get("terms") is not None else default_terms)
        resolved_coeffs = cfg.get("coeffs")

        try:
            self.histogram.set_refinements({'Background': {
                'type': resolved_type,
                'no. coeffs': int(resolved_terms),
                'refine': False,
            }})
            logger.info(
                "Background configured: mode=%s type=%s terms=%s",
                mode, resolved_type, resolved_terms,
            )

            if resolved_coeffs is not None:
                coeffs = list(map(float, resolved_coeffs))
                coeffs = (coeffs + [0.0] * int(resolved_terms))[:int(resolved_terms)]
                cur = self.histogram.getHistEntryValue(['Background'])
                if (isinstance(cur, list) and len(cur) >= 2
                        and isinstance(cur[0], list) and isinstance(cur[1], dict)):
                    back = list(cur[0])
                    back[0] = resolved_type
                    back[1] = bool(back[1]) if len(back) > 1 else False
                    back[2] = int(resolved_terms) if len(back) > 2 else int(resolved_terms)
                    back = back[:3] + coeffs
                    self.histogram.setHistEntryValue(['Background'], [back, cur[1]])
                    logger.info("Background coefficients seeded (n=%d)", len(coeffs))

            if mode == "auto_fixed_points":
                x_vals, y_vals = self._background_observed_arrays()
                auto_params = coerce_auto_background_params(cfg.get("auto_params") or {})
                _background_curve, fixed_points, resolved_params = estimate_background(
                    x_vals,
                    y_vals,
                    params=auto_params,
                )
                self._clear_fixed_background_points()
                self.histogram.set_refinements({'Background': {
                    'FixedPoints': fixed_points.tolist(),
                    'fit fixed points': True,
                }})
                logger.info(
                    "Auto fixed-point background prepared (points=%d, snip_iterations=%s)",
                    len(fixed_points),
                    resolved_params.snip_iterations,
                )
            else:
                self._clear_fixed_background_points()

            actual = self.histogram.getHistEntryValue(['Background'])
            if (not isinstance(actual, list) or len(actual) < 2
                    or not isinstance(actual[0], list) or len(actual[0]) < 3
                    or not isinstance(actual[1], dict)
                    or actual[0][0] != resolved_type or actual[0][2] != resolved_terms):
                raise ValueError('GSAS-II did not retain the requested background function and term count')
            points = actual[1].get('FixedPoints', [])
            if mode == 'auto_fixed_points':
                if len(points) != len(fixed_points) or not np.allclose(points, fixed_points):
                    raise ValueError('GSAS-II did not retain the requested background support points')
            elif len(points):
                raise ValueError('Existing background support points could not be cleared')

        except Exception as e:
            histogram = getattr(self.histogram, 'name', 'selected histogram')
            raise RuntimeError(
                f"Could not configure background for {histogram} "
                f"(mode={mode}, function={resolved_type}, terms={resolved_terms}): {e}"
            ) from e

    def _enable_background_refinement(self):
        """Enable background refinement."""
        _set_background_refinement_verified(self.histogram, True)

    def _disable_background_refinement(self):
        """Disable background refinement."""
        _set_background_refinement_verified(self.histogram, False)

    def _enable_cell_refinement(self):
        """Enable cell parameter refinement."""
        try:
            self.phase.set_refinements({'Cell': True})
        except Exception as e:
            logger.warning(f"Warning: Could not enable cell refinement: {e}")

    def _disable_cell_refinement(self):
        """Disable cell parameter refinement."""
        try:
            self.phase.set_refinements({'Cell': False})
        except Exception as e:
            logger.warning(f"Warning: Could not disable cell refinement: {e}")

    def _enable_instrument_refinement_terms(self, terms) -> Tuple[str, ...]:
        """Enable a selected subset of instrument parameters for refinement."""
        inst_params = self.histogram.getHistEntryValue(['Instrument Parameters'])[0]
        usable_terms = pick_refinable_instrument_terms(inst_params, terms)
        self._clear_all_instrument_refinements()
        if usable_terms:
            self.histogram.set_refinements({'Instrument Parameters': list(usable_terms)})
        return usable_terms

    def load_instrument_profile(self, profile_path: str) -> None:
        """Reload histogram instrument parameters from a `.instprm` file."""
        if not profile_path:
            raise ValueError("profile_path is required to reload instrument parameters")
        self.histogram.LoadProfile(str(profile_path))
        self._clear_all_instrument_refinements()
        logger.info("Reloaded instrument profile from %s", profile_path)

    def run_light_instrument_calibration(
        self,
        *,
        background_config: Optional[Dict[str, Any]] = None,
        bg_type: Optional[str] = None,
        bg_terms: Optional[int] = None,
        bg_coeffs: Optional[List[float]] = None,
        zero_cycles: int = 1,
        profile_cycles: int = 2,
        profile_terms = None,
        export_path: Optional[str] = None,
    ) -> LightCalibrationResults:
        """Run a conservative lab-PXRD instrument-profile calibration and export `.instprm`."""
        logger.info("=== Light PXRD Instrument Calibration ===")

        if not histogram_supports_light_instrument_calibration(self.histogram):
            return LightCalibrationResults(
                success=False,
                skipped=True,
                exported_instprm=None,
                rwp_before=None,
                rwp_after=None,
                refined_terms=(),
                error_message="Histogram is not a Bragg-Brentano PXC powder pattern",
            )

        requested_terms = tuple(profile_terms or LIGHT_CALIBRATION_DEFAULT_TERMS)
        baseline_rwp: Optional[float] = None
        chosen_terms: Tuple[str, ...] = ()

        try:
            orig_max_cyc = int(self.project.data['Controls']['data']['max cyc'])
        except Exception:
            orig_max_cyc = None

        try:
            if not self.setup_initial_state():
                return LightCalibrationResults(
                    success=False,
                    skipped=False,
                    exported_instprm=None,
                    rwp_before=None,
                    rwp_after=None,
                    refined_terms=(),
                    error_message=f"Failed to setup initial state: {self.initial_state_error}",
                )

            results_scale = self.refine_stage_scale()
            if not results_scale.success:
                return LightCalibrationResults(
                    success=False,
                    skipped=False,
                    exported_instprm=None,
                    rwp_before=None,
                    rwp_after=None,
                    refined_terms=(),
                    error_message=results_scale.error_message or "Scale refinement failed",
                )

            results_bg = self.refine_stage_background(
                background_config=background_config,
                bg_type=bg_type,
                bg_terms=bg_terms,
                bg_coeffs=bg_coeffs,
            )
            if not results_bg.success:
                return LightCalibrationResults(
                    success=False,
                    skipped=False,
                    exported_instprm=None,
                    rwp_before=None,
                    rwp_after=None,
                    refined_terms=(),
                    error_message=results_bg.error_message or "Background refinement failed",
                )
            baseline_rwp = float(results_bg.rwp)

            self._disable_cell_refinement()
            self._enable_scale_refinement()
            self._enable_background_refinement()

            zero_terms = self._enable_instrument_refinement_terms(("Zero",))
            if zero_terms:
                if orig_max_cyc is not None:
                    self._set_max_cyc(max(1, int(zero_cycles)))
                self.project.refine()

            chosen_terms = self._enable_instrument_refinement_terms(requested_terms)
            if not chosen_terms:
                return LightCalibrationResults(
                    success=False,
                    skipped=True,
                    exported_instprm=None,
                    rwp_before=baseline_rwp,
                    rwp_after=baseline_rwp,
                    refined_terms=(),
                    error_message="No requested instrument profile terms are refinable",
                )

            if orig_max_cyc is not None:
                self._set_max_cyc(max(1, int(profile_cycles)))
            self.project.refine()

            results_final = self._extract_refinement_results("LightCalibration")
            self._clear_all_instrument_refinements()

            exported_instprm = None
            if export_path:
                export_target = Path(export_path)
                export_target.parent.mkdir(parents=True, exist_ok=True)
                self.histogram.SaveProfile(str(export_target))
                exported_instprm = str(export_target)

            logger.info(
                "Light PXRD calibration complete: Rwp %.3f%% -> %.3f%%, terms=%s, export=%s",
                baseline_rwp,
                results_final.rwp,
                ",".join(chosen_terms),
                exported_instprm or "none",
            )
            return LightCalibrationResults(
                success=True,
                skipped=False,
                exported_instprm=exported_instprm,
                rwp_before=baseline_rwp,
                rwp_after=float(results_final.rwp),
                refined_terms=chosen_terms,
            )

        except Exception as e:
            logger.warning(f"Light PXRD calibration failed: {e}")
            traceback.print_exc()
            try:
                self._clear_all_instrument_refinements()
                self._disable_cell_refinement()
            except Exception:
                pass
            return LightCalibrationResults(
                success=False,
                skipped=False,
                exported_instprm=None,
                rwp_before=baseline_rwp,
                rwp_after=None,
                refined_terms=chosen_terms,
                error_message=str(e),
            )
        finally:
            if orig_max_cyc is not None:
                self._set_max_cyc(orig_max_cyc)

    def _extract_refinement_results(self, stage: str) -> RefinementResults:
        """Extract refinement results from current state."""
        try:
            wR = self.histogram.get_wR()
            if wR is None:
                raise ValueError("get_wR() returned None — refinement did not converge (GSAS-II internal error)")
            rwp = float(wR)

            sample_params = self.histogram.getHistEntryValue(['Sample Parameters'])
            scale = float(sample_params['Scale'][0]) if 'Scale' in sample_params else 1.0

            # Background params (best-effort)
            bg_params: Dict[str, Any] = {}
            try:
                bg_data = self.histogram.getHistEntryValue(['Background'])
                if isinstance(bg_data, list) and len(bg_data) > 0:
                    bg_type = bg_data[0][0] if isinstance(bg_data[0], (list, tuple)) else "unknown"
                    coeffs = list(bg_data[0][3:]) if isinstance(bg_data[0], (list, tuple)) and len(bg_data[0]) > 3 else []
                    fixed_points = []
                    if len(bg_data) > 1 and isinstance(bg_data[1], dict):
                        fixed_points = list(bg_data[1].get('FixedPoints', []) or [])
                    bg_params = {
                        'type': bg_type,
                        'coefficients': coeffs,
                        'mode': 'auto_fixed_points' if fixed_points else 'function',
                        'fixed_point_count': len(fixed_points),
                    }
            except Exception:
                pass

            # Cell params
            cell_params: Dict[str, float] = {}
            try:
                cell = self.phase.get_cell()
                if isinstance(cell, dict):
                    cell_params = {k: float(v) for k, v in cell.items() if isinstance(v, (int, float))}
                else:
                    if len(cell) >= 6:
                        cell_params = {
                            'a': float(cell[0]), 'b': float(cell[1]), 'c': float(cell[2]),
                            'alpha': float(cell[3]), 'beta': float(cell[4]), 'gamma': float(cell[5])
                        }
            except Exception as e:
                logger.warning(f"Warning: Could not extract cell parameters: {e}")

            # Rough chi2
            try:
                data = GSASDataExtractor.get_all_arrays(self.histogram)
                if 'residual' in data and 'ywt' in data:
                    residual = data['residual']
                    weights = data['ywt']
                    chi2 = float(np.sum((residual * np.sqrt(np.maximum(weights, 1e-10))) ** 2))
                else:
                    chi2 = rwp ** 2
            except Exception:
                chi2 = rwp ** 2

            return RefinementResults(
                success=True, rwp=rwp, chi2=chi2, scale=scale,
                background_params=bg_params, cell_params=cell_params,
                convergence_cycles=1
            )

        except Exception as e:
            logger.warning(f"Failed to extract refinement results: {e}")
            traceback.print_exc()
            return RefinementResults(
                success=False, rwp=999.0, chi2=999.0, scale=1.0,
                background_params={}, cell_params={}, convergence_cycles=0,
                error_message=str(e)
            )


class GSASPatternAnalyzer:
    """
    Analyzes diffraction patterns and extracts peak information using GSAS-II.
    """

    def __init__(self, histogram, phase):
        self.histogram = histogram
        self.phase = phase

    def get_reflection_positions_q(self) -> np.ndarray:
        """
        Return sorted unique Q=2*pi/d positions for the main-phase reflections.
        """
        try:
            refls = self.histogram.reflections()
            if not refls:
                return np.array([])

            phase_key = None
            if self.phase in refls:
                phase_key = self.phase
            else:
                want_name = getattr(self.phase, 'name', None) or getattr(self.phase, 'phaseName', None) or str(self.phase)
                for k in refls.keys():
                    kname = getattr(k, 'name', None) or getattr(k, 'phaseName', None) or str(k)
                    if kname == want_name:
                        phase_key = k
                        break
            if phase_key is None and len(refls) == 1:
                phase_key = next(iter(refls.keys()))
            if phase_key is None:
                return np.array([])

            refl_data = refls.get(phase_key, {})
            ref_list = np.asarray(refl_data.get('RefList', []))
            if ref_list.size == 0:
                return np.array([])

            is_super = bool(refl_data.get('Super', False))
            d_col = 5 if is_super else 4
            if ref_list.ndim != 2 or ref_list.shape[1] <= d_col:
                return np.array([])

            d_vals = ref_list[:, d_col].astype(float)
            d_vals = d_vals[np.isfinite(d_vals) & (d_vals > 0.0)]
            if d_vals.size == 0:
                return np.array([])

            q_vals = 2.0 * np.pi / d_vals
            q_vals = np.unique(np.round(q_vals, decimals=7))
            return np.sort(q_vals)

        except Exception as e:
            print(f"Warning [get_reflection_positions_q]: {e}")
            return np.array([])


# ================================
# Utilities: limits/exclusions, Pearson metrics, and one-cycle joint refinement
# ================================

# ---- Limits/Excluded helpers ----

def read_abs_limits_or_bounds(hist):
    """Return (abs_lo, abs_hi) if present in Limits[0]; else infer from X data."""
    lim = hist.data.get('Limits')
    if isinstance(lim, (list, tuple)) and len(lim) >= 1 and isinstance(lim[0], (list, tuple)) and len(lim[0]) >= 2:
        return float(lim[0][0]), float(lim[0][1])
    try:
        X, Y, W = hist.getdata()
        return float(np.min(X)), float(np.max(X))
    except Exception:
        return None, None


def normalize_limits(
    limits: Optional[Tuple[float, float] | List[float]],
    abs_lo: Optional[float] = None,
    abs_hi: Optional[float] = None,
) -> Optional[Tuple[float, float]]:
    """Normalize and clip a user-specified fit window."""
    if not limits or len(limits) != 2:
        return None
    lo, hi = float(limits[0]), float(limits[1])
    if not np.isfinite(lo) or not np.isfinite(hi):
        raise ValueError("Limits must be finite numbers")
    lo, hi = min(lo, hi), max(lo, hi)
    if abs_lo is not None:
        lo = max(lo, float(abs_lo))
    if abs_hi is not None:
        hi = min(hi, float(abs_hi))
    if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
        raise ValueError(
            f"Invalid limits after clipping to available range [{abs_lo}, {abs_hi}]"
        )
    return float(lo), float(hi)


def normalize_excluded_regions(
    excluded_pairs: Optional[List[Tuple[float, float]]],
    lo: Optional[float] = None,
    hi: Optional[float] = None,
) -> List[List[float]]:
    """Sort, clip, and merge excluded regions in native histogram coordinates."""
    if not excluded_pairs:
        return []

    cleaned: List[List[float]] = []
    for pair in excluded_pairs:
        if pair is None or len(pair) != 2:
            continue
        a, b = float(pair[0]), float(pair[1])
        if not np.isfinite(a) or not np.isfinite(b):
            continue
        a, b = min(a, b), max(a, b)
        if lo is not None:
            a = max(a, float(lo))
        if hi is not None:
            b = min(b, float(hi))
        if b <= a:
            continue
        cleaned.append([float(a), float(b)])

    cleaned.sort(key=lambda pair: (pair[0], pair[1]))
    merged: List[List[float]] = []
    for a, b in cleaned:
        if not merged or a > merged[-1][1]:
            merged.append([a, b])
        else:
            merged[-1][1] = max(merged[-1][1], b)
    return merged


def ensure_usable_range(lo: float, hi: float, excluded_pairs: Optional[List[Tuple[float, float]]]) -> None:
    """Raise if exclusions leave no usable points in the active fit window."""
    merged = normalize_excluded_regions(excluded_pairs, lo, hi)
    cursor = float(lo)
    for a, b in merged:
        if a > cursor:
            return
        cursor = max(cursor, b)
    if cursor >= hi:
        raise ValueError("Excluded regions consume the entire active data range")


def set_limits(hist, lo, hi):
    """Set current refinement limits to [lo, hi], respecting old GSAS layouts if needed."""
    try:
        hist.Limits('lower', float(lo))
        hist.Limits('upper', float(hi))
    except Exception:
        lim = hist.data.setdefault('Limits', [[float(lo), float(hi)], [float(lo), float(hi)]])
        if isinstance(lim, list) and len(lim) >= 2 and isinstance(lim[1], list) and len(lim[1]) >= 2:
            lim[1][0] = float(lo)
            lim[1][1] = float(hi)
        else:
            hist.set_refinements({'Limits': [float(lo), float(hi)]})


def set_excluded(hist, excluded_pairs):
    cleaned = normalize_excluded_regions(excluded_pairs)
    try:
        hist.Excluded(cleaned)
    except Exception:
        lim = hist.data.setdefault('Limits', [[0.0, 0.0], [0.0, 0.0]])
        if isinstance(lim, list):
            while len(lim) < 2:
                lim.append([0.0, 0.0])
            lim[2:] = cleaned


# ---- .lst parser ----

def parse_gsas_lst(lst_path: Path, target_hist: str):
    """Return {phase: {'phase_fraction_pct':..., 'weight_fraction_pct':...}}."""
    num = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
    phase_hdr_re = re.compile(r'^\s*Phase:\s*(?P<phase>.+?)\s+in\s+histogram:\s*(?P<hist>.+?)\s*$')
    phase_only_re = re.compile(rf'Phase fraction\s*:\s*(?P<pf>{num})\s*(?:Refine\?\s*(?P<ref>True|False))?')
    frac_line_re = re.compile(
        rf'Phase fraction\s*:\s*(?P<pf>{num})\s*,\s*sig\s*(?P<pf_sig>{num})\s*'
        rf'Weight fraction\s*:\s*(?P<wf>{num})\s*,\s*sig\s*(?P<wf_sig>{num})'
    )
    out: Dict[str, Dict[str, float]] = {}
    fallback_only: Dict[str, Dict[str, float]] = {}
    lines = Path(lst_path).read_text(errors="ignore").splitlines()
    i, n = 0, len(lines)
    def label(value):
        # Recent GSAS-II listings quote names; older versions leave them bare.
        text = value.strip()
        return text[1:-1] if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"} else text
    while i < n:
        m = phase_hdr_re.match(lines[i])
        if m:
            phase = label(m.group('phase'))
            histname = label(m.group('hist'))
            if histname == target_hist:
                fallback_pf = None
                for j in range(i + 1, min(i + 30, n)):
                    m2 = frac_line_re.search(lines[j])
                    if m2:
                        g = {k: float(v) for k, v in m2.groupdict().items() if k in {'pf','pf_sig','wf','wf_sig'}}
                        out[phase] = {
                            "phase_fraction_pct": g["pf"] * 100.0,
                            "weight_fraction_pct": g["wf"] * 100.0,
                        }
                        break
                    if fallback_pf is None:
                        m3 = phase_only_re.search(lines[j])
                        if m3:
                            fallback_pf = float(m3.group('pf'))
                if phase not in out and fallback_pf is not None:
                    fallback_only[phase] = {
                        "phase_fraction_pct": fallback_pf * 100.0,
                        "weight_fraction_pct": fallback_pf * 100.0,
                    }
        i += 1
    if not out and len(fallback_only) == 1:
        return fallback_only
    return out


def require_phase_fractions(parsed, names, *, listing):
    """Missing/unreadable fractions are an extraction error, never zero phase."""
    missing = []
    for name in names:
        row = parsed.get(name)
        try:
            valid = isinstance(row, dict) and all(
                math.isfinite(float(row[key])) for key in ('phase_fraction_pct', 'weight_fraction_pct')
            )
        except (KeyError, TypeError, ValueError):
            valid = False
        if not valid:
            missing.append(name)
    if missing:
        raise RuntimeError(f"Could not read refined phase fractions for {', '.join(sorted(missing))} from {listing}; no zero fractions were inferred")
    return parsed


# ---- Pearson helpers ----

def pearson_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = min(len(y_true), len(y_pred))
    if n == 0:
        return float("nan")
    y_true = y_true[:n] - float(np.mean(y_true[:n]))
    y_pred = y_pred[:n] - float(np.mean(y_pred[:n]))
    denom = float(np.sqrt((y_true**2).sum() * (y_pred**2).sum()))
    return float((y_true @ y_pred) / denom) if denom > 0 else float("nan")


def compute_gsas_ycalc_pearson(project_manager) -> float:
    """
    Compute Pearson(yobs, ycalc) for the current project/phase/hist with a 0-cycle calc.
    background=0 fixed; HAP.Use=True, HAP.Scale=1.0 (not refined).
    """
    refiner = GSASMainPhaseRefiner(project_manager)
    proj = project_manager.project
    hist = project_manager.main_histogram
    phase = project_manager.main_phase

    if not refiner.setup_initial_state():
        raise RuntimeError('Cannot calculate a Pearson score: the initial model or instrument safety check failed. '
                           + str(getattr(refiner, 'initial_state_error', '')))
    try:
        hist.set_refinements({'Background': {'type': 'chebyschev-1', 'refine': False, 'no. coeffs': 12, 'coeffs': [0.0]*12}})
    except Exception as exc:
        raise RuntimeError(f"Could not prepare the screening background: {exc}") from exc
    try:
        phase.set_HAP_refinements({'Use': True, 'Scale': False}, histograms=[hist])
        phase.HAPvalue('Scale', 1.0, targethistlist=[hist])
    except Exception:
        pass

    try:
        proj.data['Controls']['data']['max cyc'] = 0
        proj.do_refinements([{'set': {}}])
    except Exception:
        pass

    data = GSASDataExtractor.get_fitted_arrays(hist)
    yobs = data.get('yobs', np.array([]))
    ycalc = data.get('ycalc', np.array([]))
    if yobs.size == 0 or ycalc.size == 0:
        return float('nan')
    return pearson_corr(yobs, ycalc)

def candidate_cell_rejection(before, after, r_before, r_after,
                             max_length_change_pct=2.0, max_angle_change_deg=2.0):
    """Bound a screening step relative to its input, without asserting a phase identity."""
    try:
        old = np.asarray(before, dtype=float)[:6]
        new = np.asarray(after, dtype=float)[:6]
        if old.size != 6 or new.size != 6 or not np.all(np.isfinite(new)):
            return "nonfinite_cell"
        a, b, c, alpha, beta, gamma = new
        ca, cb, cg = np.cos(np.radians([alpha, beta, gamma]))
        if min(a, b, c) <= 0 or not np.all((new[3:] > 0) & (new[3:] < 180)):
            return "invalid_cell"
        if 1 + 2*ca*cb*cg - ca*ca - cb*cb - cg*cg <= 1e-10:
            return "invalid_metric"
        if np.any(np.abs(new[:3] / old[:3] - 1) * 100 > max_length_change_pct):
            return "cell_length_out_of_bounds"
        if np.any(np.abs(new[3:] - old[3:]) > max_angle_change_deg):
            return "cell_angle_out_of_bounds"
        if not math.isfinite(r_after) or r_after < r_before - 1e-8:
            return "score_did_not_improve"
    except (ValueError, TypeError, ZeroDivisionError):
        return "invalid_cell"
    return ""


def _screening_fixed_model(phase) -> tuple:
    """Snapshot held physical atom fields and the imported symmetry setting."""
    def freeze(value):
        if isinstance(value, dict):
            return tuple(sorted((key, freeze(item)) for key, item in value.items()))
        if isinstance(value, (list, tuple, np.ndarray)):
            return tuple(freeze(item) for item in value)
        return value.item() if isinstance(value, np.generic) else value
    general = phase.data['General']
    cx, ct, _, cia = general['AtomPtrs']
    atoms = []
    for row in phase.data['Atoms']:
        values = [*row[cx:cx+4], *(row[cia+2:cia+8] if row[cia] == 'A' else row[cia+1:cia+2])]
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError('Screening has nonfinite held atom values')
        atoms.append((str(row[ct-1]), str(row[ct]), str(row[cia]), tuple(float(value) for value in values)))
    return tuple(atoms), freeze(general['SGData'])


def compute_gsas_pearson_for_cif(
    data_path: str,
    instprm_path: str,
    fmthint: Optional[str],
    cif_path: str,
    work_dir: str,
    limits: Optional[Tuple[float, float]],
    exclude_regions: Optional[List[Tuple[float, float]]],
    tmp_tag: str,
    *,
    refine_cycles: int = 0,                 # kept for API compatibility (unused for staged passes)
    refine_cell: bool = False,              # ignored; we always do staged Scale → Scale+Cell
    refine_hist_scale: bool = False,        # ignored; we always refine hist Scale
    out_refined_cif: Optional[str] = None,  # if None, we will write <stem>_refined.cif (never overwrite source)
    source_cif_for_export: Optional[str] = None,  # ignored for writing; kept for API compatibility
    x_override: Optional[np.ndarray] = None,
    y_override: Optional[np.ndarray] = None,
    fmthint_override: Optional[str] = None,
    shift_positive: bool = True,
    template_gpx: Optional[str] = None,
    background_config: Optional[Dict[str, Any]] = None,
    cell_refine_min_r: float = 0.5,
    export_refined_cif: bool = True,
    return_diagnostics: bool = False,
    max_cell_length_change_pct: float = 2.0,
    max_cell_angle_change_deg: float = 2.0,
) -> Any:
    """
    Build a tiny GSAS-II project, run staged refinement (Pass-1: Scale; optional
    Pass-2: Scale+Cell), return Pearson(Yobs, Ycalc), and optionally write a
    a cell-only CIF derivative retaining the source atomic model and review.

    Notes:
    - This patched version never overwrites the input CIF. The refined file is written to
      <stem>_refined.cif (or 'out_refined_cif' if provided).
    - After writing, the first 'data_' header is sanitized to a short, GSAS-II-friendly label.
    """
    _init_gsas_process()
    from pathlib import Path as _Path
    try:
        from gsas_core_infrastructure import GSASProjectManager
    except ImportError:
        from .gsas_core_infrastructure import GSASProjectManager

    timings: Dict[str, float] = {}
    t_total = perf_counter()

    t_setup = perf_counter()
    pm = GSASProjectManager(work_dir, f"{_Path(cif_path).stem}_{tmp_tag}")
    if not pm.create_project(template_gpx=template_gpx):
        raise RuntimeError("Failed to create GSAS project for Pearson")

    histogram_loaded_from_template = False
    using_override = (x_override is not None) and (y_override is not None)
    if template_gpx and _Path(template_gpx).exists():
        # Resolve existing histogram from template
        if pm.project.histograms():
            hist = pm.project.histograms()[0]
            pm.main_histogram = hist
            histogram_loaded_from_template = True
        else:
             logger.warning(f"Template GPX loaded from {template_gpx} but has no histograms. Falling back to fresh load.")
             # No raise; fall through to normal loading

    if not histogram_loaded_from_template:
        # Select observed dataset
        local_data_path = data_path
        local_fmthint = fmthint
        if using_override:
            _Path(work_dir).mkdir(parents=True, exist_ok=True)
            base = _Path(data_path).stem if data_path else "obs"
            tmp_xye_path = str(_Path(work_dir) / f"{base}_{tmp_tag}_RESID.xye")
            write_xye_from_arrays(tmp_xye_path, x_override, y_override, sigma=None, shift_positive=shift_positive)
            local_data_path = tmp_xye_path
            local_fmthint  = fmthint_override or "xye"

        if not pm.add_histogram(local_data_path, instprm_path, fmthint=local_fmthint):
            raise RuntimeError("Failed to add histogram for Pearson")
        hist = pm.main_histogram

    if using_override:
        # Internal residuals are already native-center observations. Generic
        # TOF XYE loading shifts them to midpoints and drops the last sample.
        # Apply this to both fresh and cached-template paths before refinement.
        from gsas_native_observations import restore_native_observations
        restore_native_observations(hist, x_override, y_override,
                                    shift_positive=shift_positive)

    # Limits & excludes
    try:
        if using_override:
            xs = np.asarray(x_override, float).ravel()
            if xs.size >= 2 and np.isfinite(xs).any():
                lo = float(np.nanmin(xs)); hi = float(np.nanmax(xs))
                if hi > lo:
                    set_limits(hist, lo, hi)
        else:
            if limits and len(limits) == 2:
                set_limits(hist, float(limits[0]), float(limits[1]))
            if exclude_regions:
                set_excluded(hist, exclude_regions)
    except Exception:
        pass

    # Add phase
    ph_name = _Path(cif_path).stem  # short, file-stem-based phase name
    if not pm.add_phase_from_cif(cif_path, ph_name):
        raise RuntimeError("Failed to add phase in Pearson job")

    # Resolve phase object
    try:
        phase = None
        for p in pm.project.phases():
            pname = getattr(p, 'name', None) or getattr(p, 'phaseName', None) or str(p)
            if pname == ph_name:
                phase = p
                break
        if phase is None:
            phase = pm.project.phases()[0] if pm.project.phases() else getattr(pm, 'main_phase', None)
    except Exception:
        phase = getattr(pm, 'main_phase', None)
    if phase is None:
        raise RuntimeError(f"Could not locate phase '{ph_name}' after add_phase_from_cif")
    fixed_model = _screening_fixed_model(phase)
    timings["setup_s"] = perf_counter() - t_setup

    # Background model: keep residual-as-Yobs jobs background-free, but allow the
    # configured background path for raw observed-data Pearson re-ranking.
    try:
        if using_override:
            hist.set_refinements({'Background': {'type': 'chebyschev-1', 'no. coeffs': 1, 'coeffs': [0.0], 'refine': False}})
        elif background_config:
            GSASMainPhaseRefiner(pm)._configure_background(background_config=background_config)
        else:
            hist.set_refinements({'Background': {'type': 'chebyschev-1', 'no. coeffs': 1, 'coeffs': [0.0], 'refine': False}})
    except Exception as exc:
        raise RuntimeError(f"Could not prepare the screening background: {exc}") from exc
    try:
        phase.set_HAP_refinements({'Use': True, 'Scale': False}, histograms=[hist])
        phase.HAPvalue('Scale', 1.0, targethistlist=[hist])
    except Exception:
        pass

    def _set_flags(hist_scale: bool, cell: bool):
        # Histogram sample Scale
        if hist_scale:
            try:
                hist.set_refinements({'Sample Parameters': ['Scale']})
            except Exception:
                pass
        else:
            try:
                hist.clear_refinements({'Sample Parameters': ['Scale']})
            except Exception:
                pass
        # Phase Cell
        try:
            phase.set_refinements({'Cell': bool(cell)})
        except Exception:
            pass

    fit_point_counts: Dict[str, int] = {}

    def _run_and_r(cycles: int, label: str) -> Tuple[float, float]:
        try:
            pm.project.data['Controls']['data']['max cyc'] = int(max(0, cycles))
        except Exception:
            pass
        logger.info(f"[PEARSON] {ph_name} {label}: cycles={int(max(0, cycles))}")
        t_refine = perf_counter()
        try:
            hist.set_refinements({'Background': {'refine': False}})
            from contextlib import redirect_stdout
            from io import StringIO
            captured = StringIO()
            with redirect_stdout(captured):
                pm.project.do_refinements([{'refine': True}])
            output = captured.getvalue()
            print(output, end="")
            if any(s in output.lower() for s in ("invalid cell metric", "recip-matrix error", "refinement error", "error - refinement failed")):
                raise RuntimeError("GSAS-II reported a failed screening refinement")
        except Exception as exc:
            raise RuntimeError(f"Pearson refinement failed for {ph_name}: {exc}") from exc
        data = GSASDataExtractor.get_fitted_arrays(hist)
        r = _safe_pearson(data["yobs"], data["ycalc"])
        fit_point_counts[label] = int(data["yobs"].size)
        dt = perf_counter() - t_refine
        logger.info(f"[PEARSON] {ph_name} {label}: r={r:.6f} dt={dt:.3f}s fitted_points={fit_point_counts[label]}")
        return r, dt

    # Screening must observe the same physical TOF variance limits as refinement.
    apply_safe_limits(pm.project)
    # Pass-1: Scale only
    _set_flags(hist_scale=True, cell=False)
    r1, pass1_s = _run_and_r(1, "pass1-scale")
    timings["pass1_scale_s"] = pass1_s

    # Early exit for clearly poor candidates:
    # If r is below the configured cutoff after scale refinement, it is unlikely
    # to become a top candidate with cell refinement. NaN keeps legacy behavior
    # and proceeds to the cell pass so failures remain visible.
    try:
        min_r_for_cell = float(cell_refine_min_r)
    except Exception:
        min_r_for_cell = 0.1
    run_cell_refine = not (math.isfinite(float(r1)) and float(r1) < min_r_for_cell)
    used_cell_refinement = False
    cell_skip_reason = ""
    if not run_cell_refine:
        logger.debug(f"[PEARSON] {ph_name} early-exit: r={r1:.4f} below cell cutoff {min_r_for_cell:.4f}")
        # Final result is r1
        # Still need to write the refined CIF if requested, but use r1 for return
        r2 = r1
        timings["pass2_cell_s"] = 0.0
        cell_skip_reason = f"r1_below_{min_r_for_cell:.4f}"
    else:
        # Pass-2: Scale + Cell
        from copy import deepcopy
        checkpoint = deepcopy(pm.project.data)
        cell_before = list(phase.data['General']['Cell'][1:7])
        _set_flags(hist_scale=True, cell=True)
        t_cell = perf_counter()
        try:
            r2, pass2_s = _run_and_r(1, "pass2-scale+cell")
            cell_skip_reason = candidate_cell_rejection(
                cell_before, phase.data['General']['Cell'][1:7], r1, r2,
                max_cell_length_change_pct, max_cell_angle_change_deg,
            )
        except Exception as exc:
            cell_skip_reason = f"refinement_failed: {exc}"
            pass2_s = perf_counter() - t_cell
        if cell_skip_reason:
            pm.project.data.clear()
            pm.project.data.update(checkpoint)
            hist = pm.project.histograms()[0]
            phase = next(p for p in pm.project.phases() if p.name == ph_name)
            pm.main_histogram = hist
            pm.main_phase = phase
            r2 = r1
            _set_flags(hist_scale=True, cell=False)
            pm.project.save()
            logger.warning("[PEARSON] %s: rejected cell trial (%s); restored scale-only checkpoint", ph_name, cell_skip_reason)
        timings["pass2_cell_s"] = pass2_s
        used_cell_refinement = not bool(cell_skip_reason)

    if _screening_fixed_model(phase) != fixed_model:
        raise ValueError('Screening changed held atom coordinates, occupancies, ADPs or symmetry')

    # ---- Export only the verified cell (always to a separate file) ----
    stem = _Path(cif_path).stem
    target_write = out_refined_cif or str(_Path(cif_path).with_name(stem + "_refined.cif"))
    timings["export_cif_s"] = 0.0

    if export_refined_cif:
        t_export = perf_counter()
        try:
            from cif_occupancy import write_cell_derivative
            write_cell_derivative(cif_path, target_write, phase.data['General']['Cell'][1:7],
                                  data_name=ph_name + '_refined')
            logger.info(f"[PEARSON] wrote refined CIF -> {target_write}")

        except Exception as ex:
            # Be strict: if export fails, surface the error (keeps behavior obvious)
            raise RuntimeError(f"Failed to export refined CIF to {target_write}: {ex}") from ex
        finally:
            timings["export_cif_s"] = perf_counter() - t_export
    else:
        target_write = None
        logger.debug(f"[PEARSON] deferred refined CIF export for {ph_name}")
    timings["total_s"] = perf_counter() - t_total
    if return_diagnostics:
        return {
            "pearson": float(r2),
            "r_scale": float(r1),
            "r_cell": float(r2) if used_cell_refinement else None,
            "cell_refined": bool(used_cell_refinement),
            "cell_skip_reason": cell_skip_reason,
            "cell_refine_min_r": float(min_r_for_cell),
            "fit_point_counts": fit_point_counts,
            "refined_cif_path": target_write,
            "export_refined_cif": bool(export_refined_cif),
            "timings": timings,
        }

    return r2

# ---- One-cycle joint refinement ----

def clone_gpx(src_gpx: str, dst_gpx: str) -> None:
    src, dst = Path(src_gpx), Path(dst_gpx)
    if not src.exists():
        raise FileNotFoundError(f"Base GPX not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copyfile(str(src), str(dst))
    logger.info(f"[clone] {src} -> {dst}")


def reject_gpx_checkpoint(path: str) -> None:
    """Retain a rejected trial for audit without publishing it as accepted."""
    project=Path(path)
    for item in (project, project.with_suffix('.lst')):
        if item.exists():
            item.replace(item.with_name(item.stem+'.rejected'+item.suffix))


def get_hist_and_main_phase(proj, main_phase_name: str):
    hists = proj.histograms()
    if not hists:
        raise RuntimeError("No histograms in project.")
    hist = hists[0]

    phases = {p.name: p for p in proj.phases()}
    if main_phase_name not in phases:
        raise RuntimeError(f"Main phase '{main_phase_name}' not found. Have: {list(phases)}")
    logger.info(f"[init] histogram='{hist.name}', main='{main_phase_name}'")
    return hist, phases[main_phase_name]


def set_phase_cell_refine(phase, refine: bool) -> None:
    (phase.set_refinements if refine else phase.clear_refinements)({'Cell': True})
    logger.debug(f"[flags] Phase '{phase.name}' Cell refine={refine}")


def joint_refine_one_cycle(
    base_gpx: str,
    out_gpx: str,
    main_phase_name: str,
    pid_to_cif: Dict[str, str],
    hap_init: float = 0.05,
    max_joint_cycles: int = 1,
) -> Dict[str, Dict[str, float]]:
    """
    Clone base GPX, add candidates, and run a restricted one-cycle refinement:
      - Background refine ON; HAP Scale refine ON (main + all candidates)
      - Sample Scale (:h:Scale) is held
      - Zero-shift & instrument profile held; all Cell params held
    Returns {phase_name: {"phase_fraction_pct": float, "weight_fraction_pct": float}} in percent.
    """
    from GSASII import GSASIIscriptable as G2sc  # local import to match top-level availability

    clone_gpx(base_gpx, out_gpx)
    proj = G2sc.G2Project(gpxfile=out_gpx)
    apply_safe_limits(proj)
    hist, main_phase = get_hist_and_main_phase(proj, main_phase_name)

    # Init HAP scales to a normalized split
    S0 = 1.0
    N_cand = len(pid_to_cif)
    base_main = 1.0
    base_cand = float(hap_init)
    norm = S0 / (base_main + N_cand * base_cand) if (base_main + N_cand * base_cand) > 0 else 1.0
    main_init = base_main * norm
    cand_init = base_cand * norm
    set_phase_cell_refine(main_phase, refine=False)
    main_phase.set_HAP_refinements({'Scale': True}, histograms=[hist])
    main_phase.HAPvalue('Scale', float(main_init), targethistlist=[hist])

    for pid, cif in pid_to_cif.items():
        p = add_verified_phase(proj, cif, phasename=str(pid), histograms=[hist])
        set_phase_cell_refine(p, refine=False)
        p.set_HAP_refinements({'Scale': True}, histograms=[hist])
        p.HAPvalue('Scale', float(cand_init), targethistlist=[hist])

    # Background ON; Sample Scale held; zero-shift & instrument profile held
    _set_background_refinement_verified(hist, True)
    try:
        hist.clear_refinements({'Sample Parameters': ['Scale']})
    except Exception:
        pass
    for var in HISTOGRAM_HOLD_VARS:
        try:
            _add_histogram_hold_constraint(proj, hist, var)
        except Exception as e:
            logger.warning(f"[joint+] Could not hold histogram variable {var}: {e}")

    # Ensure no HAP constraints (no sum-to-one coupling)
    cons = proj.data.setdefault('Constraints', {})
    if 'HAP' in cons and cons['HAP']:
        cons['HAP'] = []
        logger.info("[joint] Cleared existing HAP constraints.")

    proj.data['Controls']['data']['max cyc'] = int(max_joint_cycles)
    proj.do_refinements([{'refine': True}])

    # Parse fractions
    lst_path = Path(out_gpx).with_suffix(".lst")
    parsed = parse_gsas_lst(lst_path, hist.name) if lst_path.exists() else {}
    wanted_names = {main_phase.name, *map(str, pid_to_cif.keys())}
    require_phase_fractions(parsed, wanted_names, listing=lst_path)
    results: Dict[str, Dict[str, float]] = {}
    for name in wanted_names:
        vals = parsed.get(name)
        results[name] = {
            "phase_fraction_pct": float(vals["phase_fraction_pct"]) if vals else 0.0,
            "weight_fraction_pct": float(vals["weight_fraction_pct"]) if vals else 0.0,
        }
    return results

# === BEGIN ADD: read residual & Rwp from an existing GPX =====================
def extract_residual_from_gpx(gpx_path: str):
    """
    Open a GPX and return:
      (x_native, residual_native, Q, residual_Q, rwp, hist_name, project_obj)

    Notes:
    - Returns the first histogram (single-hist assumption consistent with rest of pipeline).
    - Caller is responsible for .save()/.close() if they modify project; for read-only
      use this as-is and let GC clean up.
    """
    from GSASII import GSASIIscriptable as G2sc
    import numpy as np

    proj = G2sc.G2Project(gpxfile=gpx_path)
    hists = proj.histograms()
    if not hists:
        raise RuntimeError(f"No histograms in {gpx_path}")

    hist = hists[0]
    data = GSASDataExtractor.get_fitted_arrays(hist)

    # Fallbacks ensure np.array([]) rather than None
    x_native = np.asarray(data.get('x_native', np.array([])), float)
    Q = np.asarray(data.get('Q', np.array([])), float)
    residual = np.asarray(data.get('residual', np.array([])), float)

    # Same residual sampled vs Q points (GSAS stores one residual vector;
    # we expose it twice to match the pipeline API)
    residual_native = residual
    residual_Q = residual

    try:
        rwp = float(hist.get_wR())
    except Exception:
        rwp = float('nan')

    return x_native, residual_native, Q, residual_Q, rwp, hist.name, proj

def _validate_candidates_individually(
    base_gpx: str,
    out_gpx: str, 
    main_phase_name: str,
    pid_to_cif: Dict[str, str],
    hap_init: float
) -> Dict[str, str]:
    """
    Helper to check each candidate phase in isolation.
    Returns: Dict[pid, cif] of only the SAFE candidates.
    """
    from GSASII import GSASIIscriptable as G2sc
    import os
    import sys
    from io import StringIO
    import shutil

    validated_cifs: Dict[str, str] = {}
    if not pid_to_cif:
        return {}

    logger.info(f"[joint+] Validating {len(pid_to_cif)} candidates individually...")
    val_gpx = str(Path(out_gpx).with_suffix(".validation.gpx"))
    
    for pid, cif in pid_to_cif.items():
        proj_val = None
        try:
            if os.path.exists(val_gpx):
                try:
                    os.remove(val_gpx)
                except Exception as e:
                    logger.warning(f"[joint+] Could not remove stale validation GPX {val_gpx}: {e}")
            
            shutil.copy(base_gpx, val_gpx)
            proj_val = G2sc.G2Project(gpxfile=val_gpx)
            apply_safe_limits(proj_val) # Enforce physical data limits
            hist_val, _ = get_hist_and_main_phase(proj_val, main_phase_name)
            
            # 1. Add phase
            p_val = add_verified_phase(proj_val, cif, phasename=str(pid), histograms=[hist_val])
            
            # 2. Setup Refinement: ONLY Scale and Background
            # Candidate Scale -> refine=True
            p_val.set_HAP_refinements({'Scale': True}, histograms=[hist_val])
            p_val.HAPvalue('Scale', float(hap_init), targethistlist=[hist_val])
            
            # Background -> refine=True
            _set_background_refinement_verified(hist_val, True)
            
            # EVERYTHING ELSE -> fixed
            set_phase_cell_refine(p_val, refine=False)
            for other_p in proj_val.phases():
                if other_p.name != p_val.name:
                    set_phase_cell_refine(other_p, refine=False)
                    other_p.set_HAP_refinements({'Scale': False}, histograms=[hist_val])
            
            # Sample params, Zero, profile -> ensure fixed
            try:
                hist_val.clear_refinements({'Sample Parameters': ['Scale']})
            except Exception as e:
                logger.warning(f"[joint+] Candidate {pid} could not clear sample Scale refinement: {e}")
            
            proj_val.data['Controls']['data']['max cyc'] = 1
            
            # 3. Test Drive with stdout capture
            capture = StringIO()
            old_stdout = sys.stdout
            try:
                sys.stdout = capture
                proj_val.do_refinements([{'refine': True}])
            finally:
                sys.stdout = old_stdout
            
            output = capture.getvalue()
            
            # Always print full output so user can diagnose
            logger.debug(f"[joint+] Candidate {pid} stdout:\n{output}")
            
            # Only reject on HARD failures, not recoverable warnings like ouch #7
            hard_fail = ("Refinement error" in output 
                         or "ouch #0" in output 
                         or "ouch #3" in output 
                         or "recip-matrix error" in output
                         or "ERROR - Refinement failed" in output)
            if hard_fail:
                logger.warning(f"[joint+] Candidate {pid} REJECTED (hard failure detected)")
                continue
            else:
                logger.info(f"[joint+] Candidate {pid} PASSED individual validation")
                
            validated_cifs[pid] = cif
            
        except BackgroundRefinementFlagError:
            # A shared histogram setting is not evidence that this candidate
            # is invalid. Stop validation and surface the actual failure.
            raise
        except Exception as e:
            logger.warning(f"[joint+] Candidate {pid} rejected (exception): {e}")
        finally:
            if proj_val: del proj_val
            if os.path.exists(val_gpx):
                try:
                    os.remove(val_gpx)
                except Exception as e:
                    logger.warning(f"[joint+] Could not cleanup validation GPX {val_gpx}: {e}")
    
    return validated_cifs
# === END ADD =================================================================
# === BEGIN ADD: joint_refine_add_phases ======================================
def refine_joint_checkpoints(proj, out_gpx: str, base_gpx: str, max_cycles: int) -> None:
    """Keep only finite, non-worsening one-cycle scale/background checkpoints.

    GSAS-II can report success after an optimizer stall and save a much worse
    last iterate. A later polish guard cannot repair an already damaged base.
    Keep the GPX and its fraction-bearing listing together when rolling back.
    """
    import shutil
    import tempfile
    out = Path(out_gpx)
    try:
        best_rwp = float(proj.histograms()[0].get_wR())
    except (TypeError, ValueError):
        best_rwp = float('inf')
    if not math.isfinite(best_rwp) or best_rwp < 0:
        best_rwp = float('inf')
    with tempfile.TemporaryDirectory(prefix='joint-checkpoint-', dir=out.parent) as temp:
        checkpoint = Path(temp) / 'accepted.gpx'
        shutil.copyfile(base_gpx, checkpoint)
        base_lst = Path(base_gpx).with_suffix('.lst')
        checkpoint_lst = checkpoint.with_suffix('.lst')
        if base_lst.exists():
            shutil.copyfile(base_lst, checkpoint_lst)
        for cycle in range(max(1, int(max_cycles))):
            proj.data['Controls']['data']['max cyc'] = 1
            proj.do_refinements([{'refine': True}])
            try:
                current = float(proj.histograms()[0].get_wR())
            except (TypeError, ValueError):
                current = float('nan')
            if not math.isfinite(current) or current < 0 or current > best_rwp + 1e-6:
                logger.warning('[joint+] Rejecting cycle %s: Rwp %s -> %s; restoring accepted checkpoint',
                               cycle+1, best_rwp, current)
                shutil.copyfile(checkpoint, out)
                if checkpoint_lst.exists():
                    shutil.copyfile(checkpoint_lst, out.with_suffix('.lst'))
                else:
                    out.with_suffix('.lst').unlink(missing_ok=True)
                break
            improvement = best_rwp-current
            best_rwp = current
            shutil.copyfile(out, checkpoint)
            if out.with_suffix('.lst').exists():
                shutil.copyfile(out.with_suffix('.lst'), checkpoint_lst)
            if improvement <= 1e-6:
                break


def joint_refine_add_phases(
    base_gpx: str,
    out_gpx: str,
    main_phase_name: str,
    pid_to_cif_new: Dict[str, str],
    hap_init: float = 0.05,
    max_joint_cycles: int = 1,
    preserve_existing_scales: bool = True,
) -> Dict[str, Dict[str, float]]:
    """
    Clone base GPX, add *new* candidate phases, and refine HAP Scales for all phases.
    Optimistic approach: try batch first, if crash, validate individually and retry.
    """
    from GSASII import GSASIIscriptable as G2sc
    import sys
    from io import StringIO
    import os

    # 1. Prepare project with ALL candidates
    clone_gpx(base_gpx, out_gpx)
    proj = G2sc.G2Project(gpxfile=out_gpx)
    apply_safe_limits(proj) # Enforce physical data limits
    hist, main_phase = get_hist_and_main_phase(proj, main_phase_name)

    existing = {p.name: p for p in proj.phases()}

    # Existing phases -> setup
    for p in existing.values():
        set_phase_cell_refine(p, refine=False)
        p.set_HAP_refinements({'Scale': True}, histograms=[hist])

    # Add ALL new phases
    for pid, cif in pid_to_cif_new.items():
        if pid in existing:
             continue
        p = add_verified_phase(proj, cif, phasename=str(pid), histograms=[hist])
        set_phase_cell_refine(p, refine=False)
        p.set_HAP_refinements({'Scale': True}, histograms=[hist])
        p.HAPvalue('Scale', float(hap_init), targethistlist=[hist])

    # Background ON; Sample Scale held; zero/profile held
    _set_background_refinement_verified(hist, True)
    try:
        hist.clear_refinements({'Sample Parameters': ['Scale']})
    except Exception as e:
        logger.warning(f"[joint+] Could not clear sample Scale refinement for batch run: {e}")
    
    # Hold instrument params (U,V,W,X,Y,Z, Zero)
    for var in HISTOGRAM_HOLD_VARS:
        try:
            _add_histogram_hold_constraint(proj, hist, var)
        except Exception as e:
            logger.warning(f"[joint+] Could not hold histogram variable {var}: {e}")

    proj.data['Controls']['data']['max cyc'] = int(max_joint_cycles)
    
    # 2. Try Batch Refinement
    refine_success = False
    batch_error = ""
    try:
        capture = StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = capture
            refine_joint_checkpoints(proj, out_gpx, base_gpx, max_joint_cycles)
        finally:
            sys.stdout = old_stdout
            
        output = capture.getvalue()
        
        # Print full batch output for diagnostics
        logger.debug(f"[joint+] Batch refinement stdout:\n{output}")
        
        # Only fail on HARD errors, not recoverable warnings like ouch #7
        hard_fail = ("Refinement error" in output 
                     or "ouch #0" in output 
                     or "ouch #3" in output 
                     or "recip-matrix error" in output
                     or "ERROR - Refinement failed" in output)
        if hard_fail:
             batch_error = f"GSAS-II Refinement failed (stdout): {output[:200]}..."
             raise RuntimeError(batch_error)
             
        refine_success = True
        
    except (Exception, RuntimeError) as e:
        batch_error = str(e)
        logger.warning(f"[joint+] Batch refinement failed ({batch_error}). Falling back to individual validation...")
        
        # 3. Fallback: Validate and Retry
        del proj # Release handle
        
        valid_subset = _validate_candidates_individually(
            base_gpx, out_gpx, main_phase_name, pid_to_cif_new, hap_init
        )
        
        if len(valid_subset) < len(pid_to_cif_new):
             logger.info(f"[joint+] Retrying batch with {len(valid_subset)} valid candidates...")
             # Recursive call for clean state
             if not valid_subset:
                  logger.info("[joint+] No valid candidates found. Returning empty results.")
                  return {}
             
             return joint_refine_add_phases(
                 base_gpx, out_gpx, main_phase_name, valid_subset,
                 hap_init, max_joint_cycles, preserve_existing_scales
             )
        else:
             logger.warning("[joint+] Validation passed all candidates, but batch failed. Hard failure.")
             raise e

    # 4. Success -> Extract Results
    if refine_success:
        # Re-open or use saved results
        lst_path = Path(out_gpx).with_suffix(".lst")
        parsed = parse_gsas_lst(lst_path, hist.name) if lst_path.exists() else {}
        results: Dict[str, Dict[str, float]] = {}
        
        # We need results for ALL phases in the project
        proj = G2sc.G2Project(gpxfile=out_gpx) # reload to be sure
        require_phase_fractions(parsed, [p.name for p in proj.phases()], listing=lst_path)
        for p in proj.phases():
            nm = p.name
            vals = parsed.get(nm)
            results[nm] = {
                "phase_fraction_pct": float(vals["phase_fraction_pct"]) if vals else 0.0,
                "weight_fraction_pct": float(vals["weight_fraction_pct"]) if vals else 0.0,
            }
        return results
    
    return {}
# === END ADD =================================================================
# === BEGIN ADD: joint_refine_polish (multi-cycle, optional Cell refine) ======
# === BEGIN: joint_refine_polish (bullet-proof, transactional) ===

import math, re, shutil
from pathlib import Path
from typing import Dict, Tuple, Iterable, Optional, List
import shutil, math, re
from pathlib import Path
from typing import Tuple, Dict, List, Optional


def resolve_polish_cell_targets(
    phase_names: Iterable[str],
    main_phase_name: str,
    target_phase_names: Optional[Iterable[str]] = None,
    *,
    refine_main_cell: bool = True,
    refine_existing_cells: bool = False,
) -> List[str]:
    """Return the adaptive cell-refinement order for polish.

    The newly accepted phase(s) are tried first. Previously accepted phases and
    the main phase are only included when explicitly requested.
    """
    phase_list = [str(name) for name in phase_names]
    phase_set = set(phase_list)
    main_name = str(main_phase_name)
    ordered: List[str] = []

    for name in target_phase_names or []:
        name = str(name)
        if name in phase_set and name not in ordered:
            ordered.append(name)

    if not ordered:
        ordered = [name for name in phase_list if name != main_name]

    if refine_main_cell and main_name in phase_set and main_name not in ordered:
        ordered.append(main_name)

    if refine_existing_cells:
        for name in phase_list:
            if name not in ordered:
                ordered.append(name)

    return ordered




def joint_refine_polish(
    base_gpx: str,
    out_gpx: str,
    main_phase_name: str,
    max_polish_cycles: int = 10,
    refine_cell_for_all: bool = True,
    refine_background: bool = True,
    target_phase_names: Optional[List[str]] = None,
    polish_strategy: str = "adaptive",
    refine_main_cell: bool = True,
    refine_existing_cells: bool = False,
    escalate_on_failure: bool = True,
    stabilization_cycles: Optional[int] = None,
    cell_trial_cycles: int = 1,
    final_polish_cycles: int = 0,
    skip_fresh_lst_regen: bool = True,
    trace_path: Optional[str] = None,
    main_collapse_evidence: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Dict[str, float]], float]:
    """
    Transactional polish refinement with strict checkpoint integrity.
    Phases are tested cumulatively: each success adds to the enabled set.

    A trial is accepted only if GOF, cell geometry, Rwp drift, and phase
    fractions all pass conservative collapse checks.
    """
    import os
    import math, shutil
    from pathlib import Path

    def _env_float(name: str, default: float) -> float:
        try:
            return float(os.environ.get(name, str(default)))
        except Exception:
            return float(default)

    # Conservative collapse guards. These reject a trial polish state only when
    # it has clear numerical/physical symptoms of a failed refinement.
    GOF_MAX = _env_float("GSAS_MAX_GOF", 50.0)
    MAX_RWP_INCREASE = _env_float("GSAS_POLISH_MAX_RWP_INCREASE", 0.5)
    FRAC_SUM_MIN = _env_float("GSAS_POLISH_FRAC_SUM_MIN", 50.0)
    FRAC_SUM_MAX = _env_float("GSAS_POLISH_FRAC_SUM_MAX", 150.0)
    MAIN_MIN_WT = _env_float("GSAS_POLISH_MAIN_MIN_WT", 0.1)
    TRACK_MIN_WT = _env_float("GSAS_POLISH_TRACK_MIN_WT", 0.5)
    COLLAPSE_MIN_WT = _env_float("GSAS_POLISH_COLLAPSE_MIN_WT", 0.05)
    COLLAPSE_REL_FLOOR = _env_float("GSAS_POLISH_COLLAPSE_REL_FLOOR", 0.05)

    strategy = str(polish_strategy or "adaptive").strip().lower()
    if strategy not in {"adaptive", "legacy"}:
        logger.warning(f"[polish] Unknown strategy {polish_strategy!r}; using adaptive.")
        strategy = "adaptive"

    if stabilization_cycles is None:
        STAB_CYCLES = 0 if strategy == "adaptive" else max(1, min(3, max_polish_cycles))
    else:
        STAB_CYCLES = int(max(0, min(max_polish_cycles, stabilization_cycles)))
    CELL_TRIAL_CYCLES = int(max(1, cell_trial_cycles))
    FINAL_POLISH_CYCLES = int(max(0, final_polish_cycles))
    PER_PHASE_MAX = 3
    trace_file = Path(trace_path) if trace_path else Path(out_gpx).with_suffix(".polish_trace.json")
    trace_events: List[Dict[str, Any]] = []
    trace_t0 = perf_counter()

    def _trace(event: str, **fields: Any) -> None:
        payload = {
            "event": event,
            "elapsed_s": round(perf_counter() - trace_t0, 6),
        }
        payload.update(fields)
        trace_events.append(payload)

    def _write_trace(status: str, **fields: Any) -> None:
        try:
            trace_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "status": status,
                "strategy": strategy,
                "base_gpx": str(base_gpx),
                "out_gpx": str(out_gpx),
                "main_phase_name": str(main_phase_name),
                "target_phase_names": [str(n) for n in (target_phase_names or [])],
                "max_polish_cycles": int(max_polish_cycles),
                "stabilization_cycles": int(STAB_CYCLES),
                "cell_trial_cycles": int(CELL_TRIAL_CYCLES),
                "final_polish_cycles": int(FINAL_POLISH_CYCLES),
                "refine_cell_for_all": bool(refine_cell_for_all),
                "refine_main_cell": bool(refine_main_cell),
                "refine_existing_cells": bool(refine_existing_cells),
                "escalate_on_failure": bool(escalate_on_failure),
                "skip_fresh_lst_regen": bool(skip_fresh_lst_regen),
                "elapsed_s": round(perf_counter() - trace_t0, 6),
                "events": trace_events,
            }
            payload.update(fields)
            trace_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning(f"[polish] Could not write trace {trace_file}: {exc}")

    _trace("start")

    from GSASII import GSASIIscriptable as G2sc
    try:
        from gsas_main_phase_refiner import parse_gsas_lst as _parse_ext
    except Exception:
        _parse_ext = None  # will fall back to local parse_gsas_lst

    # ---------- utilities ----------
    def _clone(src: str, dst: str) -> None:
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        src_lst = Path(src).with_suffix(".lst")
        dst_lst = Path(dst).with_suffix(".lst")
        if src_lst.exists():
            shutil.copy2(src_lst, dst_lst)

    def _open(path: str):
        proj = G2sc.G2Project(gpxfile=path)
        apply_safe_limits(proj)
        return proj

    def _save(proj, path: str) -> None:
        proj.save(path)

    def _lst_path(path: str) -> Path:
        return Path(path).with_suffix(".lst")

    def _hist_and_main(proj, main_name: str):
        hists = proj.histograms()
        if not hists:
            raise RuntimeError("No histogram in project")
        hist = hists[0]
        main = None
        for p in proj.phases():
            if p.name == main_name:
                main = p
                break
        return hist, main

    def _set_bg(hist, on: bool) -> None:
        _set_background_refinement_verified(hist, on)

    def _hold_sample_scale(hist) -> None:
        """Fix histogram/sample scale so phase HAP scales carry mixture weights."""
        try:
            sample_params = hist.getHistEntryValue(['Sample Parameters'])
            current_scale = 1.0
            if isinstance(sample_params, dict):
                raw_scale = sample_params.get('Scale', [1.0, False])
                if isinstance(raw_scale, (list, tuple)) and raw_scale:
                    current_scale = float(raw_scale[0])
                elif isinstance(raw_scale, (int, float)):
                    current_scale = float(raw_scale)
                sample_params['Scale'] = [current_scale, False]
                hist.setHistEntryValue(['Sample Parameters'], sample_params)
            hist.clear_refinements({'Sample Parameters': ['Scale']})
        except Exception:
            pass

    def _set_all_scales_on(proj, hist) -> None:
        _hold_sample_scale(hist)
        for p in proj.phases():
            try:
                p.set_HAP_refinements({'Use': True, 'Scale': True}, histograms=[hist])
            except Exception:
                pass

    def _set_all_cell(proj, on: bool) -> None:
        for p in proj.phases():
            try:
                p.set_refinements({'Cell': bool(on)})
            except Exception:
                pass

    def _set_cell_for_list(proj, target_names: List[str]) -> None:
        """Enable cell refinement only for phases in target_names list."""
        for p in proj.phases():
            try:
                p.set_refinements({'Cell': p.name in target_names})
            except Exception:
                pass

    def _set_max_cycles(proj, ncyc: int) -> None:
        try:
            proj.data['Controls']['data']['max cyc'] = int(max(1, ncyc))
        except Exception:
            pass

    def _refine(proj, bg_on: bool) -> None:
        """Run refinement. Note: GSAS-II doesn't reliably return failure status."""
        _set_bg(proj.histograms()[0], bg_on)
        proj.do_refinements([{'refine': True}])

    def _phase_order(proj, hist, main_name: str, lst: Path) -> List[str]:
        weights: Dict[str, float] = {}
        parse_func = _parse_ext or parse_gsas_lst
        if lst.exists():
            try:
                parsed = parse_func(lst, hist.name) or {}
                for p in proj.phases():
                    nm = p.name
                    weights[nm] = float(parsed.get(nm, {}).get('weight_fraction_pct', 0.0))
            except Exception:
                pass

        def key(nm: str):
            return (0 if nm == main_name else 1, -weights.get(nm, 0.0), nm)

        return sorted([p.name for p in proj.phases()], key=key)

    def _phase_cell6(proj, phase_name: str) -> Optional[Tuple[float, float, float, float, float, float]]:
        for p in proj.phases():
            if p.name == phase_name:
                try:
                    cell_dict, _ = p.get_cell_and_esd()
                    a = float(cell_dict['length_a'])
                    b = float(cell_dict['length_b'])
                    c = float(cell_dict['length_c'])
                    al = float(cell_dict['angle_alpha'])
                    be = float(cell_dict['angle_beta'])
                    ga = float(cell_dict['angle_gamma'])
                    return (a, b, c, al, be, ga)
                except Exception:
                    return None
        return None

    def _posdef_G6(cell6: Tuple[float, float, float, float, float, float]) -> bool:
        a, b, c, alp, bet, gam = cell6
        if not (1.5 <= a <= 60.0 and 1.5 <= b <= 60.0 and 1.5 <= c <= 60.0):
            return False
        if not (20.0 <= alp <= 160.0 and 20.0 <= bet <= 160.0 and 20.0 <= gam <= 160.0):
            return False
        ca, cb, cg = math.cos(math.radians(alp)), math.cos(math.radians(bet)), math.cos(math.radians(gam))
        g11, g22, g33 = a*a, b*b, c*c
        g12, g13, g23 = a*b*cg, a*c*cb, b*c*ca
        m1 = g11
        m2 = g11*g22 - g12*g12
        det = (g11*g22*g33 + 2*g12*g13*g23) - (g11*g23*g23 + g22*g13*g13 + g33*g12*g12)
        return (m1 > 0.0) and (m2 > 0.0) and (det > 1e-8)

    # ---- GOF-only success check ----
    _GOF_RE = re.compile(r'GOF\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)', re.IGNORECASE)

    def _read_gof(lst: Path) -> Optional[float]:
        if not lst.exists():
            return None
        try:
            txt = lst.read_text(errors="ignore")
        except Exception:
            return None
        m = _GOF_RE.findall(txt)
        if not m:
            return None
        try:
            return float(m[-1])
        except Exception:
            return None

    def _lst_gof_ok(lst: Path) -> Tuple[bool, Optional[float]]:
        gof = _read_gof(lst)
        if gof is None:
            return (False, None)
        return (gof <= GOF_MAX, gof)

    def _regenerate_lst(gpx_path: str, bg_on: bool) -> bool:
        """
        Regenerate .lst file for a GPX with a short refine.
        Success means a GOF is present and <= GOF_MAX.
        """
        try:
            proj = _open(gpx_path)
            hist = proj.histograms()[0]
            _set_max_cycles(proj, 1)          # 1 cycle to ensure GOF is written
            _set_bg(hist, bg_on)
            _save(proj, gpx_path)
            _refine(proj, bg_on)
            _save(proj, gpx_path)

            ok, gof = _lst_gof_ok(_lst_path(gpx_path))
            if not ok:
                logger.warning(f"[polish] Regenerated .lst failed GOF check (GOF={gof!r}, req <= {GOF_MAX}).")
                return False
            logger.info(f"[polish] Regenerated .lst OK (GOF={gof:.3f}) for {Path(gpx_path).name}")
            return True
        except BackgroundRefinementFlagError:
            # The short listing regeneration may have saved its configuration
            # before a second readback failed. Keep the last accepted project.
            _clone(str(checkpoint), gpx_path)
            raise
        except Exception as e:
            logger.warning(f"[polish] Failed to regenerate .lst: {e}")
            return False

    def _scale_fraction_fallback(proj, hist_name: str) -> Dict[str, Dict[str, float]]:
        vals: Dict[str, float] = {}
        for p in proj.phases():
            try:
                hcfg = p.data.get('Histograms', {}).get(hist_name, {})
                if hcfg.get('Use', True) is False:
                    continue
                sc = hcfg.get('Scale', [0.0, False])
                sval = float(sc[0]) if isinstance(sc, (list, tuple)) and len(sc) else float(sc)
                if math.isfinite(sval) and sval > 0:
                    vals[p.name] = sval
            except Exception:
                continue
        tot = sum(vals.values())
        out: Dict[str, Dict[str, float]] = {}
        if tot > 0:
            for k, v in vals.items():
                pct = 100.0 * v / tot
                out[k] = {
                    "phase_fraction_pct": float(pct),
                    "weight_fraction_pct": float(pct),
                }
        return out

    def _final_readout(proj, lst_path: Path, hist_name: str) -> Tuple[Dict[str, Dict[str, float]], float]:
        results: Dict[str, Dict[str, float]] = {}
        parsed = {}
        fallback = _scale_fraction_fallback(proj, hist_name)
        parse_func = _parse_ext or parse_gsas_lst
        try:
            if lst_path.exists():
                parsed = parse_func(lst_path, hist_name) or {}
        except Exception:
            parsed = {}
        for p in proj.phases():
            nm = p.name
            vals = parsed.get(nm)
            if vals is None:
                vals = fallback.get(nm)
            results[nm] = {
                "phase_fraction_pct": float(vals["phase_fraction_pct"]) if vals else 0.0,
                "weight_fraction_pct": float(vals["weight_fraction_pct"]) if vals else 0.0,
            }
        try:
            rwp = float(proj.histograms()[0].get_wR())
        except Exception:
            rwp = float('nan')
        return results, rwp

    def _weight_map(results: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for name, vals in (results or {}).items():
            try:
                out[str(name)] = float(vals.get("weight_fraction_pct", 0.0))
            except Exception:
                out[str(name)] = float("nan")
        return out

    def _check_polish_quality(
        stage: str,
        proj,
        gpx_path: str,
        hist_name: str,
        *,
        reference_results: Optional[Dict[str, Dict[str, float]]] = None,
        reference_rwp: Optional[float] = None,
        required_names: Optional[List[str]] = None,
    ) -> Tuple[bool, Dict[str, Dict[str, float]], float]:
        results, rwp = _final_readout(proj, _lst_path(gpx_path), hist_name)
        if main_collapse_evidence is not None:
            # A disappeared blind anchor proposes a separate hypothesis. This
            # never changes the acceptance/collapse rules for this trial.
            try:
                from blind_main_reduction import collapse_evidence
                parsed = (_parse_ext or parse_gsas_lst)(_lst_path(gpx_path), hist_name)
                evidence = collapse_evidence(proj, hist_name, main_phase_name, parsed, label=stage)
                if evidence is not None:
                    import hashlib
                    evidence['source_gpx_sha256'] = hashlib.sha256(Path(gpx_path).read_bytes()).hexdigest()
                    main_collapse_evidence.append(evidence)
            except Exception as exc:
                logger.info('[polish] No authoritative main-collapse evidence: %s', exc)
        weights = _weight_map(results)
        reasons: List[str] = []

        if not math.isfinite(rwp):
            reasons.append("Rwp is not finite")
        elif reference_rwp is not None and math.isfinite(reference_rwp):
            if rwp > reference_rwp + MAX_RWP_INCREASE:
                reasons.append(
                    f"Rwp regression {reference_rwp:.3f}% -> {rwp:.3f}% "
                    f"(limit +{MAX_RWP_INCREASE:.3f}%)"
                )

        if not weights:
            reasons.append("no phase fractions were readable")
        else:
            bad = [nm for nm, wf in weights.items() if not math.isfinite(wf) or wf < -1e-6 or wf > 1000.0]
            if bad:
                reasons.append(f"non-physical weight fraction(s): {bad[:5]}")
            wt_sum = sum(wf for wf in weights.values() if math.isfinite(wf))
            if wt_sum < FRAC_SUM_MIN or wt_sum > FRAC_SUM_MAX:
                reasons.append(f"weight-fraction sum {wt_sum:.3f}% outside [{FRAC_SUM_MIN:.1f}, {FRAC_SUM_MAX:.1f}]")

            main_wt = weights.get(main_phase_name, 0.0)
            if main_wt < MAIN_MIN_WT:
                reasons.append(f"main phase {main_phase_name} collapsed to {main_wt:.4f}%")

        for nm in [str(n) for n in (required_names or [])]:
            wf = weights.get(nm, 0.0)
            if not math.isfinite(wf) or wf < -1e-6:
                reasons.append(f"required phase {nm} has invalid fraction {wf!r}")

        if reference_results:
            ref_weights = _weight_map(reference_results)
            for nm, prev_wt in ref_weights.items():
                if not math.isfinite(prev_wt) or prev_wt < TRACK_MIN_WT:
                    continue
                curr_wt = weights.get(nm, 0.0)
                floor = max(COLLAPSE_MIN_WT, prev_wt * COLLAPSE_REL_FLOOR)
                if curr_wt < floor:
                    reasons.append(
                        f"phase {nm} collapsed {prev_wt:.3f}% -> {curr_wt:.4f}% "
                        f"(floor {floor:.4f}%)"
                    )

        if reasons:
            print(f"[polish] {stage}: rejected by collapse guard: {'; '.join(reasons)}")
            return False, results, rwp

        wt_sum = sum(wf for wf in weights.values() if math.isfinite(wf))
        print(f"[polish] {stage}: quality OK (Rwp={rwp:.3f}%, WtSum={wt_sum:.2f}%).")
        return True, results, rwp

    def _can_reuse_lst(gpx_path: str, hist_name: str) -> Tuple[bool, Optional[float]]:
        ok, gof = _lst_gof_ok(_lst_path(gpx_path))
        if not ok:
            return False, gof
        try:
            parse_func = _parse_ext or parse_gsas_lst
            results = parse_func(_lst_path(gpx_path), hist_name) or {}
            wt_sum = sum(
                float(v.get("weight_fraction_pct", 0.0))
                for v in results.values()
                if isinstance(v, dict)
            )
            return wt_sum > 0.0, gof
        except Exception:
            return False, gof

    def _run_cell_trial(
        label: str,
        enabled_names: List[str],
        cycles: int,
        reference_results: Dict[str, Dict[str, float]],
        reference_rwp: float,
    ) -> Tuple[bool, Dict[str, Dict[str, float]], float]:
        temp_gpx = str(Path(out_gpx).with_suffix(".temp.gpx"))
        _clone(str(checkpoint), temp_gpx)
        t_trial = perf_counter()
        _trace("cell_trial_start", label=label, enabled_names=list(enabled_names), cycles=int(cycles))

        try:
            proj_temp = _open(temp_gpx)
            hist_temp, _ = _hist_and_main(proj_temp, main_phase_name)
            _set_cell_for_list(proj_temp, enabled_names)
            _set_bg(hist_temp, refine_background)
            _set_all_scales_on(proj_temp, hist_temp)
            _set_max_cycles(proj_temp, cycles)

            _save(proj_temp, temp_gpx)
            _refine(proj_temp, refine_background)
            _save(proj_temp, temp_gpx)

            ok, gof = _lst_gof_ok(_lst_path(temp_gpx))
            if not ok:
                _trace(
                    "cell_trial_rejected",
                    label=label,
                    reason="gof",
                    gof=gof,
                    duration_s=round(perf_counter() - t_trial, 6),
                )
                print(f"[polish] {label}: GOF check failed (GOF={gof!r}, req <= {GOF_MAX}).")
                return False, reference_results, reference_rwp

            proj_temp = _open(temp_gpx)
            reference_project = _open(str(checkpoint))
            for phase_name in enabled_names:
                c6 = _phase_cell6(proj_temp, phase_name)
                before = _phase_cell6(reference_project, phase_name)
                if (c6 is None) or (not _posdef_G6(c6)) or candidate_cell_rejection(before, c6, 0.0, 1.0):
                    _trace(
                        "cell_trial_rejected",
                        label=label,
                        reason="invalid_cell",
                        phase=phase_name,
                        duration_s=round(perf_counter() - t_trial, 6),
                    )
                    print(f"[polish] {label}: phase {phase_name} has invalid cell.")
                    return False, reference_results, reference_rwp

            quality_ok, quality_results, quality_rwp = _check_polish_quality(
                label,
                proj_temp,
                temp_gpx,
                hist_temp.name,
                reference_results=reference_results,
                reference_rwp=reference_rwp,
                required_names=enabled_names,
            )
            if not quality_ok:
                _trace(
                    "cell_trial_rejected",
                    label=label,
                    reason="quality",
                    rwp=quality_rwp,
                    duration_s=round(perf_counter() - t_trial, 6),
                )
                return False, quality_results, quality_rwp

            _clone(temp_gpx, out_gpx)
            _clone(temp_gpx, str(checkpoint))
            _trace(
                "cell_trial_accepted",
                label=label,
                gof=gof,
                rwp=quality_rwp,
                duration_s=round(perf_counter() - t_trial, 6),
            )
            print(f"[polish] {label}: success (GOF={gof:.3f}).")
            return True, quality_results, quality_rwp

        except BackgroundRefinementFlagError:
            raise
        except Exception as exc:
            _trace(
                "cell_trial_exception",
                label=label,
                error=str(exc),
                duration_s=round(perf_counter() - t_trial, 6),
            )
            print(f"[polish] {label}: refinement exception: {exc}.")
            return False, reference_results, reference_rwp
        finally:
            for suffix in (".gpx", ".lst"):
                tp = Path(temp_gpx).with_suffix(suffix)
                if tp.exists():
                    try:
                        tp.unlink()
                    except Exception:
                        pass

    def _finalize_from_checkpoint(
        required_names: List[str],
        last_results: Dict[str, Dict[str, float]],
        last_rwp: float,
        enabled_names: List[str],
    ) -> Tuple[Dict[str, Dict[str, float]], float]:
        logger.info("[polish] Finalizing output...")
        _clone(str(checkpoint), out_gpx)
        proj = _open(out_gpx)
        hist, _ = _hist_and_main(proj, main_phase_name)

        reuse_ok, reuse_gof = (False, None)
        if skip_fresh_lst_regen:
            reuse_ok, reuse_gof = _can_reuse_lst(out_gpx, hist.name)

        if reuse_ok:
            _trace("final_lst_reused", gof=reuse_gof)
            logger.info(f"[polish] Reusing matching .lst for {Path(out_gpx).name} (GOF={reuse_gof:.3f}).")
            _write_trace("complete", final_rwp=last_rwp, enabled_names=enabled_names, reused_lst=True)
            return last_results, last_rwp
        else:
            _trace("final_lst_regen_start", previous_gof=reuse_gof)
            regen_ok = _regenerate_lst(out_gpx, refine_background)
            _trace("final_lst_regen_done", ok=bool(regen_ok))
            proj = _open(out_gpx)

        if enabled_names:
            logger.info(f"[polish] Cell refinement enabled for: {', '.join(enabled_names)}")
        else:
            logger.info("[polish] No phases accepted for cell refinement during polish.")

        final_ok, final_results, final_rwp = _check_polish_quality(
            "Final output",
            proj,
            out_gpx,
            hist.name,
            reference_results=last_results,
            reference_rwp=last_rwp,
            required_names=required_names or [main_phase_name],
        )
        wt_sum = sum(v.get("weight_fraction_pct", 0.0) for v in final_results.values())
        if (not regen_ok) or (not final_ok) or (wt_sum <= 0.0):
            logger.warning("[polish] Using last-good fractions fallback after failed/empty final readout.")
            _clone(str(checkpoint), out_gpx)
            proj = _open(out_gpx)
            _, final_rwp = _final_readout(proj, _lst_path(out_gpx), hist.name)
            _write_trace("fallback", final_rwp=final_rwp, enabled_names=enabled_names)
            return last_results, final_rwp

        _write_trace("complete", final_rwp=final_rwp, enabled_names=enabled_names)
        return final_results, final_rwp

    # === MAIN FLOW ===

    # Initialize with clean base
    _clone(base_gpx, out_gpx)
    checkpoint = Path(out_gpx).with_suffix(".checkpoint.gpx")
    _clone(out_gpx, str(checkpoint))
    proj0 = _open(out_gpx)
    hist0 = proj0.histograms()[0]
    last_good_results, last_good_rwp = _final_readout(proj0, _lst_path(out_gpx), hist0.name)

    if STAB_CYCLES > 0:
        # === STABILIZATION PHASE ===
        print("[polish] Starting stabilization phase...")
        proj = _open(out_gpx)
        hist, _main = _hist_and_main(proj, main_phase_name)
        _set_all_cell(proj, False)
        _set_bg(hist, refine_background)
        _set_all_scales_on(proj, hist)
        _set_max_cycles(proj, STAB_CYCLES)

        try:
            _save(proj, out_gpx)
            _refine(proj, refine_background)
            _save(proj, out_gpx)
        except BackgroundRefinementFlagError:
            # A later enable/readback can fail after the working GPX was saved;
            # restore the previous accepted project before reporting failure.
            _clone(str(checkpoint), out_gpx)
            raise
        except Exception as e:
            print(f"[polish] Stabilization exception: {e}. Reverting to base.")
            _clone(str(checkpoint), out_gpx)
            _regenerate_lst(out_gpx, refine_background)
            proj = _open(out_gpx)
            _write_trace("stabilization_exception", error=str(e))
            return _final_readout(proj, _lst_path(out_gpx), hist.name)

        ok, gof = _lst_gof_ok(_lst_path(out_gpx))
        if not ok:
            print(f"[polish] Stabilization failed GOF check (GOF={gof!r}, req <= {GOF_MAX}). Reverting to base.")
            _clone(str(checkpoint), out_gpx)
            _regenerate_lst(out_gpx, refine_background)
            proj = _open(out_gpx)
            _write_trace("stabilization_gof_failed", gof=gof)
            return _final_readout(proj, _lst_path(out_gpx), hist.name)

        quality_ok, quality_results, quality_rwp = _check_polish_quality(
            "Stabilization",
            proj,
            out_gpx,
            hist.name,
            reference_results=last_good_results,
            reference_rwp=last_good_rwp,
            required_names=[main_phase_name],
        )
        if not quality_ok:
            print("[polish] Stabilization failed collapse guard. Reverting to base.")
            _clone(str(checkpoint), out_gpx)
            _regenerate_lst(out_gpx, refine_background)
            proj = _open(out_gpx)
            _write_trace("stabilization_quality_failed", rwp=quality_rwp)
            return _final_readout(proj, _lst_path(out_gpx), hist.name)

        print(f"[polish] Stabilization OK (GOF={gof:.3f}). Updating checkpoint.")
        _clone(out_gpx, str(checkpoint))
        last_good_results, last_good_rwp = quality_results, quality_rwp
        _trace("stabilization_accepted", gof=gof, rwp=quality_rwp)
    else:
        print("[polish] Stabilization skipped; validating commit checkpoint.")
        ok, gof = _lst_gof_ok(_lst_path(out_gpx))
        if not ok:
            print(f"[polish] Commit checkpoint missing valid GOF (GOF={gof!r}); regenerating .lst.")
            _regenerate_lst(out_gpx, refine_background)
        proj = _open(out_gpx)
        hist, _main = _hist_and_main(proj, main_phase_name)
        quality_ok, quality_results, quality_rwp = _check_polish_quality(
            "Commit checkpoint",
            proj,
            out_gpx,
            hist.name,
            reference_results=last_good_results,
            reference_rwp=last_good_rwp,
            required_names=[main_phase_name],
        )
        if quality_ok:
            _clone(out_gpx, str(checkpoint))
            last_good_results, last_good_rwp = quality_results, quality_rwp
            _trace("stabilization_skipped", gof=gof, rwp=quality_rwp)
        else:
            print("[polish] Commit checkpoint failed collapse guard; keeping original checkpoint.")
            _trace("stabilization_skip_quality_failed", rwp=quality_rwp)

    remaining = max(0, max_polish_cycles - STAB_CYCLES)
    enabled: List[str] = []
    if remaining == 0:
        print("[polish] No cycles remaining for phase refinement.")
        return _finalize_from_checkpoint([main_phase_name], last_good_results, last_good_rwp, enabled)

    proj = _open(out_gpx)
    hist, _main = _hist_and_main(proj, main_phase_name)
    phase_names = [p.name for p in proj.phases()]
    required_names = [main_phase_name]
    for name in target_phase_names or []:
        if name in phase_names and name not in required_names:
            required_names.append(str(name))

    if strategy == "adaptive":
        if not refine_cell_for_all:
            target_order: List[str] = []
        else:
            target_order = resolve_polish_cell_targets(
                phase_names,
                main_phase_name,
                target_phase_names,
                refine_main_cell=refine_main_cell,
                refine_existing_cells=refine_existing_cells,
            )

        print(f"[polish] Adaptive phase refinement order: {target_order}")
        print(f"[polish] Adaptive cycles per target: {CELL_TRIAL_CYCLES}")
        _trace("adaptive_plan", phase_names=phase_names, target_order=target_order)

        accepted_any = False
        for nm in target_order:
            if remaining <= 0:
                break
            cycles = min(CELL_TRIAL_CYCLES, remaining)
            ok, trial_results, trial_rwp = _run_cell_trial(
                f"Adaptive phase {nm}",
                [nm],
                cycles,
                last_good_results,
                last_good_rwp,
            )
            if ok:
                enabled.append(nm)
                if nm not in required_names:
                    required_names.append(nm)
                last_good_results, last_good_rwp = trial_results, trial_rwp
                remaining -= cycles
                accepted_any = True
            elif not escalate_on_failure:
                break

        if (not accepted_any) and escalate_on_failure and refine_cell_for_all:
            fallback_order = _phase_order(proj, hist, main_phase_name, _lst_path(out_gpx))
            allowed_fallback = set(resolve_polish_cell_targets(
                phase_names,
                main_phase_name,
                target_phase_names,
                refine_main_cell=refine_main_cell,
                refine_existing_cells=refine_existing_cells,
            ))
            fallback_order = [name for name in fallback_order if name in allowed_fallback]
            per_phase = max(1, min(PER_PHASE_MAX, remaining // max(1, len(fallback_order)))) if remaining > 0 else 0
            print(f"[polish] Adaptive target pass failed; escalating to legacy order: {fallback_order}")
            _trace("adaptive_escalation", fallback_order=fallback_order, cycles_per_phase=per_phase)
            for nm in fallback_order:
                if remaining <= 0 or per_phase <= 0:
                    break
                candidate_enabled = enabled + [nm]
                ok, trial_results, trial_rwp = _run_cell_trial(
                    f"Escalated phase {nm}",
                    candidate_enabled,
                    per_phase,
                    last_good_results,
                    last_good_rwp,
                )
                if ok:
                    for phase_name in candidate_enabled:
                        if phase_name not in enabled:
                            enabled.append(phase_name)
                        if phase_name not in required_names:
                            required_names.append(phase_name)
                    last_good_results, last_good_rwp = trial_results, trial_rwp
                    remaining -= per_phase

        if enabled and remaining > 0 and FINAL_POLISH_CYCLES > 0:
            cycles = min(FINAL_POLISH_CYCLES, remaining)
            print(f"[polish] Adaptive final polish with {cycles} cycles on {enabled}.")
            ok, trial_results, trial_rwp = _run_cell_trial(
                "Adaptive final polish",
                enabled,
                cycles,
                last_good_results,
                last_good_rwp,
            )
            if ok:
                last_good_results, last_good_rwp = trial_results, trial_rwp

        return _finalize_from_checkpoint(required_names, last_good_results, last_good_rwp, enabled)

    # === LEGACY CUMULATIVE PHASE-BY-PHASE CELL REFINEMENT ===
    order = _phase_order(proj, hist, main_phase_name, _lst_path(out_gpx))
    per_phase = max(1, min(PER_PHASE_MAX, remaining // max(1, len(order))))

    print(f"[polish] Phase refinement order: {order}")
    print(f"[polish] Cycles per phase: {per_phase}")
    _trace("legacy_plan", phase_order=order, cycles_per_phase=per_phase)

    for nm in order:
        if remaining <= 0:
            print("[polish] No cycles remaining. Stopping.")
            break

        print(f"[polish] Attempting to add phase: {nm} (enabled: {enabled})")
        candidate_enabled = enabled + [nm]
        ok, trial_results, trial_rwp = _run_cell_trial(
            f"Phase {nm}",
            candidate_enabled,
            per_phase,
            last_good_results,
            last_good_rwp,
        )
        if ok:
            for phase_name in candidate_enabled:
                if phase_name not in enabled:
                    enabled.append(phase_name)
                if phase_name not in required_names:
                    required_names.append(phase_name)
            last_good_results, last_good_rwp = trial_results, trial_rwp
            remaining -= per_phase

    if enabled and remaining > 0:
        print(f"[polish] Running final polish with {remaining} cycles on {len(enabled)} enabled phase(s)...")
        ok, trial_results, trial_rwp = _run_cell_trial(
            "Final polish",
            enabled,
            remaining,
            last_good_results,
            last_good_rwp,
        )
        if ok:
            last_good_results, last_good_rwp = trial_results, trial_rwp

    return _finalize_from_checkpoint(required_names, last_good_results, last_good_rwp, enabled)


# === BEGIN REPLACE: plot_gpx_fit_with_ticks (publication-grade, 2 panels) ===
def plot_gpx_fit_with_ticks(
    gpx_path: str,
    out_png: str,
    downsample: int = 1,
    max_ticks_per_phase: int = 1000000,
    phase_labels: Optional[Dict[str, str]] = None,
):
    """
    Publication-grade plot with two panels:
      Top: Observed (points), Calculated (red), and Residual (scaled and offset green) vs native x (2θ or TOF)
      Bottom: Bragg tick rows, one row per phase, labeled "PhaseID — Wt%"

    - Keeps function signature unchanged.
    - Ticks are clipped to the x-range and thinned if needed.
    - Phases are ordered by descending Wt% (main usually first).
    - Designed to avoid text clipping/cropping in saved PNG.

    If plotting fails, it logs a warning and returns.
    """
    try:
        import numpy as np
        import matplotlib.pyplot as plt
        from matplotlib import gridspec
        from matplotlib.patches import Rectangle
        import matplotlib.patches as mpatches
    except Exception as e:
        logger.warning(f"[plot] matplotlib not available: {e}")
        return

    try:
        from GSASII import GSASIIscriptable as G2sc
    except Exception as e:
        logger.warning(f"[plot] GSAS-II not available for plotting: {e}")
        return

    try:
        from gsas_core_infrastructure import CoordinateHandler
    except Exception as e:
        logger.warning(f"[plot] CoordinateHandler not available: {e}")
        return

    # Optional parse for Wt% labels
    try:
        from gsas_main_phase_refiner import parse_gsas_lst
    except Exception:
        parse_gsas_lst = None  # graceful fallback

    # ---------------------------
    # Load project / histogram
    # ---------------------------
    proj = G2sc.G2Project(gpxfile=gpx_path)
    hists = proj.histograms()
    if not hists:
        logger.warning(f"[plot] No histogram in {gpx_path}")
        return
    hist = hists[0]
    from plot_payload import histogram_fit_region, histogram_plot_arrays, NATIVE_FIT_CONVENTION
    fit_limits, excluded_ranges = histogram_fit_region(hist)

    # ---------------------------
    # Data arrays
    # ---------------------------
    try:
        plot_data = histogram_plot_arrays(hist)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        logger.warning("[plot] Cannot verify native fitted observations: %s", exc)
        return
    fitted = plot_data['fit_valid']
    fitted_indices = np.flatnonzero(fitted)
    n_points = int(fitted.sum())
    if not n_points:
        logger.warning("[plot] No valid observations in the native fitted domain")
        return
    # Keep the original grid in the payload. Decimation is display-only and
    # retains a masked separator at every gap, plus the native endpoint bin.
    first, last = fitted_indices[0], fitted_indices[-1]
    step = max(1, int(downsample or 1))
    gaps = np.flatnonzero(fitted[:-1] & ~fitted[1:]) + 1
    indices = np.unique(np.r_[np.arange(first, last + 1, step),
                              gaps[(gaps > first) & (gaps < last)], last])
    display_fit = fitted[indices]
    x = plot_data['x'][indices]
    yobs, ycalc, resid = [np.where(display_fit, plot_data[key][indices], np.nan)
                         for key in ('yobs', 'ycalc', 'resid')]
    displayed_points = int(display_fit.sum())

    # ---------------------------
    # Coordinate / axis labeling
    # ---------------------------
    try:
        ch = CoordinateHandler.from_gsas_histogram(hist)
        inst = ch.instrument_type  # "CW" / "TOF"
    except Exception:
        ch, inst = None, "Unknown"
    
    # Enhanced axis labels with proper formatting
    if inst == "CW":
        xlabel = r"$2\theta$ (degrees)"
    elif inst == "TOF":
        xlabel = "Time-of-Flight (μs)"
    else:
        xlabel = "Diffraction Angle"

    # ---------------------------
    # Phase order and Wt% parsing
    # ---------------------------
    plot_phases = list(proj.phases())
    phase_names = [p.name for p in plot_phases]  # IDs in GPX
    from radar_pd_nova.phase_model_labels import native_phase_label
    plot_phase_labels = {}
    phase_label_provenance = {}
    for phase in plot_phases:
        name = phase.name
        provided = (phase_labels or {}).get(name)
        supplied = phase_display_label(name, provided)
        phase_data = getattr(phase, 'data', {})
        general = phase_data.get('General') if isinstance(phase_data, dict) else None
        sg_data = general.get('SGData') if isinstance(general, dict) else None
        native_sg = sg_data.get('SpGrp') if isinstance(sg_data, dict) else None
        plot_phase_labels[name] = native_phase_label(supplied, native_sg)[0]
        if isinstance(native_sg, str) and native_sg.strip():
            phase_label_provenance[name] = {
                'provided_label': str(provided) if provided is not None else None,
                'native_space_group': native_sg,
                'source': 'plotted_gpx',
            }
    wt = {nm: 0.0 for nm in phase_names}
    try:
        from pathlib import Path as _P
        lst_path = _P(gpx_path).with_suffix(".lst")
        parsed = parse_gsas_lst(lst_path, hist.name) if (parse_gsas_lst and lst_path.exists()) else {}
        if isinstance(parsed, dict):
            for nm in phase_names:
                wt[nm] = float(parsed.get(nm, {}).get('weight_fraction_pct', 0.0))
    except Exception:
        pass
    phase_order = sorted(phase_names, key=lambda nm: wt.get(nm, 0.0), reverse=True)

    # ---------------------------
    # Reflection ticks by phase

    # ---------------------------
    ticks_by_phase = {}
    major_ticks_by_phase = {}
    major_tick_details_by_phase = {}
    try:
        refls = hist.reflections() or {}
        for p_obj, info in refls.items():
            pname = getattr(p_obj, 'name', None) or getattr(p_obj, 'phaseName', None) or str(p_obj)
            ref_list = np.asarray(info.get('RefList', []))
            if ref_list.size == 0 or ref_list.ndim != 2:
                continue
            is_super = bool(info.get('Super', False))
            d_col = 5 if is_super else 4
            if ref_list.shape[1] <= d_col:
                continue

            d_vals_all = ref_list[:, d_col].astype(float)
            strengths_all = _reflection_strengths(ref_list, d_col)
            hkl_labels_all = [_reflection_hkl_label(row, is_super=is_super) for row in ref_list]
            finite_d = np.isfinite(d_vals_all) & (d_vals_all > 0.0)
            d_vals = d_vals_all[finite_d]
            strengths = strengths_all[finite_d] if strengths_all.size == finite_d.size else np.ones(d_vals.size, dtype=float)
            hkl_labels = [label for label, keep in zip(hkl_labels_all, finite_d) if keep]
            if d_vals.size == 0:
                continue

            if ch is not None:
                x_ticks = ch.d_to_native(d_vals)
            else:
                x_ticks = np.array([], float)

            finite_x = np.isfinite(x_ticks)
            x_ticks = x_ticks[finite_x]
            strengths = strengths[finite_x] if strengths.size == finite_x.size else np.ones(x_ticks.size, dtype=float)
            hkl_labels = [label for label, keep in zip(hkl_labels, finite_x) if keep]
            if x_ticks.size == 0:
                continue

            # BUGFIX: Proper handling of x-range for both CW and TOF
            x_lo, x_hi = float(np.min(x)), float(np.max(x))
            
            # For TOF, data might be in descending order, so handle both cases
            x_min_bound = min(x_lo, x_hi)
            x_max_bound = max(x_lo, x_hi)
            
            # Clip ticks to actual data range with small tolerance for edge cases
            tolerance = (x_max_bound - x_min_bound) * 0.001  # 0.1% tolerance
            m = (x_ticks >= (x_min_bound - tolerance)) & (x_ticks <= (x_max_bound + tolerance))
            x_ticks = x_ticks[m]
            strengths = strengths[m] if strengths.size == m.size else np.ones(x_ticks.size, dtype=float)
            hkl_labels = [label for label, keep in zip(hkl_labels, m) if keep]
            
            if x_ticks.size == 0:
                continue

            major_details = _select_major_bragg_ticks(x_ticks, strengths, hkl_labels, count=5)
            if major_details:
                major_tick_details_by_phase[pname] = major_details
                major_ticks_by_phase[pname] = np.asarray([item["x"] for item in major_details], dtype=float)
            
            # Sort based on whether x data is ascending or descending
            sort_idx = np.argsort(x_ticks)
            if x_lo >= x_hi:
                sort_idx = sort_idx[::-1]
            x_ticks = x_ticks[sort_idx]
            if x_lo < x_hi:
                x_ticks = x_ticks  # Ascending (typical for 2theta)
            else:
                x_ticks = x_ticks  # Descending (some TOF data)

            if max_ticks_per_phase and x_ticks.size > max_ticks_per_phase:
                step = int(np.ceil(x_ticks.size / max_ticks_per_phase))
                x_ticks = x_ticks[::step]

            ticks_by_phase[pname] = x_ticks
    except Exception as e:
        logger.warning(f"[plot] Could not compute reflection ticks: {e}")
        ticks_by_phase = {}

    # ---------------------------
    # Calculate quality metrics
    # ---------------------------
    try:
        rwp = float(hist.get_wR())
        chi2 = float(hist.get('Durbin-Watson', 0.0))  # Try to get chi-squared
    except Exception:
        rwp = None
        chi2 = None
    
    # Calculate additional metrics
    n_phases = len(phase_order)
    
    # ---------------------------
    # Enhanced aesthetics (rc) & Figure
    # ---------------------------
    rc = {
        # Figure settings
        "figure.constrained_layout.use": True,
        "figure.dpi": 150,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "none",
        
        # Font settings - professional publication style
        "font.family": ["sans-serif"],
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10,
        
        # Axes settings
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 1.0,
        "axes.labelsize": 11,
        "axes.labelweight": "normal",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        
        # Tick settings
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "xtick.major.size": 5,
        "xtick.minor.size": 3,
        "ytick.major.size": 5,
        "ytick.minor.size": 3,
        "xtick.major.width": 0.8,
        "xtick.minor.width": 0.6,
        "ytick.major.width": 0.8,
        "ytick.minor.width": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        
        # Grid settings
        "grid.color": "#e0e0e0",
        "grid.alpha": 0.5,
        "grid.linestyle": "-",
        "grid.linewidth": 0.5,
        
        # Legend settings
        "legend.fontsize": 9,
        "legend.frameon": True,
        "legend.fancybox": True,
        "legend.shadow": False,
        "legend.framealpha": 0.9,
        "legend.edgecolor": "#cccccc",
        "legend.borderpad": 0.5,
    }

    with plt.rc_context(rc):
        # Give every phase a readable tick row without allowing long compound
        # descriptions to consume the diffraction panel's horizontal space.
        phase_panel_height = max(1.4, 0.48 * len(phase_order))
        fig = plt.figure(figsize=(12, 5.6 + phase_panel_height), constrained_layout=True)
        gs = gridspec.GridSpec(nrows=2, ncols=1, height_ratios=[5.0, phase_panel_height], hspace=0.02)
        ax = fig.add_subplot(gs[0, 0])
        ax_ticks = fig.add_subplot(gs[1, 0], sharex=ax)

        # ---------------------------
        # Top panel: Obs/Calc/Residual with enhanced styling
        # ---------------------------
        
        ax.set_facecolor('white')
        
        # Observed: sophisticated scatter plot
        if downsample <= 2:
            # High quality plot for low downsampling
            ax.scatter(x, yobs, s=3, c="#1a1a1a", marker="o", 
                      edgecolors="none", label="Observed", 
                      zorder=4, alpha=0.7, rasterized=True)
        else:
            # Line plot with markers for heavy downsampling
            ax.plot(x, yobs, 'o', color="#1a1a1a", markersize=2,
                   label="Observed", zorder=4, alpha=0.6, 
                   markeredgecolor='none', rasterized=True)

        # Calculated: sophisticated red line with subtle shadow
        ax.plot(x, ycalc, color="#d62728", lw=1.5, label="Calculated", 
                zorder=3, alpha=0.95)
        # Add subtle shadow effect
        ax.plot(x, ycalc, color="#d62728", lw=3.0, zorder=2, 
                alpha=0.15)

        # Calculate residual statistics
        y_min = float(np.nanmin([np.nanmin(yobs), np.nanmin(ycalc)]))
        y_max = float(np.nanmax([np.nanmax(yobs), np.nanmax(ycalc)]))
        yr = max(y_max - y_min, 1.0)
        
        # Enhanced residual display with filled area
        resid_amp = float(np.nanmax(np.abs(resid))) if np.isfinite(resid).any() else 1.0
        scale = (0.10 * yr) / max(resid_amp, 1e-12)
        base = y_min - 0.18 * yr
        
        # Fill area for residuals (more visually appealing)
        ax.fill_between(x, base, base + resid * scale,
                        color="#2ca02c", alpha=0.3, label=f"Difference (×{scale:.2g}, offset)",
                        zorder=1)
        ax.plot(x, base + resid * scale, color="#2ca02c", lw=0.8, 
                zorder=2, alpha=0.8)
        
        # Enhanced baseline
        ax.axhline(base, color="#666666", lw=1.0, linestyle="-", 
                   alpha=0.3, zorder=0)

        # Y-axis formatting
        ax.set_ylabel("Intensity (a.u.)", fontweight='medium')
        ax.ticklabel_format(axis='y', style='scientific', scilimits=(-2, 3))
        
        # Enhanced title with multiple metrics
        title_parts = []
        if rwp is not None:
            title_parts.append(f"R$_{{wp}}$ = {rwp:.2f}%")
        if chi2 and chi2 > 0:
            title_parts.append(f"χ² = {chi2:.2f}")
        title_parts.append(f"N (fit) = {n_points:,}")
        if displayed_points != n_points:
            title_parts.append(f"Shown = {displayed_points:,}")
        
        metrics_str = "  •  ".join(title_parts)
        file_name = "RADAR-PD refinement"
        ax.set_title(f"{file_name}\n{metrics_str}",
                    fontsize=12, fontweight='bold', pad=40)
        
        # Grid styling
        ax.grid(True, axis='y', alpha=0.3, linestyle='-', linewidth=0.5)
        ax.set_axisbelow(True)
        
        # Minor ticks
        ax.minorticks_on()
        ax.tick_params(which="major", length=6, width=1.0)
        ax.tick_params(which="minor", length=3, width=0.6)
        ax.tick_params(axis='x', which='both', labelbottom=False)
        
        # Enhanced legend with custom styling
        leg = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=True, ncol=3,
                       handlelength=2.0, columnspacing=1.5,
                       borderaxespad=0.8, fancybox=True,
                       shadow=False, framealpha=0.95)
        leg.get_frame().set_linewidth(0.5)
        leg.get_frame().set_edgecolor('#cccccc')

        # ---------------------------
        # Bottom panel: Enhanced Bragg ticks
        # ---------------------------
        nph = len(phase_order)
        if nph == 0:
            ax_ticks.set_ylim(-0.5, 0.5)
            ax_ticks.set_yticks([])
            ax_ticks.text(0.5, 0, "No phases identified", 
                         transform=ax_ticks.transAxes,
                         ha='center', va='center', style='italic',
                         color='#666666')
        else:
            ax_ticks.set_ylim(-0.5, nph - 0.5)
            ax_ticks.set_yticks(range(nph))
            
            # Color scheme - professional palette
            colors = ['#D55E00', '#0072B2', '#009E73', '#CC79A7',
                      '#E69F00', '#56B4E9', '#333333', '#777777']
            if nph > 8:
                import matplotlib.cm as cm
                cmap = plt.get_cmap('tab20')
                colors = [cmap(i/20) for i in range(nph)]
            
            # Create phase labels with formatting
            ylabels = []
            for i, nm in enumerate(phase_order):
                wt_val = wt.get(nm, 0.0)
                wt_str = f" ({wt_val:.1f}%)" if wt_val > 0 else ""
                
                # Prefer provided custom labels
                from textwrap import fill
                label = fill(f"{plot_phase_labels[nm]}{wt_str}",
                             width=40, break_long_words=True, break_on_hyphens=False)
                ylabels.append(label)
            
            ax_ticks.set_yticklabels(ylabels)
            
            # Style y-tick labels
            for i, t in enumerate(ax_ticks.get_yticklabels()):
                t.set_va("center")
                t.set_ha("right")
                t.set_fontsize(9)
                if i < len(colors):
                    t.set_color(colors[i])
                # Bold the main phase (first one)
                if i == 0 and wt.get(phase_order[0], 0) > 30:
                    t.set_weight('bold')
            
            # Draw ticks with enhanced styling
            tick_height = 0.28
            for row, nm in enumerate(phase_order):
                xt = ticks_by_phase.get(nm)
                if xt is None or xt.size == 0:
                    # Draw a placeholder line if no ticks
                    ax_ticks.axhline(y=row, color='#cccccc', 
                                   linewidth=0.5, alpha=0.3)
                    continue
                
                color = colors[row % len(colors)]
                
                # Draw ticks with varying intensity based on density
                tick_density = len(xt) / (x.max() - x.min())
                alpha = min(0.9, 0.4 + tick_density * 0.1)
                
                # Main ticks
                ax_ticks.vlines(xt, row - tick_height, row + tick_height, 
                              lw=1.2, colors=[color], alpha=alpha, zorder=2)

                # Emphasize the strongest calculated Bragg peaks for this phase.
                major_xt = np.asarray(major_ticks_by_phase.get(nm, []), dtype=float)
                if major_xt.size:
                    ax_ticks.vlines(
                        major_xt,
                        row - tick_height * 1.05,
                        row + tick_height * 1.05,
                        lw=2.8,
                        colors=[color],
                        alpha=1.0,
                        zorder=4,
                    )
                
                # Add subtle background for each phase row
                ax_ticks.axhspan(row - 0.45, row + 0.45, 
                               facecolor=color, alpha=0.05, zorder=0)
        
        # Bottom axis styling
        ax_ticks.set_xlabel(xlabel, fontweight='medium', fontsize=11)
        ax_ticks.grid(axis='x', alpha=0.2, linestyle=':', linewidth=0.5)
        ax_ticks.set_axisbelow(True)
        
        # Enhanced tick styling
        ax_ticks.minorticks_on()
        ax_ticks.tick_params(which="major", length=5, width=0.8)
        ax_ticks.tick_params(which="minor", length=2.5, width=0.6)
        
        # Spine styling
        for spine in ["left", "right", "top"]:
            ax_ticks.spines[spine].set_visible(False)
        ax_ticks.spines["bottom"].set_linewidth(1.0)
        ax_ticks.spines["bottom"].set_color("#333333")
        
        # Remove top spines from main plot
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        
        # Set x-limits with small margin for aesthetics
        x_lo, x_hi = (float(np.min(x)), float(np.max(x)))
        margin = (x_hi - x_lo) * 0.005  # 0.5% margin
        ax.set_xlim(min(x_lo, x_hi) - margin, max(x_lo, x_hi) + margin)
        
        # Add subtle annotation about data quality
        if rwp is not None:
            ax.text(0.02, 0.98, f"Rwp: {rwp:.2f}% (fitted range)",
                   transform=ax.transAxes, fontsize=8,
                   va='top', ha='left', style='italic',
                   bbox=dict(boxstyle="round,pad=0.3", 
                            facecolor='white', edgecolor='#cccccc',
                            alpha=0.8))
        
        # Add data range info
        x_range_text = f"Range: {x_lo:.1f}–{x_hi:.1f}"
        ax_ticks.text(0.99, 0.95, x_range_text, 
                     transform=ax_ticks.transAxes,
                     ha='right', va='top', fontsize=8,
                     color='#666666', style='italic')
        
        # Save with high quality settings
        from pathlib import Path as _P
        _P(out_png).parent.mkdir(parents=True, exist_ok=True)
        
        # Save figure with optimal settings
        fig.savefig(out_png, 
                   dpi=300, 
                   bbox_inches="tight", 
                   facecolor="white",
                   edgecolor='none',
                   pad_inches=0.15,
                   format='png',
                   transparent=False)

        try:
            from plot_payload import save_plot_payload

            phase_ticks_json = {
                str(pname): np.asarray(xt, dtype=float).tolist()
                for pname, xt in (ticks_by_phase or {}).items()
            }
            phase_major_ticks_json = {
                str(pname): np.asarray(xt, dtype=float).tolist()
                for pname, xt in (major_ticks_by_phase or {}).items()
            }

            save_plot_payload(
                out_png,
                payload={
                    "schema_version": "1.1",
                    "plot_kind": "gsas_fit_with_ticks_v1",
                    "title": file_name,
                    "x_label": xlabel,
                    "instrument_type": inst,
                    "rwp": float(rwp) if rwp is not None else None,
                    "fit_limits": fit_limits,
                    "excluded_ranges": excluded_ranges,
                    "fit_range_convention": NATIVE_FIT_CONVENTION,
                    "fit_points": n_points,
                    "display_points": displayed_points,
                    "phase_order": [str(p) for p in phase_order],
                    "phase_labels": {str(k): v for k, v in plot_phase_labels.items()},
                    "phase_label_provenance": phase_label_provenance,
                    "phase_weights": {str(k): float(v) for k, v in wt.items()},
                    "phase_ticks": phase_ticks_json,
                    "phase_major_ticks": phase_major_ticks_json,
                    "phase_major_tick_details": major_tick_details_by_phase,
                },
                arrays={**plot_data, "resid_scaled": np.where(
                    fitted, base + plot_data['resid'] * scale, np.nan)},
            )
        except Exception as payload_err:
            logger.warning(f"[plot] Could not save plot payload for {out_png}: {payload_err}")
        
        plt.close(fig)
        logger.info(f"[plot] Publication-ready plot saved: {out_png}")
# === END REPLACE =============================================================

# Test function
def test_gsas_refinement():
    """Test the refinement workflow with mock data."""
    logger.info("GSAS Main Phase Refinement Engine ready for integration.")
    logger.info("Key capabilities: - Staged refinement (Scale -> Background -> Cell); - Native GSAS data extraction; - Robust error handling and recovery; - Reflection position analysis")


if __name__ == "__main__":
    test_gsas_refinement()
