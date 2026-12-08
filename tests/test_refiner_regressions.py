import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from scripts.auto_background_points import estimate_background
from scripts import gsas_main_phase_refiner as refiner_mod
from scripts.gsas_main_phase_refiner import (
    GSASDataExtractor,
    GSASMainPhaseRefiner,
    RefinementResults,
    normalize_excluded_regions,
    normalize_background_config,
    parse_gsas_lst,
    phase_display_label,
    resolve_polish_cell_targets,
)


def _mk_results(rwp: float) -> RefinementResults:
    return RefinementResults(
        success=True,
        rwp=rwp,
        chi2=1.0,
        scale=1.0,
        background_params={},
        cell_params={},
        convergence_cycles=1,
    )


def test_phase_display_label_removes_internal_custom_catalog_id() -> None:
    phase_id = "user_00011_yourcustomfilename_collcode258024_bbac164417"
    label = f"{phase_id} (Al0.5V0.5Fe1 - Pm-3m (221))"

    assert phase_display_label(phase_id, label) == "Al0.5V0.5Fe1 - Pm-3m (221)"


def test_candidate_cell_rejects_drift_and_worse_scores():
    before = [4.8, 4.8, 13.0, 90, 90, 120]
    assert refiner_mod.candidate_cell_rejection(before, [5.7, 5.7, 15.5, 90, 90, 120], .59, .60) == "cell_length_out_of_bounds"
    assert refiner_mod.candidate_cell_rejection(before, before, .59, .58) == "score_did_not_improve"
    assert refiner_mod.candidate_cell_rejection(before, [4.81, 4.81, 13.02, 90, 90, 120], .59, .60) == ""
    assert refiner_mod.candidate_cell_rejection(before, [4.8, 4.8, 13, 10, 10, 170], .59, .60) == "invalid_metric"


class _FakeProject:
    def __init__(self, behavior):
        self.behavior = list(behavior)
        self.data = {
            "Controls": {"data": {"max cyc": 5}},
            "background_refine": True,
        }
        self.refine_calls = 0
        self.phase = _FakePhase()
        self.histogram = _FakeHistogram(self)

    def histograms(self):
        return [self.histogram]

    def phases(self):
        return [self.phase]

    def refine(self):
        action = self.behavior[self.refine_calls]
        self.refine_calls += 1
        if isinstance(action, Exception):
            raise action
        if action:
            print(action)


class _FakePhase:
    name = "Synthetic phase"


class _FakeHistogram:
    name = "PWDR synthetic fallback"

    def __init__(self, project):
        self.project = project

    def getHistEntryValue(self, path):
        if path == ["Background"]:
            return [["chebyschev-1", self.project.data["background_refine"], 1, 0.0], {}]
        raise KeyError(path)


def test_background_configuration_failure_stops_refinement():
    refiner = GSASMainPhaseRefiner.__new__(GSASMainPhaseRefiner)
    refiner.project = MagicMock()
    refiner.histogram = MagicMock(name='histogram')
    refiner.histogram.name = 'PWDR bank 2'
    refiner.histogram.set_refinements.side_effect = ValueError('invalid coefficient count')
    refiner.instrument_type = 'CW'
    refiner._enable_scale_refinement = MagicMock()
    refiner._disable_cell_refinement = MagicMock()
    result = refiner.refine_stage_background(background_config={'mode': 'function', 'terms': 4})
    assert not result.success
    assert 'PWDR bank 2' in result.error_message
    assert 'invalid coefficient count' in result.error_message
    refiner.project.refine.assert_not_called()


def test_background_enable_failure_stops_refinement():
    refiner = GSASMainPhaseRefiner.__new__(GSASMainPhaseRefiner)
    refiner.project = MagicMock()
    refiner.histogram = MagicMock(name='histogram')
    refiner.histogram.name = 'PWDR bank 2'
    refiner.histogram.set_refinements.side_effect = ValueError('cannot set refine flag')
    refiner._configure_background = MagicMock()
    refiner._enable_scale_refinement = MagicMock()
    refiner._disable_cell_refinement = MagicMock()
    result = refiner.refine_stage_background()
    assert not result.success
    assert 'enable background refinement' in result.error_message
    refiner.project.refine.assert_not_called()


def test_silent_background_flag_failure_stops_refinement():
    refiner = GSASMainPhaseRefiner.__new__(GSASMainPhaseRefiner)
    refiner.project = MagicMock()
    refiner.histogram = MagicMock()
    refiner.histogram.name = 'PWDR bank 2'
    refiner.histogram.getHistEntryValue.return_value = [['chebyschev-1', False, 1, 0.0], {}]
    refiner._configure_background = MagicMock()
    refiner._enable_scale_refinement = MagicMock()
    refiner._disable_cell_refinement = MagicMock()
    result = refiner.refine_stage_background()
    assert not result.success
    assert 'did not enable' in result.error_message
    refiner.project.refine.assert_not_called()


class JointCheckpointTests(unittest.TestCase):
    def test_rejected_checkpoint_retains_both_project_and_listing_for_audit(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'final.gpx';path.write_bytes(b'failed model')
            path.with_suffix('.lst').write_bytes(b'failed fractions')
            refiner_mod.reject_gpx_checkpoint(str(path))
            self.assertFalse(path.exists())
            self.assertEqual((Path(folder)/'final.rejected.gpx').read_bytes(),b'failed model')
            self.assertEqual((Path(folder)/'final.rejected.lst').read_bytes(),b'failed fractions')

    def test_joint_stall_restores_last_good_gpx_and_matching_fraction_listing(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder)/'base.gpx';out=Path(folder)/'trial.gpx'
            base.write_text('base');base.with_suffix('.lst').write_text('base fractions')
            class Project:
                data={'Controls':{'data':{}}}
                rwp=5.0
                steps=iter([4.0,100.0])
                def histograms(self):return [self]
                def get_wR(self):return self.rwp
                def do_refinements(self, steps):
                    self.rwp=next(self.steps)
                    out.write_text(str(self.rwp));out.with_suffix('.lst').write_text('fractions '+str(self.rwp))
            refiner_mod.refine_joint_checkpoints(Project(),str(out),str(base),6)
            self.assertEqual(out.read_text(),'4.0')
            self.assertEqual(out.with_suffix('.lst').read_text(),'fractions 4.0')

    def test_nonfinite_first_cycle_preserves_original_without_stale_listing(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder)/'base.gpx';out=Path(folder)/'trial.gpx';base.write_text('base')
            class Project:
                data={'Controls':{'data':{}}}
                rwp=5.0
                def histograms(self):return [self]
                def get_wR(self):return self.rwp
                def do_refinements(self, steps):
                    self.rwp=float('nan');out.write_text('invalid');out.with_suffix('.lst').write_text('invalid fractions')
            refiner_mod.refine_joint_checkpoints(Project(),str(out),str(base),3)
            self.assertEqual(out.read_text(),'base')
            self.assertFalse(out.with_suffix('.lst').exists())


class RefineStageCellTests(unittest.TestCase):
    def _make_refiner(self, project):
        refiner = GSASMainPhaseRefiner.__new__(GSASMainPhaseRefiner)
        refiner.project = project
        refiner.histogram = project.histogram
        refiner.phase = project.phase
        refiner._enable_scale_refinement = MagicMock()
        refiner._enable_background_refinement = MagicMock()
        refiner._enable_cell_refinement = MagicMock()
        refiner._disable_cell_refinement = MagicMock()
        refiner._read_cell_from_data = MagicMock(return_value=(1.0, 2.0, 3.0, 90.0, 90.0, 90.0))
        refiner._write_cell_to_data = MagicMock()
        return refiner

    def test_refine_stage_cell_retries_on_silent_metric_failure(self):
        project = _FakeProject([
            "Invalid cell metric tensor",
            "",
        ])
        refiner = self._make_refiner(project)
        refiner._extract_refinement_results = MagicMock(side_effect=[
            _mk_results(100.0),
            _mk_results(12.3),
        ])

        result = refiner.refine_stage_cell()

        self.assertAlmostEqual(result.rwp, 12.3)
        self.assertEqual(project.refine_calls, 2)
        refiner._write_cell_to_data.assert_called_once_with(
            (1.0, 2.0, 3.0, 90.0, 90.0, 90.0),
            perturb_pct=0.0,
            seed=1,
        )
        self.assertEqual(project.data["Controls"]["data"]["max cyc"], 5)

    def test_refine_stage_cell_falls_back_on_non_metric_exception(self):
        project = _FakeProject([
            RuntimeError("ordinary refinement failure"),
            "",
        ])
        refiner = self._make_refiner(project)
        refiner._extract_refinement_results = MagicMock(return_value=_mk_results(22.0))

        result = refiner.refine_stage_cell()

        self.assertAlmostEqual(result.rwp, 22.0)
        self.assertEqual(project.refine_calls, 2)
        self.assertIn("ordinary refinement failure", result.error_message)

    def test_cell_bound_rejection_preserves_its_reason_through_fallback(self):
        project = _FakeProject([""] * 5)
        refiner = self._make_refiner(project)
        before = (1.0, 2.0, 3.0, 90.0, 90.0, 90.0)
        outside = (1.03, 2.0, 3.0, 90.0, 90.0, 90.0)
        refiner._read_cell_from_data.side_effect = [before] + [outside] * 4
        refiner._extract_refinement_results = MagicMock(side_effect=[
            _mk_results(12.0) for _ in range(4)
        ] + [_mk_results(22.0)])
        result = refiner.refine_stage_cell()
        self.assertEqual(project.refine_calls, 5)
        self.assertEqual(result.rwp, 22.0)
        self.assertIn("cell_length_out_of_bounds", result.error_message)
        self.assertNotIn("metric failure", result.error_message.lower())
        self.assertEqual(project.data["Controls"]["data"]["max cyc"], 5)

    def test_invalid_cell_stage_residual_cannot_be_accepted(self):
        for invalid in (float('nan'), float('inf'), -1.0):
            with self.subTest(residual=invalid):
                project = _FakeProject(["", ""])
                refiner = self._make_refiner(project)
                refiner._extract_refinement_results = MagicMock(side_effect=[
                    _mk_results(invalid), _mk_results(12.0)
                ])
                result = refiner.refine_stage_cell()
                self.assertEqual(project.refine_calls, 2)
                self.assertEqual(result.rwp, 12.0)


class ParseLstFallbackTests(unittest.TestCase):
    def test_quoted_and_unquoted_multi_phase_labels_report_the_same_fitted_weights(self):
        for quote in ('', '"', "'"):
            with self.subTest(quote=quote), tempfile.TemporaryDirectory() as td:
                lst=Path(td)/'fractions.lst'
                lst.write_text('\n'.join(
                    f' Phase: {quote}{phase}{quote} in histogram: {quote}PWDR test{quote}\n'
                    f' Phase fraction : {scale}, sig .01 Weight fraction : {weight}, sig .001\n'
                    for phase,scale,weight in [('first phase',.98,.33768),('second phase',.51,.66232)]))
                parsed=parse_gsas_lst(lst,'PWDR test')
                refiner_mod.require_phase_fractions(parsed,{'first phase','second phase'},listing=lst)
                self.assertAlmostEqual(parsed['first phase']['weight_fraction_pct'],33.768)
                self.assertAlmostEqual(parsed['second phase']['weight_fraction_pct'],66.232)

    def test_missing_or_nonfinite_extraction_is_never_mistaken_for_zero_phase(self):
        valid={'phase_fraction_pct':0.0,'weight_fraction_pct':0.0}
        refiner_mod.require_phase_fractions({'phase':valid},['phase'],listing='test.lst')
        for parsed in ({},{'phase':{}},{'phase':{**valid,'weight_fraction_pct':float('nan')}}):
            with self.subTest(parsed=parsed), self.assertRaisesRegex(RuntimeError,'no zero fractions were inferred'):
                refiner_mod.require_phase_fractions(parsed,['phase'],listing='test.lst')

    def test_parse_gsas_lst_single_phase_fraction_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            lst = Path(td) / "single.lst"
            lst.write_text(
                " Phase: TbSSL_Main in histogram: PWDR test\n"
                "  Phase fraction : 1 Refine? False\n"
            )

            result = parse_gsas_lst(lst, "PWDR test")

            self.assertEqual(result["TbSSL_Main"]["phase_fraction_pct"], 100.0)
            self.assertEqual(result["TbSSL_Main"]["weight_fraction_pct"], 100.0)


class AdaptivePolishPlanTests(unittest.TestCase):
    def test_targets_new_phase_before_existing_phases(self):
        result = resolve_polish_cell_targets(
            ["main", "old_impurity", "new_impurity"],
            "main",
            ["new_impurity"],
            refine_main_cell=False,
            refine_existing_cells=False,
        )

        self.assertEqual(result, ["new_impurity"])

    def test_includes_main_phase_when_requested(self):
        result = resolve_polish_cell_targets(
            ["main", "old_impurity", "new_impurity"],
            "main",
            ["new_impurity"],
            refine_main_cell=True,
            refine_existing_cells=False,
        )

        self.assertEqual(result, ["new_impurity", "main"])

    def test_can_target_main_phase_only_for_final_polish(self):
        result = resolve_polish_cell_targets(
            ["main", "old_impurity", "new_impurity"],
            "main",
            ["main"],
            refine_main_cell=True,
            refine_existing_cells=False,
        )

        self.assertEqual(result, ["main"])

    def test_can_escalate_to_all_existing_phases_when_requested(self):
        result = resolve_polish_cell_targets(
            ["main", "old_impurity", "new_impurity"],
            "main",
            ["new_impurity"],
            refine_main_cell=True,
            refine_existing_cells=True,
        )

        self.assertEqual(result, ["new_impurity", "main", "old_impurity"])

    def test_falls_back_to_non_main_phase_when_target_missing(self):
        result = resolve_polish_cell_targets(
            ["main", "candidate_a", "candidate_b"],
            "main",
            ["missing"],
            refine_main_cell=False,
            refine_existing_cells=False,
        )

        self.assertEqual(result, ["candidate_a", "candidate_b"])


class ExcludedRegionNormalizationTests(unittest.TestCase):
    def test_normalize_excluded_regions_sorts_clips_and_merges(self):
        result = normalize_excluded_regions(
            [(12.0, 10.0), (11.5, 14.0), (30.0, 40.0), (-5.0, 2.0)],
            lo=0.0,
            hi=35.0,
        )

        self.assertEqual(result, [[0.0, 2.0], [10.0, 14.0], [30.0, 35.0]])


class BackgroundConfigTests(unittest.TestCase):
    def test_normalize_background_config_includes_mode_and_overrides(self):
        cfg = normalize_background_config(
            {"mode": "auto_fixed_points", "terms": 9},
            bg_type="log interpolate",
            bg_coeffs=[1.0, 2.0],
        )

        self.assertEqual(cfg["mode"], "auto_fixed_points")
        self.assertEqual(cfg["type"], "log interpolate")
        self.assertEqual(cfg["terms"], 9)
        self.assertEqual(cfg["coeffs"], [1.0, 2.0])

    def test_configure_background_auto_fixed_points_uses_gsas_fixed_points(self):
        class _FakeHistogram:
            def __init__(self):
                self.payloads = []
                self._background = [
                    ["chebyschev-1", False, 3, 0.0, 0.0, 0.0],
                    {"nDebye": 0, "debyeTerms": [], "nPeaks": 0, "peaksList": [], "background PWDR": ["", 1.0, False]},
                ]

            def set_refinements(self, payload):
                self.payloads.append(payload)
                bg = payload.get("Background")
                if isinstance(bg, dict):
                    if "type" in bg:
                        self._background[0][0] = bg["type"]
                    if "no. coeffs" in bg:
                        n = int(bg["no. coeffs"])
                        coeffs = self._background[0][3:]
                        coeffs = (coeffs + [0.0] * n)[:n]
                        self._background[0] = [self._background[0][0], False, n, *coeffs]
                    if "FixedPoints" in bg:
                        self._background[1]["FixedPoints"] = list(bg["FixedPoints"])

            def clear_refinements(self, payload):
                self.payloads.append({"clear": payload})
                self._background[1].pop("FixedPoints", None)

            def getHistEntryValue(self, path):
                if path == ["Background"]:
                    return self._background
                raise KeyError(path)

            def setHistEntryValue(self, path, value):
                if path == ["Background"]:
                    self._background = value
                    return
                raise KeyError(path)

            def getdata(self, kind):
                if kind == "x":
                    return np.ma.array(np.linspace(5.0, 120.0, 500))
                if kind == "yobs":
                    x = np.linspace(5.0, 120.0, 500)
                    y = 50.0 + 0.1 * x + 20.0 * np.exp(-0.5 * ((x - 40.0) / 0.4) ** 2)
                    return np.ma.array(y)
                raise KeyError(kind)

        refiner = GSASMainPhaseRefiner.__new__(GSASMainPhaseRefiner)
        refiner.histogram = _FakeHistogram()
        refiner.instrument_type = "CW"

        refiner._configure_background(
            background_config={
                "mode": "auto_fixed_points",
                "type": "chebyschev-1",
                "terms": 6,
            }
        )

        bg_payloads = [p["Background"] for p in refiner.histogram.payloads if "Background" in p]
        self.assertEqual(bg_payloads[0]["type"], "chebyschev-1")
        self.assertEqual(bg_payloads[0]["no. coeffs"], 6)
        self.assertTrue(any("FixedPoints" in payload for payload in bg_payloads))
        fixed_payload = next(payload for payload in bg_payloads if "FixedPoints" in payload)
        self.assertTrue(fixed_payload["fit fixed points"])
        self.assertGreater(len(fixed_payload["FixedPoints"]), 10)


class LimitPreservationTests(unittest.TestCase):
    def test_staged_refinement_preserves_actionable_initialization_error(self):
        refiner = GSASMainPhaseRefiner.__new__(GSASMainPhaseRefiner)
        reason = 'Instrument Gaussian variance is non-positive; select a supported fitted range'
        refiner._set_limits_to_data = MagicMock(side_effect=ValueError(reason))
        refiner.refine_stage_scale = MagicMock()
        result = refiner.run_staged_refinement()
        self.assertFalse(result.success)
        self.assertIn(reason, result.error_message)
        refiner.refine_stage_scale.assert_not_called()

    def test_new_successful_setup_clears_an_old_failure(self):
        refiner = GSASMainPhaseRefiner.__new__(GSASMainPhaseRefiner)
        refiner.initial_state_error = 'previous failure'
        refiner._set_limits_to_data = MagicMock()
        refiner._clear_all_instrument_refinements = MagicMock()
        refiner._disable_background_refinement = MagicMock()
        refiner._disable_cell_refinement = MagicMock()
        refiner._disable_phase_scale_refinement = MagicMock()
        refiner.phase = MagicMock()
        refiner.histogram = MagicMock()
        self.assertTrue(refiner.setup_initial_state())
        self.assertEqual(refiner.initial_state_error, '')

    def test_pearson_does_not_run_after_initial_safety_setup_fails(self):
        manager = MagicMock()
        with patch.object(refiner_mod, 'GSASMainPhaseRefiner', autospec=True) as factory:
            factory.return_value.setup_initial_state.return_value = False
            with self.assertRaisesRegex(RuntimeError, 'instrument safety check failed'):
                refiner_mod.compute_gsas_ycalc_pearson(manager)
        manager.project.do_refinements.assert_not_called()

    def test_set_limits_to_data_preserves_existing_user_window(self):
        class _FakeHistogram:
            def __init__(self):
                self._lower = 12.5
                self._upper = 98.5
                self._excluded = [[20.0, 22.0]]
                self.refinement_payloads = []

            def Limits(self, which):
                return self._lower if which == "lower" else self._upper

            def Excluded(self, value=None):
                if value is None:
                    return list(self._excluded)
                self._excluded = list(value)

            def set_refinements(self, payload):
                self.refinement_payloads.append(payload)

            def getdata(self, kind):
                if kind != "x":
                    raise AssertionError(f"unexpected data kind: {kind}")
                return [0.0, 100.0]

        refiner = GSASMainPhaseRefiner.__new__(GSASMainPhaseRefiner)
        refiner.histogram = _FakeHistogram()
        refiner.project = MagicMock()

        with patch.object(refiner_mod, "apply_safe_limits", autospec=True) as safe_limits:
            refiner._set_limits_to_data()

        self.assertEqual(
            refiner.histogram.refinement_payloads[-1],
            {"Limits": {"low": 12.5, "high": 98.5}},
        )
        self.assertEqual(refiner.histogram.Excluded(), [[20.0, 22.0]])
        safe_limits.assert_called_once_with(refiner.project)


class DataExtractorAlignmentTests(unittest.TestCase):
    def test_get_all_arrays_uses_shared_mask_for_excluded_regions(self):
        class _FakeHistogram:
            def __init__(self):
                self._mask = np.array([False, True, False, True, False])

            def getdata(self, kind):
                if kind == "x":
                    return np.ma.array([1, 2, 3, 4, 5], mask=self._mask)
                if kind == "Q":
                    return np.ma.array([10, 20, 30, 40, 50], mask=self._mask)
                if kind == "d":
                    return np.ma.array([0.1, 0.2, 0.3, 0.4, 0.5], mask=self._mask)
                if kind == "yobs":
                    return np.ma.array([100, 200, 300, 400, 500], mask=[False] * 5)
                if kind == "ycalc":
                    return np.ma.array([90, 190, 290, 390, 490], mask=self._mask)
                if kind == "background":
                    return np.ma.array([5, 5, 5, 5, 5], mask=self._mask)
                raise KeyError(kind)

        arrays = GSASDataExtractor.get_all_arrays(_FakeHistogram())

        self.assertTrue(np.array_equal(arrays["x_native"], np.array([1, 3, 5])))
        self.assertTrue(np.array_equal(arrays["Q"], np.array([10, 30, 50])))
        self.assertTrue(np.array_equal(arrays["yobs"], np.array([100, 300, 500])))
        self.assertTrue(np.array_equal(arrays["ycalc"], np.array([90, 290, 490])))
        self.assertTrue(np.array_equal(arrays["residual"], np.array([10, 10, 10])))


class AutoBackgroundPointTests(unittest.TestCase):
    def test_estimate_background_keeps_positive_tail_support_with_sparse_zero_tail(self):
        n = 1200
        x = np.linspace(3000.0, 463000.0, n)
        y = 8.0 + 0.00002 * (x.max() - x)
        y += 12.0 * np.exp(-0.5 * ((x - 75000.0) / 2500.0) ** 2)
        y += 6.0 * np.exp(-0.5 * ((x - 220000.0) / 8000.0) ** 2)
        tail_mask = x > (x.min() + 0.8 * (x.max() - x.min()))
        y[tail_mask] = 0.0
        sparse_tail = np.flatnonzero(tail_mask)[::18]
        y[sparse_tail] = np.linspace(0.4, 2.0, sparse_tail.size)

        background, points, _resolved = estimate_background(x, y)

        self.assertGreater(float(np.median(background[tail_mask])), 0.05)
        tail_points = points[points[:, 0] >= x[tail_mask][0]]
        self.assertGreater(tail_points.shape[0], 5)
        self.assertGreater(float(np.median(tail_points[:, 1])), 0.05)


if __name__ == "__main__":
    unittest.main()
