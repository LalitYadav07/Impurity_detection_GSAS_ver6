"""Fake-only failure-path checks for staged background flags."""

import unittest
from unittest.mock import MagicMock

from scripts.gsas_main_phase_refiner import GSASMainPhaseRefiner, RefinementResults


class FakePhase:
    name = "Synthetic phase"

    def set_HAP_refinements(self, payload, histograms=None):
        pass


class FakeHistogram:
    name = "PWDR synthetic stage"

    def __init__(self, project=None, *, flag=True, fail_request=None, refuse_request=None, mutate_then_fail=False):
        self.project = project
        self.flag = flag
        self.fail_request = fail_request
        self.refuse_request = refuse_request
        self.mutate_then_fail = mutate_then_fail

    def _get_flag(self):
        if self.project is not None:
            return bool(self.project.data["background_refine"])
        return bool(self.flag)

    def _set_flag(self, value):
        if self.project is not None:
            self.project.data["background_refine"] = bool(value)
        else:
            self.flag = bool(value)

    def set_refinements(self, payload):
        request = bool(payload["Background"]["refine"])
        if request == self.fail_request:
            if self.mutate_then_fail:
                self._set_flag(not request)
            raise ValueError(f"synthetic setter failure for {request}")
        if request == self.refuse_request:
            # Model a silent refusal with the stored refine flag remaining off.
            if request:
                self._set_flag(False)
            return
        self._set_flag(request)

    def getHistEntryValue(self, path):
        if path == ["Background"]:
            return [["chebyschev-1", self._get_flag(), 1, 0.0], {}]
        raise KeyError(path)


class FakeCellProject:
    def __init__(self, *, background_refine=True, refine_action=None):
        self.data = {
            "Controls": {"data": {"max cyc": 5}},
            "background_refine": bool(background_refine),
            "cell": (4.0, 5.0, 6.0, 90.0, 90.0, 90.0),
        }
        self.phase = FakePhase()
        self.histogram = FakeHistogram(self)
        self.refine_action = refine_action
        self.refine_calls = 0

    def histograms(self):
        return [self.histogram]

    def phases(self):
        return [self.phase]

    def refine(self):
        self.refine_calls += 1
        if self.refine_action is not None:
            self.refine_action(self)


def _failed_result(message="cell trial should not run"):
    return RefinementResults(
        success=False,
        rwp=999.0,
        chi2=999.0,
        scale=1.0,
        background_params={},
        cell_params={},
        convergence_cycles=0,
        error_message=message,
    )


def _successful_result(rwp=12.0):
    return RefinementResults(
        success=True,
        rwp=rwp,
        chi2=1.0,
        scale=1.0,
        background_params={},
        cell_params={},
        convergence_cycles=1,
    )


class StagedBackgroundFlagFailureTests(unittest.TestCase):
    def _initial_state_refiner(self, histogram):
        refiner = GSASMainPhaseRefiner.__new__(GSASMainPhaseRefiner)
        refiner.project = MagicMock()
        refiner.histogram = histogram
        refiner.phase = FakePhase()
        refiner.initial_state_error = ""
        refiner._set_limits_to_data = MagicMock()
        refiner._clear_all_instrument_refinements = MagicMock()
        refiner._disable_cell_refinement = MagicMock()
        refiner._disable_phase_scale_refinement = MagicMock()
        return refiner

    def test_off_setter_throw_or_silent_refusal_blocks_initial_setup_and_scale_fit(self):
        for failure in ("throw", "refuse"):
            with self.subTest(failure=failure):
                hist_setup = FakeHistogram(
                    flag=True,
                    fail_request=False if failure == "throw" else None,
                    refuse_request=False if failure == "refuse" else None,
                )
                refiner = self._initial_state_refiner(hist_setup)
                self.assertFalse(refiner.setup_initial_state())
                self.assertIn("background refinement", refiner.initial_state_error.lower())
                refiner.project.refine.assert_not_called()

                hist_scale = FakeHistogram(
                    flag=True,
                    fail_request=False if failure == "throw" else None,
                    refuse_request=False if failure == "refuse" else None,
                )
                scale_refiner = GSASMainPhaseRefiner.__new__(GSASMainPhaseRefiner)
                scale_refiner.project = MagicMock()
                scale_refiner.histogram = hist_scale
                scale_refiner._enable_scale_refinement = MagicMock()
                scale_refiner._disable_cell_refinement = MagicMock()
                result = scale_refiner.refine_stage_scale()
                self.assertFalse(result.success)
                scale_refiner.project.refine.assert_not_called()

    def _cell_refiner(self, project):
        refiner = GSASMainPhaseRefiner.__new__(GSASMainPhaseRefiner)
        refiner.project = project
        refiner.histogram = project.histogram
        refiner.phase = project.phase
        refiner._enable_scale_refinement = MagicMock()
        refiner._enable_cell_refinement = MagicMock()
        refiner._disable_cell_refinement = MagicMock()
        refiner._read_cell_from_data = MagicMock(return_value=project.data["cell"])
        refiner._write_cell_to_data = MagicMock()
        refiner._extract_refinement_results = MagicMock(return_value=_failed_result())
        return refiner

    def test_cell_enable_throw_or_silent_refusal_restores_checkpoint_and_skips_retry_fit(self):
        for failure in ("throw", "refuse"):
            with self.subTest(failure=failure):
                project = FakeCellProject(background_refine=True)
                project.histogram.fail_request = True if failure == "throw" else None
                project.histogram.refuse_request = True if failure == "refuse" else None
                project.histogram.mutate_then_fail = failure == "throw"
                refiner = self._cell_refiner(project)

                result = refiner.refine_stage_cell()

                self.assertFalse(result.success)
                self.assertIn("background refinement flag", result.error_message.lower())
                self.assertIn("restored the pre-cell checkpoint", result.error_message)
                self.assertTrue(project.data["background_refine"])
                self.assertEqual(project.data["cell"], (4.0, 5.0, 6.0, 90.0, 90.0, 90.0))
                self.assertEqual(project.refine_calls, 0)
                refiner._extract_refinement_results.assert_not_called()

    def test_cell_fallback_checks_restored_flag_before_second_fit(self):
        def fail_first_trial(project):
            project.data["cell"] = (5.0, 5.0, 6.0, 90.0, 90.0, 90.0)
            project.histogram.getHistEntryValue = lambda path: [["chebyschev-1", False, 1, 0.0], {}]
            raise ValueError("synthetic non-background cell failure")

        project = FakeCellProject(background_refine=True, refine_action=fail_first_trial)
        refiner = self._cell_refiner(project)
        refiner._enable_background_refinement = MagicMock()

        result = refiner.refine_stage_cell()

        self.assertFalse(result.success)
        self.assertIn("could not be verified as enabled", result.error_message)
        self.assertEqual(project.refine_calls, 1)
        self.assertTrue(project.data["background_refine"])
        self.assertEqual(project.data["cell"], (4.0, 5.0, 6.0, 90.0, 90.0, 90.0))
        refiner._extract_refinement_results.assert_not_called()

    def test_non_background_cell_failure_keeps_valid_background_only_fallback(self):
        def fail_once(project):
            if project.refine_calls == 1:
                raise ValueError("synthetic non-background cell failure")

        project = FakeCellProject(background_refine=True, refine_action=fail_once)
        refiner = self._cell_refiner(project)
        refiner._extract_refinement_results = MagicMock(return_value=_successful_result())

        result = refiner.refine_stage_cell()

        self.assertTrue(result.success)
        self.assertIn("synthetic non-background cell failure", result.error_message)
        self.assertEqual(project.refine_calls, 2)
        self.assertTrue(project.data["background_refine"])

    def test_missing_pre_cell_checkpoint_never_starts_a_fallback_fit(self):
        def fail(project):
            raise ValueError("synthetic cell failure")
        project = FakeCellProject(background_refine=True, refine_action=fail)
        refiner = self._cell_refiner(project)
        refiner.phase = None
        refiner._enable_background_refinement = MagicMock()
        result = refiner.refine_stage_cell()
        self.assertFalse(result.success)
        self.assertIn("pre-cell checkpoint is unavailable", result.error_message)
        self.assertEqual(project.refine_calls, 1)


if __name__ == "__main__":
    unittest.main()
