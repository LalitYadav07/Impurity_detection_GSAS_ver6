"""Fake-only checks for rapid-validation background refine flag handling."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import scripts.rapid_hypothesis_pipeline as rapid


class FakeHistogram:
    name = "PWDR synthetic"

    def __init__(self, refine=False):
        self.refine = refine
        self.setter_error = None
        self.readback_error = None
        self.returned_background = None
        self.ignore_set = False

    def set_refinements(self, payload):
        if self.setter_error is not None:
            raise self.setter_error
        requested = payload["Background"]["refine"]
        if not self.ignore_set:
            self.refine = requested

    def getHistEntryValue(self, path):
        if self.readback_error is not None:
            raise self.readback_error
        if self.returned_background is not None:
            return self.returned_background
        return [["chebyschev-1", self.refine, 2, 0.0, 0.0], {}]


class RapidBackgroundRefineFlagTests(unittest.TestCase):
    def test_true_and_false_requests_are_set_and_verified(self):
        for requested in (True, False):
            with self.subTest(requested=requested):
                hist = FakeHistogram(refine=not requested)
                rapid._set_background_refine(hist, requested)
                self.assertEqual(hist.refine, requested)

    def test_setter_exception_is_contextual(self):
        hist = FakeHistogram()
        hist.setter_error = ValueError("setter unavailable")
        with self.assertRaisesRegex(
            RuntimeError, r"PWDR synthetic to enabled.*setter unavailable"
        ):
            rapid._set_background_refine(hist, True)

    def test_silent_refusal_is_contextual_for_both_states(self):
        for requested in (True, False):
            with self.subTest(requested=requested):
                hist = FakeHistogram(refine=not requested)
                hist.ignore_set = True
                state = "enabled" if requested else "disabled"
                with self.assertRaisesRegex(RuntimeError, rf"PWDR synthetic to {state}.*expected refine={requested}"):
                    rapid._set_background_refine(hist, requested)

    def test_unreadable_or_malformed_flag_is_contextual(self):
        cases = (
            ("readback failure", "readback_error"),
            ("malformed background", "returned_background"),
        )
        for label, field in cases:
            with self.subTest(label=label):
                hist = FakeHistogram()
                if field == "readback_error":
                    hist.readback_error = OSError("readback unavailable")
                else:
                    hist.returned_background = [["chebyschev-1"], {}]
                with self.assertRaisesRegex(RuntimeError, r"PWDR synthetic to enabled"):
                    rapid._set_background_refine(hist, True)

    def test_refused_enable_stops_stable_validation_before_stage(self):
        hist = FakeHistogram(refine=False)
        hist.ignore_set = True
        phase = SimpleNamespace(name="Synthetic phase")
        project = SimpleNamespace(phases=lambda: [phase])
        manager = SimpleNamespace(main_histogram=hist, project=project)

        with tempfile.TemporaryDirectory() as folder, patch.object(
            rapid, "_configure_project_background", return_value=None
        ), patch.object(
            rapid, "_initial_hap_scales", return_value=[1.0]
        ), patch.object(
            rapid, "_candidate_refine_flags", return_value=[True]
        ), patch.object(
            rapid, "_checkpoint_project", return_value=Path(folder) / "checkpoint.gpx"
        ), patch.object(
            rapid, "_hold_histogram_scale_and_profile", return_value=None
        ), patch.object(
            rapid, "_set_phase_hap_scale", return_value=None
        ), patch.object(
            rapid, "set_phase_cell_refine", return_value=None
        ), patch.object(
            rapid, "_run_gsas_stage"
        ) as run_stage:
            with self.assertRaisesRegex(RuntimeError, r"PWDR synthetic to enabled"):
                rapid._run_stable_gsas_validation(
                    manager,
                    Path(folder) / "validation.gpx",
                    {"phase_coefs512": "1"},
                    n_candidate_phases=1,
                    cfg={},
                )

        run_stage.assert_not_called()


if __name__ == "__main__":
    unittest.main()
