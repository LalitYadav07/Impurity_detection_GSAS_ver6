"""Fake-only checks that polish propagates background flag failures."""

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import scripts.gsas_main_phase_refiner as refiner


class FakeHistogram:
    name = "PWDR synthetic polish"

    def __init__(self, shared):
        self.shared = shared

    def set_refinements(self, payload):
        if "Background" not in payload:
            return
        self.shared["calls"] += 1
        if self.shared["calls"] == self.shared.get("fail_on_call"):
            raise ValueError("synthetic setter failure")
        if self.shared["calls"] != self.shared.get("refuse_on_call"):
            self.shared["refine"] = payload["Background"]["refine"]

    def getHistEntryValue(self, path):
        if path == ["Background"]:
            return [["chebyschev-1", self.shared["refine"], 1, 0.0], {}]
        if path == ["Sample Parameters"]:
            return {"Scale": [1.0, False]}
        raise KeyError(path)

    def setHistEntryValue(self, path, value):
        if path != ["Sample Parameters"]:
            raise KeyError(path)

    def clear_refinements(self, payload):
        pass

    def get_wR(self):
        return 5.0


class FakePhase:
    name = "Main phase"

    def set_refinements(self, payload):
        pass

    def set_HAP_refinements(self, payload, histograms=None):
        pass


class FakeProject:
    def __init__(self, shared, path):
        self.histogram = FakeHistogram(shared)
        self.phase = FakePhase()
        self.data = {"Controls": {"data": {"max cyc": 1}}}
        self.path = path
        self.refine_calls = 0

    def histograms(self):
        return [self.histogram]

    def phases(self):
        return [self.phase]

    def save(self, path):
        Path(path).write_text("synthetic project", encoding="utf-8")

    def do_refinements(self, steps):
        self.refine_calls += 1


class PolishBackgroundRefinementFlagTests(unittest.TestCase):
    def test_checked_setter_verifies_true_and_false(self):
        for requested in (True, False):
            with self.subTest(requested=requested):
                shared = {"calls": 0, "refine": not requested}
                hist = FakeHistogram(shared)
                refiner._set_background_refinement_verified(hist, requested)
                self.assertIs(shared["refine"], requested)

    def test_checked_setter_rejects_exception_silent_refusal_and_bad_readback(self):
        shared = {"calls": 0, "refine": False, "fail_on_call": 1}
        with self.assertRaisesRegex(
            refiner.BackgroundRefinementFlagError,
            r"PWDR synthetic polish to enabled.*synthetic setter failure",
        ):
            refiner._set_background_refinement_verified(FakeHistogram(shared), True)

        shared = {"calls": 0, "refine": False, "refuse_on_call": 1}
        with self.assertRaisesRegex(
            refiner.BackgroundRefinementFlagError,
            r"PWDR synthetic polish to enabled.*expected refine=True",
        ):
            refiner._set_background_refinement_verified(FakeHistogram(shared), True)

        class MalformedHistogram(FakeHistogram):
            def getHistEntryValue(self, path):
                return [["chebyschev-1"], {}]

        with self.assertRaisesRegex(
            refiner.BackgroundRefinementFlagError,
            r"PWDR synthetic polish to enabled.*malformed",
        ):
            refiner._set_background_refinement_verified(
                MalformedHistogram({"calls": 0, "refine": False}), True
            )

        class UnreadableHistogram(FakeHistogram):
            def getHistEntryValue(self, path):
                raise OSError("synthetic readback failure")

        with self.assertRaisesRegex(
            refiner.BackgroundRefinementFlagError,
            r"PWDR synthetic polish to enabled.*synthetic readback failure",
        ):
            refiner._set_background_refinement_verified(
                UnreadableHistogram({"calls": 0, "refine": False}), True
            )

    def _run_polish_with_flag_failure(
        self,
        *,
        fail_on_call,
        refuse_on_call=None,
        stabilization_cycles,
        refine_cell_for_all=True,
        skip_fresh_lst_regen=True,
    ):
        shared = {
            "calls": 0,
            "refine": False,
            "fail_on_call": fail_on_call,
            "refuse_on_call": refuse_on_call,
        }
        projects = []

        def open_project(path):
            project = FakeProject(shared, path)
            projects.append(project)
            return project

        gsasii_module = types.ModuleType("GSASII")
        gsasii_module.GSASIIscriptable = types.SimpleNamespace(G2Project=lambda gpxfile: open_project(gpxfile))
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder) / "base.gpx"
            out = Path(folder) / "polished.gpx"
            base.write_text("synthetic base", encoding="utf-8")
            base.with_suffix(".lst").write_text("GOF = 1.0\n", encoding="utf-8")

            with patch.dict(
                sys.modules,
                {"GSASII": gsasii_module, "gsas_main_phase_refiner": refiner},
            ), patch.object(
                refiner, "apply_safe_limits", return_value=None
            ), patch.object(
                refiner,
                "parse_gsas_lst",
                return_value={"Main phase": {"weight_fraction_pct": 100.0, "phase_fraction_pct": 100.0}},
            ), patch.object(
                refiner, "resolve_polish_cell_targets", return_value=["Main phase"]
            ):
                with self.assertRaisesRegex(
                    refiner.BackgroundRefinementFlagError,
                    r"PWDR synthetic polish to enabled",
                ):
                    refiner.joint_refine_polish(
                        base_gpx=str(base),
                        out_gpx=str(out),
                        main_phase_name="Main phase",
                        max_polish_cycles=1,
                        refine_cell_for_all=refine_cell_for_all,
                        refine_background=True,
                        target_phase_names=["Main phase"],
                        stabilization_cycles=stabilization_cycles,
                        skip_fresh_lst_regen=skip_fresh_lst_regen,
                    )
                self.assertEqual(out.read_text(encoding="utf-8"), base.read_text(encoding="utf-8"))
                checkpoint = out.with_suffix(".checkpoint.gpx")
                self.assertEqual(checkpoint.read_text(encoding="utf-8"), base.read_text(encoding="utf-8"))

        self.assertTrue(projects)
        self.assertTrue(all(project.refine_calls == 0 for project in projects))

    def test_stabilization_catch_does_not_return_base_as_success_after_flag_failure(self):
        # Initial stabilization setter succeeds; the setter inside _refine refuses.
        self._run_polish_with_flag_failure(fail_on_call=2, stabilization_cycles=1)

    def test_cell_trial_catch_does_not_fall_through_to_success_tuple(self):
        # The first requested enable occurs inside the guarded cell trial.
        self._run_polish_with_flag_failure(
            fail_on_call=None,
            refuse_on_call=1,
            stabilization_cycles=0,
        )

    def test_listing_regeneration_catch_does_not_return_fallback_success(self):
        # With cell work disabled and listing reuse disabled, failure during
        # final regeneration must escape instead of returning last-good values.
        self._run_polish_with_flag_failure(
            fail_on_call=1,
            stabilization_cycles=0,
            refine_cell_for_all=False,
            skip_fresh_lst_regen=False,
        )

    def test_regeneration_restores_checkpoint_after_saving_configuration(self):
        # First enable succeeds and the working GPX is saved; the second
        # readback fails before the fit. The accepted checkpoint is restored.
        self._run_polish_with_flag_failure(
            fail_on_call=2,
            stabilization_cycles=0,
            refine_cell_for_all=False,
            skip_fresh_lst_regen=False,
        )


if __name__ == "__main__":
    unittest.main()
