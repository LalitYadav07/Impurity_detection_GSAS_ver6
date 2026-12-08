"""Fake-only coverage for checked background flags in joint refinement paths."""

import sys
import tempfile
import types
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from scripts import gsas_main_phase_refiner as refiner


class FakePhase:
    def __init__(self, name):
        self.name = name

    def set_refinements(self, payload):
        pass

    def clear_refinements(self, payload):
        pass

    def set_HAP_refinements(self, payload, histograms=None):
        pass

    def HAPvalue(self, name, value, targethistlist=None):
        pass


class FakeHistogram:
    name = "PWDR joint synthetic"

    def __init__(self, mode):
        self.mode = mode
        self.background_refine = False

    def set_refinements(self, payload):
        if "Background" not in payload:
            return
        requested = payload["Background"]["refine"]
        if self.mode == "throw":
            raise ValueError("synthetic background setter error")
        if self.mode == "refuse":
            return
        self.background_refine = requested

    def getHistEntryValue(self, path):
        if path == ["Background"]:
            return [["chebyschev-1", self.background_refine, 1, 0.0], {}]
        raise KeyError(path)

    def clear_refinements(self, payload):
        pass


class FakeProject:
    def __init__(self, mode):
        self.histogram = FakeHistogram(mode)
        self.phase_list = [FakePhase("Main phase")]
        self.data = {"Controls": {"data": {"max cyc": 1}}}
        self.do_refine_calls = 0

    def histograms(self):
        return [self.histogram]

    def phases(self):
        return self.phase_list

    def do_refinements(self, steps):
        self.do_refine_calls += 1


def _fake_add_phase(project, cif, *, phasename, histograms):
    phase = FakePhase(phasename)
    project.phase_list.append(phase)
    return phase


class JointBackgroundFlagChecks(unittest.TestCase):
    def _patch_joint_environment(self, stack, mode, folder):
        projects = []
        projects_by_path = {}

        def open_project(gpxfile):
            if gpxfile in projects_by_path:
                return projects_by_path[gpxfile]
            project = FakeProject(mode.pop(0) if isinstance(mode, list) else mode)
            projects.append(project)
            projects_by_path[gpxfile] = project
            return project

        gsasii = types.ModuleType("GSASII")
        gsasii.GSASIIscriptable = types.SimpleNamespace(G2Project=open_project)
        stack.enter_context(patch.dict(sys.modules, {"GSASII": gsasii}))
        stack.enter_context(patch.object(refiner, "clone_gpx", side_effect=lambda src, dst: Path(dst).write_text("fake gpx")))
        stack.enter_context(patch.object(refiner, "apply_safe_limits", return_value=None))
        stack.enter_context(patch.object(refiner, "get_hist_and_main_phase", side_effect=lambda project, name: (project.histogram, project.phase_list[0])))
        stack.enter_context(patch.object(refiner, "add_verified_phase", side_effect=_fake_add_phase))
        stack.enter_context(patch.object(refiner, "set_phase_cell_refine", return_value=None))
        stack.enter_context(patch.object(refiner, "_add_histogram_hold_constraint", return_value=None))
        stack.enter_context(patch.object(refiner, "require_phase_fractions", return_value=None))
        stack.enter_context(patch.object(
            refiner,
            "parse_gsas_lst",
            return_value={
                "Main phase": {"phase_fraction_pct": 100.0, "weight_fraction_pct": 100.0},
                "candidate": {"phase_fraction_pct": 10.0, "weight_fraction_pct": 10.0},
            },
        ))
        return projects

    def test_one_cycle_checks_flag_and_only_refines_after_successful_readback(self):
        for mode in ("throw", "refuse", "success"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
                projects = self._patch_joint_environment(stack, mode, folder)
                base = Path(folder) / "base.gpx"
                out = Path(folder) / "trial.gpx"
                base.write_text("base", encoding="utf-8")

                if mode == "success":
                    result = refiner.joint_refine_one_cycle(
                        str(base), str(out), "Main phase", {"candidate": "candidate.cif"}
                    )
                    self.assertIn("candidate", result)
                    self.assertEqual(projects[0].do_refine_calls, 1)
                else:
                    with self.assertRaisesRegex(
                        refiner.BackgroundRefinementFlagError,
                        r"PWDR joint synthetic to enabled",
                    ):
                        refiner.joint_refine_one_cycle(
                            str(base), str(out), "Main phase", {"candidate": "candidate.cif"}
                        )
                    self.assertEqual(projects[0].do_refine_calls, 0)

    def test_individual_validation_surfaces_flag_failures_and_cleans_temp_gpx(self):
        for mode in ("throw", "refuse", "success"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
                projects = self._patch_joint_environment(stack, mode, folder)
                base = Path(folder) / "base.gpx"
                out = Path(folder) / "validation_output.gpx"
                base.write_text("base", encoding="utf-8")
                if mode == "success":
                    result = refiner._validate_candidates_individually(
                        str(base), str(out), "Main phase", {"candidate": "candidate.cif"}, 0.05
                    )
                else:
                    with self.assertRaisesRegex(refiner.BackgroundRefinementFlagError, r"PWDR joint synthetic to enabled"):
                        refiner._validate_candidates_individually(
                            str(base), str(out), "Main phase", {"candidate": "candidate.cif"}, 0.05
                        )
                validation_gpx = out.with_suffix(".validation.gpx")
                self.assertFalse(validation_gpx.exists())
                if mode == "success":
                    self.assertEqual(result, {"candidate": "candidate.cif"})
                    self.assertEqual(projects[0].do_refine_calls, 1)
                else:
                    self.assertEqual(projects[0].do_refine_calls, 0)

    def test_batch_checks_flag_before_entering_existing_batch_fallback_region(self):
        for mode in ("throw", "refuse", "success"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
                projects = self._patch_joint_environment(stack, mode, folder)
                batch = stack.enter_context(patch.object(refiner, "refine_joint_checkpoints"))
                base = Path(folder) / "base.gpx"
                out = Path(folder) / "batch.gpx"
                base.write_text("base", encoding="utf-8")

                if mode == "success":
                    result = refiner.joint_refine_add_phases(
                        str(base), str(out), "Main phase", {"candidate": "candidate.cif"}
                    )
                    self.assertIn("candidate", result)
                    batch.assert_called_once()
                else:
                    with self.assertRaisesRegex(
                        refiner.BackgroundRefinementFlagError,
                        r"PWDR joint synthetic to enabled",
                    ):
                        refiner.joint_refine_add_phases(
                            str(base), str(out), "Main phase", {"candidate": "candidate.cif"}
                        )
                    batch.assert_not_called()
                self.assertEqual(sum(p.do_refine_calls for p in projects), 0)

    def test_systemic_flag_failure_during_candidate_recovery_is_not_reported_as_no_candidates(self):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            projects = self._patch_joint_environment(stack, ["success", "refuse"], folder)
            batch = stack.enter_context(patch.object(refiner, "refine_joint_checkpoints", side_effect=RuntimeError("batch stopped")))
            base = Path(folder) / "base.gpx"
            out = Path(folder) / "batch.gpx"
            base.write_text("base", encoding="utf-8")
            with self.assertRaises(refiner.BackgroundRefinementFlagError):
                refiner.joint_refine_add_phases(str(base), str(out), "Main phase", {"candidate": "candidate.cif"})
            batch.assert_called_once()
            self.assertEqual(sum(p.do_refine_calls for p in projects), 0)
            self.assertFalse(out.with_suffix(".validation.gpx").exists())


if __name__ == "__main__":
    unittest.main()
