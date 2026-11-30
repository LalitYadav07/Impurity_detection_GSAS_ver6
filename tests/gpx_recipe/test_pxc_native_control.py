"""Synthetic-only controls; no installed GSAS-II or experimental inputs."""
import copy
import importlib.util
import json
from pathlib import Path
import types

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("public_pxc_control", Path(__file__).with_name("pxc_native_control.py"))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)


def tables():
    return {
        "Fe": dict(fa=[10., 2.], fb=[1., 3.], fc=1., **{":0:FP": -.7, ":0:FPP": 2.3}),
        "O": dict(fa=[4., 1.], fb=[2., 4.], fc=.5, **{":0:FP": .02, ":0:FPP": .1}),
    }


def refs(explicit=False):
    hkl = np.array([[1, 0, 0], [0, 1, 0]], dtype=float)
    if explicit:
        hkl = np.concatenate([hkl, -hkl])
    r = np.zeros((len(hkl), 16)); r[:, :3] = hkl; r[:, 3] = 1 if explicit else 2
    r[:, 4] = 4.
    return r


def oracle(r):
    return M.intensity_oracle(r[:, :3], r[:, 4], np.array(M.POSITIONS), tables(), ":0:")


def test_oracle_anomalous_is_sensitive():
    p, n, a = oracle(refs())
    assert np.max(np.abs(p-n)) > 1
    np.testing.assert_array_equal(a, (p+n)/2)
    assert not np.array_equal(p, a)


def test_real_scattering_friedel_equal():
    t = tables()
    for row in t.values():
        row[":0:FPP"] = 0.
    r = refs(); p, n, _ = M.intensity_oracle(r[:, :3], r[:, 4], np.array(M.POSITIONS), t, ":0:")
    np.testing.assert_array_equal(p, n)


@pytest.mark.parametrize("explicit", [False, True])
def test_powder_accepts_merged_or_separate_friedel_rows(explicit):
    r = refs(explicit); p, n, a = oracle(r)
    r[:, 9] = p if explicit else a
    assert M.powder_groups(r, p, n)["passed"]


def test_isolated_sf_mismatch_is_not_full_powder_mismatch():
    r = refs(True); p, n, a = oracle(r); r[:, 9] = p
    assert np.max(np.abs(p-a)) > 1
    assert M.powder_groups(r, p, n)["passed"]


def test_merged_row_using_single_friedel_intensity_fails():
    r = refs(); p, n, _ = oracle(r); r[:, 9] = p
    result = M.powder_groups(r, p, n)
    assert not result["passed"]
    assert result["maximum_relative_scaled_error"] > 1e-3


@pytest.mark.parametrize("change", ["missing", "duplicate", "mult", "fractional", "nan"])
def test_bad_reflection_inventory_rejected(change):
    r = refs(True); p, n, a = oracle(r); r[:, 9] = a
    if change == "missing": r, p, n = r[:3], p[:3], n[:3]
    elif change == "duplicate": r[2, :3] = r[0, :3]
    elif change == "mult": r[0, 3] = 3.
    elif change == "fractional": r[0, 0] = .5
    else: r[0, 9] = np.nan
    with pytest.raises(ValueError): M.powder_groups(r, p, n)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_profile_rejected(bad):
    a = np.ones(10); b = a.copy(); b[0] = bad
    with pytest.raises(ValueError): M.profile_comparison(a, b)


def test_profile_reports_difference():
    a = np.arange(10, dtype=float)
    assert M.profile_comparison(a, a.copy())["passed"]
    assert not M.profile_comparison(a, a + 1)["passed"]


def test_json_accepts_native_scalar_types(tmp_path):
    M.save_json(tmp_path / "data.json", {"a": np.array([1., 2.]), "b": np.float64(3.)})
    assert json.loads((tmp_path / "data.json").read_text()) == {"a": [1., 2.], "b": 3.}
    assert not (tmp_path / "data.json.partial").exists()


def test_bad_return_retained_before_acceptance(tmp_path):
    a = np.array([np.nan])
    M.save_arrays(tmp_path / "return.npz", signal=a)
    with pytest.raises(ValueError): M.finite(a, (1,), "signal")
    with np.load(tmp_path / "return.npz", allow_pickle=False) as z:
        assert np.isnan(z["signal"][0])


def test_oversized_return_has_descriptor(tmp_path):
    with pytest.raises(ValueError):
        M.save_arrays(tmp_path / "return.npz", signal=np.zeros(M.MAX_FILE_BYTES//8+1))
    assert json.loads((tmp_path / "return.rejected.json").read_text())["status"] == "oversized_or_unsupported_return"


def test_unavailable_has_durable_receipt(tmp_path):
    def missing(): raise M.Unavailable("missing")
    r = M.run(tmp_path / "out", _runtime=missing)
    assert r["status"] == "unavailable" and not r["passed"]
    assert r["counts"]["SF_entered"] == 0
    assert json.loads((tmp_path / "out/RESULT.json").read_text())["status"] == "unavailable"


def test_internal_failure_is_not_unavailable(tmp_path):
    def broken(): raise KeyError("bug")
    assert M.run(tmp_path / "out", _runtime=broken)["status"] == "failed"


def mock_execution(*, hidden_sf=False, skip_sf=False, no_peak=False):
    def StructureFactor2(*_): pass
    def getFCJVoigt3(*_): pass
    def getPowderProfile(p, hd, x, vary, hist, phases, c, lookup):
        r = hist["Reflection Lists"]["phase"]["RefList"]
        if not phases["phase"]["General"].get("doPawley"):
            if not skip_sf: StructureFactor2()
            r[:, 9] = c["average"]
        else: r[:, 9] = [p[f"0::PWLref:{i}"] for i in range(len(r))]
        if not no_peak: getFCJVoigt3()
        return np.full(len(x), r[:, 9].sum()), np.zeros(len(x))
    math = types.SimpleNamespace(StructureFactor2=StructureFactor2, getPowderProfile=getPowderProfile,
                                 G2pwd=types.SimpleNamespace(getFCJVoigt3=getFCJVoigt3))
    def runtime():
        return None, {"GSASIIstrMath": math,
                      "GSASIImpsubs": types.SimpleNamespace(InitMP=lambda: (False, 1)),
                      "GSASIIstrMain": types.SimpleNamespace(ptx=types.SimpleNamespace(pyqlmninit=lambda: None))}, {"sf_variant": "synthetic"}
    def context(G, modules, folder, xyz):
        if hidden_sf: StructureFactor2()
        r = refs(); p, n, a = M.intensity_oracle(r[:, :3], r[:, 4], xyz, tables(), ":0:")
        return ({}, {}, np.linspace(20, 45, 20), {"Reflection Lists": {"phase": {"RefList": r}}},
                {"phase": {"General": {}}}, {"FFtables": tables(), "average": a}, {}, ":0:", "0::", "phase")
    return runtime, context


def test_mock_complete_driver_path_and_call_counts(tmp_path):
    runtime, context = mock_execution()
    r = M.run(tmp_path / "out", _runtime=runtime, _context=context)
    assert r["passed"] and r["status"] == "passed"
    assert r["counts"] == dict(profile_entered=4, profile_exited=4, SF_entered=2, SF_exited=2,
                                peak_entered=4, peak_exited=4, initialization_entered=1,
                                initialization_exited=1, refinement=0, experimental_inputs=0)
    assert len(r["states"]) == 2


@pytest.mark.parametrize("variant", ["hidden_sf", "skip_sf", "no_peak"])
def test_context_native_calls_and_exact_success_counts(tmp_path, variant):
    runtime, context = mock_execution(**{variant: True})
    r = M.run(tmp_path / "out", _runtime=runtime, _context=context)
    assert r["status"] == "failed" and not r["passed"]
    if variant == "hidden_sf":
        assert r["counts"]["SF_entered"] == 3
        assert r["counts"]["profile_entered"] < 4
    elif variant == "skip_sf": assert r["counts"]["SF_entered"] == 0
    else: assert r["counts"]["peak_entered"] == 0
    assert json.loads((tmp_path / "out/RESULT.json").read_text())["passed"] is False


def native_fields(positions=None):
    positions = np.array(M.POSITIONS) if positions is None else positions
    general = dict(Type="nuclear", Cell=[False, *M.CELL, 120.], AtomPtrs=[3, 1, 7, 9],
                   SGData=dict(SGInv=False, SGOps=[(np.eye(3), np.zeros(3))], SGCen=np.zeros((1, 3))))
    atoms = [[sp+"1", sp, "", *xyz, M.OCCUPANCIES[i], "1", 1, "I", M.UISO[i], *([0.]*6)]
             for i, (sp, xyz) in enumerate(zip(M.SPECIES, positions))]
    hap = dict(Extinction=[0., False], HStrain=[[0.]*6, [False]*6],
               **{"Pref.Ori.": ["MD", 1., False]}, Use=True, LeBail=False)
    phase = dict(pId=0, General=general, Atoms=atoms, Histograms={"hist": hap})
    r = refs(); r[:, 4] = [4., 5.]
    hist = dict(hId=0, name="hist", **{"Reflection Lists": {"phase": {"RefList": r}}},
                Data=[np.linspace(20., 45., 20)] + [np.zeros(20) for _ in range(5)])
    hist["Data"][2][:] = 1.
    params = {":0:Lam": 1.54, ":0:Zero": 0., "0::isMag": False,
              "0:0:BabA": 0., "0:0:BabU": 0., "0:0:Extinction": 0.}
    for i, val in enumerate([1/16, 1/25, 1/36, 0., 0., 0.]): params[f"0::A{i}"] = val
    for i, sp in enumerate(M.SPECIES):
        params.update({f"0::Atype:{i}": sp, f"0::Amul:{i}": 1., f"0::Afrac:{i}": M.OCCUPANCIES[i],
                       f"0::AI/A:{i}": "I", f"0::AUiso:{i}": M.UISO[i]})
        params.update({f"0::A{a}:{i}": v for a, v in zip("xyz", positions[i])})
        params.update({f"0::AU{a}:{i}": 0. for a in ("11", "22", "33", "12", "13", "23")})
    controls = {":0:histType": "PXC", "Natoms": {"0::": 2},
                "0:0:SizeType": "isotropic", "0:0:MustrainType": "isotropic"}
    return params, hist, {"phase": phase}, controls


def test_literal_fixture_binding():
    p, h, phases, c = native_fields()
    assert M.validate_fixture(p, h, phases, c, ":0:", "0::", "phase", np.array(M.POSITIONS))["passed"]


def test_isotropic_missing_uij_retains_native_zero_default():
    p, h, phases, c = native_fields()
    for key in list(p):
        if key.startswith("0::AU") and not key.startswith("0::AUiso"):
            del p[key]
    assert M.validate_fixture(p, h, phases, c, ":0:", "0::", "phase", np.array(M.POSITIONS))["passed"]


@pytest.mark.parametrize("field", ["cell", "op", "translation", "center", "extra_op", "position", "occupancy", "Uiso",
                                   "native_position", "native_occupancy", "native_Uiso", "BabA", "BabU", "HStrain",
                                   "native_HStrain", "texture", "extinction", "metric", "dspacing"])
def test_fixture_drift_rejected(field):
    p, h, phases, c = native_fields(); ph = phases["phase"]; g = ph["General"]; hap = ph["Histograms"]["hist"]
    if field == "cell": g["Cell"][1] += .01
    elif field == "op": g["SGData"]["SGOps"][0][0][0, 0] = -1
    elif field == "translation": g["SGData"]["SGOps"][0][1][0] = .5
    elif field == "center": g["SGData"]["SGCen"][0, 0] = .5
    elif field == "extra_op": g["SGData"]["SGOps"].append((np.eye(3), np.zeros(3)))
    elif field == "position": ph["Atoms"][0][3] += .01
    elif field == "occupancy": ph["Atoms"][0][6] = .5
    elif field == "Uiso": ph["Atoms"][0][10] += .001
    elif field == "native_position": p["0::Ax:0"] += .01
    elif field == "native_occupancy": p["0::Afrac:0"] = .5
    elif field == "native_Uiso": p["0::AUiso:0"] += .001
    elif field in ("BabA", "BabU"): p["0:0:"+field] = .01
    elif field == "HStrain": hap["HStrain"][0][0] = .001
    elif field == "native_HStrain": p["0:0:D11"] = .001
    elif field == "texture": hap["Pref.Ori."][1] = .9
    elif field == "extinction": p["0:0:Extinction"] = .001
    elif field == "metric": p["0::A0"] += .001
    else: h["Reflection Lists"]["phase"]["RefList"][0, 4] += .01
    with pytest.raises(ValueError): M.validate_fixture(p, h, phases, c, ":0:", "0::", "phase", np.array(M.POSITIONS))


def test_create_context_resets_native_gpx_index_before_reads(tmp_path):
    p, hist, phases, controls = native_fields()
    ph = phases["phase"]; calls = []
    io = types.SimpleNamespace(gpxSize=123)
    def read(label, result):
        def call(*args, **kwargs):
            assert io.gpxSize == -1
            calls.append(label); io.gpxSize = 99
            return result
        return call
    io.GetUsedHistogramsAndPhases = read("histograms", ({"hist": hist}, phases))
    io.GetRigidBodies = read("bodies", {"RBIds": {"Vector": [], "Residue": []}})
    io.GetControls = read("controls", controls)
    io.GetRigidBodyModels = lambda *a, **k: ([], {})
    io.GetPhaseData = lambda *a, **k: ({"0::": 2}, {}, [], p, {}, tables(), {}, {}, {}, {}, {})
    io.GetHistogramPhaseData = lambda *a, **k: ([], {}, {})
    io.GetHistogramData = lambda *a, **k: ([], {}, {}, {})
    io.GetFprime = lambda *a: None
    phase = types.SimpleNamespace(name="phase", data=ph, add_atom=lambda *args: None)
    histogram = types.SimpleNamespace(name="hist", data={"Background": [["chebyschev", False, 3, 0, 0, 0], {}],
        "data": [{}, [np.zeros(20) for _ in range(6)]]})
    project = types.SimpleNamespace(filename="invented.gpx", add_phase=lambda **k: phase,
        add_simulated_powder_histogram=lambda *a, **k: histogram, phases=lambda: [phase], save=lambda: None)
    G = types.SimpleNamespace(G2Project=lambda **k: project)
    M.create_context(G, {"GSASIIstrIO": io}, tmp_path, np.array(M.POSITIONS))
    assert calls == ["histograms", "bodies", "controls"]
    assert json.loads((tmp_path / "FIXTURE-CHECK.json").read_text())["passed"]


def test_transitive_module_failure_is_not_unavailable(monkeypatch):
    def missing(_): raise ModuleNotFoundError("transitive", name="transitive")
    monkeypatch.setattr(M.importlib, "import_module", missing)
    with pytest.raises(ModuleNotFoundError): M.runtime()


def test_runtime_absent_is_explicit(monkeypatch):
    def missing(_): raise ModuleNotFoundError("GSASII", name="GSASII")
    monkeypatch.setattr(M.importlib, "import_module", missing)
    with pytest.raises(M.Unavailable): M.runtime()


def test_existing_output_not_overwritten(tmp_path):
    with pytest.raises(FileExistsError): M.run(tmp_path)
