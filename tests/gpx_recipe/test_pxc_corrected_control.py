"""Source and full mock orchestration tests; never import native GSAS-II."""
import copy
import importlib.util
import json
from pathlib import Path
import types

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("pxc_corrected", Path(__file__).with_name("pxc_corrected_control.py"))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)


def synthetic_patch(monkeypatch):
    p = M.P
    source = ("def StructureFactor2():\n    return " + repr(p.CHANGES[0][0]) + "\n\n"
              "def StructureFactorDerv2():\n    return " + repr(p.CHANGES[1][0]) + "\n") .encode()
    target = source
    for old, new in p.CHANGES: target = target.replace(old.encode(), new.encode())
    monkeypatch.setattr(p, "OLD_FILE", p.sha(source)); monkeypatch.setattr(p, "NEW_FILE", p.sha(target))
    monkeypatch.setattr(p, "OLD_FUNCTIONS", p.functions(source)); monkeypatch.setattr(p, "NEW_FUNCTIONS", p.functions(target))
    return source, target


def test_exact_two_condition_patch(monkeypatch):
    source, target = synthetic_patch(monkeypatch)
    assert M.P.corrected(source) == target
    assert source.count(b"'PNC','PNT'") == 2
    assert target.count(b"'PNC','PNT','PXC'") == 2


@pytest.mark.parametrize("fault", ["source", "function", "target"])
def test_patch_rejects_changed_contract(monkeypatch, fault):
    source, target = synthetic_patch(monkeypatch)
    if fault == "source": source += b"\n"
    elif fault == "function": monkeypatch.setattr(M.P, "OLD_FUNCTIONS", {})
    else: monkeypatch.setattr(M.P, "NEW_FILE", "0"*64)
    with pytest.raises(ValueError): M.P.corrected(source)


def test_build_only_install_and_receipt(tmp_path, monkeypatch):
    source, target = synthetic_patch(monkeypatch)
    path = tmp_path / "native.py"; path.write_bytes(source)
    record = M.P.install(path, tmp_path / "receipt.json")
    assert path.read_bytes() == target and record["changed_conditions"] == 2
    with pytest.raises(ValueError): M.P.install(path, tmp_path / "receipt.json")


def test_patch_rejects_symlink(tmp_path, monkeypatch):
    source, _ = synthetic_patch(monkeypatch)
    path = tmp_path / "native.py"; path.write_bytes(source)
    link = tmp_path / "link.py"; link.symlink_to(path)
    with pytest.raises(ValueError): M.P.install(link, tmp_path / "receipt.json")
    assert path.read_bytes() == source


def base_context():
    p = {":0:Lam": 1.54, "0:0:BabA": 0., "0:0:BabU": 0.}
    for i, sp in enumerate(M.B.SPECIES):
        p.update({f"0::Atype:{i}": sp, f"0::Amul:{i}": 1., f"0::Afrac:{i}": M.B.OCCUPANCIES[i],
                  f"0::AI/A:{i}": "I", f"0::AUiso:{i}": M.B.UISO[i]})
        for a, v in zip("xyz", M.B.POSITIONS[i]): p[f"0::A{a}:{i}"] = v
    tables = {"Fe": dict(fa=[10., 2.], fb=[1., 3.], fc=1., **{":0:FP": -.7, ":0:FPP": 2.3}),
              "O": dict(fa=[4., 1.], fb=[2., 4.], fc=.5, **{":0:FP": .02, ":0:FPP": .1})}
    c = {":0:histType": "PXC", "Natoms": {"0::": 2}, "FFtables": tables,
         "EFtables": {}, "ORBtables": {}, "BLtables": {}}
    group = dict(SGInv=False, SGOps=[(np.eye(3), np.zeros(3))], SGCen=[np.zeros(3)])
    return p, c, ":0:", "0::", group


def test_finite_difference_boundary_is_one_sided():
    p = {"0::Afrac:1": 1.}; visited = []
    def f(v):
        x = v["0::Afrac:1"]; visited.append(x)
        assert x <= 1.
        return np.array([x*x])
    value, method = M.finite_difference(f, p, "0::Afrac:1", 1e-5, np.array([1.]))
    assert method == "backward_second_order" and len(visited) == 2
    np.testing.assert_allclose(value, [2.], atol=1e-9)


def test_central_finite_difference_known_polynomial():
    value, method = M.finite_difference(lambda p: np.array([p["x"]**2]), {"x": .4}, "x", 1e-5, np.array([.16]))
    assert method == "central"
    np.testing.assert_allclose(value, [.8], atol=1e-9)


def test_case_copy_isolation_and_controls():
    base = base_context()
    a = M.case(base, "anisotropic"); n = M.case(base, "no_anomalous"); centro = M.case(base, "centrosymmetric")
    assert a[0]["0::AI/A:0"] == "A" and a[0]["0::AU12:0"] == .002
    assert n[1]["FFtables"]["Fe"][":0:FPP"] == 0.
    assert base[1]["FFtables"]["Fe"][":0:FPP"] == 2.3
    assert centro[0]["0::Amul:0"] == 2. and centro[-1]["SGInv"] is True


def fake_native(*, wrong_gradient=False):
    counts = {"SF": 0, "derivative": 0}
    def StructureFactor2(ref, metric, hf, pf, group, controls, p):
        counts["SF"] += 1
        ref["RefList"][:, 9] = M.oracle(p, controls, group, hf, pf, neutron=controls[hf+"histType"] in ("PNC", "PNT"))[0]
        ref["FF"] = dict(El=["Fe", "O"], FF=np.ones((6, 2)))
    def StructureFactorDerv2(ref, metric, hf, pf, group, controls, p):
        assert ref["FF"]["FF"].shape == (6, 2), "native derivative requires the populated forward cache"
        counts["derivative"] += 1
        f = lambda v: M.oracle(v, controls, group, hf, pf)[0]
        return {field: M.finite_difference(f, p, field, 1e-6, f(p))[0] * (0. if wrong_gradient else 1.)
                for field in M.fields(p, pf, p[pf+"AI/A:0"] == "A")}
    return types.SimpleNamespace(StructureFactor2=StructureFactor2, StructureFactorDerv2=StructureFactorDerv2), counts


def test_all_direct_mock_cases_and_call_inventory(tmp_path):
    native, counts = fake_native()
    rows = M.direct_checks(native, base_context(), tmp_path, None)
    assert len(rows) == 7 and all(r["passed"] for r in rows)
    assert counts == {"SF": 127, "derivative": 2}
    assert sum(len(r["derivatives"]) for r in rows) == 60
    assert len(list(tmp_path.rglob("F2-*.npz"))) == 127


def test_wrong_derivatives_fail_without_discarding_returns(tmp_path):
    native, _ = fake_native(wrong_gradient=True)
    rows = M.direct_checks(native, base_context(), tmp_path, None)
    assert not rows[0]["passed"] and not rows[1]["passed"]
    assert (tmp_path / "anisotropic/native-derivatives.npz").is_file()
    assert (tmp_path / "PNC/RESULT.json").is_file()


def test_full_candidate_run_counts_and_returns(tmp_path, monkeypatch):
    native, _ = fake_native()
    native.getPowderProfile = lambda *args: None
    native.G2pwd = types.SimpleNamespace(getFCJVoigt3=lambda *args: None)
    modules = {"GSASIIstrMath": native, "GSASIIstrMain": types.SimpleNamespace()}
    counts = dict(SF_entered=2, SF_exited=2, profile_entered=4, profile_exited=4,
                  peak_entered=100, peak_exited=100, initialization_entered=1,
                  initialization_exited=1, refinement=0, experimental_inputs=0)
    monkeypatch.setattr(M.B, "run", lambda *a, **k: {"passed": True, "counts": counts})
    def context(*args):
        p, c, hf, pf, group = base_context()
        return p, {}, np.arange(6.), {}, {"phase": {"General": {"SGData": group}}}, c, {}, hf, pf, "phase"
    monkeypatch.setattr(M.B, "create_context", context)
    runtime = lambda receipt: (None, modules, {"synthetic": True})
    result = M.run(tmp_path / "out", "unused", _runtime=runtime)
    assert result["passed"] and result["status"] == "passed"
    assert result["counts"]["SF_entered"] == 129
    assert result["counts"]["derivative_entered"] == 2
    assert json.loads((tmp_path / "out/RESULT.json").read_text())["passed"]


def test_full_run_preserves_preflight_error(tmp_path):
    def broken(receipt): raise ValueError("deliberate setup error")
    result = M.run(tmp_path / "out", "unused", _runtime=broken)
    assert not result["passed"] and "deliberate setup error" in result["traceback"]
    assert (tmp_path / "out/RESULT.json").is_file()


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_nonfinite_derivative_rejected(value):
    with pytest.raises(ValueError): M.scaled_error(np.array([value]), np.array([1.]))


def test_no_anomalous_and_centrosymmetric_are_true_negative_controls():
    for kind in ("no_anomalous", "centrosymmetric"):
        p, c, hf, pf, group = M.case(base_context(), kind)
        _, plus, minus = M.oracle(p, c, group, hf, pf)
        np.testing.assert_array_equal(plus, minus)


def test_single_crystal_is_not_powder_mean():
    p, c, hf, pf, group = M.case(base_context(), "single_crystal")
    expected, plus, minus = M.oracle(p, c, group, hf, pf)
    np.testing.assert_array_equal(expected, plus)
    assert not np.array_equal(expected, (plus+minus)/2)


def test_candidate_workflow_is_branch_isolated():
    root = Path(__file__).resolve().parents[2]
    text = (root / ".github/workflows/pxc-corrected-control.yaml").read_text()
    assert "codex/pxc-corrected-20261130" in text
    assert "codex/pxc-native-control-20261130" not in text
    assert "--network none" in text and "--memory=8g" in text and "--cpus=1" in text
