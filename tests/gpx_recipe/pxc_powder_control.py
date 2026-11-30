"""Public installed-v4 PXC regression, including a triclinic Uij control.

No fitted data or model is used. Uij follows the native CIF crystallographic
convention: off-diagonal reciprocal metric terms enter isotropic d-spacing,
while anisotropic Uij scales by the reciprocal-axis lengths sqrt(diag(G)).
"""
from __future__ import annotations
import argparse
import copy
import importlib.util
import inspect
import json
import math
from pathlib import Path
import sys
import traceback

import numpy as np


def sibling(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


B = sibling("pxc_native_control")
from gpx_recipe.symmetry import kernel_patch as P

TRICLINIC_METRIC = np.array([[1/16, .007, -.003], [.007, 1/25, .004], [-.003, .004, 1/36]], np.float64)
STEPS = (1e-5, 1e-6)
DERIVATIVE_TOLERANCE = 1e-6
HKL = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [2, 1, 1], [-1, 2, 1]], np.float64)
TENSOR = (.012, .016, .020, .002, .001, .0015)
BASELINE = dict(run_id=46396300102, source="95cb5891b5768c480708cd6ee52e3300241130c4",
    archive_sha256="a222334f86854d69f7cc147c01498972e8603bf4ccefad63ca9f8628b70ef0fe",
    state_profile_L2=[0.06267317541409785, 0.06467874165681721],
    state_maximum_F2_error=[0.13225451616903033, 0.13225734777856402],
    recomputed=False)


def production_runtime():
    G, modules, meta = B.runtime(); m = modules["GSASIIstrMath"]
    actual = {k: B.function_hash(getattr(m, k)) for k in P.CORRECTED_NUCLEAR_FUNCTIONS}
    if (actual != P.CORRECTED_NUCLEAR_FUNCTIONS
            or B.sha(Path(m.__file__).read_bytes()) != P.CORRECTED_PRODUCTION_SHA256):
        raise ValueError("Installed v4 production source and both nuclear functions required")
    meta["patch_version"] = P.PATCH_VERSION
    return G, modules, meta


def reflection_rows(metric=None):
    metric = np.diag(1/np.array(B.CELL[:3])**2) if metric is None else np.asarray(metric, np.float64)
    rows = np.zeros((len(HKL), 16), np.float64)
    rows[:, :3] = HKL; rows[:, 3] = 2.
    rows[:, 4] = 1 / np.sqrt(np.einsum("ni,ij,nj->n", HKL, metric, HKL))
    rows[:, 14] = 2.  # Declared wavelength for the direct neutron regression.
    return rows


def oracle(params, controls, group, hf, pf, *, neutron=False, metric=None):
    """Independent scalar complex sum and crystallographic Uij exponent."""
    metric = np.diag(1/np.array(B.CELL[:3])**2) if metric is None else np.asarray(metric, np.float64)
    if (metric.shape != (3, 3) or not np.isfinite(metric).all()
            or not np.array_equal(metric, metric.T) or np.linalg.eigvalsh(metric).min() <= 0):
        raise ValueError("Positive symmetric reciprocal metric required")
    plus = []; minus = []
    for h in HKL:
        q = h * np.sqrt(np.diag(metric)); sq = float(h @ metric @ h) / 4.
        forward = 0j; reverse = 0j
        for i in range(2):
            element = params[pf+f"Atype:{i}"]
            if neutron:
                real, imag = controls["BLtables"][element][1]["SL"]
                factor = complex(real, imag)
            else:
                t = controls["FFtables"][element]
                real = sum(float(a)*math.exp(-float(b)*sq) for a, b in zip(t["fa"], t["fb"]))
                factor = complex(real + t["fc"] + t[hf+"FP"], t[hf+"FPP"])
            if params[pf+f"AI/A:{i}"] == "I":
                thermal = math.exp(-8*math.pi**2*sq*params[pf+f"AUiso:{i}"])
            else:
                a, b, c, d, e, f = [params[pf+f"AU{k}:{i}"] for k in ("11", "22", "33", "12", "13", "23")]
                u = np.array([[a, d, e], [d, b, f], [e, f, c]])
                if np.linalg.eigvalsh(u).min() <= 0:
                    raise ValueError("Finite-difference tensor left its positive domain")
                thermal = math.exp(-2*math.pi**2*float(q @ u @ q))
            xyz = np.array([params[pf+f"A{k}:{i}"] + params.get(pf+f"dA{k}:{i}", 0.) for k in "xyz"])
            phase = 2*math.pi*float(h @ xyz)
            z = complex(math.cos(phase), math.sin(phase))
            if group["SGInv"]:
                z = z + z.conjugate()
            weight = params[pf+f"Afrac:{i}"] * thermal
            forward += weight*factor*z; reverse += weight*factor*z.conjugate()
        plus.append(abs(forward)**2); minus.append(abs(reverse)**2)
    plus = np.array(plus, np.float64); minus = np.array(minus, np.float64)
    expected = plus if controls[hf+"histType"] == "SXC" else (plus+minus)/2
    return expected, plus, minus


def scaled_error(actual, expected):
    if (type(actual) is not np.ndarray or actual.dtype != np.float64 or actual.shape != expected.shape
            or not np.isfinite(actual).all() or not np.isfinite(expected).all()):
        raise ValueError("Same finite float64 derivative/forward arrays required")
    return float(np.max(np.abs(actual-expected))) / max(1., float(np.max(np.abs(expected))))


def case(base, kind):
    params, controls, hf, pf, group = copy.deepcopy(base)
    controls[hf+"histType"] = "SXC" if kind == "single_crystal" else "PXC"
    group["SGInv"] = kind == "centrosymmetric"
    for i in range(2):
        params[pf+f"Amul:{i}"] = 2. if group["SGInv"] else 1.
        params[pf+f"AI/A:{i}"] = "A" if kind == "anisotropic" else "I"
        params[pf+f"AUiso:{i}"] = 0. if kind == "anisotropic" else B.UISO[i]
        for key, value in zip(("11", "22", "33", "12", "13", "23"), TENSOR):
            params[pf+f"AU{key}:{i}"] = value if kind == "anisotropic" else 0.
    if kind == "no_anomalous":
        for table in controls["FFtables"].values(): table[hf+"FPP"] = 0.
    if kind == "single_crystal":
        phf = pf.split(":")[0]+hf
        controls.update({phf+"NTL": 1, phf+"TwinNMN": 0,
                         phf+"TwinLaw": np.eye(3)[None], phf+"TwinInv": [False]})
        params[phf+"TwinFr:0"] = 1.
    if kind in ("PNC", "PNT"):
        controls[hf+"histType"] = kind; params[hf+"Lam"] = 2.
        controls["BLtables"] = {e: ["Nat. Abund.", {"SL": list(v)}]
                                for e, v in zip(B.SPECIES, ((.7, .24), (.58, .01)))}
    return params, controls, hf, pf, group


def fields(params, pf, anisotropic):
    return [pf+key+":"+str(i) for i in range(2)
            for key in (["dAx", "dAy", "dAz", "Afrac"] +
                        (["AU11", "AU22", "AU33", "AU12", "AU13", "AU23"] if anisotropic else ["AUiso"]))]


def finite_difference(evaluate, params, field, step, base):
    """Centered interior, second-order backward at the occupancy-one bound."""
    x = params.get(field, 0.)
    a, b = dict(params), dict(params)
    if ":Afrac:" in field and x == 1.:
        a[field] = x-step; b[field] = x-2*step
        return (3*base-4*evaluate(a)+evaluate(b))/(2*step), "backward_second_order"
    a[field] = x+step; b[field] = x-step
    return (evaluate(a)-evaluate(b))/(2*step), "central"


class Calls:
    def __init__(self, output, modules, initial):
        self.output = output
        self.counts = dict(initial, derivative_entered=0, derivative_exited=0)
        m = modules["GSASIIstrMath"]
        self.codes = {m.StructureFactor2.__code__: "SF", m.StructureFactorDerv2.__code__: "derivative",
                      m.getPowderProfile.__code__: "profile", m.G2pwd.getFCJVoigt3.__code__: "peak"}
        self.forbidden = {fn.__code__ for fn in (getattr(m, "errRefine", None),
            getattr(modules["GSASIIstrMain"], "Refine", None)) if hasattr(fn, "__code__")}
    def save(self):
        B.save_json(self.output / "COUNTS.json", self.counts)
    def observe(self, frame, event, arg):
        if event == "call" and frame.f_code in self.forbidden:
            self.counts["refinement"] += 1; self.save()
            raise ValueError("No refinement allowed")
        name = self.codes.get(frame.f_code)
        if name and event in ("call", "return"):
            self.counts[name + ("_entered" if event == "call" else "_exited")] += 1; self.save()
            if (self.counts["SF_entered"] > 300 or self.counts["derivative_entered"] > 4
                    or self.counts["profile_entered"] > 4 or self.counts["peak_entered"] > 384):
                raise ValueError("Candidate native call cap exceeded")


def direct_checks(m, base, output, calls, *, metric=None, kinds=None):
    results = []; sequence = 0
    metric = np.diag(1/np.array(B.CELL[:3])**2) if metric is None else np.asarray(metric, np.float64)
    for kind in (kinds or ("isotropic", "anisotropic", "centrosymmetric", "no_anomalous", "single_crystal", "PNC", "PNT")):
        folder = output / kind; folder.mkdir()
        params, controls, hf, pf, group = case(base, kind)
        last_ref = [None]
        def native(p):
            nonlocal sequence
            refs = dict(RefList=reflection_rows(metric), FF={})
            m.StructureFactor2(refs, metric, hf, pf, group, copy.deepcopy(controls), dict(p))
            sequence += 1
            B.save_arrays(folder / f"F2-{sequence:03d}.npz", reflections=np.asarray(refs["RefList"]).copy(),
                          form_factors=np.asarray(refs["FF"]["FF"]).copy(),
                          form_factor_elements=np.asarray(refs["FF"]["El"], dtype="U"))
            last_ref[0] = copy.deepcopy(refs)
            return np.asarray(refs["RefList"][:, 9]).copy()
        def expected(p): return oracle(p, controls, group, hf, pf, neutron=kind in ("PNC", "PNT"), metric=metric)[0]
        observed = native(params); wanted = expected(params)
        error = scaled_error(observed, wanted)
        result = dict(case=kind, forward_error=error, passed=error <= B.INTENSITY_TOLERANCE, derivatives=[])
        if kind in ("isotropic", "anisotropic"):
            # The derivative requires the forward's populated FF cache.
            # Reuse the already-counted base return, not an extra SF call.
            refs = copy.deepcopy(last_ref[0])
            derivative = m.StructureFactorDerv2(refs, metric, hf, pf, group, copy.deepcopy(controls), dict(params))
            if not isinstance(derivative, dict) or len(derivative) > 256:
                raise ValueError("Bounded native derivative mapping required")
            B.save_arrays(folder / "native-derivatives.npz", **{k: np.asarray(v) for k, v in derivative.items()})
            for field in fields(params, pf, kind == "anisotropic"):
                actual = np.asarray(derivative[field])
                for step in STEPS:
                    fd_native, method = finite_difference(native, params, field, step, observed)
                    fd_oracle, _ = finite_difference(expected, params, field, step, wanted)
                    a, b = scaled_error(actual, fd_native), scaled_error(actual, fd_oracle)
                    result["derivatives"].append(dict(field=field, step=step, method=method,
                        native_FD_error=a, independent_FD_error=b, passed=max(a, b) <= DERIVATIVE_TOLERANCE))
            result["passed"] &= all(r["passed"] for r in result["derivatives"])
        _, plus, minus = oracle(params, controls, group, hf, pf, neutron=kind in ("PNC", "PNT"), metric=metric)
        contrast = float(np.max(abs(plus-minus))/max(1., float(np.max(abs(plus)))))
        result["Bijvoet_contrast"] = contrast
        if kind in ("isotropic", "anisotropic") and contrast <= 1e-3:
            raise ValueError("Anomalous positive control disappeared")
        if kind in ("centrosymmetric", "no_anomalous") and contrast > 1e-12:
            raise ValueError("Negative control is not Friedel symmetric")
        B.save_json(folder / "RESULT.json", result); results.append(result)
    return results


def run(output, *, _runtime=production_runtime):
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    result = dict(schema="public-production-PXC-native-regression/v1", status="failed", passed=False,
                  baseline_reference=BASELINE, production_admitted=False, direct=[])
    calls = None; old = sys.getprofile()
    try:
        if old is not None: raise ValueError("Existing profiler must not be replaced")
        G, modules, runtime = _runtime(); result["runtime"] = runtime
        profiles = B.run(output / "profiles", _runtime=lambda: (G, modules, runtime))
        result["profiles"] = profiles
        result["counts"] = profiles["counts"]
        if not profiles["passed"]:
            raise ValueError("Candidate failed complete public powder/profile gate")
        calls = Calls(output, modules, profiles["counts"]); calls.save(); sys.setprofile(calls.observe)
        folder = output / "direct-context"; folder.mkdir()
        p, _, _, _, phases, c, _, hf, pf, name = B.create_context(G, modules, folder, np.array(B.POSITIONS))
        group = phases[name]["General"]["SGData"]
        orth = output / "orthogonal"; orth.mkdir()
        result["direct"] = direct_checks(modules["GSASIIstrMath"], (p, c, hf, pf, group), orth, calls)
        tri = output / "triclinic"; tri.mkdir()
        result["triclinic"] = direct_checks(modules["GSASIIstrMath"], (p, c, hf, pf, group), tri, calls,
            metric=TRICLINIC_METRIC, kinds=("isotropic", "anisotropic"))
        if (calls.counts["SF_entered"] != 251 or calls.counts["SF_exited"] != 251
                or calls.counts["derivative_entered"] != 4 or calls.counts["derivative_exited"] != 4
                or calls.counts["profile_entered"] != 4 or calls.counts["profile_exited"] != 4
                or calls.counts["peak_entered"] != 100 or calls.counts["peak_exited"] != 100
                or calls.counts["initialization_entered"] != 1 or calls.counts["initialization_exited"] != 1
                or calls.counts["refinement"] != 0):
            raise ValueError("Exact candidate call ledger not completed")
        result["passed"] = all(r["passed"] for r in result["direct"] + result["triclinic"])
        result["status"] = "passed" if result["passed"] else "parity_failed"
    except Exception as exc:
        result.update(error_type=type(exc).__name__, reason=str(exc)[:1500],
                      traceback=traceback.format_exc(limit=12)[-12000:])
    finally:
        sys.setprofile(old)
        if calls is not None: calls.save(); result["counts"] = calls.counts
        B.save_json(output / "RESULT.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv); result = run(args.output)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
