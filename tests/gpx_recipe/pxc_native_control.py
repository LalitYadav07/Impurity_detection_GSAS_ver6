"""Standalone, public invented PXC powder control; never a training producer.

Run only as an explicitly approved installed-image check. No GSAS function is
replaced. The two known SF hashes select a diagnostic label, not eligibility
for the application. Both the actual reflection multiplicities and the full
native profile are checked against independent Friedel-mean intensities.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import traceback

import numpy as np

SF_HASHES = {
    "adac1ed638a4a062ff606676b2aeb4e43522b7ffa4b44bb388333f49c3672309": "v3_PNC_PNT_only",
    "3bb98a0432d6c55e3f5fb7675ec0ad27d977c63b2f0640829e9ece2a6cd32854": "v4_PNC_PNT_PXC",
}
DRIVER_HASH = "caa9e0aac821043004b54a2382008b2c0d04abb97ac8b057d57be6044880944d"
MAX_REFLECTIONS = 96
MAX_BINS = 402
MAX_FILE_BYTES = 2 * 1024**2
PROFILE_TOLERANCE = 1e-10
INTENSITY_TOLERANCE = 1e-10
SPECIES = ("Fe", "O")
POSITIONS = ((.11, .21, .32), (.42, .07, .28))
OCCUPANCIES = (.8, 1.)
UISO = (.012, .017)
CELL = (4., 5., 6., 90., 90., 90.)
PROFILE = ("#GSAS-II instrument parameter file\n"
           "Type:PXC\nBank:1\nLam:1.54\nZero:0\nU:.12\nV:0\nW:.08\n"
           "X:0\nY:0\nZ:0\nSH/L:.002\nPolariz.:0\nAzimuth:0\n")


class Unavailable(Exception):
    """The installed implementation is outside this bounded check."""


def sha(value):
    return hashlib.sha256(value).hexdigest()


def function_hash(fn):
    return sha(inspect.getsource(fn).encode())


def save_json(path, value):
    def encode(obj):
        if isinstance(obj, np.ndarray):
            if obj.nbytes > MAX_FILE_BYTES:
                raise ValueError("Oversized JSON array")
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError("Unsupported JSON value")
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False, default=encode) + "\n").encode()
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("Control JSON exceeds bound")
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def save_arrays(path, **arrays):
    """Retain finite or malformed bounded native returns before acceptance."""
    for value in arrays.values():
        if type(value) is not np.ndarray or value.dtype.hasobject or value.nbytes > MAX_FILE_BYTES:
            save_json(path.with_suffix(".rejected.json"), {
                "status": "oversized_or_unsupported_return", "type": type(value).__name__,
                "shape": list(value.shape) if isinstance(value, np.ndarray) else None,
                "dtype": str(value.dtype) if isinstance(value, np.ndarray) else None,
            })
            raise ValueError("Native return exceeds bounded numeric storage")
    if sum(a.nbytes for a in arrays.values()) > MAX_FILE_BYTES:
        raise ValueError("Aggregate native return exceeds storage bound")
    np.savez_compressed(path, **arrays)


def finite(value, shape, name):
    if (type(value) is not np.ndarray or value.dtype != np.float64
            or value.shape != shape or not np.isfinite(value).all()):
        raise ValueError("Invalid native " + name)
    return value


def intensity_oracle(hkl, dspacing, positions, tables, hfx):
    """Independent scalar complex sum, using explicit +/- h separately.

    Fixed two-site P1, isotropic ADPs, no Babinet or other atomic correction.
    Native tables supply element coefficients and actual-energy FP/FPP. The
    fixture coordinates/occupancies/ADPs are literals, not native SF outputs.
    """
    hkl = np.asarray(hkl)
    dspacing = np.asarray(dspacing)
    positions = np.asarray(positions)
    if (hkl.ndim != 2 or hkl.shape[1] != 3 or not 1 <= len(hkl) <= MAX_REFLECTIONS
            or dspacing.shape != (len(hkl),) or positions.shape != (2, 3)
            or not np.isfinite(hkl).all() or not np.equal(hkl, np.rint(hkl)).all()
            or np.any(np.all(hkl == 0, axis=1)) or not np.isfinite(dspacing).all()
            or np.any(dspacing <= 0) or not np.isfinite(positions).all()):
        raise ValueError("Bounded literal P1 reflection/site fields required")
    plus, minus = [], []
    for h, d in zip(hkl, dspacing):
        sq = 1. / (2. * float(d))**2
        amplitudes = []
        for i, species in enumerate(SPECIES):
            table = tables[species]
            coeff = list(table["fa"]); exponents = list(table["fb"])
            if len(coeff) != len(exponents) or not 1 <= len(coeff) <= 16:
                raise ValueError("Bounded native form-factor table required")
            values = coeff + exponents + [table["fc"], table[hfx + "FP"], table[hfx + "FPP"]]
            if not all(type(x) in (float, int) or isinstance(x, np.floating) for x in values):
                raise ValueError("Numeric native form-factor table required")
            if not all(math.isfinite(float(x)) for x in values):
                raise ValueError("Finite native form-factor table required")
            real = sum(float(a) * math.exp(-float(b) * sq) for a, b in zip(coeff, exponents))
            form = complex(real + float(table["fc"]) + float(table[hfx + "FP"]),
                           float(table[hfx + "FPP"]))
            amplitudes.append(OCCUPANCIES[i] * math.exp(-8. * math.pi**2 * UISO[i] * sq) * form)
        vals = []
        for sign in (1, -1):
            z = sum(a * complex(math.cos(sign * 2. * math.pi * float(h @ pos)),
                                math.sin(sign * 2. * math.pi * float(h @ pos)))
                    for a, pos in zip(amplitudes, positions))
            vals.append(z.real*z.real + z.imag*z.imag)
        plus.append(vals[0]); minus.append(vals[1])
    plus = np.asarray(plus, np.float64); minus = np.asarray(minus, np.float64)
    return plus, minus, (plus + minus) / 2.


def powder_groups(reflections, plus, minus):
    """Compare entire +/- families, admitting merged or explicit mates.

    This fixture is P1: a family must be one row of multiplicity 2, or two
    opposite rows each of multiplicity 1. Repeated same-sign rows are invalid.
    No shell-distance grouping or tolerance-selected reflection removal.
    """
    if (type(reflections) is not np.ndarray or reflections.dtype != np.float64
            or reflections.ndim != 2 or reflections.shape[1] < 10
            or not 1 <= len(reflections) <= MAX_REFLECTIONS
            or not np.isfinite(reflections).all()):
        raise ValueError("Complete finite native reflection table required")
    if (plus.shape != (len(reflections),) or minus.shape != plus.shape
            or not np.isfinite(plus).all() or not np.isfinite(minus).all()):
        raise ValueError("Finite full reflection oracle required")
    grouped = {}
    for i, row in enumerate(reflections):
        h = tuple(map(int, row[:3]))
        if tuple(row[:3]) != h or h == (0, 0, 0) or row[3] not in (1., 2.):
            raise ValueError("P1 integer HKL/multiplicity required")
        sign = 1 if next(v for v in h if v) > 0 else -1
        key = tuple(sign*v for v in h)
        grouped.setdefault(key, []).append((i, sign))
    records = []
    for key, entries in sorted(grouped.items()):
        ids = [i for i, _ in entries]
        mult = reflections[ids, 3]
        if not ((len(ids) == 1 and mult[0] == 2.) or
                (len(ids) == 2 and set(s for _, s in entries) == {-1, 1} and np.all(mult == 1.))):
            raise ValueError("Native P1 Friedel coverage is incomplete or duplicated")
        native = float(np.dot(mult, reflections[ids, 9]))
        expected = float(np.dot(mult, (plus[ids] + minus[ids]) / 2.))
        error = abs(native-expected) / max(1., abs(expected))
        records.append(dict(hkl=list(key), ordinals=ids, signs=[s for _, s in entries],
                            multiplicities=mult.tolist(), native=native, expected=expected,
                            relative_scaled_error=error))
    maximum = max(r["relative_scaled_error"] for r in records)
    return dict(passed=maximum <= INTENSITY_TOLERANCE, families=records,
                maximum_relative_scaled_error=maximum)


def profile_comparison(native, reference):
    if native.shape != reference.shape or native.ndim != 1 or not 3 <= len(native) <= MAX_BINS:
        raise ValueError("Same bounded profile shape required")
    finite(native, native.shape, "profile"); finite(reference, native.shape, "oracle profile")
    difference = native-reference
    norm = float(np.linalg.norm(reference)); peak = float(np.max(np.abs(reference)))
    if norm <= 0 or peak <= 0:
        raise ValueError("Nonzero reference profile required")
    l2 = float(np.linalg.norm(difference))/norm
    scaled = float(np.max(np.abs(difference)))/peak
    return dict(passed=l2 <= PROFILE_TOLERANCE and scaled <= PROFILE_TOLERANCE,
                relative_L2=l2, peak_scaled=scaled)


def runtime():
    # Canonical installed namespace only. Transitive import errors remain errors.
    try:
        G = importlib.import_module("GSASII.GSASIIscriptable")
    except ModuleNotFoundError as exc:
        if exc.name in ("GSASII", "GSASII.GSASIIscriptable"):
            raise Unavailable("Installed GSAS-II package absent") from exc
        raise
    modules = {name: importlib.import_module("GSASII." + name) for name in
               ("GSASIIstrMath", "GSASIIstrIO", "GSASIIlattice", "GSASIIstrMain", "GSASIImpsubs")}
    m = modules["GSASIIstrMath"]
    sf = function_hash(m.StructureFactor2); driver = function_hash(m.getPowderProfile)
    meta = dict(sf_sha256=sf, driver_sha256=driver, numpy=np.__version__,
                modules={k: dict(path=v.__file__, sha256=sha(Path(v.__file__).read_bytes()))
                         for k, v in modules.items()})
    if sf not in SF_HASHES or driver != DRIVER_HASH:
        raise Unavailable("Installed SF/profile source outside this diagnostic's exact hashes")
    meta["sf_variant"] = SF_HASHES[sf]
    return G, modules, meta


def validate_fixture(params, histogram, phases, controls, hf, pf, name, positions):
    """Bind native extracted inputs to the invented source, before any SF call."""
    if set(phases) != {name}:
        raise ValueError("Exactly one invented phase required")
    phase = phases[name]; general = phase["General"]; sg = general["SGData"]
    ops = sg["SGOps"]
    if (general.get("Type") != "nuclear" or general.get("Modulated") or general.get("doPawley")
            or sg.get("SGInv") or len(ops) != 1
            or not np.array_equal(ops[0][0], np.eye(3))
            or not np.array_equal(ops[0][1], np.zeros(3))
            or not np.array_equal(sg["SGCen"], np.zeros((1, 3)))
            or not np.array_equal(general["Cell"][1:7], CELL)):
        raise ValueError("Invented fixed cell or complete P1 operation inventory changed")
    if controls[hf+"histType"] != "PXC" or params.get(pf+"isMag"):
        raise ValueError("Invented nuclear PXC scope changed")
    if (params[hf+"Lam"] != 1.54 or hf+"Lam1" in params or hf+"Lam2" in params
            or params[hf+"Zero"] != 0. or controls.get("PhasePartials")):
        raise ValueError("Invented single-wavelength calibration changed")
    cx, ct, _, ci = general["AtomPtrs"]
    atoms = phase["Atoms"]
    if len(atoms) != 2 or controls["Natoms"].get(pf) != 2:
        raise ValueError("Invented site count changed")
    for i, (atom, xyz, species) in enumerate(zip(atoms, positions, SPECIES)):
        if (atom[ct-1] != species+"1" or atom[ct] != species
                or not np.array_equal(atom[cx:cx+3], xyz)
                or atom[cx+3] != OCCUPANCIES[i] or atom[ci] != "I" or atom[ci+1] != UISO[i]
                or np.any(np.asarray(atom[ci+2:ci+8]) != 0)
                or params[pf+f"Atype:{i}"] != species or params[pf+f"Amul:{i}"] != 1.
                or params[pf+f"Afrac:{i}"] != OCCUPANCIES[i]
                or params[pf+f"AI/A:{i}"] != "I" or params[pf+f"AUiso:{i}"] != UISO[i]
                or any(params[pf+f"A{axis}:{i}"] != v or params.get(pf+f"dA{axis}:{i}", 0.) != 0.
                       for axis, v in zip("xyz", xyz))
                # GetAtomFXU initializes omitted isotropic Uij fields to zero.
                or any(params.get(pf+f"AU{axis}:{i}", 0.) != 0. for axis in ("11", "22", "33", "12", "13", "23"))):
            raise ValueError("Native site fields differ from the literal invented fixture")
    phf = f"{phase['pId']}:{histogram['hId']}:"
    hap = phase["Histograms"][histogram["name"]]
    if (any(params[phf+k] != 0. for k in ("BabA", "BabU", "Extinction"))
            or any(v != 0. for v in hap["HStrain"][0])
            or hap["Extinction"][0] != 0. or hap["Pref.Ori."][1] != 1.
            or general.get("SH Texture", {}).get("Order", 0) != 0
            or hap.get("LeBail") or not hap.get("Use", True)
            or controls.get(phf+"SizeType") != "isotropic"
            or controls.get(phf+"MustrainType") != "isotropic"):
        raise ValueError("Invented Babinet/strain/texture/extinction scope changed")
    if any(params.get(phf+"D"+axis, 0.) != 0. for axis in ("11", "22", "33", "12", "13", "23")):
        raise ValueError("Native extracted HStrain changed")
    reciprocal = np.array([params[pf+f"A{i}"] for i in range(6)], float)
    expected = np.array([1/CELL[i]**2 for i in range(3)] + [0., 0., 0.])
    # Native cos(90 deg) conversion can retain tiny roundoff off-diagonals.
    tolerance = 64*np.finfo(float).eps
    if not np.isfinite(reciprocal).all() or not np.allclose(reciprocal, expected, rtol=0., atol=tolerance):
        raise ValueError("Native reciprocal metric differs from literal orthogonal cell")
    refs = histogram["Reflection Lists"][name]["RefList"]
    hkl = refs[:, :3]
    expected_d = 1/np.sqrt(np.sum((hkl/np.asarray(CELL[:3]))**2, axis=1))
    if not np.allclose(refs[:, 4], expected_d, rtol=tolerance, atol=0.):
        raise ValueError("Native d spacings differ from the literal metric")
    return dict(passed=True, sites=2, full_P1_operations=True, literal_cell=list(CELL),
                reciprocal_metric_tolerance=tolerance, zero_Babinet_HStrain_texture_extinction=True)


def create_context(G, modules, folder, positions):
    """Invented two-site P1 GPX, no CIF or experimental input accepted."""
    inst = folder / "invented.instprm"; inst.write_text(PROFILE)
    p = G.G2Project(newgpx=str(folder / "invented.gpx"))
    ph = p.add_phase(phasename="Invented Fe O control", cell=list(CELL), spacegroup="P 1")
    for species, pos in zip(SPECIES, positions):
        ph.add_atom(*map(float, pos), species, species + "1")
    cx, ct, _, cia = ph.data["General"]["AtomPtrs"]
    for i, atom in enumerate(ph.data["Atoms"]):
        if atom[ct] != SPECIES[i]:
            raise ValueError("Invented source species order changed")
        atom[cx+3] = OCCUPANCIES[i]; atom[cia] = "I"; atom[cia+1] = UISO[i]
    h = p.add_simulated_powder_histogram("Invented PXC control", str(inst),
                                       20., 45., Npoints=401, scale=1., phases=[ph])
    h.data["Background"][0][2] = 3; h.data["Background"][0][3:] = [0., 0., 0.]
    for i in (1, 3, 4, 5):
        h.data["data"][1][i][:] = 0.
    h.data["data"][1][2][:] = 1.
    for phase in p.phases():
        for hap in phase.data["Histograms"].values():
            hap["Extinction"][0] = 0.
    # No observation likelihood is called. Native import still saves an empty
    # planned grid; direct getPowderProfile cannot synthesize measured counts.
    p.save()
    io = modules["GSASIIstrIO"]
    io.gpxSize = -1
    histograms, phases = io.GetUsedHistogramsAndPhases(p.filename)
    io.gpxSize = -1
    bodies = io.GetRigidBodies(p.filename); ids = bodies.get("RBIds", {"Vector": [], "Residue": []})
    _, bp = io.GetRigidBodyModels(bodies, Print=False)
    n, ix, _, pp, pawley, ff, ef, orb, bl, mf, wave = io.GetPhaseData(phases, {}, ids, Print=False)
    io.gpxSize = -1
    controls = dict(io.GetControls(p.filename), atomIndx=ix, Natoms=n,
                    FFtables=ff, EFtables=ef, ORBtables=orb, BLtables=bl, MFtables=mf, maxSSwave=wave)
    _, hp, hc = io.GetHistogramPhaseData(phases, histograms, Controls=controls, Print=False)
    controls.update(hc)
    _, dp, hd, dc = io.GetHistogramData(histograms, Print=False); controls.update(dc)
    params = dict(bp, **pp); params.update(hp); params.update(dp)
    io.GetFprime(controls, histograms)
    histogram = histograms[h.name]; phase = phases[ph.name]
    # The name is explicit metadata, used only to select the same HAP below.
    histogram["name"] = h.name
    hf = f":{histogram['hId']}:"; pf = f"{phase['pId']}::"
    if (controls[hf+"histType"] != "PXC" or hf+"Lam1" in params
            or float(params[hf+"Lam"]) != 1.54 or controls.get("PhasePartials")
            or phase["General"]["SGData"].get("SGInv") or phase["General"].get("Modulated")):
        raise ValueError("Fixed single-wavelength P1 scope changed")
    refs = histogram["Reflection Lists"][ph.name]["RefList"]
    if not 1 <= len(refs) <= MAX_REFLECTIONS:
        raise ValueError("Invented reflection inventory exceeded cap")
    axis = np.asarray(histogram["Data"][0], dtype=np.float64)
    if not 3 <= len(axis) <= MAX_BINS or np.ma.getmaskarray(histogram["Data"][0]).any():
        raise ValueError("Invented grid changed")
    general = phase["General"]; sg = general["SGData"]
    save_json(folder / "fixture-extracted.json", dict(
        general={k: general.get(k) for k in ("Type", "Cell", "Modulated", "doPawley", "SH Texture")},
        symmetry={k: sg[k] for k in ("SGInv", "SGOps", "SGCen")}, atoms=phase["Atoms"],
        atom_pointers=general["AtomPtrs"], HAP=phase["Histograms"][h.name],
        parameters={k: v for k, v in params.items() if k.startswith((hf, pf))},
        controls={k: controls[k] for k in controls if k.startswith((hf, pf)) or k == "Natoms"}))
    save_json(folder / "FIXTURE-CHECK.json", validate_fixture(params, histogram, phases, controls, hf, pf, ph.name, positions))
    return params, hd, axis, histogram, phases, controls, pawley, hf, pf, ph.name


def run(output, *, _runtime=runtime, _context=create_context):
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    counts = dict(profile_entered=0, profile_exited=0, SF_entered=0, SF_exited=0,
                  peak_entered=0, peak_exited=0, initialization_entered=0, initialization_exited=0,
                  refinement=0, experimental_inputs=0)
    result = dict(schema="public-PXC-native-powder-control/v1", status="failed", passed=False,
                  fixture="invented Fe/O P1, fixed-cell/profile, isotropic, single Lam",
                  production_admitted=False, counts=counts, states=[],
                  counter_semantics="entered/exited frames; exited may include exceptional unwinding; numerical returns are validated separately")
    old_profiler = sys.getprofile()
    try:
        if old_profiler is not None:
            raise ValueError("An existing profiler cannot be replaced")
        G, modules, meta = _runtime(); result["runtime"] = meta
        m = modules["GSASIIstrMath"]
        codes = {m.StructureFactor2.__code__: "SF", m.getPowderProfile.__code__: "profile",
                 m.G2pwd.getFCJVoigt3.__code__: "peak"}
        forbidden = {fn.__code__ for fn in (getattr(m, "errRefine", None),
                     getattr(modules["GSASIIstrMain"], "Refine", None)) if hasattr(fn, "__code__")}
        def observer(frame, event, arg):
            if frame.f_code in forbidden and event == "call":
                counts["refinement"] += 1
                save_json(output / "COUNTS.json", counts)
                raise ValueError("Refinement is forbidden in the public forward control")
            name = codes.get(frame.f_code)
            if name and event in ("call", "return"):
                key = name + ("_entered" if event == "call" else "_exited")
                counts[key] += 1
                save_json(output / "COUNTS.json", counts)
                if counts["profile_entered"] > 4 or counts["SF_entered"] > 2 or counts["peak_entered"] > 4*MAX_REFLECTIONS:
                    raise ValueError("Exact native call cap exceeded")
        sys.setprofile(observer)
        mp = modules["GSASIImpsubs"]
        if mp.InitMP()[0]:
            raise ValueError("Single-CPU control cannot use native multiprocessing")
        counts["initialization_entered"] += 1
        save_json(output / "COUNTS.json", counts)
        modules["GSASIIstrMain"].ptx.pyqlmninit()
        counts["initialization_exited"] += 1
        save_json(output / "COUNTS.json", counts)
        for index, xyz in enumerate((np.array(POSITIONS), np.array(POSITIONS) + [[0., 0., 0.], [.013, -.007, .009]])):
            folder = output / str(index); folder.mkdir()
            p, hd, x, hist, phases, c, pw, hf, pf, phase_name = _context(G, modules, folder, xyz)
            save_json(folder / "tables.json", {species: c["FFtables"][species] for species in SPECIES})
            refs = hist["Reflection Lists"][phase_name]["RefList"]
            plus, minus, average = intensity_oracle(refs[:, :3], refs[:, 4], xyz, c["FFtables"], hf)
            oracle_hist = copy.deepcopy(hist); oracle_phases = copy.deepcopy(phases)
            oracle_phases[phase_name]["General"]["doPawley"] = True
            lookup = {}; op = copy.deepcopy(p)
            for i, row in enumerate(refs):
                lookup[pf + ",".join(str(int(v)) for v in row[:3])] = i
                op[pf + f"PWLref:{i}"] = float(average[i])
            try:
                baseline_reflection_geometry = refs[:, :5].copy()
                signal, bg = m.getPowderProfile(p, hd, x, [], hist, phases, c, pw)
                save_arrays(folder / "native-return.npz", signal=signal, background=bg,
                            reflections=np.asarray(hist["Reflection Lists"][phase_name]["RefList"]).copy())
                finite(signal, x.shape, "signal"); finite(bg, x.shape, "background")
                if not np.array_equal(refs[:, :5], baseline_reflection_geometry):
                    raise ValueError("Native forward changed the fixed reflection geometry")
                oracle_signal, oracle_bg = m.getPowderProfile(op, copy.deepcopy(hd), x.copy(), [],
                    oracle_hist, oracle_phases, copy.deepcopy(c), lookup)
                save_arrays(folder / "oracle-return.npz", signal=oracle_signal, background=oracle_bg,
                            plus=plus, minus=minus, average=average, x=x)
                finite(oracle_signal, x.shape, "oracle signal"); finite(oracle_bg, x.shape, "oracle background")
            finally:
                # The observer remains active across all context construction.
                pass
            f2 = powder_groups(hist["Reflection Lists"][phase_name]["RefList"], plus, minus)
            profiles = profile_comparison(signal+bg, oracle_signal+oracle_bg)
            contrast = float(np.max(np.abs(plus-minus)/np.maximum(1., np.maximum(plus, minus))))
            if contrast <= 1e-3:
                raise ValueError("Actual-energy anomalous positive control is too weak; do not tune fixture")
            state = dict(index=index, powder=f2, profile=profiles, maximum_Bijvoet_relative_difference=contrast)
            save_json(folder / "CHECK.json", state); result["states"].append(state)
        if (len(result["states"]) != 2 or counts["profile_entered"] != 4 or counts["profile_exited"] != 4
                or counts["SF_entered"] != 2 or counts["SF_exited"] != 2
                or not 0 < counts["peak_entered"] == counts["peak_exited"] <= 4*MAX_REFLECTIONS
                or counts["initialization_entered"] != 1 or counts["initialization_exited"] != 1):
            raise ValueError("Exact two-state native execution counts not completed")
        result["passed"] = all(s["powder"]["passed"] and s["profile"]["passed"] for s in result["states"])
        result["status"] = "passed" if result["passed"] else "parity_failed"
    except Unavailable as exc:
        result.update(status="unavailable", reason=str(exc))
    except Exception as exc:
        result.update(status="failed", error_type=type(exc).__name__, reason=str(exc)[:1000],
            traceback=[dict(file=f.filename, line=f.lineno, function=f.name)
                       for f in traceback.extract_tb(exc.__traceback__, limit=12)])
    finally:
        sys.setprofile(old_profiler)
        save_json(output / "COUNTS.json", counts); save_json(output / "RESULT.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--output", required=True)
    args = p.parse_args(argv); result = run(args.output)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
