"""Closed, typed vocabulary: each stage defines its COMPLETE active set."""
import copy
import json
import math
import re

from . import SCHEMA
from .snapshot import digest

BACKGROUNDS = ["chebyschev-1", "chebyschev", "cosine", "Q^2 power series", "Q^-2 power series", "lin interpolate", "inv interpolate", "log interpolate"]
KINDS = {"background", "instrument_profile", "phase_scale", "histogram_scale", "preferred_orientation", "sample_size", "sample_microstrain", "cell", "atom"}


def exact_keys(value, allowed, required=()):
    if not isinstance(value, dict) or set(value) - set(allowed) or set(required) - set(value):
        raise ValueError("Unexpected or missing fields: " + repr(value)[:200])


def validate_plan(plan, context):
    exact_keys(plan, {"schema", "model_signature", "source_sha256", "reference_policy", "failure_policy", "request", "assumptions", "questions", "unsupported", "stages"},
               {"schema", "model_signature", "request", "assumptions", "questions", "unsupported", "stages"})
    if plan["schema"] != SCHEMA or plan["model_signature"] != context["model_signature"]:
        raise ValueError("Plan does not match the inspected GPX model")
    if 'source_sha256' in plan and (not isinstance(plan['source_sha256'],str) or not plan['source_sha256'] or plan['source_sha256']!=context['source']['sha256']):
        raise ValueError('This recipe is bound to a different source GPX revision; rebuild its reference decisions.')
    if not isinstance(plan["request"], str) or not 0 < len(plan["request"]) <= 16000:
        raise ValueError("A bounded user request is required")
    for field in ("assumptions", "questions", "unsupported"):
        if not isinstance(plan[field], list) or any(not isinstance(v, str) or len(v) > 3000 for v in plan[field]):
            raise ValueError("Invalid " + field)
    if (not isinstance(plan["stages"], list) or len(plan["stages"]) > 20
            or (not plan["stages"] and not (plan["questions"] or plan["unsupported"]))):
        raise ValueError("Use 1–20 explicit stages, or no stages when clarification/unsupported operations prevent a plan")
    if plan.get('failure_policy','stop') not in {'stop','continue_independent'}:
        raise ValueError('Choose stop or continue_independent for failed stages')
    phases = {p["key"]: p for p in context["phases"]}
    hists = {h["key"]: h for h in context["histograms"]}
    stage_ids = set()
    normalized = set(context.get("normalized_histograms", []))
    uiso_groups = copy.deepcopy(context.get('uiso_equivalence_groups',[]))
    for stage in plan["stages"]:
        from .advanced import STAGE_FIELDS, validate_stage
        exact_keys(stage, {"id", "title", "cycles", "max_function_evaluations", "relative_objective_tolerance", "free", "background", "constraints", "convergence", "depends_on"} | STAGE_FIELDS, {"id", "title", "cycles", "free", "constraints"})
        if not isinstance(stage["id"], str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,40}", stage["id"]) or stage["id"].casefold() in stage_ids:
            raise ValueError("Stage IDs must be unique safe identifiers")
        if stage['id'].casefold() in {'baseline','final'}:
            raise ValueError('Stage IDs baseline and final are reserved for the original and final result artifacts')
        dependencies=stage.get('depends_on',[])
        if not isinstance(dependencies,list) or any(not isinstance(d,str) or d.casefold() not in stage_ids for d in dependencies):
            raise ValueError('Stage dependencies must name earlier stages')
        stage_ids.add(stage["id"].casefold())
        if not isinstance(stage["title"], str) or not 0 < len(stage["title"]) <= 500:
            raise ValueError("Stage title required")
        if type(stage["cycles"]) is not int or not 1 <= stage["cycles"] <= 30:
            raise ValueError("Stage cycles must be an integer from 1 to 30")
        if 'relative_objective_tolerance' in stage:
            from .native_objective import validate_tolerance
            validate_tolerance(stage['relative_objective_tolerance'])
        from .native_budget import NUMERICAL_METHODS
        method = (context.get('controls') or {}).get('deriv type')
        if method in NUMERICAL_METHODS and 'max_function_evaluations' not in stage:
            raise ValueError('This numerical recipe needs a reviewed max_function_evaluations; its stored cycle count cannot limit this minimizer.')
        if 'max_function_evaluations' in stage:
            limit = stage['max_function_evaluations']
            if type(limit) is not int or not 1 <= limit <= 100000:
                raise ValueError('Maximum function evaluations must be an integer from 1 to 100000')
            if method and method not in NUMERICAL_METHODS:
                raise ValueError('A function-evaluation budget is supported only by the native numerical/Jacobian minimizers')
        if stage.get('convergence') is not None:
            from .convergence import finite, require_screen_support
            exact_keys(stage['convergence'],{'max_shift_over_sigma'},{'max_shift_over_sigma'})
            ceiling=stage['convergence']['max_shift_over_sigma']
            if not finite(ceiling) or not 0 < ceiling <= 1:
                raise ValueError('Convergence requires a final-cycle shift/sigma ceiling in (0, 1]')
            require_screen_support(context)
        if not isinstance(stage["free"], list) or not stage["free"] or len(stage["free"]) > 500:
            raise ValueError("Every stage needs a bounded explicit active set")
        seen = set()
        for target in stage["free"]:
            kind = target.get("kind") if isinstance(target, dict) else None
            fields = {"instrument_profile": {"kind", "histogram", "parameter"}, "background": {"kind", "histogram"}, "histogram_scale": {"kind", "histogram"},
                      "preferred_orientation": {"kind", "phase", "histogram"}, "phase_scale": {"kind", "phase", "histogram"},
                      "sample_size": {"kind", "phase", "histogram"}, "sample_microstrain": {"kind", "phase", "histogram"},
                      "cell": {"kind", "phase"}, "atom": {"kind", "phase", "atom", "flags"}}
            if kind not in KINDS:
                raise ValueError("Unsupported active parameter family: " + str(kind))
            exact_keys(target, fields[kind], fields[kind])
            if kind == 'instrument_profile':
                # Width refinement always requires the native convergence
                # screen, including when no explicit ceiling was supplied.
                from .convergence import require_screen_support
                require_screen_support(context)
            if "histogram" in target and target["histogram"] not in hists:
                raise ValueError(f"Stage {stage.get('title') or stage.get('id')}: unknown histogram {target['histogram']}. Choose one of the inspected histogram keys: "+', '.join(sorted(hists)))
            phase = phases.get(target.get("phase"))
            if "phase" in target and phase is None:
                raise ValueError("Unknown phase " + str(target["phase"]))
            if kind in {"cell","atom"} and not phase['histograms']:
                raise ValueError("The requested phase has no active powder-histogram links. Review its source setup; the worker will not infer links or enable excluded phases.")
            if kind in {"phase_scale", "preferred_orientation", "sample_size", "sample_microstrain"} and hists[target["histogram"]]["name"] not in phase["histograms"]:
                raise ValueError("Phase is not active in the selected histogram")
            if kind in {"sample_size", "sample_microstrain"}:
                family = "Size" if kind == "sample_size" else "Mustrain"
                model = phase.get("histogram_phase_models", {}).get(target["histogram"], {}).get(family, [])
                if not model or model[0] != "isotropic":
                    raise ValueError("Sample width release requires an existing isotropic " + family + " model; model conversion must be prepared explicitly")
            if kind == "atom":
                matches = [a for a in phase["atoms"] if a["label"] == target["atom"]]
                if len(matches) != 1:
                    raise ValueError("Unknown/ambiguous atom " + str(target["atom"]))
                flags = target["flags"]
                if not isinstance(flags, str) or not re.fullmatch(r"[FXU]{1,3}", flags) or len(set(flags)) != len(flags):
                    raise ValueError("Atom flags must select F (occupancy), X (position), U (isotropic ADP)")
                if "U" in flags and matches[0]["adp_type"] != "I":
                    raise ValueError("Version 1 supports isotropic displacement parameters only")
                if "X" in flags and matches[0].get("position_dof") == 0:
                    raise ValueError(f"{target['phase']}:{target['atom']} has no symmetry-independent positions")
            if kind == 'instrument_profile':
                from .tof_profile import TERMS
                if not isinstance(target['parameter'], str) or target['parameter'] not in TERMS:
                    raise ValueError(f"Stage {stage.get('title') or stage.get('id')}: select an exact native TOF key: sig-0, sig-1, sig-2, sig-q, X, Y or Z. The pinned GSAS-II has no sig-3 key; if σ3 was intended, identify the exact key or formula before continuing.")
            identity = (kind, target.get("phase"), target.get("histogram"), target.get("atom"), target.get("parameter"))
            if identity in seen:
                raise ValueError("Duplicate target; combine flags explicitly")
            seen.add(identity)
        from .tof_profile import validate_targets
        validate_targets(stage, context)
        bg = stage.get("background")
        if bg is not None:
            exact_keys(bg, {"histogram", "function", "coefficients", "fixed_points"}, {"histogram", "function", "coefficients", "fixed_points"})
            if bg["histogram"] not in hists or bg["function"] not in BACKGROUNDS:
                raise ValueError("Unsupported background selection")
            if type(bg["coefficients"]) is not int or not 1 <= bg["coefficients"] <= 36:
                raise ValueError("Background coefficients must be an integer from 1 to 36")
            if bg["fixed_points"] not in {"preserve", "remove"}:
                raise ValueError("Choose preserve/remove explicitly for existing background support points")
        if not isinstance(stage["constraints"], list) or len(stage["constraints"]) > 30:
            raise ValueError("Constraint list is required")
        from .identity import validate_joint_uiso_release
        validate_joint_uiso_release(stage,uiso_groups)
        for constraint in stage["constraints"]:
            if isinstance(constraint,dict) and constraint.get('kind')=='uiso_equal':
                exact_keys(constraint, {'kind','atoms','reason'}, {'kind','atoms','reason'})
                if not isinstance(constraint['reason'],str) or not constraint['reason'].strip():
                    raise ValueError('Explain each user-requested Uiso equality')
                if not isinstance(constraint['atoms'],list) or not 2<=len(constraint['atoms'])<=100:
                    raise ValueError('A Uiso equality needs 2–100 explicit existing atoms')
                selected=set()
                for target in constraint['atoms']:
                    exact_keys(target,{'phase','atom'},{'phase','atom'})
                    p=phases.get(target['phase']);a=next((a for a in p['atoms'] if a['label']==target['atom']),None) if p else None
                    if a is None or a['adp_type']!='I':
                        raise ValueError('Uiso equalities require exact isotropic atom targets; anisotropic ADPs are not converted')
                    ident=(target['phase'],target['atom'])
                    if ident in selected:raise ValueError('Duplicate Uiso equality target')
                    selected.add(ident)
                active={(t['phase'],t['atom']) for t in stage['free'] if t['kind']=='atom' and 'U' in t['flags']}
                if len(selected & active)==1:
                    raise ValueError('A Uiso equality with only one released atom removes its refinement freedom; preserve requested fixed/free choices or clarify')
                uiso_groups.append(copy.deepcopy(constraint['atoms']))
                validate_joint_uiso_release(stage,uiso_groups)
                continue
            exact_keys(constraint, {"kind", "terms", "total", "reason"}, {"kind", "terms", "total", "reason"})
            if constraint["kind"] != "occupancy_sum" or not isinstance(constraint["reason"], str) or not constraint["reason"].strip():
                raise ValueError("Version 1 new constraints require an explained occupancy_sum")
            if type(constraint["total"]) not in (int, float) or not math.isfinite(constraint["total"]):
                raise ValueError("Constraint total must be finite")
            if not isinstance(constraint["terms"], list) or not 2 <= len(constraint["terms"]) <= 20:
                raise ValueError("Occupancy relation needs 2–20 explicit terms")
            identities = set()
            for term in constraint["terms"]:
                exact_keys(term, {"phase", "atom", "coefficient"}, {"phase", "atom", "coefficient"})
                if term["phase"] not in phases or term["atom"] not in {a["label"] for a in phases[term["phase"]]["atoms"]}:
                    raise ValueError("Unknown atom in occupancy relation")
                if type(term["coefficient"]) not in (float, int) or not math.isfinite(term["coefficient"]) or term["coefficient"] == 0:
                    raise ValueError("Constraint coefficient must be finite and nonzero")
                identity = (term["phase"], term["atom"])
                if identity in identities:
                    raise ValueError("Duplicate occupancy relation term")
                identities.add(identity)
            active_occupancies = {(t["phase"], t["atom"]) for t in stage["free"]
                                  if t["kind"] == "atom" and "F" in t["flags"]}
            if len(identities & active_occupancies) == 1:
                raise ValueError("A new occupancy equation with exactly one released occupant and all other terms held fixed removes that occupant's refinement freedom. Do not invent a site-total equation; preserve the user's requested fixed/free choices or ask for clarification.")
        validate_stage(stage, context, normalized)
    if 'reference_policy' in plan:
        from .reference_transfer import validate_reference_policy
        validate_reference_policy(context, plan)
    return copy.deepcopy(plan)


def plan_hash(plan):
    return digest(plan)


def target_labels(target):
    if target["kind"] == "instrument_profile":
        return {f"instrument_profile:{target['histogram']}:{target['parameter']}"}
    if target["kind"] == "atom":
        return {f"{target['phase']}:{target['atom']}:{flag}" for flag in target["flags"]}
    return {":".join(str(target.get(k, "")) for k in ("kind", "phase", "histogram")).rstrip(":")}


def stage_table(plan, context=None):
    previous = set()
    if context:
        for h in context["histograms"]:
            if h.get("background", {}).get("refine"):
                previous.update(target_labels({"kind": "background", "histogram": h["key"]}))
            if h.get("sample_parameters", {}).get("Scale", [0, False])[1]:
                previous.update(target_labels({"kind": "histogram_scale", "histogram": h["key"]}))
        for p in context["phases"]:
            texture=p.get('global_texture',{})
            if texture.get('SH Coeff',[False])[0]:previous.add('global_texture:'+p['key'])
            if any(texture.get(k,[False])[0] for k in ['Sample omega','Sample chi','Sample phi']):previous.add('texture_angles:'+p['key'])
            for key,record in p.get('histogram_phase_models',{}).items():
                if record.get('Pref.Ori.',[None,None,False])[2]:previous.update(target_labels({'kind':'preferred_orientation','phase':p['key'],'histogram':key}))
                for family,kind in [('Size','sample_size'),('Mustrain','sample_microstrain')]:
                    model=record.get(family,[])
                    if len(model)>2 and model[0]=='isotropic' and model[2][0]:
                        previous.update(target_labels({'kind':kind,'phase':p['key'],'histogram':key}))
            if p.get("cell_refined"):
                previous.update(target_labels({"kind": "cell", "phase": p["key"]}))
            for scale in p.get("phase_scales", []):
                if scale["refine"]:
                    previous.update(target_labels({"kind": "phase_scale", "phase": p["key"], "histogram": scale["histogram"]}))
            for atom in p["atoms"]:
                flags = atom.get("refinement_flags", "").strip()
                if flags:
                    previous.update(target_labels({"kind": "atom", "phase": p["key"], "atom": atom["label"], "flags": flags}))
    rows = []
    for stage in plan["stages"]:
        current = set().union(*(target_labels(t) for t in stage["free"]))
        rows.append({"id": stage["id"], "title": stage["title"], "free": sorted(current),
                     "newly_free": sorted(current - previous), "newly_fixed": sorted(previous - current),
                     "fixed_policy": "Every other ordinary refinement parameter is fixed; original constraints/restraints remain.",
                     "cycles": stage["cycles"], "depends_on": list(stage.get("depends_on", [])), "background": stage.get("background"), "new_constraints": stage["constraints"],
                     "edits": {k: stage[k] for k in ("fit_ranges", "exclusions", "bounds", "phase_normalization", "texture", "convergence", "max_function_evaluations", "relative_objective_tolerance") if stage.get(k)}})
        previous = current
    return rows
