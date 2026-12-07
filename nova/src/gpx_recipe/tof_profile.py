"""Exact histogram-scoped TOF width release and post-fit qualification."""
import math
import numpy as np

LORENTZIAN_TERMS = ('X', 'Y', 'Z')
GAUSSIAN_TERMS = ('sig-0', 'sig-1', 'sig-2', 'sig-q')
TERMS = LORENTZIAN_TERMS + GAUSSIAN_TERMS


def capabilities(histogram):
    inst = histogram.get('instrument', {})
    if 'T' not in str(inst.get('Type', '')):
        return {}
    # The pinned native TOF calculation reads all four Gaussian terms even
    # when only a Lorentzian coefficient is released. Do not advertise a
    # stage that the native calculation or the post-fit audit cannot run.
    if not all(type(inst.get(name)) in (int, float) and math.isfinite(inst[name])
               for name in GAUSSIAN_TERMS):
        return {}
    allowed = LORENTZIAN_TERMS + (GAUSSIAN_TERMS if inst.get('Type') == 'PNT' else ())
    return {name: float(inst[name]) for name in allowed
            if type(inst.get(name)) in (int, float) and math.isfinite(inst[name])}


def capability_records(histogram):
    """Describe exact native keys without inventing values or sigma aliases."""
    inst = histogram.get('instrument', {})
    available = capabilities(histogram)
    terms = []
    for name in TERMS:
        value = inst.get(name)
        present = type(value) in (int, float) and math.isfinite(value)
        terms.append({'native_key': name, 'family': 'Gaussian variance' if name in GAUSSIAN_TERMS else 'Lorentzian width',
                      'present': present, 'value': float(value) if present else None,
                      'can_refine': name in available, 'units': 'native GSAS-II units'})
    return terms


def validate_targets(stage, context):
    hists = {h['key']: h for h in context['histograms']}
    stage_label = stage.get('title') or stage.get('id') or 'unnamed stage'
    for target in stage['free']:
        if target['kind'] != 'instrument_profile':
            continue
        histogram = hists[target['histogram']]
        available = capabilities(histogram)
        if not isinstance(target['parameter'], str) or target['parameter'] not in available:
            inst = histogram.get('instrument', {})
            missing = [name for name in GAUSSIAN_TERMS if type(inst.get(name)) not in (int,float) or not math.isfinite(inst[name])]
            if 'T' not in str(inst.get('Type', '')):
                reason=' The selected histogram is not TOF; this recipe does not support its instrument profile.'
            elif missing:
                reason=f" Native TOF calculation and review need all four Gaussian keys; missing or nonfinite: {', '.join(missing)}."
            elif target['parameter'] in GAUSSIAN_TERMS and inst.get('Type') != 'PNT':
                reason=' Gaussian coefficient refinement currently requires Type PNT.'
            else:
                reason=' The requested coefficient is absent or nonfinite in this histogram.'
            raise ValueError(f"Stage {stage_label}, histogram {histogram.get('name',target['histogram'])} ({target['histogram']}, Type {inst.get('Type','unknown')}): requested native TOF coefficient {target['parameter']!r} is not available. Available exact keys: {', '.join(available) or 'none'}." + reason + ' Select a matching profile or revise the stage; position calibration stays fixed.')
        if any(t['kind'] in {'sample_size', 'sample_microstrain'} and
               t['histogram'] == target['histogram'] for t in stage['free']):
            raise ValueError(f"Stage {stage_label}, histogram {histogram.get('name',target['histogram'])}: hold sample size/microstrain while adjusting the instrument profile; their width contributions are confounded. Move them to separately reviewed stages or keep one family fixed.")


def gamma_domain(values, lower, upper):
    """Exact quadratic extrema: signed coefficients are allowed."""
    z, x, y = (float(values.get(k, 0)) for k in ('Z', 'X', 'Y'))
    if not all(math.isfinite(v) for v in (z, x, y, lower, upper)) or not 0 < lower < upper:
        raise ValueError('A finite, increasing positive d-spacing domain is required.')
    points = [lower, upper]
    if y and lower < -x / (2*y) < upper:
        points.append(-x / (2*y))
    widths = [z + x*d + y*d*d for d in points]
    if min(widths) < -1e-7:
        raise ValueError('The adjusted TOF Lorentzian width becomes negative in the fitted d-spacing domain.')
    return {'d_min': lower, 'd_max': upper, 'gamma_min': min(widths),
            'gamma_max': max(widths), 'formula': 'gamma(d) = Z + X*d + Y*d^2',
            'interpretation': 'Empirical profile adjustment; not an independently calibrated instrument standard.'}


def gaussian_domain(values, lower, upper):
    """Check the complete optimized Gaussian variance between fitted limits."""
    from .tof_domain import _coefficients, _minimum
    missing = [name for name in GAUSSIAN_TERMS if name not in values]
    if missing:
        raise ValueError('The native TOF Gaussian profile is missing '+', '.join(missing)+'; use a complete reviewed instrument profile.')
    if not all(math.isfinite(v) for v in (lower, upper)) or not 0 < lower < upper:
        raise ValueError('A finite, increasing positive d-spacing domain is required.')
    coefficients = _coefficients(values)
    minimum = _minimum(coefficients, lower, upper)
    if not math.isfinite(minimum) or minimum <= 0:
        raise ValueError(f'The adjusted TOF Gaussian variance is non-positive in the fitted d range {lower:.6g}–{upper:.6g} Å. Restore the previous checkpoint and review the profile or fit range.')
    return {'variance_min': minimum, 'formula': 'sig-0 + sig-1*d^2 + sig-2*d^4 + sig-q*d'}


def audit(project, stage, context, covariance):
    from .advanced import lattice
    selected = [t for t in stage['free'] if t['kind'] == 'instrument_profile']
    if not selected:
        return []
    native = {h['key']: project.histogram(h['name']) for h in context['histograms']}
    rows = []
    for key in sorted({t['histogram'] for t in selected}):
        hist = native[key]
        inst = hist.InstrumentParameters
        if 'T' not in str(inst['Type'][0]):
            raise ValueError('The histogram is no longer a TOF measurement.')
        x = np.asarray(hist.getdata('X'), dtype=float)
        lo, hi = hist.data['Limits'][1]
        used = np.isfinite(x) & (x >= lo) & (x <= hi)
        for a, b in hist.data['Limits'][2:]:
            used &= (x < a) | (x > b)
        d = np.asarray(lattice(project).Pos2dsp(inst, x[used]), dtype=float)
        if len(d) < 20 or not np.all(np.isfinite(d)) or np.any(d <= 0):
            raise ValueError('The adjusted profile has insufficient qualified fitted points.')
        values = {name: float(inst[name][1]) for name in LORENTZIAN_TERMS if name in inst}
        check = gamma_domain(values, float(min(d)), float(max(d)))
        gaussian = {name: float(inst[name][1]) for name in GAUSSIAN_TERMS if name in inst}
        gaussian_check = gaussian_domain(gaussian, float(min(d)), float(max(d)))
        rows.append({'histogram': key, 'coefficients': {**values, **gaussian},
                     'gaussian_audit': gaussian_check, **check})
    vary = [str(v) for v in covariance.get('varyList', [])]
    cov = np.asarray(covariance.get('covMatrix', []), dtype=float)
    names = {f':{native[t["histogram"]].id}:{t["parameter"]}' for t in selected}
    if cov.shape != (len(vary), len(vary)):
        raise ValueError('Profile identifiability needs fresh native covariance.')
    if (not names.issubset(set(vary)) or not np.all(np.isfinite(cov)) or
            any(cov[vary.index(name), vary.index(name)] <= 0 for name in names)):
        raise ValueError('Profile identifiability needs finite positive variances for every released coefficient.')
    for i, name in enumerate(vary):
        if name not in names:
            continue
        for j in range(len(vary)):
            if i == j or cov[i,i] <= 0 or cov[j,j] <= 0:
                continue
            correlation = float(cov[i,j] / math.sqrt(cov[i,i]*cov[j,j]))
            if abs(correlation) > .995:
                raise ValueError('Adjusted profile is not independently identifiable: '+name+
                                 ' and '+vary[j]+f' have correlation {correlation:.5f}. Release fewer terms or use a better reference.')
    return rows
