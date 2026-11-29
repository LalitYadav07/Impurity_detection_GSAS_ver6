"""Post-hoc posterior-mass candidate sets; no fitting or calibrated guarantees.

A minimal sorted prefix reaches the requested fraction of supplied mass. Its
boundary is expanded to include every exactly tied score. Groups remain exact
(SG, primitive-index numerator, denominator) keys; SG mass is their sum.
"""
import numpy as np

from . import coarse_ranking_metrics as M

MAX_MASS_LEVELS = 16


def _mass_levels(values):
    if (not isinstance(values, (tuple, list)) or not 1 <= len(values) <= MAX_MASS_LEVELS
            or any(type(x) not in (int, float) or not np.isfinite(x) or not 0 < x <= 1
                   for x in values)):
        raise ValueError('Bounded mass fractions in (0, 1] required')
    result = tuple(float(x) for x in values)
    if result != tuple(sorted(set(result))):
        raise ValueError('Increasing distinct mass fractions required')
    return result


def _ranked_sets(row, fractions):
    order = np.argsort(-row, kind='stable')
    ranked = row[order]
    cumulative = np.cumsum(ranked, dtype=np.float64)
    # Within the input normalization tolerance, use the supplied row's actual
    # float64 cumulative mass. This is numerical normalization, not calibration.
    minimal = np.minimum(np.searchsorted(cumulative,
        np.asarray(fractions) * cumulative[-1], side='left') + 1, len(order))
    expanded = np.searchsorted(-ranked, -ranked[minimal - 1], side='right')
    inverse = np.empty(len(order), dtype=np.int64)
    inverse[order] = np.arange(len(order))
    return minimal, expanded, inverse, cumulative[minimal - 1] / cumulative[-1], cumulative[expanded - 1] / cumulative[-1]


def _sizes(values):
    if not len(values):
        return dict(mean=None, median=None, p90=None, maximum=None)
    return dict(mean=float(np.mean(values)), median=float(np.median(values)),
        p90=float(np.quantile(values, .9, method='linear')), maximum=int(np.max(values)))


def _mass_summary(values):
    return (dict(mean=float(np.mean(values)), minimum=float(np.min(values)), maximum=float(np.max(values)))
            if len(values) else dict(mean=None, minimum=None, maximum=None))


def summarize_mass_sets(probabilities, groups, targets, *, mass_levels=(.9, .95)):
    """Summarize all rows; weak-target ANY coverage is empirical, not promised."""
    if not isinstance(probabilities, np.ndarray) or probabilities.ndim != 2:
        raise ValueError('Bounded probability matrix required')
    return summarize_mass_strata(probabilities, groups, targets,
        {'all': np.ones(len(probabilities), dtype=np.bool_)}, mass_levels=mass_levels)['all']


def summarize_mass_strata(probabilities, groups, targets, strata, *, mass_levels=(.9, .95)):
    """Share rankings across mass thresholds and overlapping row subsets.

    Inputs are normalized group probabilities, never action logits. No rows or
    targets are silently omitted. Canonical order breaks ties only for the
    reported minimal prefix; the actual candidate set includes the complete
    exact boundary tie. P90 uses NumPy's linear quantile convention.
    """
    keys, fractions = M._groups(groups), _mass_levels(mass_levels)
    if (not isinstance(probabilities, np.ndarray)
            or probabilities.dtype not in (np.dtype('float32'), np.dtype('float64'))
            or probabilities.ndim != 2 or probabilities.shape[1] != len(keys)
            or probabilities.shape[0] > M.MAX_ROWS or probabilities.nbytes > M.MAX_BYTES
            or not np.isfinite(probabilities).all() or (probabilities < 0).any()):
        raise ValueError('Bounded finite nonnegative float32/64 group probabilities required')
    n = len(probabilities)
    if not np.allclose(probabilities.sum(axis=1, dtype=np.float64), 1., rtol=1e-5, atol=1e-7):
        raise ValueError('Normalized group probabilities required, not logits')
    if not isinstance(targets, (tuple, list)) or len(targets) != n:
        raise ValueError('One explicit target set per row required')
    if not isinstance(strata, dict) or not 1 <= len(strata) <= 64:
        raise ValueError('Bounded named row subsets required')
    masks = {}
    for name, mask in strata.items():
        if (not isinstance(name, str) or not 1 <= len(name) <= 256
                or not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != (n,)):
            raise ValueError('Each named subset requires an exact boolean row mask')
        masks[name] = np.array(mask, copy=True)
    group_set = set(keys)
    weak = [M._targets(value, group_set) for value in targets]
    lookup = {key: j for j, key in enumerate(keys)}
    sg_keys = tuple(sorted({key[0] for key in keys}))
    sg_lookup = {key: j for j, key in enumerate(sg_keys)}
    group_sg = np.array([sg_lookup[key[0]] for key in keys], dtype=np.int64)
    shape = (n, len(fractions))
    data = {name: dict(minimal=np.zeros(shape, dtype=np.int32),
        expanded=np.zeros(shape, dtype=np.int32),
        minimal_hits=np.zeros(shape, dtype=np.bool_), hits=np.zeros(shape, dtype=np.bool_),
        minimal_mass=np.zeros(shape, dtype=np.float64), expanded_mass=np.zeros(shape, dtype=np.float64))
        for name in ('joint', 'space_group')}
    active = np.logical_or.reduce(list(masks.values()))
    constant = n > 0 and probabilities.strides[0] == 0
    cached = None
    for j, (row, target) in enumerate(zip(probabilities, weak)):
        if not active[j]:
            continue
        if cached is None:
            joint = _ranked_sets(row, fractions)
            sg_mass = np.bincount(group_sg, weights=row, minlength=len(sg_keys))
            space_group = _ranked_sets(sg_mass, fractions)
            if constant:
                cached = joint, space_group
        else:
            joint, space_group = cached
        indices = ([lookup[key] for key in target],
                   [sg_lookup[key] for key in {key[0] for key in target}])
        for name, ranked, target_columns in zip(data, (joint, space_group), indices):
            minimum, expanded, inverse, minimal_mass, expanded_mass = ranked
            earliest = np.min(inverse[target_columns])
            data[name]['minimal'][j] = minimum
            data[name]['expanded'][j] = expanded
            data[name]['minimal_hits'][j] = earliest < minimum
            data[name]['hits'][j] = earliest < expanded
            data[name]['minimal_mass'][j] = minimal_mass
            data[name]['expanded_mass'][j] = expanded_mass

    output = {}
    for name, mask in masks.items():
        count = int(np.count_nonzero(mask))
        result = dict(schema='radar-adaptive-candidate-set-metrics/v1', rows=count,
            mass_levels=list(fractions), calibrated=False,
            coverage_guarantee=False, absence_proof=False,
            semantics='Empirical ANY weak-target coverage of exact-tie-expanded posterior-mass sets',
            tie_policy='Exact supplied score equality at the boundary; minimal prefix uses canonical order',
            normalization='Requested fraction of float64 cumulative supplied row mass; input sum within rtol1e-5/atol1e-7 of1',
            threshold_selection='Caller-declared thresholds; no threshold fitting is performed here',
            size_quantile='p90 linear')
        for level, classes in [('joint', len(keys)), ('space_group', len(sg_keys))]:
            d = data[level]
            values = {}
            for j, fraction in enumerate(fractions):
                minimum, expanded = d['minimal'][mask, j], d['expanded'][mask, j]
                hits, minimal_hits = int(d['hits'][mask, j].sum()), int(d['minimal_hits'][mask, j].sum())
                values[str(fraction)] = dict(requested_mass=fraction, denominator=count, hits=hits,
                    empirical_any_coverage=hits / count if count else None,
                    minimal_hits=minimal_hits,
                    minimal_any_coverage=minimal_hits / count if count else None,
                    minimal_size=_sizes(minimum), tie_expanded_size=_sizes(expanded),
                    ties_added_size=_sizes(expanded - minimum),
                    minimal_achieved_mass=_mass_summary(d['minimal_mass'][mask, j]),
                    tie_expanded_achieved_mass=_mass_summary(d['expanded_mass'][mask, j]))
            result[level] = dict(class_count=classes, mass_sets=values)
        output[name] = result
    return output
