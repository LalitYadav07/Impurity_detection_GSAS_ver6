"""Saved-probability metrics and source-balanced TRAIN frequency baselines.

ANY-compatible accuracy and per-class retrieval answer different questions.
A weak label's other successful alternative never earns credit for a missed
class. This module performs no fitting, inference, calibration or file I/O.
"""
import math
from collections import defaultdict

import numpy as np

from .parent_candidate_contract import group_key


MAX_GROUPS = 4099
MAX_ROWS = 200000
MAX_BYTES = 512 * 1024**2


def _groups(values):
    if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= MAX_GROUPS:
        raise ValueError('Bounded explicit group columns required')
    result = tuple(group_key(v) for v in values)
    if result != tuple(sorted(set(result))):
        raise ValueError('Unique canonical group column order required')
    return result


def _targets(values, groups):
    if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= MAX_GROUPS:
        raise ValueError('Bounded nonempty weak target set required')
    result = frozenset(group_key(v) for v in values)
    if not result <= groups:
        raise ValueError('Every requested group must be represented; no target dropout')
    return result


def summarize_probabilities(probabilities, groups, targets, *, top_k=(1, 5)):
    """Evaluate normalized coarse-group probabilities, never action logits.

    SG probabilities sum coarse-group mass. Top-k ties use canonical group/SG
    order. Class macro gives each row fractional 1/|weak set| support and credits
    only that particular class's retrieval. Unrepresented classes have null
    recall and are excluded from the macro denominator, but remain visible.
    """
    if not isinstance(probabilities, np.ndarray) or probabilities.ndim != 2:
        raise ValueError('Bounded probability matrix required')
    return summarize_strata(probabilities, groups, targets,
        {'all': np.ones(len(probabilities), dtype=np.bool_)}, top_k=top_k)['all']


def summarize_strata(probabilities, groups, targets, strata, *, top_k=(1, 5)):
    """Share exact ranking work across named, possibly overlapping row subsets.

    Identical masks share accumulators. A broadcast constant prior requires one
    pair of sorts, regardless of row count. No probability cache or rounding is
    used, and every subset retains the same ascending original row order.
    """
    keys = _groups(groups)
    if (not isinstance(probabilities, np.ndarray)
            or probabilities.dtype not in (np.dtype('float32'), np.dtype('float64'))
            or probabilities.ndim != 2 or probabilities.shape[1] != len(keys)
            or probabilities.shape[0] > MAX_ROWS or probabilities.nbytes > MAX_BYTES
            or not np.isfinite(probabilities).all() or (probabilities < 0).any()):
        raise ValueError('Bounded finite nonnegative float32/64 group probabilities required')
    n = probabilities.shape[0]
    if not np.allclose(probabilities.sum(axis=1, dtype=np.float64), 1., rtol=1e-5, atol=1e-7):
        raise ValueError('Normalized group probabilities required, not logits')
    if not isinstance(targets, (list, tuple)) or len(targets) != n:
        raise ValueError('One explicit target set per row required')
    if (not isinstance(top_k, (list, tuple)) or not top_k
            or any(type(k) is not int or not 1 <= k <= MAX_GROUPS for k in top_k)
            or tuple(top_k) != tuple(sorted(set(top_k)))):
        raise ValueError('Increasing distinct bounded top-k values required')
    if not isinstance(strata, dict) or not 1 <= len(strata) <= 64:
        raise ValueError('Bounded named row subsets required')
    masks = {}
    names = {}
    for name, value in strata.items():
        if (not isinstance(name, str) or not 1 <= len(name) <= 256
                or not isinstance(value, np.ndarray) or value.dtype != np.bool_
                or value.shape != (n,)):
            raise ValueError('Each named subset requires an exact boolean row mask')
        key = value.tobytes()
        if key not in masks:
            masks[key] = np.array(value, copy=True)
        names[name] = key
    group_set = set(keys)
    target_sets = [_targets(v, group_set) for v in targets]
    sg_keys = tuple(sorted({g[0] for g in keys}))
    sg_index = {g: i for i, g in enumerate(sg_keys)}
    column_sg = np.array([sg_index[g[0]] for g in keys], dtype=np.int64)
    lookup = {g: i for i, g in enumerate(keys)}
    accumulators = [dict(mask=mask, rows=int(mask.sum()),
        joint_support=np.zeros(len(keys), dtype=np.float64),
        sg_support=np.zeros(len(sg_keys), dtype=np.float64),
        joint_credit=np.zeros((len(top_k), len(keys)), dtype=np.float64),
        sg_credit=np.zeros((len(top_k), len(sg_keys)), dtype=np.float64),
        joint_hits=[0] * len(top_k), sg_hits=[0] * len(top_k)) for mask in masks.values()]
    by_mask = dict(zip(masks, accumulators))
    constant = n > 0 and probabilities.strides[0] == 0
    cached_ranks = None
    for row_index, (row, weak) in enumerate(zip(probabilities, target_sets)):
        active = [a for a in accumulators if a['mask'][row_index]]
        if not active:
            continue
        ji = np.array(sorted(lookup[g] for g in weak), dtype=np.int64)
        si = np.array(sorted({sg_index[g[0]] for g in weak}), dtype=np.int64)
        if cached_ranks is None:
            jr = np.argsort(-row, kind='stable')
            sg_mass = np.bincount(column_sg, weights=row, minlength=len(sg_keys))
            sr = np.argsort(-sg_mass, kind='stable')
            if constant:
                cached_ranks = jr, sr
        else:
            jr, sr = cached_ranks
        jseen = [np.isin(ji, jr[:k]) for k in top_k]
        sseen = [np.isin(si, sr[:k]) for k in top_k]
        for a in active:
            a['joint_support'][ji] += 1. / len(ji)
            a['sg_support'][si] += 1. / len(si)
            for i in range(len(top_k)):
                a['joint_hits'][i] += int(jseen[i].any())
                a['sg_hits'][i] += int(sseen[i].any())
                a['joint_credit'][i, ji] += jseen[i] / len(ji)
                a['sg_credit'][i, si] += sseen[i] / len(si)

    def report(labels, support, credit, hits, count):
        active = support > 0
        recalls = np.divide(credit, support[None, :], out=np.zeros_like(credit), where=active[None, :])
        return dict(class_count=len(labels), supported_classes=int(active.sum()),
            top_k={str(k): dict(effective_k=min(k, len(labels)), hits=hits[i],
                accuracy=hits[i] / count if count else None,
                class_macro_recall=float(recalls[i, active].mean()) if active.any() else None)
                for i, k in enumerate(top_k)},
            classes=[dict(key=list(label) if isinstance(label, tuple) else label,
                fractional_support=float(support[j]),
                recall={str(k): float(recalls[i, j]) if active[j] else None for i, k in enumerate(top_k)})
                for j, label in enumerate(labels)])

    reports = {}
    for name, key in names.items():
        a = by_mask[key]
        count = a['rows']
        reports[name] = dict(schema='radar-coarse-ranking-metrics/v1', rows=count,
            semantics='ANY-compatible accuracy; fractional own-class macro retrieval',
            calibrated=False,
            joint=report(keys, a['joint_support'], a['joint_credit'], a['joint_hits'], count),
            space_group=report(sg_keys, a['sg_support'], a['sg_credit'], a['sg_hits'], count))
    return reports


def train_frequency_baseline(records, catalogue_groups, *, alpha):
    """One TRAIN source-record vote, preserving within-source row weights.

    Parent/source IDs are already authenticated by the caller. These IDs are
    not assumed to be independent physical families. VAL targets are not read.
    Effective-fold -1 and zero-weight rows remain outside this baseline.
    """
    if type(alpha) not in (int, float) or alpha not in (0, 1):
        raise ValueError('Use explicitly declared alpha=0 or alpha=1')
    if not isinstance(records, (list, tuple)) or not 1 <= len(records) <= MAX_ROWS:
        raise ValueError('Bounded original TRAIN/VAL metadata required')
    if not isinstance(catalogue_groups, dict) or not catalogue_groups:
        raise ValueError('Explicit parent catalogues required')
    catalogues = {p: _groups(g) for p, g in catalogue_groups.items()}
    group_sets = {p: set(g) for p, g in catalogues.items()}
    parents = set()
    by_source = defaultdict(lambda: defaultdict(list))
    for r in records:
        parent, source = r['parent_id'], r['source_id']
        if not isinstance(parent, str) or not parent or not isinstance(source, str) or not source:
            raise ValueError('Explicit parent/source record identities required')
        fold, effective, weight = r['original_fold'], r['effective_fold'], r['original_weight']
        if (type(fold) is not int or fold not in (0, 1) or type(effective) is not int
                or effective not in (-1, fold) or type(weight) not in (int, float)
                or not math.isfinite(weight) or weight < 0):
            raise ValueError('Original TRAIN/VAL ancestry and nonnegative weight required')
        parents.add(parent)
        if parent not in catalogues:
            raise ValueError('Missing parent catalogue')
        if fold == 0 and effective == 0 and weight > 0:
            target = _targets(r['alias_union'], group_sets[parent])
            by_source[parent][source].append((weight, target))
    if parents != set(catalogues) or set(by_source) != parents:
        raise ValueError('Every parent needs its original eligible TRAIN source records')
    output = {}
    for parent, keys in catalogues.items():
        contributions = {g: [float(alpha)] for g in keys}
        for rows in by_source[parent].values():
            # Scaling prevents overflow for otherwise valid large row weights.
            maximum = max(weight for weight, target in rows)
            denominator = math.fsum(weight / maximum for weight, target in rows)
            for weight, target in rows:
                credit = (weight / maximum) / denominator / len(target)
                for group in target:
                    contributions[group].append(credit)
        mass = {g: math.fsum(v) for g, v in contributions.items()}
        total = math.fsum(mass.values())
        values = np.array([mass[g] / total for g in keys], dtype=np.float64)
        output[parent] = dict(groups=keys,
            probabilities=np.frombuffer(values.tobytes(), dtype=np.float64),
            source_records=len(by_source[parent]), alpha=alpha)
    return output
