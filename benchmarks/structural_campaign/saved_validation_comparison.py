"""Paired saved-rank comparisons with explicit dependence accounting.

Repeated raw inputs do not become extra independent observations. Source
lineages connected by an identical input travel together in the bootstrap.
This changes reporting weights only; no dataset, label or model is modified.
"""
from collections import Counter

import numpy as np

from .paired_family_comparison import compare


def comparison_clusters(source_lineages, input_ids):
    lineages, inputs = list(source_lineages), list(input_ids)
    if (not lineages or len(lineages) != len(inputs)
            or any(not isinstance(v, str) or not v for v in lineages + inputs)):
        raise ValueError('Complete aligned source-lineage and raw-input identities required')
    parent = list(range(len(lineages)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    for values in (lineages, inputs):
        first = {}
        for i, value in enumerate(values):
            if value in first:
                a, b = find(i), find(first[value]); parent[max(a, b)] = min(a, b)
            else:
                first[value] = i
    # A stable row index identifies each connected cluster within this frozen roster.
    return [str(find(i)) for i in range(len(lineages))]


def compare_ranks(source_lineages, input_ids, left, right, *, k, draws=10000, seed=20261129):
    groups, inputs = list(source_lineages), list(input_ids)
    clusters = comparison_clusters(groups, inputs)
    a, b = np.asarray(left), np.asarray(right)
    if (a.shape != (len(groups),) or b.shape != a.shape
            or a.dtype.kind not in 'iu' or b.dtype.kind not in 'iu'
            or (a < 0).any() or (b < 0).any() or type(k) is not int or k < 1):
        raise ValueError('Aligned nonnegative best ranks and positive cutoff required')
    ah, bh = (a > 0) & (a <= k), (b > 0) & (b <= k)
    counts = Counter(inputs)
    weights = np.asarray([1/counts[value] for value in inputs], dtype=np.float64)
    intervals = compare(clusters, ah, bh, weights=weights, draws=draws, seed=seed)
    family_left, family_right = [], []
    for group in sorted(set(groups)):
        selected = np.asarray([value == group for value in groups])
        family_left.append(float(ah[selected].mean()))
        family_right.append(float(bh[selected].mean()))
    return dict(schema='radar-saved-validation-rank-comparison/v1', cutoff=k,
                raw_rows=len(groups), unique_raw_inputs=len(counts),
                source_lineages=len(set(groups)), resampling_clusters=len(set(clusters)),
                repeated_input_rows=len(groups)-len(counts),
                raw_row_accuracy=dict(left=float(ah.mean()), right=float(bh.mean()),
                                      difference=float(bh.mean()-ah.mean())),
                source_lineage_macro_accuracy=dict(left=float(np.mean(family_left)),
                    right=float(np.mean(family_right)),
                    difference=float(np.mean(family_right)-np.mean(family_left))),
                input_weighted_paired_comparison=intervals,
                unsupported_target_ranks_remain_misses=True, model_forwards=0,
                dependence_rule='Merge source lineages sharing an exact raw input; each raw input has total weight one.',
                limit='Descriptive fixed-roster comparison; not independent across training seeds or materials.')
