"""Descriptive paired resampling of saved held-family predictions.

Rows in one closed source lineage travel together. Intervals describe this
fixed validation population/model pair, not unseen-material performance or
uncertainty across training seeds. No predictions or model fitting occur here.
"""
import numpy as np


def compare(groups, left, right, *, weights=None, draws=10000, seed=20261129):
    groups = list(groups)
    a = np.asarray(left)
    b = np.asarray(right)
    if (not groups or any(not isinstance(g, str) or not g for g in groups)
            or a.dtype != np.bool_ or b.dtype != np.bool_
            or a.shape != (len(groups),) or b.shape != a.shape):
        raise ValueError('Nonempty closed-lineage IDs and paired boolean hits required')
    if type(draws) is not int or not 100 <= draws <= 100000:
        raise ValueError('Use a bounded resample count of at least 100')
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError('Explicit nonnegative integer seed required')
    w = np.ones(len(groups)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != a.shape or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError('Finite positive row weights required')
    names = sorted(set(groups))
    lookup = {name: i for i, name in enumerate(names)}
    idx = np.asarray([lookup[g] for g in groups])
    denominator = np.bincount(idx, weights=w, minlength=len(names))
    numerator_a = np.bincount(idx, weights=w*a, minlength=len(names))
    numerator_b = np.bincount(idx, weights=w*b, minlength=len(names))
    if len(names)<2:
        delta=float((numerator_b.sum()-numerator_a.sum())/denominator.sum())
        return dict(schema='radar-paired-held-lineage-comparison/v1',rows=len(groups),
            lineages=len(names),draws=0,requested_draws=draws,actual_resamples=0,seed=seed,
            left_accuracy=float(numerator_a.sum()/denominator.sum()),
            right_accuracy=float(numerator_b.sum()/denominator.sum()),accuracy_difference=delta,
            percentile_95_interval=None,equal_lineage_difference=delta,
            equal_lineage_percentile_95_interval=None,improved_lineages=int(delta>0),
            worsened_lineages=int(delta<0),tied_lineages=int(delta==0),compatible_with_zero=None,
            interval_estimable=False,interval_unavailable_reason='Fewer than two independent resampling clusters',
            resampling_unit='complete closed source lineage; paired model outcomes',
            inference_limit='Descriptive point estimates only; one cluster cannot estimate a resampling interval.')
    rng = np.random.default_rng(seed)
    samples = np.empty(draws)
    macro = np.empty(draws)
    family_delta = (numerator_b-numerator_a)/denominator
    # Bounded allocation even for thousands of lineages.
    for start in range(0, draws, 128):
        n = min(128, draws-start)
        selected = rng.integers(len(names), size=(n, len(names)))
        samples[start:start+n] = ((numerator_b-numerator_a)[selected].sum(1)
                                  / denominator[selected].sum(1))
        macro[start:start+n] = family_delta[selected].mean(1)
    delta = float((numerator_b.sum()-numerator_a.sum())/denominator.sum())
    interval = np.quantile(samples, [.025, .975]).tolist()
    return dict(schema='radar-paired-held-lineage-comparison/v1', rows=len(groups),
        lineages=len(names), draws=draws, requested_draws=draws,actual_resamples=draws,
        interval_estimable=True,interval_unavailable_reason=None,seed=seed,
        left_accuracy=float(numerator_a.sum()/denominator.sum()),
        right_accuracy=float(numerator_b.sum()/denominator.sum()),
        accuracy_difference=delta, percentile_95_interval=interval,
        equal_lineage_difference=float(family_delta.mean()),
        equal_lineage_percentile_95_interval=np.quantile(macro,[.025,.975]).tolist(),
        improved_lineages=int((family_delta>0).sum()),
        worsened_lineages=int((family_delta<0).sum()),
        tied_lineages=int((family_delta==0).sum()),
        compatible_with_zero=bool(interval[0] <= 0 <= interval[1]),
        resampling_unit='complete closed source lineage; paired model outcomes',
        inference_limit='Descriptive fixed-validation comparison; not a post-selection test, '
                        'training-seed interval, or experimental/material accuracy claim')
