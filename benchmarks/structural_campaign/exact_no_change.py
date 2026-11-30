"""Exact no-change admission for prepared, pre-affine three-curve inputs.

This small advisory gate does not call a model or assign a space group.
``eligible`` means eligible for subsequent ranking, not evidence that a
distortion is detectable. Parent, probe, grid, bundle and source-ownership
checks remain mandatory at the caller's normal admission boundary.

The input-stage argument is an explicit caller declaration, not independent
proof of preprocessing provenance. Never apply this gate after the learned
input affine: a zero raw difference can become nonzero after mean subtraction.
"""
from dataclasses import dataclass

import numpy as np

PRE_AFFINE_STAGE = 'prepared_shared_asinh_before_affine'
MAX_ROWS = 32
MIN_BINS = 64
MAX_BINS = 8192


@dataclass(frozen=True, slots=True)
class RankingEligibility:
    row_index: int
    eligible: bool
    reason: str
    supported_bins: int


def assess(features, valid, *, input_stage):
    """Return immutable per-row eligibility using exact supported values.

    The rectangular shape, dtype and size bounds match ``B.affine_input``.
    Here an all-masked row is retained as ineligible instead of being passed
    to the ranker. Unsupported bins are never compared or used in arithmetic.
    Supported NaN/Inf values invalidate the batch; no partial answer returns.

    Equality is numeric float32 equality without tolerance: signed zeros are
    equal, and any nonzero subnormal difference counts as a change. No noise
    threshold, confidence, calibration or physical absence claim is made.
    The function never changes either input array.
    """
    if type(input_stage) is not str or input_stage != PRE_AFFINE_STAGE:
        raise ValueError('Explicit prepared shared-asinh pre-affine stage required')
    if (not isinstance(features, np.ndarray) or np.ma.isMaskedArray(features)
            or features.dtype != np.float32 or features.ndim != 3
            or not 1 <= len(features) <= MAX_ROWS or features.shape[1] != 3
            or not MIN_BINS <= features.shape[2] <= MAX_BINS
            or not isinstance(valid, np.ndarray) or np.ma.isMaskedArray(valid)
            or valid.dtype != np.bool_ or valid.shape != (len(features), features.shape[2])):
        raise ValueError('Bounded float32 Bx3xN and explicit Boolean BxN support required')
    decisions = []
    for index in range(len(features)):
        support = valid[index]
        count = int(np.count_nonzero(support))
        if not count:
            decisions.append(RankingEligibility(index, False, 'no_supported_bins', 0))
            continue
        values = features[index][:, support]
        if not np.isfinite(values).all():
            raise ValueError(f'Nonfinite supported input in row {index}')
        no_change = bool(np.array_equal(values[0], values[1]) and np.all(values[2] == 0))
        decisions.append(RankingEligibility(index, not no_change,
                                             'no_change' if no_change else 'changed', count))
    return tuple(decisions)
