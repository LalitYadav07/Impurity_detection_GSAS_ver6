"""Compare saved rankings without hiding targets absent from a model head.

Each model keeps its complete original output vocabulary and column order.
This module performs no inference, normalization, label generation or fitting.
It deliberately does not choose an evaluation population or a data split.
"""
from dataclasses import dataclass

import numpy as np

from .structural_label_identity import _label


def _labels(values, level):
    values = tuple(values)
    if level == 'joint':
        return tuple(_label(v) for v in values)
    if level == 'SG' and all(type(v) is int and 1 <= v <= 230 for v in values):
        return values
    raise ValueError('Explicit SG or joint structural labels required')


@dataclass(frozen=True)
class Outcomes:
    best_rank: np.ndarray
    compatible_mass: np.ndarray
    target_inside_vocabulary: np.ndarray
    all_targets_inside_vocabulary: np.ndarray
    vocabulary_size: int

    def hits(self, k):
        if type(k) is not int or k < 1:
            raise ValueError('A positive integer rank cutoff is required')
        # Zero denotes a completely unsupported target set, never rank one.
        return (self.best_rank > 0) & (self.best_rank <= min(k, self.vocabulary_size))


def outcomes(probabilities, labels, target_sets, *, level):
    """Score every supplied row, including wholly unsupported target sets.

    A target set is correct if any of its compatible physical labels is found.
    Missing labels receive zero probability; existing columns are not rescaled.
    The stable saved column order resolves exact ties.
    """
    labels = _labels(labels, level)
    if not labels or len(set(labels)) != len(labels) or len(labels) > 4096:
        raise ValueError('A nonempty unique bounded output vocabulary is required')
    if np.ma.isMaskedArray(probabilities):
        raise ValueError('Masked saved probabilities are not supported')
    p = np.asarray(probabilities)
    if (p.dtype.kind != 'f' or p.ndim != 2 or not 1 <= len(p) <= 131072
            or p.shape[1] != len(labels) or p.size > 16 * 1024**2
            or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
            or not np.allclose(p.sum(1, dtype=np.float64), 1, rtol=0, atol=2e-5)):
        raise ValueError('Complete finite normalized saved probabilities required')
    targets = [_labels(row, level) for row in target_sets]
    if len(targets) != len(p) or any(not row or len(set(row)) != len(row) for row in targets):
        raise ValueError('One nonempty unique compatible target set per row is required')
    lookup = {label: i for i, label in enumerate(labels)}
    truth = np.zeros(p.shape, dtype=bool)
    all_inside = np.empty(len(p), dtype=bool)
    for i, row in enumerate(targets):
        selected = [lookup[label] for label in row if label in lookup]
        truth[i, selected] = True
        all_inside[i] = len(selected) == len(row)
    inside = truth.any(1)
    ranked = np.take_along_axis(truth, np.argsort(-p, axis=1, kind='stable'), axis=1)
    rank = np.where(inside, ranked.argmax(1) + 1, 0).astype(np.int64)
    mass = (p * truth).sum(1, dtype=np.float64)
    for value in (rank, mass, inside, all_inside):
        value.flags.writeable = False
    return Outcomes(rank, mass, inside, all_inside, len(labels))


def align_row_ids(reference_ids, saved_ids):
    """Return saved-array indices for an exact immutable comparison roster."""
    reference, saved = tuple(reference_ids), tuple(saved_ids)
    if (not reference or any(not isinstance(v, str) or not v for v in reference + saved)
            or len(set(reference)) != len(reference) or len(set(saved)) != len(saved)
            or set(reference) != set(saved)):
        raise ValueError('Exact unique comparison row identities are required')
    lookup = {value: i for i, value in enumerate(saved)}
    indices = np.asarray([lookup[value] for value in reference], dtype=np.int64)
    indices.flags.writeable = False
    return indices
