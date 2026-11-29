import numpy as np
import pytest

from benchmarks.structural_campaign.saved_rank_outcomes import align_row_ids, outcomes


def test_absent_true_class_is_a_miss_even_when_k_covers_the_whole_head():
    result = outcomes(np.array([[.6, .4]]), [14, 136], [[62]], level='SG')
    assert result.best_rank.tolist() == [0]
    assert result.compatible_mass.tolist() == [0.]
    assert not result.hits(1).any() and not result.hits(5).any()


def test_different_heads_are_scored_without_intersection_or_renormalization():
    target = [[62]]
    old = outcomes(np.array([[.6, .4]]), [14, 136], target, level='SG')
    new = outcomes(np.array([[.2, .3, .5]]), [14, 136, 62], target, level='SG')
    assert old.vocabulary_size == 2 and new.vocabulary_size == 3
    assert old.hits(1).tolist() == [False] and new.hits(1).tolist() == [True]
    assert new.compatible_mass.tolist() == [.5]


def test_compatible_union_accepts_present_member_and_reports_missing_member():
    result = outcomes(np.array([[.1, .9]]), [(14, 1, 1), (62, 2, 1)],
                      [[(62, 2, 1), (136, 1, 1)]], level='joint')
    assert result.hits(1).tolist() == [True]
    assert result.target_inside_vocabulary.tolist() == [True]
    assert result.all_targets_inside_vocabulary.tolist() == [False]
    assert result.compatible_mass.tolist() == [.9]


def test_ties_keep_saved_column_order_without_optimistic_reassignment():
    result = outcomes(np.array([[.5, .5]]), [136, 62], [[62]], level='SG')
    assert result.best_rank.tolist() == [2]
    assert not result.hits(1)[0]


def test_cell_index_is_not_silently_collapsed_into_space_group_type():
    result = outcomes(np.array([[.8, .2]]), [(14, 1, 1), (14, 2, 1)],
                      [[(14, 2, 1)]], level='joint')
    assert result.best_rank.tolist() == [2] and not result.hits(1)[0]


@pytest.mark.parametrize('probabilities,targets', [
    (np.array([[.2, .3]]), [[14]]),
    (np.array([[np.nan, .4]]), [[14]]),
    (np.array([[.6, .4]]), [[]]),
    (np.array([[.6, .4]]), [[14, 14]]),
])
def test_malformed_saved_evidence_is_rejected(probabilities, targets):
    with pytest.raises(ValueError):
        outcomes(probabilities, [14, 62], targets, level='SG')


def test_rows_are_aligned_by_explicit_identity_not_array_position():
    assert align_row_ids(['before-A', 'before-B'], ['before-B', 'before-A']).tolist() == [1, 0]


@pytest.mark.parametrize('saved', [['a'], ['a', 'a'], ['a', 'c']])
def test_missing_duplicate_or_different_comparison_rows_are_rejected(saved):
    with pytest.raises(ValueError):
        align_row_ids(['a', 'b'], saved)
