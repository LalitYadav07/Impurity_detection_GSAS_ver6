import numpy as np
import pytest

from benchmarks.structural_campaign.saved_validation_comparison import (
    compare_ranks, comparison_clusters,
)


def test_shared_inputs_connect_source_lineages_transitively():
    clusters = comparison_clusters(['a', 'a', 'b', 'b', 'c'], ['x', 'y', 'y', 'z', 'other'])
    assert clusters[:4] == ['0']*4 and clusters[4] == '4'


def test_repeated_controls_do_not_inflate_input_weight_or_bootstrap_count():
    report = compare_ranks(['a', 'b', 'c'], ['same', 'same', 'other'],
                           np.array([1, 1, 0]), np.array([0, 0, 1]), k=5)
    assert report['raw_row_accuracy']['left'] == 2/3
    assert report['unique_raw_inputs'] == report['resampling_clusters'] == 2
    assert report['input_weighted_paired_comparison']['left_accuracy'] == .5
    assert report['input_weighted_paired_comparison']['right_accuracy'] == .5
    assert report['input_weighted_paired_comparison']['accuracy_difference'] == 0


def test_unsupported_rank_zero_stays_a_miss_even_with_large_k():
    r = compare_ranks(['a', 'b'], ['x', 'y'], np.array([0, 2]), np.array([0, 1]), k=100)
    assert r['raw_row_accuracy']['left'] == r['raw_row_accuracy']['right'] == .5
    assert r['input_weighted_paired_comparison']['percentile_95_interval'] == [0, 0]


def test_fixed_comparison_is_deterministic():
    args = (['a', 'b', 'c'], ['x', 'y', 'z'], np.array([1, 0, 8]), np.array([2, 1, 0]))
    assert compare_ranks(*args, k=5) == compare_ranks(*args, k=5)


@pytest.mark.parametrize('groups,inputs,a,b,k', [
    ([], [], [], [], 5),
    (['a'], ['x', 'y'], [1], [1], 5),
    (['a'], ['x'], [-1], [1], 5),
    (['a'], ['x'], [1.5], [1], 5),
    (['a'], ['x'], [1], [1], 0),
])
def test_invalid_alignment_or_ranks_fail(groups, inputs, a, b, k):
    with pytest.raises(ValueError): compare_ranks(groups, inputs, np.asarray(a), np.asarray(b), k=k)
