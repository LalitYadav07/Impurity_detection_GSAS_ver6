import math
import numpy as np
import pytest
from benchmarks.structural_campaign.coarse_ranking_metrics import summarize_probabilities, summarize_strata, train_frequency_baseline

G = ((1, 1, 1), (2, 1, 1), (3, 1, 1))


def row(source, targets, weight=1., fold=0, effective=None):
    return dict(parent_id='p', source_id=source, original_fold=fold,
        effective_fold=fold if effective is None else effective,
        original_weight=weight, alias_union=targets)


def test_any_hit_does_not_credit_missed_weak_class():
    r = summarize_probabilities(np.array([[.8, .1, .1]]), G, [[G[0], G[1]]])
    assert r['joint']['top_k']['1']['accuracy'] == 1.
    assert r['joint']['top_k']['1']['class_macro_recall'] == .5
    assert [c['recall']['1'] for c in r['joint']['classes']] == [1., 0., None]
    assert [c['fractional_support'] for c in r['joint']['classes']] == [.5, .5, 0.]


def test_sg_mass_is_sum_of_coarse_group_probabilities():
    groups = ((1, 1, 1), (1, 2, 1), (2, 1, 1))
    r = summarize_probabilities(np.array([[.3, .3, .4]]), groups, [[groups[0], groups[1]]])
    assert r['joint']['top_k']['1']['hits'] == 0
    assert r['space_group']['top_k']['1']['hits'] == 1
    assert r['space_group']['classes'][0]['fractional_support'] == 1.


def test_ties_are_canonical_and_small_class_count_is_explicit():
    r = summarize_probabilities(np.array([[1/3]*3]), G, [[G[0]]])
    assert r['joint']['top_k']['1']['accuracy'] == 1
    assert r['joint']['top_k']['5']['effective_k'] == 3


def test_empty_stratum_is_visible_not_perfect_accuracy():
    r = summarize_probabilities(np.empty((0, 3)), G, [])
    assert r['rows'] == 0 and r['joint']['top_k']['5']['accuracy'] is None
    assert r['joint']['supported_classes'] == 0


@pytest.mark.parametrize('probs,groups,targets', [
    (np.array([[1., 0., 0.]]), G, [[(4, 1, 1)]]),
    (np.array([[1., 0., 0.]]), G, [[]]),
    (np.array([[.4, .4, .4]]), G, [[G[0]]]),
    (np.array([[2., -1., 0.]]), G, [[G[0]]]),
    (np.array([[math.nan, 0., 0.]]), G, [[G[0]]]),
    (np.array([[1., 0., 0.]]), tuple(reversed(G)), [[G[0]]]),
])
def test_invalid_or_uncovered_inputs_are_rejected(probs, groups, targets):
    with pytest.raises(ValueError): summarize_probabilities(probs, groups, targets)


def test_source_balance_is_not_row_balance_and_val_labels_are_unused():
    rows = [row('a', [G[0]]) for _ in range(100)] + [row('b', [G[1]])]
    rows += [dict(parent_id='p', source_id='val', original_fold=1, effective_fold=1, original_weight=1.)]
    b = train_frequency_baseline(rows, {'p': G}, alpha=0)['p']
    assert b['source_records'] == 2
    np.testing.assert_array_equal(b['probabilities'], [.5, .5, 0.])
    with pytest.raises(ValueError): b['probabilities'].flags.writeable = True
    np.testing.assert_array_equal(train_frequency_baseline(rows, {'p': G}, alpha=1)['p']['probabilities'], [.4, .4, .2])


def test_within_source_weights_weak_fractions_and_overflow_resistance():
    rows = [row('a', [G[0], G[1]], 1e308), row('a', [G[2]], 1e308)]
    np.testing.assert_array_equal(train_frequency_baseline(rows, {'p': G}, alpha=0)['p']['probabilities'], [.25, .25, .5])
    rows = [row('a', [G[0]], 3), row('a', [G[1]], 1)]
    np.testing.assert_array_equal(train_frequency_baseline(rows, {'p': G}, alpha=0)['p']['probabilities'], [.75, .25, 0.])


@pytest.mark.parametrize('bad', [row('a', [G[0]], fold=2), row('a', [G[0]], effective=1),
    row('a', [G[0]], weight=-1), row('a', [G[0]], weight=math.inf), row('a', [(4, 1, 1)])])
def test_baseline_never_reassigns_or_drops_incompatible_rows(bad):
    with pytest.raises(ValueError): train_frequency_baseline([bad], {'p': G}, alpha=0)


def test_zero_weight_and_excluded_rows_do_not_change_baseline():
    rows = [row('a', [G[0]]), row('b', [G[1]], weight=0), row('c', [G[2]], effective=-1)]
    np.testing.assert_array_equal(train_frequency_baseline(rows, {'p': G}, alpha=0)['p']['probabilities'], [1., 0., 0.])
    with pytest.raises(ValueError): train_frequency_baseline(rows[1:], {'p': G}, alpha=0)


def test_target_count_is_bounded_before_duplicate_collapse():
    targets = [G[0]] * 4100
    with pytest.raises(ValueError, match='Bounded nonempty'):
        summarize_probabilities(np.array([[1., 0., 0.]]), G, [targets])
    with pytest.raises(ValueError, match='Bounded nonempty'):
        train_frequency_baseline([row('a', targets)], {'p': G}, alpha=0)


def test_shared_strata_match_independent_subset_results():
    groups = ((1, 1, 1), (1, 2, 1), (2, 1, 1), (3, 1, 1))
    probabilities = np.random.default_rng(2).random((9, 4))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    targets = [[groups[i % 4], groups[(i + 1) % 4]] for i in range(9)]
    masks = {'all': np.ones(9, dtype=bool), 'even': np.arange(9) % 2 == 0,
             'same_even': np.arange(9) % 2 == 0, 'empty': np.zeros(9, dtype=bool)}
    result = summarize_strata(probabilities, groups, targets, masks)
    for name, mask in masks.items():
        assert result[name] == summarize_probabilities(probabilities[mask], groups,
            [targets[i] for i in np.flatnonzero(mask)])
    result['even']['joint']['top_k']['1']['hits'] = -1
    assert result['same_even']['joint']['top_k']['1']['hits'] >= 0


def test_rank_work_shared_and_constant_prior_sorted_once(monkeypatch):
    original = np.argsort
    calls = []
    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(np, 'argsort', counted)
    masks = {'all': np.ones(8, dtype=bool), 'duplicate': np.ones(8, dtype=bool),
             'even': np.arange(8) % 2 == 0}
    targets = [[G[i % 3]] for i in range(8)]
    constant = np.broadcast_to(np.array([.5, .3, .2]), (8, 3))
    summarize_strata(constant, G, targets, masks)
    assert len(calls) == 2
    calls.clear()
    summarize_strata(constant.copy(), G, targets, masks)
    assert len(calls) == 16


def test_strata_are_exact_masks_and_cannot_hide_invalid_targets():
    values = np.array([[1., 0., 0.]])
    with pytest.raises(ValueError, match='boolean'):
        summarize_strata(values, G, [[G[0]]], {'x': np.array([1.])})
    with pytest.raises(ValueError, match='represented'):
        summarize_strata(values, G, [[(4, 1, 1)]], {'empty': np.array([False])})
