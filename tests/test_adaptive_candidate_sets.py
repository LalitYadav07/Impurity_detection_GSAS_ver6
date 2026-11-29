import numpy as np
import pytest
from benchmarks.structural_campaign.adaptive_candidate_sets import summarize_mass_sets, summarize_mass_strata

G = ((1, 1, 1), (2, 1, 1), (3, 1, 1), (4, 1, 1))


def cell(report, mass=.9, level='joint'):
    return report[level]['mass_sets'][str(float(mass))]


def test_known_vectors_and_thresholds_use_achieved_mass():
    r = summarize_mass_sets(np.array([[.91, .04, .03, .02], [.8, .1, .06, .04]]), G,
                            [[G[1]], [G[0]]])
    a, b = cell(r), cell(r, .95)
    assert (a['denominator'], a['hits'], a['empirical_any_coverage']) == (2, 1, .5)
    assert a['minimal_size'] == dict(mean=1.5, median=1.5, p90=1.9, maximum=2)
    assert b['minimal_size']['mean'] == 2.5
    assert b['hits'] == 2
    assert a['tie_expanded_achieved_mass']['minimum'] >= .9
    assert b['tie_expanded_achieved_mass']['minimum'] >= .95
    assert not r['calibrated'] and not r['coverage_guarantee'] and not r['absence_proof']


def test_exact_boundary_ties_all_included():
    r = summarize_mass_sets(np.array([[.5, .25, .25, 0.]]), G, [[G[2]]], mass_levels=(.75, 1.))
    a = cell(r, .75)
    assert a['minimal_size']['maximum'] == 2
    assert a['tie_expanded_size']['maximum'] == 3
    assert a['minimal_hits'] == 0 and a['hits'] == 1
    assert a['minimal_achieved_mass']['mean'] == .75
    assert a['tie_expanded_achieved_mass']['mean'] == 1.
    assert cell(r, 1.)['tie_expanded_size']['maximum'] == 3  # Zero-mass tail is not required.


def test_sg_probability_is_summed_and_ties_expand_at_sg_boundary():
    keys = ((1, 1, 1), (1, 2, 1), (2, 1, 1), (3, 1, 1))
    r = summarize_mass_sets(np.array([[.45, .35, .1, .1]]), keys, [[keys[3]]])
    assert cell(r)['tie_expanded_size']['maximum'] == 4
    a = cell(r, level='space_group')
    assert r['space_group']['class_count'] == 3
    assert a['minimal_size']['maximum'] == 2 and a['tie_expanded_size']['maximum'] == 3
    assert a['hits'] == 1 and a['minimal_hits'] == 0


def test_weak_set_any_hit_is_not_all_label_retrieval():
    r = summarize_mass_sets(np.array([[.98, .01, .005, .005]]), G, [[G[0], G[3]]])
    assert cell(r)['hits'] == 1 and cell(r)['tie_expanded_size']['maximum'] == 1


def test_single_class_and_empty_rows():
    one = summarize_mass_sets(np.array([[1.]]), [G[0]], [[G[0]]])
    assert cell(one)['tie_expanded_size']['maximum'] == 1
    empty = summarize_mass_sets(np.empty((0, 4)), G, [])
    assert empty['rows'] == 0 and cell(empty)['empirical_any_coverage'] is None
    assert cell(empty)['tie_expanded_size']['mean'] is None
    assert cell(empty)['tie_expanded_achieved_mass']['minimum'] is None


@pytest.mark.parametrize('probs,groups,targets', [
    (np.array([[1., 0., 0., 0.]]), G, [[(5, 1, 1)]]),
    (np.array([[1., 0., 0., 0.]]), G, [[]]),
    (np.array([[.5, .5, .5, .5]]), G, [[G[0]]]),
    (np.array([[2., -1., 0., 0.]]), G, [[G[0]]]),
    (np.array([[np.nan, 0., 0., 0.]]), G, [[G[0]]]),
    (np.array([[np.inf, 0., 0., 0.]]), G, [[G[0]]]),
    (np.array([[1, 0, 0, 0]]), G, [[G[0]]]),
    (np.array([[1., 0., 0., 0.]]), tuple(reversed(G)), [[G[0]]]),
    (np.array([[1., 0., 0., 0.]]), (G[0], G[0], G[2], G[3]), [[G[0]]]),
])
def test_invalid_inputs_are_rejected(probs, groups, targets):
    with pytest.raises(ValueError):
        summarize_mass_sets(probs, groups, targets)


@pytest.mark.parametrize('masses', [(), (0.,), (-.1,), (1.01,), (np.nan,), (True,), (.95, .9), (.9, .9), tuple(np.linspace(.01, .99, 17))])
def test_invalid_thresholds_rejected(masses):
    with pytest.raises(ValueError):
        summarize_mass_sets(np.array([[1., 0., 0., 0.]]), G, [[G[0]]], mass_levels=masses)


def test_all_strata_share_one_row_ranking_and_reuse_thresholds(monkeypatch):
    original = np.argsort
    calls = []
    def counted(*a, **kw):
        calls.append(1)
        return original(*a, **kw)
    monkeypatch.setattr(np, 'argsort', counted)
    values = np.array([[.4, .3, .2, .1]] * 5)
    targets = [[G[j % 4]] for j in range(5)]
    masks = {'all': np.ones(5, dtype=bool), 'same': np.ones(5, dtype=bool), 'even': np.arange(5) % 2 == 0}
    summarize_mass_strata(values, G, targets, masks, mass_levels=(.5, .9, .95, 1.))
    assert len(calls) == 10
    calls.clear()
    summarize_mass_strata(np.broadcast_to(values[0], values.shape), G, targets, masks)
    assert len(calls) == 2


def test_strata_match_independent_rows_and_do_not_share_mutable_reports():
    values = np.random.default_rng(4).random((7, 4)); values /= values.sum(axis=1, keepdims=True)
    targets = [[G[j % 4]] for j in range(7)]
    masks = {'all': np.ones(7, dtype=bool), 'even': np.arange(7) % 2 == 0, 'same': np.arange(7) % 2 == 0, 'empty': np.zeros(7, dtype=bool)}
    reports = summarize_mass_strata(values, G, targets, masks)
    for name, mask in masks.items():
        assert reports[name] == summarize_mass_sets(values[mask], G, [targets[j] for j in np.flatnonzero(mask)])
    cell(reports['even'])['hits'] = -5
    assert cell(reports['same'])['hits'] >= 0


def test_empty_mask_cannot_hide_missing_target_or_accept_nonbool_mask():
    with pytest.raises(ValueError, match='represented'):
        summarize_mass_strata(np.array([[1., 0., 0., 0.]]), G, [[(5, 1, 1)]], {'empty': np.array([False])})
    with pytest.raises(ValueError, match='boolean'):
        summarize_mass_strata(np.array([[1., 0., 0., 0.]]), G, [[G[0]]], {'bad': np.array([0])})


def test_float32_normalization_tolerance_is_explicit_and_no_near_tie_merge():
    values = np.array([[.5, .25, np.nextafter(np.float32(.25), np.float32(0)), 0.]], dtype=np.float32)
    r = summarize_mass_sets(values, G, [[G[2]]], mass_levels=(.75,))
    assert cell(r, .75)['tie_expanded_size']['maximum'] == 2
    assert cell(r, .75)['hits'] == 0
