"""A model's required background cannot silently become the raw signal."""
import numpy as np
import pytest

from gpx_recipe.preparation import structural_attention_weights as weights
from gpx_recipe.preparation import structural_paired_ranker as paired
from gpx_recipe.preparation import structural_ranker as legacy
from gpx_recipe.preparation.structural_features import (
    independent_curve_features, three_curve_features,
)


def ranker(kind):
    cls = legacy.Ranker if kind == 'legacy' else paired.Ranker
    result = object.__new__(cls)
    result.metadata = dict(parent_sha256='a'*64, instrument_sha256='b'*64,
        background_required=True, reference_kind=weights.FIXED_REFERENCE_KIND
        if kind == 'measured' else 'calculated_parent')
    result.edges = np.linspace(1., 5., 65)
    result._rank_features = lambda prepared: prepared
    return result


def inputs(kind):
    q = np.linspace(1., 5., 129)
    reference_q = np.linspace(1., 5., 193) if kind == 'measured' else q
    before = 8.+np.sin(reference_q)
    after = 11.+np.cos(q)
    reference = dict(q=reference_q, intensity=before,
                     background=np.full_like(reference_q, 7.))
    if kind == 'measured':
        reference.update(kind='measured_before_transition', parent_sha256='a'*64,
            instrument_sha256='b'*64, source_sha256='c'*64)
    return dict(q=q, intensity=after, background=np.full_like(q, 10.),
                reference=reference, parent_sha256='a'*64, instrument_sha256='b'*64)


@pytest.mark.parametrize('kind', ['legacy', 'calculated', 'measured'])
@pytest.mark.parametrize('missing', ['current', 'reference'])
def test_missing_background_rejected_before_projection_or_model(kind, missing, monkeypatch):
    model = ranker(kind); args = inputs(kind)
    if missing == 'current':
        args['background'] = None
    else:
        args['reference']['background'] = None
    def forbidden(*args, **kwargs):
        pytest.fail('Missing required background reached feature projection')
    monkeypatch.setattr(paired, 'three_curve_features', forbidden)
    monkeypatch.setattr(paired, 'independent_curve_features', forbidden)
    monkeypatch.setattr(legacy, 'pattern_features', forbidden)
    with pytest.raises(ValueError, match=missing+'-pattern background'):
        model.rank(**args)


@pytest.mark.parametrize('kind', ['calculated', 'measured'])
def test_each_endpoint_is_subtracted_once_and_numerics_are_unchanged(kind):
    model = ranker(kind); args = inputs(kind)
    before = args['reference']; expected = (independent_curve_features(
        args['q'], args['intensity']-args['background'], before['q'],
        before['intensity']-before['background'], model.edges)
        if kind == 'measured' else three_curve_features(args['q'],
        args['intensity']-args['background'], before['intensity']-before['background'], model.edges))
    actual = model.rank(**args)
    for key in ('features', 'coverage', 'q_edges'):
        np.testing.assert_array_equal(actual[key], expected[key])


@pytest.mark.parametrize('kind', ['calculated', 'measured'])
def test_explicit_zero_background_remains_valid(kind):
    model = ranker(kind); args = inputs(kind)
    args['background'][:] = 0.
    args['reference']['background'][:] = 0.
    actual = model.rank(**args)
    assert actual['features'].shape == (3, 64)
    assert np.isfinite(actual['features']).all()
