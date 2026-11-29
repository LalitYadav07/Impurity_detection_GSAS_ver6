import numpy as np
import pytest
from benchmarks.structural_campaign.paired_family_comparison import compare


def test_identical_predictions_have_exact_zero_difference():
    a=np.array([True,False,True,False])
    x=compare(['a','a','b','b'],a,a,draws=100)
    assert x['accuracy_difference']==0
    assert x['percentile_95_interval']==[0,0]
    assert x['tied_lineages']==2


def test_correlated_rows_resample_as_whole_lineages():
    # Any row-independent resampling would shrink this interval incorrectly.
    a=np.zeros(100,dtype=bool)
    b=np.array([True]*50+[False]*50)
    x=compare(['a']*50+['b']*50,a,b,draws=1000)
    assert x['accuracy_difference']==.5
    assert x['percentile_95_interval']==[0,1]
    assert x['lineages']==2


def test_weighted_pooled_and_equal_lineage_statistics_are_distinct():
    x=compare(['a','a','b'],np.array([False,False,True]),
              np.array([True,True,False]),weights=[2,2,1],draws=100)
    assert x['accuracy_difference']==pytest.approx(.6)
    assert x['equal_lineage_difference']==0
    assert x['improved_lineages']==x['worsened_lineages']==1


def test_reproducible_paired_swapping_reverses_point_estimate():
    a=np.array([True,False,True]);b=~a;g=['a','b','c']
    x=compare(g,a,b,draws=100);y=compare(g,a,b,draws=100)
    assert x==y
    z=compare(g,b,a,draws=100)
    assert x['accuracy_difference']==-z['accuracy_difference']


def test_single_cluster_retains_points_but_cannot_estimate_an_interval(monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('No random resampling for one cluster')
    monkeypatch.setattr(np.random,'default_rng',forbidden)
    x=compare(['one','one'],np.array([False,False]),np.array([True,False]),draws=10000)
    assert x['accuracy_difference']==x['equal_lineage_difference']==.5
    assert x['percentile_95_interval']is None and x['equal_lineage_percentile_95_interval']is None
    assert x['compatible_with_zero']is None and x['interval_estimable']is False
    assert x['draws']==x['actual_resamples']==0 and x['requested_draws']==10000


def test_global_duplicate_input_linking_does_not_create_independence():
    from benchmarks.structural_campaign.saved_validation_comparison import compare_ranks
    x=compare_ranks(['a','a','b','b'],['x','bridge','bridge','y'],np.array([2,2,2,2]),np.array([1,1,2,2]),k=1)
    assert x['resampling_clusters']==1
    assert x['input_weighted_paired_comparison']['interval_estimable']is False
    assert x['input_weighted_paired_comparison']['percentile_95_interval']is None


def test_multiple_clusters_still_resample():
    x=compare(['a','b'],np.array([False,False]),np.array([True,False]),draws=100,seed=23)
    assert x['interval_estimable']is True
    assert x['actual_resamples']==x['draws']==x['requested_draws']==100
    assert x['percentile_95_interval']==[0.,1.]


@pytest.mark.parametrize('groups,a,b,weights',[
    ([],[],[],None),(['a'],[1],[0],None),([''],[True],[True],None),
    (['a'],[True],[False],[0]),(['a'],[True],[False],[float('nan')]),
    (['a','b'],[True],[False],None),
])
def test_reject_invalid_units_or_weights(groups,a,b,weights):
    with pytest.raises(ValueError):compare(groups,a,b,weights=weights,draws=100)
