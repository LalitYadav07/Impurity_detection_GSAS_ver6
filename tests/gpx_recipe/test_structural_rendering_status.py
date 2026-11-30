"""Rendering diagnostics never imply a new forward or total-call claim."""
from copy import deepcopy

import pytest

from gpx_recipe.preparation.structural_rendering_status import summarize, validate


def fixture():
    return dict(examples=10,independent_native_checks=3,regenerated_examples=0,
        original_profile_fallback=False,
        renderer=dict(method='batched native scalars and original native TOF kernels',
            requests=10,rendered=10,native_anchor_checks=1,native_fallback_calls=0,
            kernel_hits=900,kernel_misses=100,bypasses={},native_batch_fallbacks={},
            native_peak_batch=dict(previous_plane_hits=8,previous_plane_misses=1,native_reflections=100)),
        timing=dict(child_rendering_seconds=dict(forward_curves=2.,independent_native_checks=.3,
            native_regeneration=0.,geometry_labels=.1)))


def test_cached_counts_remain_separate_and_json_bounded():
    detail=fixture();result=summarize(detail)
    assert result==validate(result)
    assert result['counts']['cached_plane_hits']==8
    assert result['counts']['kernel_lookup_hits']==900
    assert result['counts']['native_anchor_checks']==1
    assert result['counts']['independent_native_checks']==3
    assert 'total_native_calls' not in result
    assert result['seconds']['forward_including_anchor_seconds']==2.
    result['counts']['native_anchor_checks']=8
    assert detail['renderer']['native_anchor_checks']==1


def test_original_native_keeps_unknown_engine_counts():
    result=summarize(dict(examples=4,renderer=dict(method='original native profile'),
        independent_native_anchor_checks=0,regenerated_examples=0,original_profile_fallback=False))
    assert result['method']=='original_native'
    assert result['counts']['native_anchor_checks'] is None
    assert result['counts']['cached_plane_hits'] is None
    assert result['counts']['independent_native_checks']==0
    assert result['anchor_agreement'] is None


@pytest.mark.parametrize('agreement',[True,False])
def test_anchor_agreement_kept_separate_from_later_fallback_count(agreement):
    detail=fixture();detail['renderer']['anchor_comparison']={'array_identical':agreement}
    result=summarize(detail)
    assert result['anchor_agreement'] is agreement
    assert result['counts']['native_fallback_calls']==0


def test_fallback_and_regenerated_are_not_merged():
    detail=fixture();detail.update(regenerated_examples=3,original_profile_fallback=True)
    detail['renderer'].update(requests=4,rendered=3,native_fallback_calls=1,
        bypasses={'Unreviewed profile':1},native_batch_fallbacks={'Native batch cap':1})
    result=summarize(detail)
    assert result['switched_to_original']
    assert result['counts']['native_fallback_calls']==1
    assert result['counts']['regenerated_patterns']==3
    assert result['counts']['independent_native_checks']==3
    assert result['reasons']==[dict(kind='native',reason='Unreviewed profile',count=1),
                              dict(kind='kernel_batch',reason='Native batch cap',count=1)]


@pytest.mark.parametrize('change',[
    lambda d:d.update(examples=True),lambda d:d.update(examples=-1),
    lambda d:d['renderer'].update(native_fallback_calls=-1),
    lambda d:d['renderer'].update(native_anchor_checks=True),
    lambda d:d['renderer'].update(requests=11),
    lambda d:d['renderer'].update(rendered=11),
    lambda d:d['renderer'].update(native_peak_batch='bad'),
    lambda d:d['renderer'].update(anchor_comparison=[]),
    lambda d:d['renderer'].update(anchor_comparison={'array_identical':1}),
    lambda d:d['timing']['child_rendering_seconds'].update(forward_curves=float('inf')),
    lambda d:d['timing']['child_rendering_seconds'].update(forward_curves=10**1000),
    lambda d:d['renderer'].update(bypasses={'bad':.5}),
])
def test_malformed_diagnostics_are_unavailable(change):
    detail=fixture();change(detail)
    assert summarize(detail) is None


def test_legacy_missing_and_unknown_methods_are_unavailable():
    assert summarize({}) is None
    assert summarize(dict(examples=1,renderer={'method':'unknown'})) is None
    assert validate(None) is None


def test_timing_layouts_are_both_supported():
    detail=fixture();detail['rendering_timing_seconds']=detail.pop('timing')['child_rendering_seconds']
    assert summarize(detail)['seconds']['independent_native_checks_seconds']==.3


def test_worker_receipt_propagates_summary_without_native_work(monkeypatch,tmp_path):
    from gpx_recipe.preparation import structural_jobs as jobs,structural_examples
    detail=fixture();detail.update(candidate={'id':'sample'},trajectory_slice=[0,1],
        mode_dimensions=2,cell_dimensions=1,examples_sha256='a'*64,seconds=.5)
    request=dict(destination=str(tmp_path),settings=dict(candidate={},mode_radius=.1,cell_radius=.1,
        seed=1,trajectories=1,steps=4,trajectory_slice=[0,1]))
    monkeypatch.setattr(jobs,'validate_examples',lambda r:r)
    monkeypatch.setattr(structural_examples,'generate',lambda *a,**k:detail)
    monkeypatch.setattr(jobs,'publish_result',lambda kind,request,receipt,names:receipt)
    result=jobs.execute_examples(request)
    assert result['rendering_status']==summarize(detail)
    assert result['seconds']>=0


def test_unhashable_or_excessive_diagnostics_are_unavailable():
    detail=fixture();detail['renderer']['method']=[]
    assert summarize(detail) is None
    status=summarize(fixture());status['method']=[]
    assert validate(status) is None
    detail=fixture();detail['renderer']['bypasses']={str(i):1 for i in range(17)}
    assert summarize(detail) is None
    detail=fixture();detail['renderer']['bypasses']={'x'*2049:1}
    assert summarize(detail) is None


def pnc_fixture():
    return dict(examples=32,independent_native_checks=2,regenerated_examples=0,
        original_profile_fallback=False,rendering_timing_seconds=dict(forward_curves=.3),
        renderer=dict(method='native PNC factors plus original float32 CW window sums',
            requests=32,captures=1,hits=31,full_native_calls=1,structure_factor_only_calls=31,
            raw_window_sum_calls=32,cached_peak_fortran_calls=0,cache_entries=1,evictions=0,
            single_bin_noop_wrapper_calls=2,minimum_cell_repeats=32,bypasses={}))


def test_pnc_v2_counts_do_not_relabel_anchor_as_fallback_or_fortran():
    value=summarize(pnc_fixture());assert value==validate(value)
    assert value['schema']=='radar-structural-rendering-status/v2'
    c=value['counts'];assert c['full_native_profile_calls']==1 and c['native_capture_attempts']==1
    assert c['native_fallback_calls']is None and c['native_anchor_checks']is None
    assert c['raw_window_sum_calls']==32 and c['cached_peak_fortran_calls']==0
    assert c['minimum_cell_repeats']==32 and c['cached_state_hits']==31


@pytest.mark.parametrize('key,value',[
    ('cached_peak_fortran_calls',1),('minimum_cell_repeats',2),
    ('cached_state_hits',32),('cache_entries',3),('cache_evictions',2),
    ('raw_window_sum_calls',True),('full_native_profile_calls',-1)])
def test_pnc_malformed_counts_fail_without_invented_values(key,value):
    detail=pnc_fixture();detail['renderer'][key if key not in ('cached_state_hits','cache_evictions','full_native_profile_calls')
        else dict(cached_state_hits='hits',cache_evictions='evictions',full_native_profile_calls='full_native_calls')[key]]=value
    assert summarize(detail)is None


def test_v2_is_not_silently_accepted_as_old_v1():
    value=summarize(pnc_fixture());value['schema']='radar-structural-rendering-status/v1'
    assert validate(value)is None
