"""Small descriptive rendering receipts; never numerical reuse authority."""
import math

SCHEMA = 'radar-structural-rendering-status/v1'
PNC_SCHEMA = 'radar-structural-rendering-status/v2'
COUNT_KEYS = (
    'renderer_requests', 'batched_curve_attempts', 'native_anchor_checks',
    'native_fallback_calls', 'independent_native_checks', 'regenerated_patterns',
    'kernel_lookup_hits', 'kernel_lookup_misses', 'cached_plane_hits',
    'cached_plane_misses', 'compiled_native_kernels', 'parent_native_calls',
)
TIME_KEYS = (
    'forward_including_anchor_seconds', 'independent_native_checks_seconds',
    'regeneration_seconds', 'geometry_label_seconds',
)
PNC_COUNT_KEYS = COUNT_KEYS + (
    'native_capture_attempts', 'cached_state_hits', 'full_native_profile_calls',
    'direct_structure_factor_calls', 'raw_window_sum_calls', 'cached_peak_fortran_calls',
    'cache_entries', 'cache_evictions', 'single_bin_noop_wrapper_calls', 'minimum_cell_repeats',
)


def _count(value):
    return value is None or type(value) is int and 0 <= value <= 10**12


def _seconds(value):
    return value is None or (type(value) in (int, float)
                             and 0 <= value <= 10**12 and math.isfinite(value))


def validate(value):
    """Return a bounded JSON copy, or None for missing/legacy/malformed data."""
    schema=value.get('schema') if isinstance(value,dict) else None
    if not isinstance(schema,str) or schema not in (SCHEMA,PNC_SCHEMA):return None
    keys=PNC_COUNT_KEYS if schema==PNC_SCHEMA else COUNT_KEYS
    methods={'native_pnc_raw'} if schema==PNC_SCHEMA else {'original_native','native_tof_batch'}
    if (not isinstance(value, dict)
            or set(value) != {'schema', 'method', 'patterns', 'switched_to_original', 'anchor_agreement',
                              'counts', 'seconds', 'reasons'}
            or not isinstance(value['method'],str)
            or value['method'] not in methods
            or type(value['patterns']) is not int or not 1 <= value['patterns'] <= 10**6
            or type(value['switched_to_original']) is not bool
            or (value['anchor_agreement'] is not None and type(value['anchor_agreement']) is not bool)
            or not isinstance(value['counts'], dict) or set(value['counts']) != set(keys)
            or any(not _count(v) for v in value['counts'].values())
            or not isinstance(value['seconds'], dict) or set(value['seconds']) != set(TIME_KEYS)
            or any(not _seconds(v) for v in value['seconds'].values())
            or not isinstance(value['reasons'], list) or len(value['reasons']) > 16):
        return None
    reasons=[]
    for row in value['reasons']:
        if (not isinstance(row, dict) or set(row) != {'kind', 'reason', 'count'}
                or not isinstance(row['kind'],str) or row['kind'] not in {'native', 'kernel_batch'}
                or not isinstance(row['reason'], str) or not 1 <= len(row['reason']) <= 180
                or not row['reason'].isprintable() or row['reason'] != row['reason'].strip()
                or type(row['count']) is not int or not 1 <= row['count'] <= 10**12):
            return None
        reasons.append(dict(row))
    counts=dict(value['counts']);requests=counts['renderer_requests']
    if requests is not None:
        if requests > value['patterns']:
            return None
        for key in ('batched_curve_attempts', 'native_anchor_checks', 'native_fallback_calls'):
            if counts[key] is not None and counts[key] > requests:
                return None
    if counts['regenerated_patterns'] is not None and counts['regenerated_patterns'] > value['patterns']:
        return None
    if schema==PNC_SCHEMA:
        if counts['minimum_cell_repeats']!=32 or counts['cached_peak_fortran_calls'] not in (None,0):return None
        for key in ('native_capture_attempts','cached_state_hits','full_native_profile_calls',
                    'direct_structure_factor_calls','raw_window_sum_calls'):
            if requests is not None and counts[key] is not None and counts[key]>requests:return None
        if counts['cache_entries'] is not None and counts['cache_entries']>2:return None
        captures,hits=counts['native_capture_attempts'],counts['cached_state_hits']
        if requests is not None and captures is not None and hits is not None and captures+hits>requests:return None
        if captures is not None and counts['cache_evictions'] is not None and counts['cache_evictions']>captures:return None
    return dict(schema=schema, method=value['method'], patterns=value['patterns'],
                switched_to_original=value['switched_to_original'], anchor_agreement=value['anchor_agreement'], counts=counts,
                seconds=dict(value['seconds']), reasons=reasons)


def summarize(detail):
    """Keep distinct counters from a completed examples/pairs manifest.

    In particular, no sum here purports to be the total native-profile count:
    engine fallbacks, native anchors, external checks and regeneration have
    different owners. Missing counters stay unknown, rather than becoming 0.
    """
    if not isinstance(detail, dict) or not isinstance(detail.get('renderer'), dict):
        return None
    renderer=detail['renderer'];method=renderer.get('method')
    methods={'original native profile':'original_native',
             'batched native scalars and original native TOF kernels':'native_tof_batch',
             'native PNC factors plus original float32 CW window sums':'native_pnc_raw'}
    if not isinstance(method,str) or method not in methods:
        return None
    anchor=renderer.get('anchor_comparison')
    if anchor is not None and not isinstance(anchor,dict):return None
    agreement=anchor.get('array_identical') if anchor is not None else None
    if agreement is not None and type(agreement) is not bool:return None
    pnc=methods[method]=='native_pnc_raw'
    counts={key:None for key in (PNC_COUNT_KEYS if pnc else COUNT_KEYS)}
    for dest, source in [('renderer_requests','requests'),('batched_curve_attempts','rendered'),
                         ('native_anchor_checks','native_anchor_checks'),
                         ('native_fallback_calls','native_fallback_calls'),
                         ('kernel_lookup_hits','kernel_hits'),('kernel_lookup_misses','kernel_misses')]:
        counts[dest]=renderer.get(source)
    if pnc:
        for dest,source in (
            ('native_capture_attempts','captures'),('cached_state_hits','hits'),
            ('full_native_profile_calls','full_native_calls'),
            ('direct_structure_factor_calls','structure_factor_only_calls'),
            ('raw_window_sum_calls','raw_window_sum_calls'),
            ('cached_peak_fortran_calls','cached_peak_fortran_calls'),
            ('cache_entries','cache_entries'),('cache_evictions','evictions'),
            ('single_bin_noop_wrapper_calls','single_bin_noop_wrapper_calls'),
            ('minimum_cell_repeats','minimum_cell_repeats')):
            counts[dest]=renderer.get(source)
    counts['independent_native_checks']=detail.get('independent_native_checks',
        detail.get('independent_native_anchor_checks'))
    counts['regenerated_patterns']=detail.get('regenerated_examples')
    counts['parent_native_calls']=detail.get('parent_native_calls')
    batch=renderer.get('native_peak_batch')
    if batch is not None:
        if not isinstance(batch,dict):return None
        for dest,source in [('cached_plane_hits','previous_plane_hits'),
                            ('cached_plane_misses','previous_plane_misses'),
                            ('compiled_native_kernels','native_reflections')]:
            counts[dest]=batch.get(source)
    times=detail.get('rendering_timing_seconds')
    if times is None:
        timing=detail.get('timing',{})
        if not isinstance(timing,dict):return None
        times=timing.get('child_rendering_seconds',{})
    if not isinstance(times,dict):return None
    seconds={dest:times.get(source) for dest,source in (
        ('forward_including_anchor_seconds','forward_curves'),
        ('independent_native_checks_seconds','independent_native_checks'),
        ('regeneration_seconds','native_regeneration'),('geometry_label_seconds','geometry_labels'))}
    reasons=[]
    for kind,key in [('native','bypasses'),('kernel_batch','native_batch_fallbacks')]:
        values=renderer.get(key,{})
        if not isinstance(values,dict) or len(values)>16:return None
        for reason,count in sorted(values.items(),key=lambda item:str(item[0])):
            if type(count)is not int or not 0 <= count <= 10**12 or not isinstance(reason,str) or len(reason)>2048:return None
            if not count:continue
            reason=' '.join(reason.split())
            if len(reason)>180:reason=reason[:179]+'…'
            if not reason:return None
            reasons.append(dict(kind=kind,reason=reason,count=count))
    if len(reasons)>16:return None
    return validate(dict(schema=PNC_SCHEMA if pnc else SCHEMA,method=methods[method],patterns=detail.get('examples'),
                         switched_to_original=detail.get('original_profile_fallback',False),
                         anchor_agreement=agreement,
                         counts=counts,seconds=seconds,reasons=reasons))
