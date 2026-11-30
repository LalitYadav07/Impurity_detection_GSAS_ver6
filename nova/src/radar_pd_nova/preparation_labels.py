"""Bounded descriptive labels from the library's captured discovery scope.

These labels describe the declared model; they never authorize scientific
reuse or replace the native parent/site/operator checks.
"""
import json
import math

from gpx_recipe.preparation.library import confined
from gpx_recipe.symmetry.isodistort_forms import _method1_catalog_group


def queue_activity(state):
    """Distinguish an owned intent from an acknowledged Galaxy job."""
    counts=dict(accepted=0,reconciling=0,waiting=0)
    for job in (state or {}).get('jobs',[]):
        if job['phase']=='collected':continue
        handle=job.get('handle') or {}
        if handle.get('job'):counts['accepted']+=1
        elif handle.get('submission_started'):counts['reconciling']+=1
        else:counts['waiting']+=1
    return counts


def queue_activity_label(state, *, pending=0):
    counts=queue_activity(state);parts=[]
    if counts['accepted']:
        n=counts['accepted']
        parts.append(f"{n} accepted Galaxy {'job awaiting' if n==1 else 'jobs awaiting'} results")
    if counts['reconciling']:
        n=counts['reconciling']
        parts.append(f"{n} {'submission being' if n==1 else 'submissions being'} checked")
    if counts['waiting']:
        n=counts['waiting']
        parts.append(f"{n} {'batch waiting' if n==1 else 'batches waiting'} to submit")
    if parts:return ' · '.join(parts)+'.'
    if state and not state.get('paused',True) and pending:
        return ('Preparing the next batch and saving its recovery information; '
                'no Galaxy job has been submitted yet.')
    return 'No Galaxy jobs awaiting results.'


def training_progress(library,state):
    """Describe acknowledged queue state, never infer device execution."""
    result={};checkpoints={}
    for job in (state or {}).get('jobs',[]):
        for member in job['members']:
            key=member['entry']
            if library.row(key)['model']['kind']!='structural-training':continue
            lineage=(key,member.get('attempt'))
            if job['phase']=='collected':
                if job['outcomes'].get(key,{}).get('reason')=='training_checkpoint_available':
                    checkpoints[lineage]=job['reason']
                    result[key]=job['reason']
                continue
            if job['reason']:
                message=job['reason']
            else:
                handle=job.get('handle') or {};acknowledged=handle.get('job') or {}
                if not acknowledged:
                    message=('Recovering the existing training submission; no duplicate will be started.'
                        if handle.get('submission_started') else
                        'Preparing training inputs; no training job has been acknowledged yet.')
                elif acknowledged.get('status')=='running':
                    message='Training job running in Galaxy. The model appears after all epochs and held-out checks.'
                elif acknowledged.get('status')=='ok':
                    message='Training job finished; collecting and verifying its model or continuation checkpoint.'
                else:
                    message='Training job queued in Galaxy; waiting for its compute allocation.'
            # A continuation owns a new Galaxy job, not a new logical attempt.
            # Keep its last verified checkpoint visible without presenting it
            # as live epoch telemetry or carrying it into an explicit retry.
            previous=checkpoints.get(lineage)
            result[key]=(previous+' Current segment: '+message) if previous else message
    return result


def scope_labels(library):
    name=library.document['specification'].get('scope')
    if not name:return {}
    path=confined(library.root,name)
    if path.stat().st_size>4*1024*1024:raise ValueError('Preparation scope display exceeds its metadata budget')
    path=library.verify_assets([name])[name]
    document=json.loads(path.read_text())
    if not isinstance(document,dict) or document.get('schema')!='radar-preparation-declared-scope/v1':return {}
    labels={}
    searches=document.get('searches',[])
    if not isinstance(searches,list):return {}
    for search in searches:
        if not isinstance(search,dict):continue
        selected=search.get('selected_candidates',[]);vector=search.get('k');coverage=search.get('coverage')
        if (search.get('kind') not in {'structural','magnetic'} or not isinstance(selected,list)
                or any(not isinstance(v,str) for v in selected) or not isinstance(vector,list)
                or len(vector)!=3 or any(not isinstance(v,str) for v in vector)
                or not isinstance(coverage,dict) or not isinstance(coverage.get('candidates'),list)):continue
        selected=set(selected)
        for row in coverage['candidates']:
            if not isinstance(row,dict) or not isinstance(row.get('id'),str) or row['id'] not in selected:continue
            key=(search.get('kind'),row['id'])
            item=dict(k=vector,label=str(row.get('label',''))[:2000])
            values=labels.setdefault(key,[])
            if item not in values:values.append(item)
    return labels


def _entry_detail(library,entry,kinds):
    if entry.get('state') != 'prepared' or entry['model']['kind'] not in kinds:
        return None
    names = [row['path'] for row in entry.get('files', [])
             if row['path'].endswith('/entry.json')]
    if not names:
        return None
    if len(names) != 1:
        raise ValueError('Prepared model has ambiguous entry metadata')
    path = confined(library.root, names[0])
    if path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError('Prepared entry metadata exceeds its display budget')
    path = library.verify_assets(names)[names[0]]
    document = json.loads(path.read_text())
    model = entry['model']
    if (not isinstance(document, dict)
            or document.get('schema') != 'radar-experiment-preparation-entry/v1'
            or document.get('kind') != model['kind']
            or document.get('settings') != model.get('settings')
            or document.get('grid') != model.get('grid')):
        raise ValueError('Prepared entry metadata differs from this model')
    detail = document.get('detail')
    return detail if isinstance(detail,dict) else None


def _native_dimensions_from_detail(detail):
    if detail is None:return None
    counts = tuple(detail.get(k) for k in ('mode_dimensions', 'cell_dimensions'))
    if any(type(value) is not int or value < 0 for value in counts):
        return None
    return counts


def native_dimensions(library, entry):
    """Checked completed-entry counts; not authority for numerical reuse."""
    return _native_dimensions_from_detail(
        _entry_detail(library,entry,{'structural','structural-examples'}))


def rendering_description(library,entry):
    """Describe recorded rendering work, without estimating total calls."""
    if entry.get('state')!='prepared' or entry['model']['kind']!='structural-examples':return None
    return _rendering_from_detail(_entry_detail(library,entry,{'structural-examples'}))


def native_entry_details(library,entry):
    """Read one verified display snapshot, shared only within this call.

    There is no cache across entries or refreshes. The existing standalone
    helpers remain available for callers that need only one description.
    """
    detail=_entry_detail(library,entry,{'structural','structural-examples'})
    rendering=(_rendering_from_detail(detail)
        if entry.get('state')=='prepared' and entry['model']['kind']=='structural-examples'
        else None)
    return dict(dimensions=_native_dimensions_from_detail(detail),rendering=rendering)


def _rendering_from_detail(detail):
    from gpx_recipe.preparation.structural_rendering_status import validate
    status=validate(detail.get('rendering_status')) if detail is not None else None
    if status is None:
        if detail is not None and 'rendering_status' in detail:
            return dict(summary='Rendering details unavailable',details=['The saved rendering report could not be read; no counts were inferred.'])
        return dict(summary='Rendering details unavailable',details=['This saved block did not record compatible rendering details.'])
    pnc=status['method']=='native_pnc_raw'
    mode=('PNC native window reuse' if pnc else
        'Original native rendering' if status['method']=='original_native' else 'Native kernel batching')
    if (status['switched_to_original'] or status['anchor_agreement'] is False
            or (status['counts']['native_fallback_calls'] or 0)>0
            or pnc and status['reasons']):mode+=' · native fallback used'
    lines=[];counts=status['counts']
    if status['anchor_agreement'] is not None:
        lines.append('Native anchor agreement: '+('matched' if status['anchor_agreement'] else 'did not match'))
    for key,label in [('batched_curve_attempts','Batched curve attempts'),
                      ('native_anchor_checks','Native anchor checks'),
                      ('native_fallback_calls','Native fallbacks'),
                      ('independent_native_checks','Independent native checks'),
                      ('regenerated_patterns','Regenerated patterns'),
                      ('kernel_lookup_hits','Reused kernel lookups'),
                      ('kernel_lookup_misses','Kernel lookup misses'),
                      ('cached_plane_hits','Reused kernel planes'),
                      ('cached_plane_misses','Kernel plane misses'),
                      ('compiled_native_kernels','Native kernel evaluations in completed batches'),
                      ('parent_native_calls','Parent native calculations')]:
        if counts[key] is not None:lines.append(f'{label}: {counts[key]:,}')
    if pnc:
        for key,label in (
            ('native_capture_attempts','Native window captures'),('cached_state_hits','States using saved windows'),
            ('full_native_profile_calls','Original native profiles, including anchors'),
            ('direct_structure_factor_calls','Structure-factor updates'),('raw_window_sum_calls','Raw window sums'),
            ('cached_peak_fortran_calls','Peak-kernel calls during saved-window sums'),
            ('cache_entries','Retained exact cells'),('cache_evictions','Released exact-cell entries'),
            ('single_bin_noop_wrapper_calls','Native single-bin no-op returns')):
            if counts[key] is not None:lines.append(f'{label}: {counts[key]:,}')
        lines.append(f"Automatic reuse requires at least {counts['minimum_cell_repeats']:,} patterns at the same exact cell; other states use original native rendering.")
    for key,label in [('forward_including_anchor_seconds','Forward rendering, including anchors'),
                      ('independent_native_checks_seconds','Independent checks'),
                      ('regeneration_seconds','Regeneration')]:
        if status['seconds'][key] is not None:lines.append(f"{label}: {status['seconds'][key]:.2f} s")
    for row in status['reasons']:
        label='Native fallback' if row['kind']=='native' else 'Kernel batching fallback'
        lines.append(f"{label}: {row['reason']} ({row['count']:,})")
    lines.append('These are separate rendering counters, not a total native-call count or a speedup measurement.')
    return dict(summary=f"{mode} · {status['patterns']:,} patterns",details=lines)


def training_description(library,entry):
    detail=_entry_detail(library,entry,{'structural-training','structural-ranking-model'})
    if detail is None or 'dataset' not in detail:return None
    from gpx_recipe.preparation.structural_training_counts import validate,partition_names
    counts=validate(detail['dataset']);parts=counts['partitions']
    names=partition_names(counts)
    split=' / '.join(f"{parts[name]['clean_pairs']:,}" for name in names)
    text=(f"{counts['unique_clean_pairs']:,} unique clean pairs · "
        f"{' / '.join(names)}: {split} · "
        f"{counts['unique_simulated_only_rows']:,} additional simulated rows · "
        f"{counts['trajectory_groups']:,} separate trajectory groups")
    if 'family_coverage' in counts:
        coverage=counts['family_coverage'];training=coverage['partitions']['train']
        group=min(coverage['classes'],key=lambda c:(training[str(c)]['clean_pairs'],
            training[str(c)]['clean_trajectory_groups'],c))
        cell=training[str(group)];pairs=cell['clean_pairs'];trajectories=cell['clean_trajectory_groups']
        text+=(f" · {len(coverage['classes'])} symmetry families; least-covered SG {group}: "
            f"{pairs:,} clean training {'pair' if pairs==1 else 'pairs'} across "
            f"{trajectories:,} {'trajectory' if trajectories==1 else 'trajectories'}")
    if entry['model']['kind']=='structural-ranking-model':
        candidates=detail.get('candidate_count');families=detail.get('mode_families')
        if type(candidates) is int and candidates>0:
            text+=f" · {candidates} original constructions retained"
        if type(families) is int and families>0:
            text+=f" · {families} irrep/k mode families"
    return text


def training_validation(library, entry):
    """Keep clean and perturbed held-out results separate in the library UI.

    These are stored simulation diagnostics, not experimental accuracy or
    authority to remove native candidates. No numerical weights are loaded.
    """
    detail = _entry_detail(library, entry, {'structural-training','structural-ranking-model'})
    if detail is None:
        return []
    test = detail.get('test', {})
    if not isinstance(test, dict):
        raise ValueError('Training validation requires typed held-out diagnostics')
    observed = test.get('observation_metrics')
    if observed is None:
        return []
    if not isinstance(observed, dict) or not isinstance(observed.get('partitions'), dict):
        raise ValueError('Training validation needs separate clean and simulated-observation results')
    result = []
    for key, title in [('clean_native', 'Clean native simulations'),
                       ('simulated_observation', 'Simulated observation variants')]:
        row = observed['partitions'].get(key)
        if row is None:
            continue
        if not isinstance(row, dict):
            raise ValueError('Invalid held-out simulation diagnostics')
        count, recall = row.get('rows'), row.get('top5')
        if type(count) is not int or count < 0:
            raise ValueError('Held-out simulation counts need nonnegative integers')
        if count == 0 and recall is None:
            continue
        if (type(recall) not in (int, float) or not math.isfinite(recall)
                or not 0 <= recall <= 1):
            raise ValueError('Held-out simulation counts and recall need finite bounded values')
        if count:
            from .preparation_ranking_summary import metadata as ranking_metadata
            context=ranking_metadata(row,classes=detail.get('classes'),dataset=detail.get('dataset'))
            balanced=[]
            for field,label in [('macro_top5','Class-balanced compatible hit'),('worst_class_top5','Lowest class compatible hit')]:
                if field not in row:continue
                value=row[field]
                if (type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=1):
                    raise ValueError('Per-class simulation recall needs finite bounded values')
                balanced.append(f'{label}: {value:.1%}')
            if 'label_retention' in row:
                from gpx_recipe.preparation.structural_label_retention import validate
                retention=row['label_retention']
                if not isinstance(retention,dict) or 'top5' not in retention:
                    raise ValueError('Complete compatible-label retention diagnostics required')
                retained=validate(retention['top5'],rows=count)
                if retained['requested_top_k']!=5 or not math.isclose(
                        retained['any_compatible_hit_rate'],recall,rel_tol=0.,abs_tol=1e-12):
                    raise ValueError('Compatible-label retention needs the same top-five counts and depth')
                balanced=[f"Each compatible label: {retained['macro_label_retention']:.1%} average",
                    f"Lowest label: {retained['worst_class_label_retention']:.1%}",
                    f"All labels retained: {retained['all_compatible_retention']:.1%} of patterns"]
            first=row.get('top1')
            if first is not None and (type(first)not in (int,float) or not math.isfinite(first) or not 0<=first<=recall):
                raise ValueError('Recorded top-one recall is invalid')
            value=f'Top-5 {recall:.1%}' if first is None else f'Top-1 {first:.1%} · Top-5 {recall:.1%}'
            balanced.append(context['text'])
            if context['note']:balanced.append(context['note'])
            result.append(dict(title=title,value=value,
                count=f'{count:,} held-out patterns',detail=' · '.join(balanced)))
    return result


def entry_label(model, labels, *, dimensions=None):
    settings=model.get('settings',{});candidate=settings.get('candidate',{})
    identifier=candidate.get('id','');kind=model['kind']
    if kind in {'structural-training','structural-ranking-model'}:
        return dict(model='Imported structural family ranking model' if kind=='structural-ranking-model' else 'Structural family ranking model',
            k='All selected k families',candidate='',
            coordinates=('Read-only trained data; native compatibility is checked for each scan' if kind=='structural-ranking-model'
                else f"Trains after {len(settings['dependencies'])} native example blocks"),basis='',origin='')
    structural=kind in {'structural','structural-examples'}
    label=candidate.get('magnetic_space_group') or candidate.get('irrep') or identifier or 'Parent and profile'
    vector=settings.get('k',[])
    choices=labels.get(('structural' if structural else kind,identifier),[])
    if vector:choices=[row for row in choices if row['k']==vector]
    if len(choices)==1:
        if not vector:vector=choices[0]['k']
        if structural:
            group=_method1_catalog_group(choices[0]['label'])
            if group:label=group['catalog_child_space_group_symbol']+' · '+label
    coordinates = ''
    if structural:
        modes = candidate.get('modes')
        if dimensions is not None:
            coordinates = f'{dimensions[0]} native displacement coordinates · {dimensions[1]} lattice coordinates'
        elif isinstance(modes, list) and modes:
            coordinates = f'{len(modes)} displacement modes in discovery; native count pending'
        else:
            coordinates = 'Native coordinate count unavailable'
        if kind=='structural-examples':
            first,last=settings['trajectory_slice']
            label+=' · training patterns'
            coordinates=f"Trajectories {first+1}–{last} of {settings['trajectories']} · "+coordinates
    return dict(model=label,k=', '.join(vector),candidate=identifier,
        coordinates=coordinates,
        basis=str(candidate.get('transformation_matrix',[])),origin=str(candidate.get('origin_shift',[])))
