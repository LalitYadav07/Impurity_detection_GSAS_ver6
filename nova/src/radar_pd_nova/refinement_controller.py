"""Application integration for reviewed GPX recipes and incremental scan queues."""
from __future__ import annotations

import asyncio
import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from types import SimpleNamespace
import uuid

from gpx_recipe.contracts import stage_table, plan_hash
from gpx_recipe.usage import usage_labels
from .refinement_plots import empty_figure, fit_figure, trend_figure, electrical_exposure, refinement_axis_options, refinement_parameter_label
from .refinement_runtime import configured_runtime, verify_result_files
from .refinement_sources import RefinementScope, CheckpointSelectionRequired, digest, source_from_record, refinement_source_title
from .refinement_workspace import RefinementWorkspace
from .refinement_messages import convergence_notice, refinement_review_status, retain_review_evidence, galaxy_refinement_activity, review_notices, final_stage_criterion, refinement_empty_message
from .results import experiment_axis_options
from .guided_refinement_controller import GuidedRefinementMixin
from .refinement_parameters import execution_parameters, parameter_table
from .recipe_presentation import explicit_edit_lines, failure_policy_notice


REFINEMENT_PROGRESS_SECONDS = 1.0
# Bound both entry count and serialized metadata size. Raw pattern arrays
# remain in the separate, smaller full-view cache used for individual fits.
REFINEMENT_TREND_CACHE_ENTRIES = 512
REFINEMENT_TREND_CACHE_BYTES = 32 * 1024 * 1024


def _refinement_view_reference(job,name):
    root=Path(job['result']['directory']).resolve();path=(root/name).resolve()
    expected=job['result']['files'].get(name)
    if not expected or not path.is_relative_to(root):raise ValueError('This view is not in the verified refinement receipt')
    stat=path.stat()
    return path,expected,(str(path),stat.st_mtime_ns,stat.st_size,expected)


def refinement_transport_label(runtime_kind):
    return 'Local scientific worker' if runtime_kind == 'local' else 'Galaxy scientific jobs'


def refinement_activity_label(job, runtime_kind):
    """A local dispatch claim is not evidence that a Galaxy worker is running."""
    status = job['status']
    if runtime_kind == 'galaxy':
        if status == 'running':
            phase=job.get('transport_phase')
            if phase=='saving_dispatch':return 'Saving dispatch checkpoint'
            if phase=='saving_acknowledgement':return 'Saving submitted job recovery state'
            return galaxy_refinement_activity(job['remote_action']) if job.get('remote_action') else 'Preparing submission'
        if status == 'recovering':
            return 'Recovering Galaxy job' if job.get('remote_action') else 'Checking prior submission'
    return status.replace('_', ' ').capitalize()


def recipe_preparation_text(progress, *, elapsed_delta=0.):
    labels={'starting':'Preparing recipe', 'inspect':'Preparing source and inspecting native model',
        'planning':'Planning recipe with Luna', 'guided':'Building the reviewed guided recipe',
        'baseline':'Building the baseline recipe', 'saved':'Checking saved recipe applicability',
        'preflight':'Checking recipe with native worker'}
    phase=labels.get(progress.get('phase'),'Preparing recipe')
    status=progress.get('status')
    def duration(value):
        seconds=max(0,int(value));minutes,seconds=divmod(seconds,60)
        return f'{minutes}:{seconds:02d}'
    elapsed=duration(progress.get('elapsed_seconds',0.)+elapsed_delta)
    if status=='ready':return f'Preparation complete · {elapsed} elapsed'
    if status=='needs_input':return f'Preparation needs clarification · {elapsed} elapsed · native preflight has not run'
    if status in {'error','interrupted'}:return f'Preparation stopped: {phase} · {elapsed} elapsed'
    return f'{phase} · {elapsed} elapsed · current step {duration(progress.get("phase_seconds",0.)+elapsed_delta)}'


@dataclass(frozen=True)
class _RefinementMetadataRead:
    record_uid: str
    name: str
    dataset_id: str
    destination: Path


def _refinement_catalog_directory(workspace, record):
    return workspace.root/'catalog'/digest([record.uid,record.output_dataset_ids])[:24]


def _prefetch_refinement_metadata(service, workspace, records):
    """Read small immutable publications with at most two REST transfers.

    Workers never mutate records, the workspace, or a nova-galaxy datastore.
    Legacy archive collection remains in the serial source reader.
    """
    reads=[]
    for record in records:
        root=record.local_output_dir
        if root and any((root/name).is_file() for name in ('gpx_index.json','ndip/gpx_index.json')):
            continue
        if not (record.output_dataset_ids.get('summary') and record.output_dataset_ids.get('gpx_projects')):
            continue
        directory=_refinement_catalog_directory(workspace,record)
        for name in ('summary','gpx_index'):
            identifier=record.output_dataset_ids.get(name)
            target=directory/(name+'.json')
            if identifier and not target.exists():
                reads.append(_RefinementMetadataRead(record.uid,name,str(identifier),target))
    def fetch(read):
        temporary=read.destination.with_name('.'+read.destination.name+'-'+uuid.uuid4().hex+'.partial')
        try:
            read.destination.parent.mkdir(parents=True,exist_ok=True)
            service._download_dataset(read.dataset_id,temporary)
            if not isinstance(json.loads(temporary.read_text()),dict):
                raise ValueError('Published metadata is not a JSON object')
            temporary.replace(read.destination)
            return ''
        except Exception as exc:
            return f'{read.name}: {exc}'
        finally:
            temporary.unlink(missing_ok=True)
    errors={}
    if reads:
        with ThreadPoolExecutor(max_workers=2,thread_name_prefix='radar-refinement-metadata') as workers:
            pending=[workers.submit(fetch,read) for read in reads]
            # Preserve record/document order even when requests finish out of order.
            for read,future in zip(reads,pending):
                error=future.result()
                if error:errors.setdefault(read.record_uid,[]).append(error)
    return errors


def _refinement_record_stamp(record):
    """Identity and source inputs that must still own a catalog result."""
    return digest(dict(uid=record.uid,job=record.galaxy_job_id,name=record.name,
        status=str(getattr(record.status,'value',record.status)),
        inputs=record.inputs.model_dump(mode='json') if record.inputs else None,
        outputs=record.output_dataset_ids,root=str(record.local_output_dir or '')))


def figure_json(figure):
    return json.loads(figure.to_json())


ATOMIC_REFINEMENT_EXAMPLE = (
    'Use only the phases and histograms already in this GPX. Keep their published '
    'starting model and preserve existing constraints, restraints, background '
    'function, coefficient count and support points. Fit the full measured range '
    'of each histogram, retaining its existing invalid/masked bins and exclusions; '
    'show the changed fit limits in the plan. Use at most six cycles per stage. '
    'Stage 1: refine the existing background and phase scales. Stage 2: keep '
    'those terms free and refine the unit cells. Stage 3: keep those terms free '
    'and refine only symmetry-allowed independent atomic positions for these '
    'sites: [enter phase and atom labels]. Then add isotropic Uiso one named '
    'site per stage for: [enter phase and atom labels]. Bound each Uiso to '
    '0–0.05 Å². Hold occupancies, instrument/profile, sample parameters and '
    'texture fixed throughout. Every stage must list its complete free set. '
    'Do not request symmetry-fixed positions or release several Uiso sites at '
    'once. If an atom, displacement model, measured range or requested bound is '
    'ambiguous, ask for review. Stop on unphysical values or a bound hit; '
    'report weakly constrained parameters and strong correlations for review. '
    'Do not silently clip, drop a phase or claim the full-range Rwp is '
    'comparable to the original.'
)


def atomic_refinement_example(context):
    from gpx_recipe.native_budget import NUMERICAL_METHODS, DEFAULT_NUMERICAL_EVALUATIONS
    method = str((context.get('controls') or {}).get('deriv type') or '')
    if method in NUMERICAL_METHODS:
        limit = f'Use at most {DEFAULT_NUMERICAL_EVALUATIONS} residual evaluations per stage. '
    elif 'Hessian' in method:
        limit = 'Use at most six cycles per stage. '
    else:
        limit = 'Use a bounded stopping limit supported by the inspected minimizer and show it for each stage. '
    return ATOMIC_REFINEMENT_EXAMPLE.replace('Use at most six cycles per stage. ', limit)


def refinement_rwp_summary(notice):
    def number(value):return f'{value:.3f}%' if value is not None else '—'
    original=number(notice.get('original_rwp'))
    selected=number(notice.get('polished_rwp'))
    starting=notice.get('starting_label') or 'Original'
    if notice.get('original_rwp') is None:
        return f'Starting model has no evaluated Rwp · selected {selected}'
    if notice.get('rwp_comparable'):
        return f'{starting} Rwp {original} → selected {selected}'
    return f'{starting} Rwp {original} · selected {selected} (weighted comparison not qualified; compare the curves, not these scores)'


def refinement_histogram_options(view, source):
    """Use verified preparation labels; a native import ordinal is not a bank."""
    banks=source.get('metadata',{}).get('physical_banks',{})
    return [dict(title=f"Physical bank {banks[h['name']]}" if h['name'] in banks else h['name'],
                 value=h['name']) for h in view['histograms']]


def refinement_exposure_notice(source):
    exposure=electrical_exposure(source)
    if not exposure:return ''
    voltage=exposure.get('voltage_v')
    mean=f"Mean voltage {voltage['mean']:.4g} V over covered intervals" if voltage else 'Voltage unavailable'
    current=exposure.get('current_a')
    current_text=f"mean current {current['mean']:.4g} A ({exposure['current_coverage_fraction']:.1%} coverage)" if current else 'current unavailable'
    clock=exposure.get('clock_uncertainty_seconds')
    return (f"{mean} ({exposure['coverage_fraction']:.1%} voltage coverage); {current_text}. "
            f"Clock uncertainty: {'unknown' if clock is None else str(clock)+' s'}. No SOC is inferred.")


def _bounded_stage_text(value,limit=220):
    """Collapse untrusted stage text to one bounded UI line."""
    text=' '.join(str(value).split()) if value is not None else ''
    from .galaxy_service import _redact_runner_secrets
    text=_redact_runner_secrets(text)
    text=re.sub(r'(?i)(\bbearer\s+)[^\s,;]+',r'\1[redacted]',text)
    return text if len(text)<=limit else text[:limit-1].rstrip()+'…'


def _stage_display_label(row, fallback_id=None):
    stage_id=_bounded_stage_text(row.get('id') or fallback_id,80)
    title=_bounded_stage_text(row.get('title'),100)
    if title and stage_id and title!=stage_id:return f'{title} [ID {stage_id}]'
    return title or (f'Stage {stage_id}' if stage_id else 'Unknown stage')


def _verified_stage_labels(result):
    labels=[]
    for row in result.get('stages') or []:
        if isinstance(row,dict):
            label=_stage_display_label(row)
            if label!='Unknown stage':labels.append(label)
    return labels


def refinement_status_message(result, baseline, *, source=None):
    from .refinement_messages import sample_width_failure_message
    width_message=sample_width_failure_message(result,source)
    if width_message:return width_message
    if (result.get('status') in {'failed','needs_review'} and
            'violated physical/requested bounds' not in str(result.get('error') or '')):
        stage=next((row for row in reversed(result.get('stage_outcomes') or [])
                    if isinstance(row,dict) and row.get('status') in {'failed','rejected','needs_review'}),None)
        if stage:
            label=_stage_display_label(stage)
            reason=_bounded_stage_text(stage.get('reason') or result.get('error') or
                'The worker did not report a cause.')
            outcome=(' Previous checkpoint restored.' if stage.get('rollback')=='previous_checkpoint_restored' else '')
            heading=label if label.startswith('Stage ') else 'Stage '+label
            message=f"{heading}: {reason.rstrip('.')}.{outcome} Review the stage settings and retained results."
            other=[]
            for row in result.get('stage_outcomes') or []:
                if row is stage or not isinstance(row,dict) or row.get('status') not in {'failed','rejected','skipped','needs_review'}:
                    continue
                name=_stage_display_label(row);why=_bounded_stage_text(row.get('reason'))
                other.append(f'{name}: {why}' if why else name)
            if other:
                shown=other[:8]
                if len(other)>len(shown):shown.append(f'… and {len(other)-len(shown)} more stage(s)')
                message+=' Other stages needing review: '+'; '.join(shown)+'.'
            accepted=_verified_stage_labels(result)
            if accepted:
                message+=' Verified accepted stage outputs preserved: '+'; '.join(accepted[:8])+'. Review these outputs; they do not establish scientific qualification.'
            elif result.get('error')=='No stage produced an accepted checkpoint' and not result.get('final_gpx'):
                message+=' No accepted checkpoint or final GPX was produced.'
            return message
    if result.get('rejected_stages'):
        outcomes={str(row.get('id')):row for row in result.get('stage_outcomes') or []
                  if isinstance(row,dict) and row.get('id') is not None}
        failures=[];restored=[]
        for identifier in result['rejected_stages']:
            row=outcomes.get(str(identifier),{})
            label=_stage_display_label(row,identifier)
            reason=_bounded_stage_text(row.get('reason'))
            failures.append(f'{label}: {reason}' if reason else label)
            if row.get('rollback')=='previous_checkpoint_restored':restored.append(label)
        shown=failures[:8]
        if len(failures)>len(shown):shown.append(f'… and {len(failures)-len(shown)} more stage(s)')
        parts=['Recipe finished with rejected/skipped stages: '+'; '.join(shown)+'.']
        if restored:parts.append('Previous checkpoint restored for: '+'; '.join(restored[:8])+'. Rejected changes for these stages were discarded.')
        accepted=_verified_stage_labels(result)
        if accepted:
            labels=accepted[:8]
            if len(accepted)>len(labels):labels.append(f'… and {len(accepted)-len(labels)} more')
            parts.append('Verified accepted stage outputs preserved: '+'; '.join(labels)+'. Review these outputs; they do not establish scientific qualification.')
        elif not restored:
            parts.append('Inspect the retained stage history for available checkpoints before scientific use.')
        return ' '.join(parts)
    completed=len(result.get('stages') or [])
    ready=(f"{completed} verified stage{'s' if completed!=1 else ''} completed. Final GPX ready for scientific review."
           if result.get('status')=='completed' and result.get('final_gpx')
           else 'Verified output ready for scientific review')
    message=str(result.get('error') or ready)
    if result.get('status')!='needs_review' or 'violated physical/requested bounds' not in message:
        return message
    matches=re.findall(r"\('(\d+)::AUiso:(\d+)',\s*([-+\d.eE]+)\)",message)
    phases=((source or {}).get('context') or {}).get('phases') or (baseline or {}).get('phases') or []
    if not matches or len(matches)!=len(re.findall(r"\('[^']+',\s*[-+\d.eE]+\)",message)):return message
    labels=[]
    for phase_index,atom_index,value in matches:
        try:
            phase=next(p for p in phases if p.get('native_id')==int(phase_index))
            atom=next(a for a in phase['atoms'] if a.get('native_id')==int(atom_index))
            labels.append(f"{phase['name']} · {atom['label']} Uiso = {float(value):.5g} Å²")
        except (StopIteration,IndexError,KeyError,TypeError,ValueError):return message
    return (f"Stage {completed+1} stopped: {'; '.join(labels)} fell outside the requested physical bounds. "
            f"{completed} earlier verified stage{'s' if completed!=1 else ''} remain available; no final GPX was accepted.")


def refinement_parameter_warnings(view):
    """Describe conditional precision without accepting or rejecting a model."""
    warnings=[]
    for p in view.get('parameters') or []:
        if p.get('parameter')!='Uiso' or not str(p.get('status','')).startswith('refined'):
            continue
        label=p.get('label') or f"{p.get('phase','')} · {p.get('atom','')} Uiso"
        value,sigma=p.get('value'),p.get('sigma')
        if not isinstance(sigma,(int,float)) or not math.isfinite(sigma) or sigma<=0:
            warnings.append(f'{label}: no usable conditional uncertainty was reported; review this parameter before interpreting it.')
        elif isinstance(value,(int,float)) and math.isfinite(value) and abs(value)<2*sigma:
            warnings.append(f'{label} = {value:.5g} ± {sigma:.3g} Å² (conditional 1σ). Its magnitude is less than twice its uncertainty; it is weakly constrained.')
    from gpx_recipe.guided import species
    mobile_ions={(phase['name'],atom['label']):species(atom) for phase in view.get('phases',[]) for atom in phase.get('atoms',[])
                 if species(atom) in {'Li','Na'}}
    for p in view.get('parameters') or []:
        element=mobile_ions.get((p.get('phase'),p.get('atom')))
        if p.get('parameter')!='occupancy' or not element:continue
        label=p.get('label') or f"{p['phase']} · {p['atom']} occupancy"
        if p.get('status') in {'fixed','fixed_by_model'}:
            warnings.append(f"{label} = {p['value']:.6g} is fixed by the starting model; {element} content was not measured.")
        else:
            warnings.append(f'{label} is a conditional site parameter. {element}-content interpretation requires a reviewed site model, calibration and sensitivity to nuisance parameters and competing phases.')
    return warnings


def refinement_stage_positions(result, plan=None):
    """Keep approved stage numbers after a rejected stage is omitted from GPXs."""
    for rows in ((plan or {}).get('stages'), result.get('stage_outcomes')):
        if not isinstance(rows, list) or not rows:
            continue
        ids = [row.get('id') if isinstance(row, dict) else None for row in rows]
        if all(isinstance(value, str) and value for value in ids) and len(set(ids)) == len(ids):
            return {value: index + 1 for index, value in enumerate(ids)}
    # Legacy stopped recipes contain consecutive verified stages. When a
    # recovered recipe lacks its original order, do not invent new numbers.
    if not result.get('rejected_stages'):
        return {row['id']: index + 1 for index, row in enumerate(result.get('stages') or [])}
    return {}


def selected_refinement_dataset(result, stage):
    if stage=='final':return result.get('final_dataset_id')
    return (result.get('stage_dataset_ids') or {}).get(stage)


def refinement_artifact_filename(job, name, recipes):
    """Name a download from its saved job, never from the current form or paths."""
    def part(value, fallback, limit):
        text=str(value or '')
        # Experiment/scan labels are display metadata, not transport locations.
        if '/' in text or '\\' in text or '://' in text:return fallback
        return re.sub(r'[^A-Za-z0-9._-]+','_',text).strip('._-')[:limit] or fallback

    source=job.get('source') or {}
    experiment=part(source.get('experiment_label'),'',48) or part(source.get('experiment'),'experiment',48)
    run=source.get('run_number')
    scan=part('scan-'+str(run) if run is not None else source.get('scan_label'),'scan',40)
    bank=part('bank-'+str(source['bank']),'bank',20) if source.get('bank') not in (None,'') else ''
    recipe=recipes.get(job.get('recipe_id'),{})
    version=recipe.get('version')
    recipe_name=part('recipe-v'+str(version),'recipe',24) if version is not None else 'recipe-'+digest(job.get('recipe_id'))[:8]
    native=Path(str(name).replace('\\','/')).name
    suffix=Path(native).suffix
    if not re.fullmatch(r'\.[A-Za-z0-9]{1,10}',suffix):suffix='.bin'
    stem=part(native[:-len(suffix)] if native.endswith(suffix) else native,'artifact',55)
    job_suffix=digest(str(job.get('id') or ''))[:10]
    return '_'.join(value for value in [experiment,scan,bank,recipe_name,stem,job_suffix] if value)+suffix


def refinement_result_title(job, recipes):
    versions=[str(recipes[rid]['version']) for rid in (job.get('recipes') or [job.get('recipe_id')])
              if rid in recipes]
    recipe='Recipe '+', '.join(versions) if versions else 'Recipe unavailable'
    return f"{job['source']['scan_label']} · {job['source']['sample_label']} · {recipe}"


def refinement_output_provenance(result, stage, plan=None):
    if stage=='final' and result.get('final_gpx'):
        location=(f"Galaxy History → Verified refinement-stage GPXs → final (dataset {result['final_dataset_id']})"
                  if result.get('final_dataset_id') else 'available in Verified output')
        return f'Final refined GPX: {location}. The starting RADAR-PD GPX is unchanged.'
    stages=result.get('stages') or []
    selected=next((v for v in stages if v['id']==stage),None)
    if not selected:return ''
    dataset=selected_refinement_dataset(result,stage)
    location=(f'Galaxy History → Verified refinement-stage GPXs → {stage} (dataset {dataset})'
              if dataset else 'available in Verified output')
    number=refinement_stage_positions(result,plan).get(stage)
    identity=f'This is stage {number} of the recipe. ' if number is not None else 'This is a retained recipe stage. '
    message=f'Verified intermediate GPX: {location}. '+identity
    if not result.get('final_gpx'):
        return message+'No final GPX was accepted.'
    final_location='Galaxy History' if result.get('final_dataset_id') else 'Verified output'
    return message+f'The final refined GPX is also available in {final_location}.'


def published_refinement_source(service, workspace, record, scan, sha_cache, *, checkpoint_key=None):
    root=record.local_output_dir
    has_index=root and any(p.is_file() for p in [root/'gpx_index.json',root/'ndip/gpx_index.json'])
    if not has_index and record.output_dataset_ids.get('summary') and record.output_dataset_ids.get('gpx_projects'):
        # Modern Live publications carry their project index in the summary.
        # Keep the initial catalog small; resolve a GPX only when selected.
        root=_refinement_catalog_directory(workspace,record);root.mkdir(parents=True,exist_ok=True)
        for name in ['summary','gpx_index']:
            dataset=record.output_dataset_ids.get(name);target=root/(name+'.json')
            if dataset and not target.exists():
                temporary=target.with_suffix('.partial')
                service._download_dataset(dataset,temporary)
                json.loads(temporary.read_text());temporary.replace(target)
    elif not has_index and record.output_dataset_ids:
        record=service.collect_results(record);root=record.local_output_dir
    if root is None:raise ValueError('RADAR-PD result files are not available yet')
    payload={}
    for name in ['summary','gpx_index']:
        p=next((p for p in [root/(name+'.json'),root/'ndip'/(name+'.json')] if p.is_file()),None)
        if p:payload[name]=json.loads(p.read_text())
    source=source_from_record(record,payload,scan,workspace.history_id,sha_cache=sha_cache,root_override=root,
                              checkpoint_key=checkpoint_key)
    canonical=getattr(workspace,'canonical_source',None)
    return canonical(source) if canonical else source


def recover_completed_refinement_records(service, controller):
    """Hydrate restored completed jobs without collecting their large archives."""
    warnings=[]
    for run_id,run in controller.state.completed.items():
        record=controller.records.get(run_id)
        if record is None and run.galaxy_job_id:
            record=controller._minimal_record(run)
        if record is None:
            continue
        has_publication=record.output_dataset_ids.get('summary') and record.output_dataset_ids.get('gpx_projects')
        if str(getattr(record.status,'value',record.status)).lower()=='ok' and has_publication:
            continue
        try:
            controller.records[run_id]=service.refresh(record)
        except Exception as exc:
            warnings.append(dict(scan=record.name,reason=f'Could not refresh saved Galaxy result: {exc}'))
    return warnings


def refinement_experiment_options(workspace):
    """Keep older completed recipes accessible after source metadata improves."""
    labels={v['experiment']:v['experiment_label'] for v in workspace.state['sources'].values()}
    for job in workspace.state['jobs'].values():
        source=job['source'];experiment=source['experiment']
        if experiment not in labels:
            labels[experiment]='Earlier refinement results · '+str(source.get('experiment_label') or source.get('scan_label') or experiment)
    return labels


def recipe_cards(plan, context, *, physical_banks=None):
    from gpx_recipe.phase_labels import phase_label
    phases={p['key']:phase_label(p) for p in context['phases']}
    banks=physical_banks or {}
    histograms={h['key']:(f"Physical bank {banks[h['name']]}" if h['name'] in banks else h['name']) for h in context['histograms']}
    flags={'X':'positions','U':'Uiso','F':'occupancy'}
    def label(target):
        kind=target['kind'];p=phases.get(target.get('phase'),'');h=histograms.get(target.get('histogram'),'')
        if kind=='instrument_profile':return f"{h} / TOF peak-profile {target['parameter']} (position calibration held)"
        if kind=='atom':return f"{p} / {target['atom']}: "+', '.join(flags[f] for f in target['flags'])
        name={'cell':'cell','phase_scale':'phase scale','histogram_scale':'histogram scale','background':'background','preferred_orientation':'preferred orientation','sample_size':'isotropic crystallite size (µm)','sample_microstrain':'isotropic sample microstrain'}[kind]
        return ' / '.join(x for x in [p,h,name] if x)
    def held(value):
        parts=value.split(':')
        if parts[0] in phases:return f"{phases[parts[0]]} / {':'.join(parts[1:-1])}: {flags.get(parts[-1],parts[-1])}"
        return ' / '.join(phases.get(x,histograms.get(x,{'background':'background','phase_scale':'phase scale','histogram_scale':'histogram scale','cell':'cell'}.get(x,x))) for x in parts if x)
    cards=[]
    from gpx_recipe.native_budget import iteration_caption
    titles={stage['id'].casefold():stage['title'] for stage in plan['stages']}
    for number,(stage,row) in enumerate(zip(plan['stages'],stage_table(plan,context)),1):
        changes=[]
        if stage.get('depends_on'):
            changes.append('Requires successful stages: '+', '.join(titles.get(key.casefold(),key) for key in stage['depends_on']))
        if stage.get('background'):changes.append('Background: '+stage['background']['function']+f" · {stage['background']['coefficients']} coefficients")
        for bound in stage.get('bounds') or []:
            parameter = {'U': 'Uiso', 'F': 'occupancy'}.get(bound['parameter'], bound['parameter'])
            unit = ' Å²' if bound['parameter'] == 'U' else ''
            changes.append(f"{phases.get(bound['phase'], bound['phase'])} / {bound['atom']}: "
                           f"{bound['lower']:g} ≤ {parameter} ≤ {bound['upper']:g}{unit}")
        changes.extend(explicit_edit_lines(stage, context, physical_banks=physical_banks))
        convergence = (f"Convergence check: native solver converged, no abort, and complete final-cycle "
                       f"|shift/sigma| ≤ {stage['convergence']['max_shift_over_sigma']:g}."
                       if stage.get('convergence') else '')
        cards.append(dict(id=stage['id'],number=number,title=stage['title'],cycles=stage['cycles'],free=[label(t) for t in stage['free']],
            iteration_caption=iteration_caption(stage,context),
            held=[held(t) for t in row['newly_fixed']],edits=changes,convergence=convergence))
    return cards


class RefinementMixin(GuidedRefinementMixin):
    def _init_refinement(self):
        self._refinement_workspace=None;self._refinement_tasks=set();self._refinement_refresh_task=None;self._refinement_queue_task=None
        self._refinement_sha_cache={};self._refinement_view_cache={};self._refinement_selection_token=''
        self._refinement_trend_cache={};self._refinement_trend_cache_bytes=0
        self._refinement_refresh_again=False;self._refinement_internal=False
        self._refinement_checkpoint_task=None;self._refinement_checkpoint_dirty=False
        self._refinement_approving=False
        self._refinement_inspecting=False
        self._refinement_preparations={}
        self._refinement_checkpoint_catalog={}
        self._refinement_checkpoint_owner=None
        s=self.server.state
        for key,value in self._refinement_state_defaults().items():setattr(s,key,value)
        self._init_guided_refinement()
        self.server.state.change('experiment_result_view','workspace_view')(self._refinement_view_changed)
        self.server.state.change('rf_experiment')(self._refinement_experiment_changed)
        self.server.state.change('rf_scope','rf_samples','rf_scans','rf_banks','rf_existing','rf_future')(self._refinement_scope_changed)
        self.server.state.change('rf_source')(self._refinement_source_changed)
        self.server.state.change('rf_selected_job')(self._refinement_selection_changed)
        self.server.state.change('rf_request')(self._refinement_request_changed)
        self.server.state.change('rf_setup_mode')(self._refinement_setup_changed)
        self.server.state.change('rf_stage')(self._refinement_stage_changed)
        self.server.state.change('rf_histogram','rf_axis','rf_display','rf_zoom')(self._refinement_plot_changed)
        self.server.state.change('rf_trend_stage','rf_trend_metric','rf_trend_axis','rf_trend_display','rf_trend_temperature_span')(self._refinement_trend_changed)
        self.server.state.change('rf_recipe_filter')(self._refinement_recipe_filter_changed)
        self.server.state.change('rf_parallel_jobs')(self._refinement_parallel_changed)
        self.server.state.change('rf_checkpoint_run')(self._refinement_checkpoint_run_changed)

    @staticmethod
    def _refinement_state_defaults():
        return dict(rf_mode='recipe',rf_busy=False,rf_loading=False,rf_catalog_message='',rf_message='',rf_preparation_progress='',rf_error='',rf_transport='',rf_source_qualification='',rf_can_load_baseline=False,rf_provider='Guided rules · no model call required',rf_illumine_configured=bool(os.environ.get('AZURE_ILLUMINE_API_KEY')),rf_bilbao_configured=bool(os.environ.get('BCS_API_KEY')),
            rf_experiment='',rf_experiments=[],rf_source='',rf_sources=[],rf_source_details=[],rf_context_atoms=[],rf_context_profile_rows=[],rf_context_search='',rf_scope='scans',rf_samples=[],rf_sample_options=[],rf_scans=[],rf_scan_options=[],rf_banks=[],rf_bank_options=[],rf_scope_rows=[],
            rf_failure_policy='stop',rf_failure_policy_explicit=False,rf_plan_failure_notice='',rf_existing=True,rf_future=False,rf_scope_summary='No published GPXs available',rf_scope_token='',rf_question_answer='',rf_request='',rf_draft_status='',rf_cards=[],rf_questions=[],rf_unsupported=[],rf_assumptions=[],rf_plan_calls='',rf_model_tokens='',rf_model_cost='',rf_model_has_luna_price=False,rf_plan_ready=False,
            rf_approved=False,rf_recipe_id='',rf_recipe_summary='',rf_active_summary='',rf_saved_recipe='',rf_recipe_versions=[],rf_recipe_filter='all',rf_metrics=[],rf_source_warnings=[],rf_future_armed=False,
            rf_checkpoint_runs=[],rf_checkpoint_run='',rf_checkpoint_options=[],rf_checkpoint_key='',rf_checkpoint_busy=False,rf_checkpoint_message='',rf_checkpoint_error='',
            rf_compatibility_rows=[],rf_compatibility_summary='',rf_compatibility_blocked=False,
            rf_jobs=[],rf_job_search='',rf_job_status='all',rf_progress_text='No refinements started',rf_progress_percent=0,rf_selected_job='',rf_selected_title='',rf_selected_message='',rf_has_output=False,rf_output_provenance='',rf_empty_message=refinement_empty_message(),rf_recovery_available=False,rf_recovering=False,
            rf_result_tab='fit',rf_stage='final',rf_stages=[],rf_histogram='',rf_histograms=[],rf_axis='d',rf_display='compare',rf_fit=figure_json(empty_figure()),rf_fit_notice='',rf_rwp_summary='',rf_parameter_warnings=[],rf_convergence_notice='',rf_exposure_notice='',rf_zoom=0,rf_parallel_jobs=2,
            rf_trend=figure_json(empty_figure('Completed refinements will populate this trend')),rf_trend_notice='',rf_trend_stage='final',rf_trend_stage_options=[],rf_trend_metric='rwp',rf_trend_metrics=[dict(title='Rwp · original and polished',value='rwp')],rf_trend_axis='run_number',rf_trend_axes=[dict(title='Scan number',value='run_number')],rf_trend_display='absolute',rf_trend_temperature_span=True,
            rf_parameters=[],rf_parameter_search='',rf_parameter_notice='',rf_downloads=[],rf_download='',rf_can_open_gsas=False,rf_open_gsas_label='Open selected verified GPX in GSAS-II',rf_queue_running=False,rf_follow=True,rf_expanded=False)

    def _refinement_schedule(self,coroutine,name):
        try:loop=asyncio.get_running_loop()
        except RuntimeError:coroutine.close();return None
        task=loop.create_task(coroutine,name=name);self._refinement_tasks.add(task);task.add_done_callback(self._refinement_tasks.discard)
        return task

    def _refinement_visible(self):
        s=self.server.state
        return getattr(s,'workspace_view',None)=='refinement' or (getattr(s,'workspace_view',None)=='experiment' and getattr(s,'experiment_result_view',None)=='refinement')

    def _refinement_view_changed(self,**_):
        if self._refinement_visible():self.refresh_refinement_sources()

    def _refinement_maybe_refresh(self):
        workspace=getattr(self,'_refinement_workspace',None)
        if self._refinement_visible() or (workspace and any(r.get('armed') for r in workspace.state['recipes'].values())) or getattr(self,'_model_following',lambda:False)():
            self.refresh_refinement_sources()

    def _refinement_store(self):
        if self._refinement_workspace:return self._refinement_workspace
        history=str(getattr(self.service,'history_id',None) or 'local')
        base=Path(os.environ.get('RADAR_PD_REFINEMENT_ROOT') or (Path(getattr(self.service,'output_root',tempfile.gettempdir()))/'refinement'))
        root=base/digest([history])[:16]
        runtime=configured_runtime(root,self.service)
        if runtime is None:raise ValueError('Configure the native refinement worker or a signed-in Galaxy history to use Refinement')
        workspace=RefinementWorkspace(root,history_id=history,runtime=runtime)
        workspace.restore_remote();self._refinement_workspace=workspace
        self.server.state.rf_parallel_jobs=workspace.parallel_jobs
        return workspace

    def _refinement_parallel_changed(self,**_):
        workspace=getattr(self,'_refinement_workspace',None)
        if workspace is None:return
        try:
            if type(self.server.state.rf_parallel_jobs) is int and self.server.state.rf_parallel_jobs==workspace.parallel_jobs:return
            if self.server.state.rf_queue_running:
                raise ValueError('Let active polishing jobs finish before changing their concurrency')
            workspace.set_parallel_jobs(self.server.state.rf_parallel_jobs)
            self._refinement_checkpoint()
        except ValueError as exc:
            self.server.state.rf_parallel_jobs=workspace.parallel_jobs
            self.server.state.rf_error=str(exc)

    def refresh_refinement_sources(self,**_):
        if self._refinement_refresh_task and not self._refinement_refresh_task.done():
            self._refinement_refresh_again=True;return
        self._refinement_refresh_task=self._refinement_schedule(self._refresh_refinement_sources(),'radar-refinement-catalog')

    async def _refresh_refinement_sources(self):
        s=self.server.state;s.rf_loading=True;s.rf_error=''
        s.rf_catalog_message='Refreshing published projects. Existing choices remain available while the catalog is checked.'
        selection=(s.rf_experiment,s.rf_source,s.rf_selected_job)
        owner=object();self._refinement_catalog_owner=owner;workspace=None;service=self.service
        controller=getattr(self,'_powgen_controller',None)
        def owns_workspace():
            return (getattr(self,'_refinement_catalog_owner',None) is owner
                    and self.service is service
                    and getattr(self,'_powgen_controller',None) is controller
                    and (workspace is None or self._refinement_workspace is workspace))
        def live_records():
            records=dict(self.records)
            current=getattr(self,'_powgen_controller',None)
            if current:records.update({r.uid:r for r in current.records.values()})
            return records
        s.flush()
        try:
            workspace=await asyncio.to_thread(self._refinement_store)
            if not owns_workspace():return
            s.rf_transport=refinement_transport_label(workspace.runtime.kind)
            recovery_warnings=[]
            if controller:
                # Recovery also receives private records. Apply its results only
                # if the live watch still owns the same job and source inputs.
                completed=copy.deepcopy(dict(controller.state.completed))
                recovery_records={};recovery_stamps={}
                for run_id,run in completed.items():
                    record=controller.records.get(run_id)
                    if record is None and run.galaxy_job_id:record=controller._minimal_record(run)
                    if record is not None:
                        recovery_stamps[run_id]=_refinement_record_stamp(record)
                        recovery_records[run_id]=copy.deepcopy(record)
                snapshot=SimpleNamespace(state=SimpleNamespace(completed=completed),records=recovery_records,_minimal_record=lambda run:None)
                recovery_warnings=await asyncio.to_thread(recover_completed_refinement_records,service,snapshot)
                if not owns_workspace() or getattr(self,'_powgen_controller',None) is not controller:return
                for run_id,record in snapshot.records.items():
                    current=controller.state.completed.get(run_id);original=completed[run_id]
                    live=controller.records.get(run_id)
                    if (current is not None and current.galaxy_job_id==original.galaxy_job_id
                            and current.fingerprint==original.fingerprint
                            and (live is None or _refinement_record_stamp(live)==recovery_stamps[run_id])):
                        controller.records[run_id]=record
            records={uid:copy.deepcopy(record) for uid,record in live_records().items()
                     if str(getattr(record.status,'value',record.status)).lower()=='ok'}
            stamps={uid:_refinement_record_stamp(record) for uid,record in records.items()}
            watched_uids={r.uid for run_id,r in controller.records.items() if run_id in controller.state.completed} if controller else set()
            rows={r.get('record_uid'):copy.deepcopy(r) for r in (s.powgen_all_scientific_rows or [])}
            s.rf_catalog_message='Loading published project details. Existing choices remain available.';s.flush()
            failures=await asyncio.to_thread(_prefetch_refinement_metadata,service,workspace,tuple(records.values()))
            if not owns_workspace():return
            sha_cache=dict(self._refinement_sha_cache)
            def catalog():
                sources=[];warnings=[];checkpoints={}
                for uid,record in records.items():
                    if uid in failures:
                        warnings.append(dict(scan=record.name,reason='Could not read published project metadata: '+'; '.join(failures[uid])))
                        continue
                    try:
                        source=published_refinement_source(service,workspace,record,rows.get(record.uid),sha_cache)
                        source['live_watch']=record.uid in watched_uids
                        sources.append(source)
                    except CheckpointSelectionRequired as exc:
                        warnings.append(dict(scan=record.name,reason=str(exc)))
                        if exc.choices:
                            checkpoints[uid]=dict(record=record,scan=rows.get(uid),stamp=stamps[uid],choices=exc.choices,
                                                  service=service,workspace=workspace,controller=controller)
                    except Exception as exc:warnings.append(dict(scan=record.name,reason=str(exc)))
                return sources,warnings,checkpoints
            sources,warnings,checkpoints=await asyncio.to_thread(catalog)
            if not owns_workspace():return
            warnings=recovery_warnings+warnings
            current_records=live_records();current_rows={r.get('record_uid'):r for r in (s.powgen_all_scientific_rows or [])}
            accepted=[]
            for source in sources:
                uid=source['record_uid'];current=current_records.get(uid)
                if (current is None or _refinement_record_stamp(current)!=stamps[uid]
                        or current_rows.get(uid)!=rows.get(uid)):
                    warnings.append(dict(scan=source['scan_label'],reason='Published result changed while its metadata was loading; refresh the catalog.'))
                    continue
                # Legacy collection populated only the private snapshot. Keep
                # its verified cache reference without replacing live timing,
                # console, configuration, or selection fields.
                snapshot=records[uid]
                if snapshot.output_dir!=current.output_dir:
                    current.output_dir=snapshot.output_dir
                    current.cache_manifest=copy.deepcopy(snapshot.cache_manifest)
                    current.result_status=snapshot.result_status
                    current.output_dataset_ids=dict(snapshot.output_dataset_ids)
                accepted.append(source)
            sources=accepted
            self._refinement_sha_cache.update(sha_cache)
            # Incomplete metadata is not evidence that an older watched source
            # disappeared. Only a complete catalog may retire those flags.
            active_ids=None if warnings else {source['id'] for source in sources if source.get('live_watch')}
            await asyncio.to_thread(workspace.observe,sources,active_live_ids=active_ids)
            if not owns_workspace():return
            self._refinement_checkpoint_catalog={uid:entry for uid,entry in checkpoints.items()
                if uid in current_records and _refinement_record_stamp(current_records[uid])==entry['stamp']
                and current_rows.get(uid)==entry['scan']}
            s.rf_checkpoint_runs=[dict(value=uid,title=f"{entry['record'].name} · {len(entry['choices'])} candidates")
                for uid,entry in sorted(self._refinement_checkpoint_catalog.items(),key=lambda item:item[1]['record'].name)]
            self._refinement_checkpoint_run_changed()
            # Legacy publications need a checksum captured from actual bytes.
            # Download only newly enrolled future matches here; backlog choices
            # remain browsable before materializing the user's selected scope.
            for source in sources:
                enrolled=any(r.get('armed') and RefinementScope(**r['scope']).matches(source) and workspace.state['sources'][source['id']]['observed_utc']>r['approved_utc'] for r in workspace.state['recipes'].values())
                if not source.get('source_sha256') and enrolled:
                    try:
                        material=await asyncio.to_thread(workspace.runtime.resolve,source)
                        if not owns_workspace():return
                        workspace.observe([material])
                    except Exception as exc:warnings.append(dict(scan=source['scan_label'],reason=str(exc)))
            s.rf_source_warnings=warnings
            experiments=refinement_experiment_options(workspace)
            s.rf_experiments=[dict(title=v,value=k) for k,v in sorted(experiments.items(),key=lambda x:x[1])]
            selection_current=selection==(s.rf_experiment,s.rf_source,s.rf_selected_job)
            if s.rf_experiment not in experiments and selection_current:
                selected=next((v['experiment'] for v in sources if v.get('live_watch')),None)
                if selected is None:
                    selected=next((v['experiment'] for v in sources if v['record_uid']==s.selected_run_uid),None)
                s.rf_experiment=selected or (next(iter(experiments)) if experiments else '')
                self._refinement_experiment_changed()
            self._refinement_sync();self._refinement_start_pump()
            if not s.rf_selected_job and selection_current:
                completed=[j for j in workspace.state['jobs'].values() if j['source']['experiment']==s.rf_experiment and (j.get('result') or {}).get('stages')]
                if completed:await self._select_refinement_job(max(completed,key=lambda j:(j['source'].get('run_number') or 0,j['queued_utc']))['id'])
        except Exception as exc:
            if owns_workspace():s.rf_error=str(exc)
        finally:
            if owns_workspace():
                s.rf_loading=False;s.rf_catalog_message='';s.flush()
                if self._refinement_refresh_again:
                    self._refinement_refresh_again=False
                    self._refinement_refresh_task=None;self.refresh_refinement_sources()

    def _refinement_checkpoint_run_changed(self,**_):
        s=self.server.state
        entry=getattr(self,'_refinement_checkpoint_catalog',{}).get(s.rf_checkpoint_run)
        s.rf_checkpoint_options=copy.deepcopy(entry['choices']) if entry else []
        if s.rf_checkpoint_key not in {choice['value'] for choice in s.rf_checkpoint_options}:
            s.rf_checkpoint_key=''
        if not entry:s.rf_checkpoint_run=''

    def choose_published_checkpoint(self,**_):
        if not self.server.state.rf_checkpoint_busy:
            return self._refinement_schedule(self._choose_published_checkpoint(),'radar-select-published-checkpoint')

    async def _choose_published_checkpoint(self):
        s=self.server.state
        if s.rf_checkpoint_busy:return
        owner=object();self._refinement_checkpoint_owner=owner
        s.rf_checkpoint_busy=True;s.rf_checkpoint_message='';s.rf_checkpoint_error='';s.flush()
        service=self.service;workspace=self._refinement_workspace
        controller=getattr(self,'_powgen_controller',None)
        selection=(s.rf_checkpoint_run,s.rf_checkpoint_key)
        entry=getattr(self,'_refinement_checkpoint_catalog',{}).get(selection[0])
        def current():
            if (self.service is not service or self._refinement_workspace is not workspace
                    or self._refinement_checkpoint_owner is not owner
                    or getattr(self,'_powgen_controller',None) is not controller
                    or selection!=(s.rf_checkpoint_run,s.rf_checkpoint_key)):
                return False
            records=dict(self.records)
            if controller:records.update({record.uid:record for record in controller.records.values()})
            record=records.get(selection[0])
            row=next((row for row in (s.powgen_all_scientific_rows or []) if row.get('record_uid')==selection[0]),None)
            return (entry is not None and entry['service'] is service and entry['workspace'] is workspace
                    and entry['controller'] is controller and record is not None and _refinement_record_stamp(record)==entry['stamp']
                    and row==entry['scan'])
        try:
            if (workspace is None or entry is None or not current()
                    or selection[1] not in {choice['value'] for choice in entry['choices']}):
                raise ValueError('Choose a current run and its published checkpoint; refresh if the result changed')
            source=await asyncio.to_thread(published_refinement_source,service,workspace,
                copy.deepcopy(entry['record']),copy.deepcopy(entry['scan']),{},checkpoint_key=selection[1])
            if not current():raise ValueError('The selected result changed while loading; refresh and choose its checkpoint again')
            workspace.observe([source],manual=True,enroll_future=False)
            self._refinement_internal=True
            try:
                if s.rf_experiment!=source['experiment']:s.rf_request=''
                s.rf_experiment=source['experiment'];s.rf_source=source['id']
                s.rf_scope='scans';s.rf_scans=['source:'+source['id']];s.rf_samples=[];s.rf_banks=[]
                s.rf_existing=True;s.rf_future=False;s.rf_approved=False;s.rf_recipe_id=''
                s.rf_message='';s.rf_error=''
                self._clear_refinement_output(clear_trends=True)
                experiments=refinement_experiment_options(workspace)
                s.rf_experiments=[dict(title=value,value=key) for key,value in sorted(experiments.items(),key=lambda item:item[1])]
            finally:self._refinement_internal=False
            self._refinement_hold_enrollment()
            self._refinement_sync()
            if getattr(self,'_symmetry_start_changed',None):
                s.sx_start_source=source['id'];self._symmetry_start_changed()
            self._refinement_checkpoint()
            s.rf_checkpoint_message=('Selected '+source['collection_name']+'. No calculation was submitted. '
                'Only this saved result is selected; inspect its starting model before preparing a recipe or model search.')
        except Exception as exc:
            if self.service is service and self._refinement_workspace is workspace:
                s.rf_checkpoint_error=str(exc)
        finally:
            if self._refinement_checkpoint_owner is owner:
                s.rf_checkpoint_busy=False;s.flush()

    def _refinement_experiment_changed(self,**_):
        if self._refinement_internal:return
        s=self.server.state;w=self._refinement_workspace
        self._clear_refinement_output(clear_trends=True)
        draft=(w.state['drafts'].get(s.rf_experiment) if w else None) or {}
        recipe=(w.state['recipes'].get(draft.get('approved_recipe')) if w else None) or {}
        if draft:s.rf_setup_mode='guided' if draft.get('guided') else 'expert'
        scope=recipe.get('scope') or {}
        s.rf_source=draft.get('source_id','');s.rf_request=draft.get('request','')
        s.rf_failure_policy=(draft.get('plan') or {}).get('failure_policy','stop')
        s.rf_failure_policy_explicit=False
        s.rf_scope=scope.get('mode','scans');s.rf_samples=list(scope.get('samples',[]));s.rf_scans=list(scope.get('scans',[]));s.rf_banks=list(scope.get('banks',[]))
        s.rf_existing=recipe.get('existing',True);s.rf_future=recipe.get('future',False);s.rf_selected_job='';s.rf_recipe_filter='all'
        if s.rf_mode!='models' and w and any(j['source']['experiment']==s.rf_experiment for j in w.state['jobs'].values()):s.rf_mode='results'
        self._refinement_sync()

    def _clear_refinement_output(self,*,clear_trends=False):
        """Release visible output ownership, retaining saved jobs and view caches."""
        self._refinement_recovery_owner=None
        defaults=self._refinement_state_defaults()
        fields=('rf_selected_job','rf_selected_title','rf_selected_message','rf_has_output','rf_empty_message','rf_recovery_available','rf_recovering',
            'rf_output_provenance','rf_parameters','rf_parameter_notice','rf_parameter_warnings','rf_convergence_notice',
            'rf_exposure_notice','rf_stages','rf_stage','rf_histograms','rf_histogram',
            'rf_downloads','rf_download','rf_rwp_summary','rf_fit_notice','rf_fit',
            'rf_can_open_gsas','rf_open_gsas_label','rf_expanded')
        if clear_trends:
            fields+=('rf_trend','rf_trend_notice','rf_trend_metrics','rf_trend_axes')
        for name in fields:setattr(self.server.state,name,copy.deepcopy(defaults[name]))

    def _refinement_selection_changed(self,**_):
        if not self.server.state.rf_selected_job:self._clear_refinement_output()

    def _refinement_recipe_filter_changed(self,**_):
        if self._refinement_internal:return
        self._refinement_sync()
        self._refinement_trend_changed()

    def _refinement_scope(self):
        s=self.server.state
        return RefinementScope(s.rf_experiment,s.rf_scope,tuple(s.rf_samples or []),tuple(s.rf_scans or []),tuple(s.rf_banks or []))

    def _refinement_scope_changed(self,**_):
        if not self._refinement_internal:
            self._refinement_sync()

    def refinement_policy_edited(self,*_,**__):
        self._refinement_hold_enrollment();self._refinement_sync_approval()

    def refinement_failure_policy_edited(self,*_,**__):
        self.server.state.rf_failure_policy_explicit=True
        self.refinement_policy_edited()

    def load_atomic_refinement_example(self,**_):
        self._refinement_hold_enrollment()
        state=self.server.state
        workspace=self._refinement_workspace
        source=(workspace.state['sources'].get(state.rf_source) if workspace else None) or {}
        state.rf_request=atomic_refinement_example(source.get('context') or {})
        self.server.state.rf_message='Example loaded. Replace both bracketed atom lists with exact names from Inspect starting model before generating.'
        self._refinement_sync_approval();self.server.state.flush()

    def _refinement_hold_enrollment(self):
        w=self._refinement_workspace
        if w:
            with w.lock:
                changed=False
                for recipe in w.state['recipes'].values():
                    if recipe['experiment']==self.server.state.rf_experiment and recipe.get('armed'):
                        recipe['armed']=False;changed=True
                if changed:
                    w.save();self.server.state.rf_future_armed=False;self.server.state.rf_active_summary='';self._refinement_checkpoint()

    def _refinement_request_changed(self,**_):
        if self._refinement_internal:return
        self._refinement_sync_approval()
        self._refinement_sync_preview()
        self._sync_recipe_preparation_progress()

    def _refinement_setup_changed(self,**_):
        if self._refinement_internal:return
        self._guided_epoch=uuid.uuid4().hex
        self._guided_proposal=None;self.server.state.rf_guide_can_accept=False;self.server.state.rf_guide_proposal=''
        self._refinement_sync()

    def _refinement_setup_matches(self,draft):
        if (getattr(self.server.state,'rf_setup_mode','expert')=='expert' and hasattr(self.server.state,'rf_failure_policy')
                and (draft.get('plan') or {}).get('failure_policy','stop')!=self.server.state.rf_failure_policy):return False
        mode=getattr(self.server.state,'rf_setup_mode',None)
        return not mode or mode==('guided' if draft.get('guided') else 'expert')

    def _refinement_sync_preview(self,draft=None):
        """Only show a checked plan for the visible request; never change busy state."""
        s=self.server.state;w=self._refinement_workspace
        if draft is None:
            draft=(w.state.get('drafts',{}).get(s.rf_experiment,{}) if w else {})
        displayed=draft if (draft.get('source_id')==s.rf_source
            and self._refinement_setup_matches(draft)
            and draft.get('request')==s.rf_request and draft.get('status')!='busy') else {}
        s.rf_cards=recipe_cards(displayed['plan'],displayed['context'],
            physical_banks=w.state['sources'].get(s.rf_source,{}).get('metadata',{}).get('physical_banks')) if displayed.get('plan') else []
        s.rf_questions=(displayed.get('plan') or {}).get('questions',[])
        s.rf_unsupported=(displayed.get('plan') or {}).get('unsupported',[])
        s.rf_assumptions=(displayed.get('plan') or {}).get('assumptions',[])
        s.rf_plan_failure_notice=failure_policy_notice(displayed.get('plan'))
        s.rf_plan_calls=f"{displayed.get('planning_calls',0)} model call(s) · native preflight passed" if displayed.get('preview') else ''
        s.rf_model_tokens,s.rf_model_cost=usage_labels(displayed.get('model_usage'))
        s.rf_model_has_luna_price=bool((displayed.get('model_usage') or {}).get('price_basis'))

    def _refinement_source_changed(self,**_):
        if self._refinement_internal:return
        self._refinement_sync()

    def _refinement_sync_source(self):
        s=self.server.state;w=self._refinement_workspace
        source=(w.state['sources'].get(s.rf_source) if w else None) or {}
        prepared=source.get('project',{}).get('stage') in {'prepared_unqualified','edited_unqualified'}
        s.rf_source_qualification=('Prepared starting hypothesis. No refinement has been accepted; calibration, phase assignments and composition require scientific review.' if prepared else '')
        warnings=review_notices(source.get('scientific_warnings',[]))
        if warnings:
            s.rf_source_qualification=(' '.join([s.rf_source_qualification,
                'Starting result requires scientific review: ' + ' '.join(warnings)])).strip()
        s.rf_can_load_baseline=source.get('project',{}).get('stage')=='prepared_unqualified'
        s.rf_source_details=[dict(label='Sample',value=source.get('sample_label','—')),dict(label='Bank',value=source.get('bank') or '—'),dict(label='Prepared GPX' if prepared else 'Published GPX',value=source.get('collection_name','—'))]
        catalog=(source.get('metadata') or {}).get('catalog_context') or {}
        if prepared and isinstance(catalog,dict) and catalog.get('role')=='review_only':
            s.rf_source_details.append(dict(label='Catalog comparison',
                value=catalog.get('comparison_status','unavailable').replace('_',' ')+' · recorded context only'))
            if catalog.get('proposal_title'):
                s.rf_source_details.append(dict(label='Recorded proposal',value=catalog['proposal_title']))
            if catalog.get('comparison_status')=='conflict':
                s.rf_source_qualification+=' '+catalog.get('message','Captured catalog disagreement requires review.')
        exposure_notice=refinement_exposure_notice(source)
        if exposure_notice:s.rf_source_details.append(dict(label='Electrical exposure',value=exposure_notice))
        from gpx_recipe.phase_labels import phase_label
        s.rf_context_atoms=[dict(phase=phase_label(p),atom=a['label'],element=a['element'],adp=a['adp_type'],position_dof=a.get('position_dof'),occupancy=a.get('occupancy')) for p in source.get('context',{}).get('phases',[]) for a in p['atoms']]
        from .instrument_inventory import profile_inventory
        histograms=source.get('context',{}).get('histograms',[])
        physical_banks=(source.get('metadata') or {}).get('physical_banks') or {}
        if not isinstance(physical_banks,dict):physical_banks={}
        s.rf_context_profile_rows=[]
        for hist in histograms:
            inst=hist.get('instrument') or {}
            bank=physical_banks.get(hist.get('name'))
            if bank is None and len(histograms)==1:bank=source.get('bank')
            owner=f"{hist.get('name',hist.get('key','Histogram'))} · physical bank {bank if bank is not None else 'not recorded'} · Type {inst.get('Type','unknown')}"
            for record in profile_inventory(hist):
                s.rf_context_profile_rows.append(dict(id=hist['key']+':'+record['native_key'],histogram=owner,
                    parameter=record['native_key'],value=record['value'],status=record['status'],meaning=record['meaning']))
        self._guided_source_changed()

    def inspect_refinement_project(self,**_):
        s=self.server.state
        if s.rf_busy or not s.rf_source:return
        uid=s.rf_source;workspace=self._refinement_workspace
        owner=object();self._refinement_inspection_owner=owner
        self._refinement_inspecting=True;s.rf_busy=True;s.rf_error='';s.rf_message='Inspecting the starting model without a model call…';s.flush()
        def current():
            return (self._refinement_inspection_owner is owner
                    and self._refinement_workspace is workspace and s.rf_source==uid)
        async def inspect():
            try:
                await asyncio.to_thread(workspace.inspect,uid)
                if current():s.rf_message='Starting model inspected. Atom labels and displacement models are available below the source GPX.'
            except Exception as exc:
                if current():s.rf_error=str(exc)
            finally:
                if self._refinement_inspection_owner is owner:
                    self._refinement_inspecting=False
                    if self._refinement_workspace is workspace:self._refinement_sync();s.flush()
        self._refinement_schedule(inspect(),'radar-refinement-inspect')

    def _refinement_sync_approval(self):
        s=self.server.state;w=self._refinement_workspace
        draft=(w.state['drafts'].get(s.rf_experiment) if w else None) or {}
        if draft.get('source_id')!=s.rf_source or not self._refinement_setup_matches(draft):
            draft={}
        recipe=w.state['recipes'].get(draft.get('approved_recipe')) if w else None
        s.rf_recipe_id=recipe['id'] if recipe else ''
        same_request=draft.get('request')==s.rf_request
        same_request=same_request and self._refinement_setup_matches(draft)
        s.rf_approved=bool(recipe and same_request and recipe['selection_token']==self._refinement_selection_token and draft.get('source_id')==s.rf_source)
        s.rf_plan_ready=bool(same_request and draft.get('status')=='ready' and draft.get('source_id')==s.rf_source)
        s.rf_compatibility_rows=[];s.rf_compatibility_summary='';s.rf_compatibility_blocked=False
        if s.rf_plan_ready and getattr(s,'rf_existing',False):
            from gpx_recipe.compatibility import preview
            try:scope=self._refinement_scope()
            except ValueError as exc:
                s.rf_compatibility_summary=str(exc);s.rf_compatibility_blocked=True
            else:
                sources=[source for source in w.sources(s.rf_experiment) if scope.matches(source)]
                report=preview(sources,draft['context'])
                s.rf_compatibility_rows=report['rows']
                s.rf_compatibility_summary=(f"{report['compatible']} match the recipe model · "
                    f"{report['incompatible']} need a separate recipe · {report['unverified']} not yet checked")
                s.rf_compatibility_blocked=bool(report['incompatible'])
        s.rf_recipe_summary=(f"Recipe {recipe['version']} · {len(recipe['baseline'])} captured results"+(' · future matches included' if recipe['future'] else '')) if recipe else ''
        plan=draft.get('plan') or {}
        s.rf_transfer_notice=(
            'Prepare a recipe for the selected model and setup method to review its scan applicability.' if not plan else
            'This recipe applies only to the exact starting GPX. Select its scan and turn off future enrollment.' if plan.get('source_sha256') else
            'Apply once to the approved scan scope. Every scan must match the held reference model. You are responsible for reference applicability across the selected and enabled future scans.' if plan.get('reference_policy') else
            'The approved stages run independently on each compatible selected scan and any enabled future arrivals. Each scan starts from its own GPX; no model call or previous-scan parameter transfer is needed.')

    def _refinement_sync(self):
        w=self._refinement_workspace;s=self.server.state
        if not w or not s.rf_experiment:
            s.rf_plan_failure_notice=''
            self._sync_recipe_preparation_progress()
            self._clear_refinement_output(clear_trends=True)
            return
        w.lock.acquire()
        self._refinement_internal=True
        try:
            sources=w.sources(s.rf_experiment)
            s.rf_sample_options=[dict(title=label,value=key) for key,label in sorted({v['sample_key']:v['sample_label'] for v in sources}.items(),key=lambda x:x[1])]
            from .refinement_sources import refinement_scan_options
            s.rf_scan_options=refinement_scan_options(sources, s.rf_scans or [])
            s.rf_bank_options=[dict(title='Bank '+b,value=b) for b in sorted({v['bank'] for v in sources if v['bank']})]
            try:
                scope=self._refinement_scope();snapshot,token=w.selection(scope,existing=s.rf_existing,future=s.rf_future)
                selected=[v for v in sources if scope.matches(v)];self._refinement_selection_token=token;s.rf_scope_token=token
                s.rf_scope_rows=[dict(id=v['id'],label=refinement_source_title(v),
                    bank=str(v.get('bank') or 'Not reported'),
                    checksum=str(v.get('source_sha256') or 'Not captured')) for v in selected]
                s.rf_scope_summary=f"{len(selected)} available run results"+(' · matching future arrivals' if s.rf_future else ' · existing scans only')
            except ValueError as exc:selected=[];self._refinement_selection_token='';s.rf_scope_token='';s.rf_scope_summary=str(exc);s.rf_scope_rows=[]
            s.rf_sources=[dict(title=refinement_source_title(v),value=v['id']) for v in sources]
            if s.rf_source not in {v['id'] for v in sources}:s.rf_source=sources[0]['id'] if sources else ''
            self._refinement_sync_source()
            draft=w.state['drafts'].get(s.rf_experiment) or {}
            if draft.get('source_id')!=s.rf_source or not self._refinement_setup_matches(draft):
                draft={}  # A preflight for a different model is not this model's plan.
            s.rf_provider=draft.get('origin') or ('Guided rules · no model call required' if getattr(s,'rf_setup_mode','guided')=='guided' else 'Illumine Luna · lowest reasoning')
            s.rf_draft_status=draft.get('status','');s.rf_busy=draft.get('status')=='busy' or self._refinement_approving or self._refinement_inspecting
            self._refinement_sync_preview(draft)
            if draft.get('request')==s.rf_request and draft.get('error'):s.rf_error=draft['error']
            recipes=[r for r in w.state['recipes'].values() if r['experiment']==s.rf_experiment]
            s.rf_recipe_versions=[dict(title=f"Recipe {r['version']} · {r['plan']['request'][:65]}",value=r['id']) for r in recipes]
            if s.rf_recipe_filter!='all' and s.rf_recipe_filter not in {r['id'] for r in recipes}:
                s.rf_recipe_filter='all'
            s.rf_future_armed=any(r.get('armed') for r in recipes)
            active=[r for r in recipes if r.get('armed')]
            s.rf_active_summary=('Active recipe '+', '.join(str(r['version']) for r in active)+' continues to enroll matching future results. Approving the current form captures its available scans separately.') if active else ''
            jobs=[j for j in w.state['jobs'].values() if j['source']['experiment']==s.rf_experiment
                  and (s.rf_recipe_filter=='all' or s.rf_recipe_filter in j['recipes'])]
            if s.rf_selected_job not in {j['id'] for j in jobs}:self._clear_refinement_output()
            jobs.sort(key=lambda j:(j['source'].get('run_number') or 0,j['queued_utc']),reverse=True)
            version={r['id']:r['version'] for r in recipes}
            reviews={j['id']:refinement_review_status(j.get('result') or {}) for j in jobs}
            s.rf_jobs=[dict(id=j['id'],scan=j['source']['scan_label'],sample=j['source']['sample_label'],bank=j['source'].get('bank'),status=j['status'],
                status_label=('Completed · needs review' if reviews[j['id']]['needs_review'] else
                    'Completed · diagnostics unavailable' if reviews[j['id']]['status']=='unavailable' else 'Completed')
                    if j['status']=='completed' else refinement_activity_label(j,w.runtime.kind),
                needs_review=j['status']=='completed' and reviews[j['id']]['needs_review'],
                review_message=reviews[j['id']]['message'] if j['status'] in {'completed','needs_review'} else j['message'],
                filter_statuses=[j['status']]+(['needs_review'] if j['status']=='completed' and reviews[j['id']]['needs_review'] else []),
                message=j['message'],terminal_galaxy_failure=bool(j.get('terminal_galaxy_failure')),recipe=', '.join(str(version.get(rid,'?')) for rid in j['recipes']),recipe_id=j['recipe_id'],recipe_ids=j['recipes'],has_output=bool((j.get('result') or {}).get('final_view') or (j.get('result') or {}).get('stages'))) for j in jobs]
            completed=sum(j['status']=='completed' for j in jobs)
            terminal={'completed','failed','interrupted','needs_review','needs_recipe'}
            attention=sum(j['status'] in terminal-{'completed'} or (j['status']=='completed' and reviews[j['id']]['needs_review']) for j in jobs)
            processed=sum(j['status'] in terminal for j in jobs)
            running=sum(j['status'] in {'running','recovering'} for j in jobs)
            queued=sum(j['status']=='queued' for j in jobs)
            s.rf_progress_text=(f'{processed} of {len(jobs)} processed · {running} active · {queued} queued · {completed} completed jobs · {attention} need attention' if jobs else 'No refinements started')
            s.rf_progress_percent=round(100*processed/len(jobs)) if jobs else 0
            s.rf_metrics=[dict(label='Available GPXs',value=len(sources)),dict(label='Queued / active',value=queued+running),dict(label='Completed jobs',value=completed),dict(label='Needs attention',value=attention)]
            selected_job = next((j for j in jobs if j['id'] == s.rf_selected_job), None)
            if selected_job and selected_job['status'] in {'queued','running','recovering','paused','interrupted','failed'}:
                s.rf_selected_message = selected_job['message']
                if not s.rf_has_output and not selected_job.get('result'):
                    s.rf_empty_message = refinement_empty_message(selected_job)
            self._refinement_sync_approval()
            self._sync_recipe_preparation_progress()
            s.flush()
        finally:self._refinement_internal=False;w.lock.release()

    def _recipe_preparation_current(self,owner,*,include_request=True):
        s=self.server.state;w=owner['workspace']
        if self._refinement_workspace is not w:return False
        selection=(s.rf_experiment,s.rf_source,s.rf_request,getattr(s,'rf_setup_mode',None))
        if include_request and selection!=owner['selection']:return False
        if not include_request and (selection[:2],selection[3])!=(owner['selection'][:2],owner['selection'][3]):return False
        state=getattr(w,'state',{})
        if owner['source_sha256']:
            current=state.get('sources',{}).get(owner['selection'][1],{})
            if current.get('source_sha256')!=owner['source_sha256']:return False
        if owner.get('generation'):
            draft=state.get('drafts',{}).get(owner['selection'][0],{})
            if draft.get('generation')!=owner['generation']:return False
        return True

    def _sync_recipe_preparation_progress(self):
        s=self.server.state;w=self._refinement_workspace
        owners=getattr(self,'_refinement_preparations',{})
        owner=next((o for o in reversed(list(owners.values())) if self._recipe_preparation_current(o)),None)
        progress=owner.get('progress') if owner else None
        if not progress and any(
                self._recipe_preparation_current(o,include_request=False)
                and o['selection'][2]!=s.rf_request
                and (o.get('progress') or {}).get('status')=='running'
                for o in owners.values()):
            s.rf_preparation_progress=(
                'Finishing preparation of the previous request. Your edited request has not been submitted; '
                'generate it when preparation finishes. No new refinement has been approved.')
            return
        if not progress and w:
            draft=getattr(w,'state',{}).get('drafts',{}).get(s.rf_experiment,{})
            if (draft.get('source_id')==s.rf_source and draft.get('request')==s.rf_request
                    and draft.get('status')!='busy' and self._refinement_setup_matches(draft)):
                progress=copy.deepcopy(draft.get('preparation'))
                if progress and progress.get('generation')!=draft.get('generation'):progress=None
                source=getattr(w,'state',{}).get('sources',{}).get(s.rf_source,{})
                if progress and progress.get('source_sha256')!=source.get('source_sha256'):progress=None
                if progress and draft.get('status')!='busy':progress['status']=draft.get('status')
        delta=max(0.,time.monotonic()-progress['sampled_monotonic']) if owner and progress and progress.get('status')=='running' else 0.
        s.rf_preparation_progress=recipe_preparation_text(progress,elapsed_delta=delta) if progress else ''

    async def _prepare_recipe_with_progress(self,owner):
        """Display host phases while preserving the existing one-call workflow."""
        w=owner['workspace'];experiment,source,request,_=owner['selection']
        loop=asyncio.get_running_loop();token=object()
        owners=getattr(self,'_refinement_preparations',None)
        if owners is None:owners={};self._refinement_preparations=owners
        owners[token]=owner
        owner['progress']=dict(phase='starting',status='running',elapsed_seconds=0.,phase_seconds=0.,sampled_monotonic=time.monotonic())
        def publish(event):
            if owners.get(token) is not owner:return
            if owner.get('generation') not in {None,event['generation']}:return
            owner['generation']=event['generation'];owner['progress']=event
            if self._recipe_preparation_current(owner):
                self._sync_recipe_preparation_progress();self.server.state.flush()
        def progress(event):loop.call_soon_threadsafe(publish,event)
        # A default or restored selector must not silently overwrite a policy
        # requested in chat. A deliberate control edit remains authoritative.
        state=self.server.state
        policy_selection=(getattr(state,'rf_failure_policy','stop'),
                          bool(getattr(state,'rf_failure_policy_explicit',False)))
        options=dict(progress=progress,failure_policy=policy_selection[0]
                     if 'guided' not in owner and policy_selection[1] else None)
        if 'guided' in owner:options['guided']=owner['guided']
        work=asyncio.create_task(asyncio.to_thread(w.prepare,experiment,source,request,**options))
        try:
            if self._recipe_preparation_current(owner):
                self._sync_recipe_preparation_progress();self.server.state.flush()
            while True:
                done,_=await asyncio.wait({work},timeout=REFINEMENT_PROGRESS_SECONDS)
                if self._recipe_preparation_current(owner):
                    self._sync_recipe_preparation_progress();self.server.state.flush()
                if done:
                    draft=work.result()
                    current=(getattr(state,'rf_failure_policy','stop'),
                             bool(getattr(state,'rf_failure_policy_explicit',False)))
                    if (draft and 'guided' not in owner and self._recipe_preparation_current(owner)
                            and current==policy_selection and not policy_selection[1]):
                        state.rf_failure_policy=(draft.get('plan') or {}).get('failure_policy','stop')
                    return draft
        finally:
            owners.pop(token,None)
            # Cancelling this UI waiter cannot cancel an already accepted native
            # inspection/preflight. Consume its eventual exception without
            # letting it publish into a cleared or newer request.
            if not work.done():
                work.add_done_callback(lambda task:task.exception() if not task.cancelled() else None)
            if self._recipe_preparation_current(owner) or self._refinement_workspace is None:
                self._sync_recipe_preparation_progress();self.server.state.flush()

    def answer_recipe_questions(self, answer=None, **_):
        s=self.server.state
        text=str(answer if answer is not None else s.rf_question_answer).strip()
        if s.rf_busy or not s.rf_questions or not text:return
        native_key=re.fullmatch(r'\s*(sig-(?:0|1|2|q))\s*',text,re.I)
        if native_key and any('no sig-3 key' in question for question in s.rf_questions):
            request=re.sub(r'(?<![A-Za-z0-9_])(?:σ|sigma|sig)\s*[-_]?\s*[3₃](?![A-Za-z0-9_])',
                           native_key.group(1).lower(),s.rf_request,flags=re.I)
        else:
            request=s.rf_request+'\n\nClarification for this draft:\n'+text
        s.rf_question_answer=''
        self.generate_refinement_recipe({'experiment':s.rf_experiment,'source':s.rf_source,'request':request})

    def generate_refinement_recipe(self, submission_payload=None, **_):
        s=self.server.state
        if s.rf_busy:return
        payload = submission_payload or {}
        experiment,source,request=(payload.get('experiment',s.rf_experiment),
            payload.get('source',s.rf_source),payload.get('request',s.rf_request))
        if not all(isinstance(v,str) for v in (experiment,source,request)):
            s.rf_error='Choose a representative GPX and describe the refinement';return
        if experiment!=s.rf_experiment or source!=s.rf_source:
            s.rf_error='The selected project changed. Review the source and generate again.';return
        # Capture the exact visible text with the click. A pending text-field
        # update must never cause the server to plan the previous request.
        s.rf_request=request
        if not source or not request.strip():s.rf_error='Choose a representative GPX and describe the refinement';return
        self._refinement_hold_enrollment()
        w=self._refinement_workspace
        owner=dict(workspace=w,selection=(experiment,source,request,getattr(s,'rf_setup_mode',None)),
            source_sha256=getattr(w,'state',{}).get('sources',{}).get(source,{}).get('source_sha256'))
        s.rf_busy=True;s.rf_error='';s.rf_message='';self._refinement_sync_preview({});s.flush()
        async def work():
            try:
                draft=await self._prepare_recipe_with_progress(owner)
                if draft and self._recipe_preparation_current(owner):
                    s.rf_message=('Review every stage and the execution scope before approving.' if draft.get('status')=='ready'
                        else 'Resolve the recipe questions before native preflight and approval.')
            except Exception as exc:
                if self._recipe_preparation_current(owner):
                    s.rf_error=str(exc);s.rf_message='Planning did not complete; no new approval was issued.'
            finally:
                if self._refinement_workspace is w:self._refinement_sync();self._refinement_checkpoint()
                s.flush()
        self._refinement_schedule(work(),'radar-refinement-plan')

    def load_battery_baseline_recipe(self,**_):
        from gpx_recipe.battery.recipes import BASELINE_REQUEST
        s=self.server.state;w=self._refinement_workspace
        if s.rf_busy or not w or not s.rf_source:return
        source=w.state['sources'].get(s.rf_source,{})
        if source.get('project',{}).get('stage')!='prepared_unqualified':
            s.rf_error='Choose the explicitly prepared battery starting model';return
        experiment,source_id=s.rf_experiment,s.rf_source
        self._refinement_hold_enrollment();s.rf_request=BASELINE_REQUEST
        s.rf_busy=True;s.rf_error='';s.rf_message='Checking the baseline recipe against the native model; no model call is made.';s.flush()
        async def work():
            try:
                await asyncio.to_thread(w.prepare,experiment,source_id,BASELINE_REQUEST,template='battery_baseline')
                s.rf_message='Baseline preflight passed. Review both stages and the selected scans before approving.'
            except Exception as exc:s.rf_error=str(exc)
            finally:self._refinement_sync();self._refinement_checkpoint();s.flush()
        self._refinement_schedule(work(),'radar-battery-baseline')

    def reuse_refinement_recipe(self,**_):
        s=self.server.state;w=self._refinement_workspace
        if s.rf_busy or getattr(s,'rf_guided_busy',False) or not s.rf_source or not s.rf_saved_recipe:return
        saved=w.state['recipes'].get(s.rf_saved_recipe)
        if not saved or saved['experiment']!=s.rf_experiment:return
        s.rf_setup_mode='guided' if saved.get('guided') else 'expert'
        experiment,source,recipe_id=s.rf_experiment,s.rf_source,s.rf_saved_recipe
        s.rf_request=saved['plan']['request'];s.rf_busy=True;s.rf_error='';self._refinement_hold_enrollment();s.rf_message='Checking the saved recipe against this source GPX without a model call…';s.flush()
        async def work():
            try:
                draft=await asyncio.to_thread(w.prepare,experiment,source,saved['plan']['request'],reuse_recipe=recipe_id)
                if s.rf_experiment==experiment and s.rf_source==source and draft:
                    self._guided_state=None;self._guided_epoch=uuid.uuid4().hex;self._guided_proposal=None
                    s.rf_guide_question=None;s.rf_guide_complete=False;s.rf_guide_summary=[];s.rf_guide_summary_notice=''
                    s.rf_guide_proposal='';s.rf_guide_can_accept=False
                    self._guided_source_changed()
                    s.rf_message='Saved recipe preflight passed. Review and approve the current scan scope.'
            except Exception as exc:
                if s.rf_experiment==experiment and s.rf_source==source:s.rf_error=str(exc)
            finally:self._refinement_sync();self._refinement_checkpoint();s.flush()
        self._refinement_schedule(work(),'radar-refinement-reuse')

    def approve_refinement_recipe(self,selection_token=None,solver_form=None,**_):
        s=self.server.state;w=self._refinement_workspace
        if s.rf_busy:return
        try:
            self._guard_guided_solver_form(solver_form)
            experiment=s.rf_experiment;draft=copy.deepcopy(w.state['drafts'][experiment]);scope=self._refinement_scope()
            if not self._refinement_setup_matches(draft):raise ValueError('Build and review a recipe using the selected setup method before approving.')
            existing,future=bool(s.rf_existing),bool(s.rf_future)
            before,before_token=w.selection(scope,existing=existing,future=future)
            if selection_token is not None and selection_token!=before_token:raise ValueError('The selected scans changed. Review the updated scope before approving.')
            if draft['source_id']!=s.rf_source or draft['request']!=s.rf_request:raise ValueError('Regenerate the recipe for this representative GPX and request')
        except Exception as exc:s.rf_error=str(exc)
        else:
            self._refinement_approving=True;s.rf_busy=True;s.rf_error='';s.flush()
            async def capture_and_approve():
                try:
                    selected=[v for v in w.sources(experiment) if scope.matches(v) and not v.get('source_sha256')] if existing else []
                    for index,value in enumerate(selected,1):
                        s.rf_message=f'Capturing selected published GPXs · {index} of {len(selected)}';s.flush()
                        material=await asyncio.to_thread(w.runtime.resolve,value);w.observe([material])
                    after,token=w.selection(scope,existing=existing,future=future)
                    initial={v['id']:v['sha256'] for v in before['baseline']};current={v['id']:v['sha256'] for v in after['baseline']}
                    if set(initial)!=set(current) or any(sha and sha!=current[key] for key,sha in initial.items()):
                        raise ValueError('The selected scans changed while their GPXs were captured. Review the updated scope and approve again; no new model call is needed.')
                    if s.rf_experiment!=experiment or self._refinement_scope()!=scope or s.rf_existing!=existing or s.rf_future!=future or s.rf_source!=draft['source_id'] or s.rf_request!=draft['request'] or not self._refinement_setup_matches(draft):
                        raise ValueError('The request or execution scope changed; review it before approving')
                    w.approve(experiment,draft['generation'],scope,existing=existing,future=future,selection_token=token,approver='RADAR-PD interactive approval')
                    s.rf_message='Recipe and scan scope approved. Start the queue when ready.'
                except Exception as exc:s.rf_error=str(exc)
                finally:self._refinement_approving=False;self._refinement_sync();self._refinement_checkpoint();s.flush()
            self._refinement_schedule(capture_and_approve(),'radar-refinement-approve')
        s.flush()

    def start_refinement_queue(self,solver_form=None,**_):
        s=self.server.state
        try:
            self._guard_guided_solver_form(solver_form)
            self._refinement_sync_approval()
            if not s.rf_approved:raise ValueError('Review and approve the current recipe and execution scope')
            self._refinement_workspace.start(s.rf_recipe_id,self._refinement_selection_token)
            s.rf_mode='results';s.rf_error='';s.rf_message='Recipe submitted. See Results for progress and verified outputs. Original RADAR-PD results are preserved.'
            self._refinement_sync();self._refinement_checkpoint();self._refinement_start_pump()
        except Exception as exc:s.rf_error=str(exc)
        s.flush()

    def _refinement_start_pump(self):
        if self._refinement_queue_task and not self._refinement_queue_task.done():return
        self._refinement_queue_task=self._refinement_schedule(self._refinement_pump(),'radar-refinement-queue')

    async def _refinement_pump(self):
        w=self._refinement_workspace;s=self.server.state
        if not w:return
        lanes=[];last_progress=None;deferred_completion=False
        def current():return self._refinement_workspace is w
        def checkpoint_completion():
            nonlocal deferred_completion
            with w.lock:
                next_claim=(getattr(getattr(w,'runtime',None),'kind',None)=='galaxy' and
                    any(j['status'] in {'queued','recovering'} for j in w.state['jobs'].values()))
            if next_claim:
                # run_next's mandatory claim checkpoint contains this completed
                # receipt too. Do not serialize a redundant full upload first.
                deferred_completion=True
            else:
                deferred_completion=False;self._refinement_checkpoint()
        def sync_progress(*,force=False):
            nonlocal last_progress
            if not current() or not w.lock.acquire(blocking=force):return
            try:
                if not current():return
                # Poll only queue metadata. Refresh forms on a real change;
                # result files and plots are loaded once when a job finishes.
                progress=(s.rf_experiment,tuple((j['id'],j['status'],j.get('message'),j.get('attempts'))
                    for j in w.state['jobs'].values() if j['source']['experiment']==s.rf_experiment))
                if progress!=last_progress:
                    self._refinement_sync();last_progress=progress
            finally:w.lock.release()
        s.rf_queue_running=True;s.flush()
        try:
            async def lane():
                while current():
                    task=asyncio.create_task(asyncio.to_thread(w.run_next),name='radar-refinement-worker')
                    try:
                        while not task.done():
                            # wait() leaves the scientific worker running on a
                            # timeout; wait_for() would cancel its async owner.
                            await asyncio.wait({task},timeout=REFINEMENT_PROGRESS_SECONDS)
                            if not current():return
                            if not task.done():sync_progress()
                        job=await task
                    finally:
                        # A native thread may still finish its durable dispatch,
                        # but no detached async task may update a cleared view
                        # or claim another queued scan after cancellation.
                        if not task.done():task.cancel()
                        await asyncio.gather(task,return_exceptions=True)
                    if not current():return
                    if job is None:return
                    sync_progress(force=True);checkpoint_completion()
                    if getattr(self,'_battery_portfolio_token',None):
                        try:self._battery_portfolio_sync()
                        except Exception as exc:s.battery_error=str(exc)
                    if job['source']['experiment']==s.rf_experiment and (s.rf_follow or not s.rf_selected_job or s.rf_selected_job==job['id']):
                        await self._select_refinement_job(job['id'])
                    elif job['source']['experiment']==s.rf_experiment and job['status']=='completed':
                        # Series trends follow completed arrivals independently
                        # of which individual fit the user has pinned.
                        self._refinement_trend_changed();s.flush()
            lanes=[asyncio.create_task(lane(),name='radar-refinement-lane') for _ in range(getattr(w,'parallel_jobs',1))]
            await asyncio.gather(*lanes)
        except Exception as exc:
            if current():s.rf_error=str(exc)
        finally:
            for task in lanes:
                if not task.done():task.cancel()
            await asyncio.gather(*lanes,return_exceptions=True)
            if current():
                if deferred_completion:self._refinement_checkpoint()
                s.rf_queue_running=False;s.flush()

    def _refinement_checkpoint(self):
        w=self._refinement_workspace
        if w is None:return
        owner=getattr(self,'_refinement_checkpoint_workspace',None)
        self._refinement_checkpoint_dirty=True
        if self._refinement_checkpoint_task and not self._refinement_checkpoint_task.done() and owner is w:return
        self._refinement_checkpoint_workspace=w
        async def work():
            try:
                while (self._refinement_checkpoint_dirty and self._refinement_workspace is w
                       and self._refinement_checkpoint_workspace is w):
                    self._refinement_checkpoint_dirty=False
                    await asyncio.to_thread(w.checkpoint)
            except Exception as exc:
                if self._refinement_workspace is w and self._refinement_checkpoint_workspace is w:
                    self.server.state.rf_error='The local receipt is saved, but Galaxy session backup failed: '+str(exc);self.server.state.flush()
        self._refinement_checkpoint_task=self._refinement_schedule(work(),'radar-refinement-checkpoint')

    def pause_refinement_queue(self,**_):
        self._refinement_workspace.pause(self.server.state.rf_experiment);self.server.state.rf_message='Queued work paused and future enrollment stopped. Active native jobs will finish.';self._refinement_sync();self._refinement_checkpoint()

    def resume_refinement_queue(self,**_):
        self._refinement_workspace.resume_queue(self.server.state.rf_experiment);self._refinement_sync();self._refinement_start_pump()

    def retry_refinement_job(self,**_):
        try:self._refinement_workspace.retry(self.server.state.rf_selected_job);self._refinement_sync();self._refinement_start_pump()
        except Exception as exc:self.server.state.rf_error=str(exc);self.server.state.flush()

    def select_refinement_job(self,uid,**_):
        self.server.state.rf_follow=False
        self._refinement_schedule(self._select_refinement_job(str(uid)),'radar-refinement-select')

    def recover_refinement_output(self,**_):
        s=self.server.state;w=self._refinement_workspace;uid=s.rf_selected_job
        job=w.state['jobs'].get(uid) if w else None
        if s.rf_recovering or not job or not job.get('remote_action') or not job.get('result'):
            return
        experiment=s.rf_experiment
        owner=object();self._refinement_recovery_owner=owner
        def current():return (self._refinement_recovery_owner is owner and self._refinement_workspace is w
                              and s.rf_selected_job==uid and s.rf_experiment==experiment)
        s.rf_recovering=True;s.rf_error='';s.rf_selected_message='Recovering the existing Galaxy output; no refinement is being rerun.';s.flush()
        async def recover():
            try:
                await asyncio.to_thread(w.recover_job_artifacts,uid)
                if current():
                    await self._select_refinement_job(uid,show_fit=True)
            except Exception as exc:
                if current():
                    s.rf_error='Could not recover the existing Galaxy output: '+str(exc)+'. Check the saved job and artifacts in Galaxy History; no refinement was rerun.'
            finally:
                if current():
                    self._refinement_recovery_owner=None;s.rf_recovering=False;s.flush()
        self._refinement_schedule(recover(),'radar-refinement-recover-output')

    def select_refinement_trend_point(self,event,**_):
        """Open only the checkpoint represented by the clicked, current point."""
        s=self.server.state;w=self._refinement_workspace
        if not w or s.rf_result_tab!='trends' or not isinstance(event,dict):return
        points=event.get('points') or []
        if not isinstance(points,list):return
        point=points[0].get('customdata') if points and isinstance(points[0],dict) else None
        if not isinstance(point,dict) or not isinstance(point.get('job_id'),str):return
        job=w.state['jobs'].get(point.get('job_id'))
        if not job or job['source']['experiment']!=s.rf_experiment:return
        rid=point.get('recipe_id');stage=point.get('stage')
        result=job.get('result') or {}
        item=next((row for row in result.get('stages',[]) if row['id']==stage),{})
        view=result.get('final_view') if stage=='final' else item.get('view')
        valid=(rid in job['recipes'] and (s.rf_recipe_filter=='all' or rid==s.rf_recipe_filter)
               and point.get('trend_stage')==s.rf_trend_stage
               and point.get('source_sha256')==job['source'].get('source_sha256')
               and bool(view) and point.get('view_sha256')==(result.get('files') or {}).get(view))
        if not valid:
            s.rf_message='This trend has changed. Select a point from the updated plot.';s.flush();return
        s.rf_follow=False
        self._refinement_schedule(self._select_refinement_job(job['id'],requested_stage=stage,show_fit=True),
                                  'radar-refinement-trend-select')

    def _read_refinement_view(self,job,name):
        path,expected,stamp=_refinement_view_reference(job,name)
        from .refinement_sources import file_sha
        # A reset replaces this dictionary while an old background read may
        # still finish. Keep that late result out of the new workspace cache.
        cache=self._refinement_view_cache
        if stamp not in cache:
            if file_sha(path)!=expected:raise ValueError('The saved refinement view changed; recover its original output')
            cache[stamp]=json.loads(path.read_text())
            if len(cache)>30:cache.pop(next(iter(cache)))
        return cache[stamp]

    def _read_refinement_trend_view(self,job,name):
        """Reuse verified compact records without retaining full curve arrays."""
        from gpx_recipe.worker import trend_view
        _,_,stamp=_refinement_view_reference(job,name)
        cache=getattr(self,'_refinement_trend_cache',None)
        if cache is None:
            cache=self._refinement_trend_cache={};self._refinement_trend_cache_bytes=0
        if stamp in cache:
            item=cache.pop(stamp);cache[stamp]=item
            return item[0]
        compact=copy.deepcopy(trend_view(self._read_refinement_view(job,name)))
        if _refinement_view_reference(job,name)[2]!=stamp:
            raise ValueError('The saved refinement view changed during trend preparation')
        if cache is not self._refinement_trend_cache:return compact
        size=len(json.dumps(compact,separators=(',',':'),allow_nan=False).encode('utf-8'))
        if size<=REFINEMENT_TREND_CACHE_BYTES:
            cache[stamp]=(compact,size);self._refinement_trend_cache_bytes+=size
            while len(cache)>REFINEMENT_TREND_CACHE_ENTRIES or self._refinement_trend_cache_bytes>REFINEMENT_TREND_CACHE_BYTES:
                _,old_size=cache.pop(next(iter(cache)))
                self._refinement_trend_cache_bytes-=old_size
        return compact

    async def _select_refinement_job(self,uid,*,requested_stage=None,show_fit=False):
        s=self.server.state;w=self._refinement_workspace
        if uid!=getattr(s,'rf_selected_job',''):
            self._refinement_recovery_owner=None;s.rf_recovering=False
        owner=object();self._refinement_selection_owner=owner
        if not uid:
            self._clear_refinement_output();s.flush();return
        if w is None:return
        job=w.state['jobs'].get(uid)
        if not job or job['source']['experiment']!=s.rf_experiment:return
        if getattr(s,'rf_recipe_filter','all')!='all' and s.rf_recipe_filter not in job['recipes']:return
        experiment=s.rf_experiment
        def current():return (self._refinement_workspace is w and s.rf_selected_job==uid
            and s.rf_experiment==experiment and self._refinement_selection_owner is owner
            and (getattr(s,'rf_recipe_filter','all')=='all' or s.rf_recipe_filter in job['recipes'])
            and w.state['jobs'].get(uid) is job)
        # Release the old curve before assigning a new scan's heading. Keep
        # visibility false across every awaited recovery or baseline read.
        s.rf_has_output=False;s.rf_fit=figure_json(empty_figure('Loading the selected verified fit'))
        s.rf_empty_message='Loading the selected refinement and checking its saved outputs.'
        s.rf_selected_job=uid;s.rf_selected_title=refinement_result_title(job,w.state.get('recipes',{}))
        s.rf_selected_message=job['message'];s.rf_error='';s.rf_stage='final';s.rf_has_output=False;s.rf_output_provenance='';s.rf_parameter_warnings=[]
        # A running scan or a slow artifact recovery must not inherit another
        # scan's parameter table or downloads under its new heading.
        s.rf_parameters=[];s.rf_parameter_notice='';s.rf_stages=[];s.rf_histograms=[];s.rf_histogram=''
        s.rf_downloads=[];s.rf_download='';s.rf_rwp_summary='';s.rf_fit_notice=''
        s.rf_convergence_notice='';s.rf_exposure_notice=refinement_exposure_notice(job['source'])
        s.rf_expanded=False
        result=job.get('result') or {};s.rf_can_open_gsas=False;s.rf_open_gsas_label='Open selected verified GPX in GSAS-II'
        s.rf_recovery_available=bool(job.get('remote_action') and result.get('status') in {'completed','needs_review'})
        s.flush()
        if result and not Path(result.get('directory','')).is_dir() and job.get('remote_action'):
            try:
                await asyncio.to_thread(w.recover_job_artifacts,uid)
                if not current():return
                result=job['result']
            except Exception as exc:
                if not current():return
                s.rf_error=str(exc)
        stages=result.get('stages') or []
        recipe_plan=(w.state.get('recipes',{}).get(job.get('recipe_id'),{}) or {}).get('plan')
        positions=refinement_stage_positions(result,recipe_plan)
        s.rf_stages=([dict(title='Final refined result',value='final')] if result.get('final_view') else [])+[
            dict(title=(f"{positions[v['id']]}. " if v['id'] in positions else '')+v['title'],value=v['id']) for v in stages]
        if requested_stage is not None and requested_stage not in {row['value'] for row in s.rf_stages}:
            s.rf_error='This checkpoint is no longer available. Refresh the trend and choose a current point.';s.flush();return
        baseline=None
        if s.rf_stages:
            if requested_stage is not None:s.rf_stage=requested_stage
            elif not result.get('final_view'):s.rf_stage=s.rf_stages[-1]['value']
            try:
                baseline=await asyncio.to_thread(self._read_refinement_view,job,result['baseline_view'])
                if not current():return
                source=job['source']
                current_source=w.state.get('sources',{}).get(source.get('id'),source)
                if current_source.get('source_sha256')==source.get('source_sha256'):
                    source=current_source
                s.rf_histograms=refinement_histogram_options(baseline,source)
                s.rf_histogram=s.rf_histograms[0]['value']
                if all(h.get('fit_statistics',{}).get('calculation_status')=='not_yet_evaluated' for h in baseline['histograms']):
                    s.rf_display='polished'
            except Exception as exc:
                if not current():return
                s.rf_error=('Could not open the saved fit artifact: '+str(exc)+
                    ('. Use Recover saved output to recheck the existing Galaxy job; no refinement will be rerun.' if job.get('remote_action') else '. Restore the saved workspace and its artifacts; no refinement was rerun.'))
                s.rf_has_output=False;baseline=None
        stage_labels={v['gpx']:(f"Stage {positions[v['id']]} GPX" if v['id'] in positions else 'Retained stage GPX')+
                      f" · {v['title']}" for v in stages}
        s.rf_downloads=[dict(title=('Final refined GPX' if name==result.get('final_gpx') else stage_labels.get(name,name)),value=name,
            filename=refinement_artifact_filename(job,name,w.state.get('recipes',{})))
            for name in sorted(result.get('files',{})) if name.endswith('.gpx') or name in ['refine.py','polished.execution.json','plan.json','approval.json']]
        selected_gpx=(result.get('final_gpx') if s.rf_stage=='final' else
                      next((row['gpx'] for row in stages if row['id']==s.rf_stage),None))
        s.rf_download=selected_gpx or (s.rf_downloads[0]['value'] if s.rf_downloads else '')
        if result:s.rf_selected_message=refinement_status_message(result,baseline,source=job['source'])
        if not current():return
        s.rf_has_output=baseline is not None
        if not s.rf_has_output:
            s.rf_empty_message=refinement_empty_message(job,unavailable=bool(s.rf_error))
        if show_fit and s.rf_has_output:s.rf_result_tab='fit'
        self._refinement_plot_changed();self._refinement_trend_changed();s.flush()

    def _refinement_stage_changed(self,**_):
        """Default the download to the stage the user just selected."""
        s=self.server.state;w=self._refinement_workspace
        job=w.state['jobs'].get(s.rf_selected_job) if w else None
        if job and job['source']['experiment']==s.rf_experiment:
            result=job.get('result') or {}
            name=(result.get('final_gpx') if s.rf_stage=='final' else
                  next((row.get('gpx') for row in result.get('stages',[]) if row['id']==s.rf_stage),None))
            if name and name in result.get('files',{}):
                s.rf_download=name
        self._refinement_plot_changed()

    def _refinement_plot_changed(self,**_):
        s=self.server.state;w=self._refinement_workspace
        if not w or not s.rf_has_output:return
        job=w.state['jobs'].get(s.rf_selected_job)
        if not job or job['source']['experiment']!=s.rf_experiment:
            self._clear_refinement_output();return
        fields=('rf_selected_job','rf_experiment','rf_stage','rf_histogram','rf_axis','rf_display','rf_zoom')
        selected=tuple(getattr(s,key,None) for key in fields)
        published_result=job.get('result');result=published_result or {}
        publication={key:copy.deepcopy(result.get(key)) for key in
                     ('source_sha256','status','execution','files','stages','final_gpx','final_view','output_sha256')}
        def current():
            return (self._refinement_workspace is w and w.state['jobs'].get(selected[0]) is job
                    and job.get('result') is published_result
                    and all(result.get(key)==value for key,value in publication.items())
                    and selected==tuple(getattr(s,key,None) for key in fields))
        try:
            name=result.get('final_view') if s.rf_stage=='final' else next((v['view'] for v in result.get('stages',[]) if v['id']==s.rf_stage),None)
            if not name:raise ValueError('Choose a verified completed stage to inspect its parameters')
            baseline=self._read_refinement_view(job,result['baseline_view']);view=self._read_refinement_view(job,name)
            rows=parameter_table(view);parameter_notice=''
            if result.get('execution'):
                try:
                    recipe=w.state.get('recipes',{}).get(job.get('recipe_id'),{})
                    expected_plan=plan_hash(recipe['plan']) if recipe.get('plan') else None
                    if not expected_plan or (recipe.get('approval') or {}).get('approved_plan_sha256')!=expected_plan:
                        raise ValueError('The saved recipe has no matching approval for these execution parameters')
                    execution=self._read_refinement_view(job,result['execution'])
                    extra,parameter_notice=execution_parameters(view,result,execution,s.rf_stage,
                        source_sha=job['source'].get('source_sha256'),
                        plan_sha=expected_plan,
                        context=job['source'].get('context') or recipe.get('context'))
                    rows=parameter_table(view,extra)
                except (OSError,ValueError,KeyError,TypeError) as exc:
                    parameter_notice='Additional execution parameters unavailable: '+str(exc)
            if not current():return
            histogram=s.rf_histogram
            histogram_label=next((item['title'] for item in s.rf_histograms if item['value']==histogram),None)
            fig,notice=fit_figure(baseline,view,histogram=histogram,axis=s.rf_axis,display=s.rf_display,reset=s.rf_zoom,
                                 histogram_label=histogram_label,
                                 starting_label='Starting structural model' if job['source'].get('model_checkpoint') else 'Starting model')
            s.rf_fit=figure_json(fig);s.rf_fit_notice=notice.get('notice','')
            s.rf_rwp_summary=refinement_rwp_summary(notice)
            s.rf_parameter_warnings=refinement_parameter_warnings(view)
            s.rf_convergence_notice=convergence_notice(view)
            if s.rf_stage=='final':
                recipe=w.state.get('recipes',{}).get(job.get('recipe_id'),{})
                criteria=final_stage_criterion(result,recipe.get('plan'))
                if retain_review_evidence(result,view,criteria):
                    w.save();self._refinement_sync()
            s.rf_output_provenance=refinement_output_provenance(result,s.rf_stage,
                (w.state.get('recipes',{}).get(job.get('recipe_id'),{}) or {}).get('plan'))
            s.rf_can_open_gsas=bool(selected_refinement_dataset(result,s.rf_stage))
            s.rf_open_gsas_label=('Open final refined GPX in GSAS-II' if s.rf_stage=='final' else 'Open selected verified stage in GSAS-II')
            labels={'refined':'Refined','refined_in_prior_stage':'Refined earlier; held now','fixed':'Held','fixed_by_model':'Fixed by model','derived':'Derived','configured':'Released; not estimated','unknown':'Not estimated'}
            s.rf_parameter_notice=parameter_notice
            s.rf_parameters=[dict(p,label=refinement_parameter_label(p,job['source']),value_display=f"{p['value']:.8g}",sigma_display=f"{p['sigma']:.3g}" if p.get('sigma') is not None else '—',status_display=labels.get(p['status'],p['status'].replace('_',' ')),stage=p.get('refined_stage') or s.rf_stage) for p in rows]
        except Exception as exc:
            if not current():return
            s.rf_error=str(exc);s.rf_fit=figure_json(empty_figure('The verified fit view is unavailable'))
            s.rf_convergence_notice='';s.rf_parameter_warnings=[];s.rf_parameters=[];s.rf_parameter_notice=''
            s.rf_rwp_summary='';s.rf_fit_notice='';s.rf_output_provenance='';s.rf_can_open_gsas=False

    def _refinement_trend_changed(self,**_):
        s=self.server.state;w=self._refinement_workspace
        if not w:return
        try:
            rows=[];eligible=0;no_final=0;missing_stage=0;unavailable=0
            jobs=[job for job in w.state['jobs'].values()
                  if job['source']['experiment']==s.rf_experiment
                  and (s.rf_recipe_filter=='all' or s.rf_recipe_filter in job['recipes'])]
            stage_options={'final':dict(title='Final recipe output',recipe_id=None,stage_id=None)}
            for job in jobs:
                rid=s.rf_recipe_filter if s.rf_recipe_filter!='all' else job['recipe_id']
                recipe=w.state['recipes'].get(rid,{})
                result=job.get('result') or {}
                positions=refinement_stage_positions(result,recipe.get('plan'))
                for stage in result.get('stages',[]):
                    # Stage IDs are only unique within one recipe. Do not
                    # combine unrelated "stage1" checkpoints in one trend.
                    key=json.dumps([rid,stage['id']],separators=(',',':'))
                    number=f"{positions[stage['id']]}. " if stage['id'] in positions else ''
                    title=f"Recipe {recipe.get('version',rid)} · {number}{stage.get('title') or stage['id']}"
                    stage_options.setdefault(key,dict(title=title,recipe_id=rid,stage_id=stage['id']))
            selected_stage=getattr(s,'rf_trend_stage','final')
            selection_notice=''
            if selected_stage not in stage_options:
                legacy=[key for key,value in stage_options.items() if value['stage_id']==selected_stage]
                selected_stage=legacy[0] if len(legacy)==1 else 'final'
                s.rf_trend_stage=selected_stage
                if not legacy:selection_notice=' The previous stage is unavailable in this selection; showing final outputs.'
                elif len(legacy)>1:selection_notice=' Choose the recipe-specific retained stage above; stage names differ between recipes.'
            s.rf_trend_stage_options=[dict(value=key,title=value['title']) for key,value in stage_options.items()]
            selection=stage_options[selected_stage]
            selected_jobs=[job for job in jobs if selection['recipe_id'] is None or selection['recipe_id'] in job['recipes']]
            for job in selected_jobs:
                if job['status'] not in {'completed','needs_review'}:continue
                eligible+=1
                result=job.get('result') or {}
                rid=selection['recipe_id'] or (s.rf_recipe_filter if s.rf_recipe_filter!='all' else job['recipe_id'])
                try:
                    compact=result.get('trend_views') or {}
                    if selected_stage=='final':
                        if not result.get('final_view') and not compact.get('final'):
                            if result.get('final_gpx'):unavailable+=1
                            else:no_final+=1
                            continue
                        final=compact.get('final') or self._read_refinement_trend_view(job,result['final_view'])
                    else:
                        stage=next((r for r in result.get('stages',[]) if r['id']==selection['stage_id']),None)
                        if not stage:
                            missing_stage+=1
                            continue
                        final=self._read_refinement_trend_view(job,stage['view'])
                    baseline=compact.get('baseline') or self._read_refinement_trend_view(job,result['baseline_view'])
                    view=result.get('final_view') if selected_stage=='final' else stage['view']
                    point=dict(job_id=job['id'],recipe_id=rid,stage=selection['stage_id'] or 'final',
                        trend_stage=selected_stage,source_sha256=job['source'].get('source_sha256'),
                        view_sha256=(result.get('files') or {}).get(view))
                    rows.append(dict(id=job['id'],source=job['source'],recipe_id=rid,recipe_label='Recipe '+str(w.state['recipes'][rid]['version']),baseline=baseline,final=final,
                        review=refinement_review_status(result),trend_point=point))
                except (OSError,ValueError,KeyError):unavailable+=1
            s.rf_trend_notice=f"{len(rows)} of {eligible} processed results shown for {selection['title']}."+selection_notice
            if selected_stage!='final':s.rf_trend_notice+=' Retained stages are intermediate checkpoints, not accepted final refinements.'
            if no_final:s.rf_trend_notice+=f' {no_final} result(s) have no accepted final GPX. Select a retained stage above to inspect their earlier fits.'
            if missing_stage:s.rf_trend_notice+=f' {missing_stage} result(s) do not contain this stage.'
            if unavailable:s.rf_trend_notice+=f' {unavailable} saved result(s) could not be loaded. Recover their saved artifacts.'
            options={'rwp':'Rwp · original and polished'}
            for row in rows:
                for p in row['final'].get('parameters',[]):
                    if p['kind']=='weight':options['phase_fractions']='Modeled crystalline phase fractions'
                    options[p['key']]=refinement_parameter_label(p,row['source'])+(f" ({p['unit']})" if p.get('unit') else '')
            s.rf_trend_metrics=[dict(title=v,value=k) for k,v in options.items()]
            s.rf_trend_axes=refinement_axis_options([r['source'] for r in rows])
            if s.rf_trend_metric not in options:s.rf_trend_metric='rwp'
            if s.rf_trend_metric in {'rwp','phase_fractions'}:s.rf_trend_display='absolute'
            if s.rf_trend_axis not in {v['value'] for v in s.rf_trend_axes}:s.rf_trend_axis='run_number'
            figure=trend_figure(rows,metric=s.rf_trend_metric,x_key=s.rf_trend_axis,display=s.rf_trend_display,
                show_temperature_span=getattr(s,'rf_trend_temperature_span',True))
            if not rows:
                message=('No accepted final GPX. Select a retained stage above.' if no_final else
                         'Saved result files are unavailable. Recover their artifacts.' if unavailable else
                         'This stage is absent from the processed results.' if missing_stage else
                         'Waiting for a completed refinement in this selection.' if any(job['status'] in {'queued','running','submitting'} for job in selected_jobs) else
                         'No processed refinements in this selection.')
                figure=empty_figure(message)
            if (figure.layout.meta or {}).get('temperature_spans'):
                s.rf_trend_notice+=' Horizontal bars show the recorded within-scan temperature range, not a 1σ uncertainty.'
            references=(figure.layout.meta or {}).get('references',[])
            if references:
                s.rf_trend_notice+=' Reference by group: '+'; '.join(row['description'] for row in references)+'. '
                s.rf_trend_notice+=('The reference follows the lowest available scan number and may change when an earlier result arrives.'
                    if all(row['run_number'] is not None for row in references) else
                    'The reference follows the available result ordering and may change when earlier results arrive.')
            s.rf_trend=figure_json(figure)
        except Exception as exc:s.rf_error=str(exc);s.rf_trend=figure_json(empty_figure(str(exc)))

    def download_refinement_artifact(self,**_):
        s=self.server.state
        try:
            job=self._refinement_workspace.state['jobs'][s.rf_selected_job];result=job['result'];name=s.rf_download
            if name not in {v['value'] for v in s.rf_downloads} or name not in result.get('files',{}):raise ValueError('Choose a verified output artifact')
            verify_result_files(result['directory'],result);path=Path(result['directory'])/name
            self.download_file(refinement_artifact_filename(job,name,self._refinement_workspace.state.get('recipes',{})),
                               'application/octet-stream',path.read_bytes())
        except Exception as exc:s.rf_error=str(exc);s.flush()

    def open_refinement_in_gsasii(self,**_):
        s=self.server.state
        if s.gsasii_session_status in {'starting','ready'}:
            return
        job=self._refinement_workspace.state['jobs'].get(s.rf_selected_job)
        if not job or not job.get('result'):
            s.rf_error='Select a verified refinement result before opening GSAS-II.';s.flush();return
        dataset=selected_refinement_dataset(job['result'],s.rf_stage)
        if not dataset:
            s.rf_error='This stage has no published Galaxy GPX. Choose a published verified stage.';s.flush();return
        from .galaxy_service import GSASII_INTERACTIVE_TOOL_ID
        name='Verified refinement '+s.rf_stage+': '+job['source']['scan_label']
        s.rf_error='';s.gsasii_session_status='starting';s.gsasii_launch_url=''
        s.gsasii_status_message='Submitting the selected verified GPX and waiting for a GSAS-II desktop.';s.flush()
        async def launch():
            try:
                action=await self._submit_utility_action(tool_id=GSASII_INTERACTIVE_TOOL_ID,name=name,
                    inputs={'project_source|source_kind':'single','project_source|gpx_project':{'dataset_id':dataset}},
                    associated_run_uid=job['source'].get('record_uid'))
                if action is None:
                    raise RuntimeError(s.error_message or 'Galaxy did not confirm the GSAS-II launch. Check Galaxy History before trying again; the session may exist.')
            except Exception as exc:
                s.rf_error=str(exc);s.gsasii_session_status='error';s.gsasii_status_message=str(exc);s.flush()
        self._schedule_utility(launch(),'radar-polished-gsasii')
