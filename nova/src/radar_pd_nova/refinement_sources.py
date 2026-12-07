"""Published-GPX discovery and explicit experiment/sample/scan scope.

This module never unpickles a project. The scientific worker owns GPX inspection.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


@dataclass(frozen=True)
class RefinementScope:
    experiment: str
    mode: str = 'all'
    samples: tuple[str, ...] = ()
    scans: tuple[str, ...] = ()
    banks: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.experiment or self.mode not in {'all', 'samples', 'scans'}:
            raise ValueError('Choose an experiment and a valid refinement scope')
        for name in ('samples', 'scans', 'banks'):
            object.__setattr__(self, name, tuple(sorted(set(str(x) for x in getattr(self, name) if str(x)))))
        if self.mode == 'samples' and not self.samples:
            raise ValueError('Select at least one sample')
        if self.mode == 'scans' and not self.scans:
            raise ValueError('Select at least one scan')

    def matches(self, source: dict) -> bool:
        return (source['experiment'] == self.experiment
                and (not self.banks or str(source.get('bank', '')) in self.banks)
                and (self.mode != 'samples' or source.get('sample_key') in self.samples)
                and (self.mode != 'scans' or published_selection_key(source) in self.scans
                     or source.get('scan_key') in self.scans))

    def to_dict(self):
        return asdict(self)

    @property
    def signature(self):
        return digest(self.to_dict())


def published_selection_key(source: dict) -> str:
    """Pin new UI selections to one publication, not every reduction of a run.

    Unprefixed logical scan keys remain readable for already saved recipes.
    Their representation and signatures are deliberately unchanged.
    """
    return 'source:' + str(source['id'])


def refinement_source_title(source: dict) -> str:
    from .scan_conditions import condition_display, qualified_metadata
    title=f"{source['scan_label']} · {source['sample_label']}"
    temperature=qualified_metadata(source.get('metadata') or {}).get('temperature')
    title+=' · '+(condition_display(temperature, 'Temperature') or 'Temperature not recorded')
    if source.get('explicit_checkpoint'):
        title+=' · candidate '+str(source.get('collection_name') or source['id'])
    return title


def refinement_scan_options(sources: list[dict], selected=()) -> list[dict]:
    options = [dict(title=refinement_source_title(s),
                    value=published_selection_key(s)) for s in sources]
    for key in dict.fromkeys(selected):
        if str(key).startswith('source:'):
            continue
        matches = [s for s in sources if s.get('scan_key') == key]
        if matches:
            options.append(dict(value=key, title=(
                f"{matches[0]['scan_label']} · saved scan selection "
                f"({len(matches)} {'result' if len(matches) == 1 else 'results'})")))
    return options


def experiment_key(history: str, instrument: str, ipts: str, *, record_uid='') -> str:
    if instrument and ipts:
        return digest([history, str(instrument).upper(), str(ipts).upper()])[:24]
    return digest([history, 'single', record_uid])[:24]


def retained_fallback_group(source: dict, prior: dict, history: str) -> dict | None:
    """Retain a legacy pending-handle group only for its exact publication.

    Recipe scopes refer to the original group and scan keys. Acknowledging a
    Galaxy job does not change that science, and must not rewrite those scopes.
    This does not join publications by run name, sample, or similar metadata.
    """
    pending = prior.get('fallback_record_uid') or prior.get('record_uid')
    job = source.get('galaxy_job_id')
    if (not isinstance(pending, str) or not pending.startswith('pending-')
            or not job or prior.get('galaxy_job_id') != job
            or source.get('id') != prior.get('id')
            or prior.get('experiment') != experiment_key(history, '', '', record_uid=pending)
            or source.get('experiment') != experiment_key(history, '', '', record_uid=job)):
        return None
    for key in ('collection_id', 'collection_name', 'internal_source_sha256',
                'published_sha256', 'source_sha256'):
        if not source.get(key) or source[key] != prior.get(key):
            return None
    if (not re.fullmatch(r'[a-f0-9]{64}', str(source['published_sha256']))
            or source['source_sha256'] != source['published_sha256']
            or source.get('run_number') != prior.get('run_number')
            or source.get('bank') != prior.get('bank')
            or (source.get('metadata') or {}).get('product_id') != (prior.get('metadata') or {}).get('product_id')):
        return None
    old_sample, new_sample = prior.get('sample_key'), source.get('sample_key')
    if old_sample != new_sample and (old_sample, new_sample) != ('scan:' + pending, 'scan:' + job):
        return None
    if not prior.get('scan_key'):
        return None
    return dict(experiment=prior['experiment'], experiment_label=prior.get('experiment_label') or source['experiment_label'],
                scan_key=prior['scan_key'], sample_key=old_sample, fallback_record_uid=pending)


def _inside(root: Path, value: Any) -> Path | None:
    if not value:
        return None
    target = (root / str(value)).resolve()
    if not target.is_relative_to(root) or not target.is_file() or target.suffix.lower() != '.gpx':
        return None
    return target


def checkpoint_selection_key(project: dict) -> str:
    """Bind a choice to a publication and its exact model bytes, not list order."""
    return digest({key: project.get(key) for key in (
        'sha256', 'source_sha256', 'published_sha256', 'collection_name',
        'collection_path', 'stage', 'status')})


def _checkpoint_choices(projects: list[dict]) -> list[dict]:
    choices = {}
    for project in projects:
        name = project.get('collection_name')
        path = project.get('collection_path')
        if (project.get('status') not in {'accepted', 'checkpoint'}
                or not isinstance(project.get('stage'), str) or not project['stage']
                or not all(re.fullmatch(r'[a-f0-9]{64}', str(project.get(key) or ''))
                           for key in ('sha256', 'published_sha256'))
                or not isinstance(name, str) or not name.endswith('.gpx')
                or Path(name).name != name or '\\' in name):
            continue
        if path and (not isinstance(path, str) or Path(path).is_absolute()
                     or '..' in Path(path).parts or '\\' in path or Path(path).name != name):
            continue
        key = checkpoint_selection_key(project)
        choices[key] = dict(value=key, title=f"{name} · {project['status']} · {project['published_sha256'][:10]}")
    return sorted(choices.values(), key=lambda value: value['title'])


class CheckpointSelectionRequired(ValueError):
    def __init__(self, message: str, projects: list[dict]):
        super().__init__(message)
        self.choices = _checkpoint_choices(projects)


def select_published_project(result: dict, index: dict, *, checkpoint_key: str | None = None) -> dict:
    """Select the exact indexed baseline, never an arbitrary filesystem GPX."""
    projects = [p for p in (result.get('gpx_projects') or index.get('projects') or [])
                if isinstance(p, dict) and p.get('status') not in {'failed', 'rollback'}]
    if not projects:
        raise ValueError('The completed RADAR-PD run has no published GPX yet')
    if checkpoint_key is not None:
        # Only resolve genuine ambiguity. An explicit choice must not bypass a
        # stale selected-model hash or silently replace a newly accepted final.
        try:
            select_published_project(result, index)
        except CheckpointSelectionRequired as exc:
            if checkpoint_key not in {choice['value'] for choice in exc.choices}:
                raise ValueError('The selected published checkpoint is no longer available; refresh and choose again') from exc
            return dict(next(project for project in projects
                             if checkpoint_selection_key(project) == checkpoint_key))
        raise ValueError('This result no longer needs a checkpoint choice; refresh its accepted model')
    model_hash = (result.get('observables') or {}).get('source_gpx_sha256')
    if not model_hash:
        model_hash = (result.get('pattern_observation') or {}).get('source_gpx_sha256')
    if model_hash:
        exact = [p for p in projects if p.get('sha256') == model_hash or p.get('source_sha256') == model_hash]
        if len(exact) == 1:
            return dict(exact[0])
        if len(exact) > 1:
            # Final freezes and the retained joint-cell checkpoint can publish
            # the same bytes under different names. They are one model only
            # when both the selected internal hash and the published hash agree.
            published = {p.get('published_sha256') for p in exact}
            final = [p for p in exact if p.get('stage') == 'final_refinement' and p.get('status') == 'accepted']
            if (len(published) == 1 and re.fullmatch(r'[a-f0-9]{64}', str(next(iter(published))))
                    and final):
                # Prefer the established canonical publication, independent of
                # index order. Other byte-identical aliases remain in History.
                def publication_order(project):
                    name = str(project.get('collection_name') or '')
                    return (name != '03_Final_accepted_model.gpx', name,
                            str(project.get('collection_path') or ''),
                            str(project.get('source_path') or project.get('path') or ''))
                return dict(min(final, key=publication_order))
            raise CheckpointSelectionRequired('Several published GPXs claim the selected model; choose a checkpoint explicitly', exact)
        # A stale summary/index must not silently select a different solution.
        raise ValueError('The published GPX index does not identify the model used by this result')
    priorities = {'final_refinement': 0, 'main_phase_anchor': 1, 'targeted_refinement': 2}
    ranked = [p for p in projects if p.get('stage') in priorities and p.get('status') == 'accepted']
    if not ranked:
        raise CheckpointSelectionRequired('No accepted final GPX is identified; choose a checkpoint explicitly', projects)
    best = min(priorities[p['stage']] for p in ranked)
    finalists = [p for p in ranked if priorities[p['stage']] == best]
    if len(finalists) != 1:
        raise CheckpointSelectionRequired('Several accepted GPX solutions exist; choose a checkpoint explicitly', finalists)
    return dict(finalists[0])


def published_project_path(root: Path, project: dict) -> Path | None:
    root = root.resolve()
    published = project.get('collection_path')
    name = project.get('collection_name') or (Path(str(published)).name if published else '')
    candidates = []
    if published:
        candidates.extend(_inside(root, p) for p in [published, 'ndip/' + str(published)])
    if name:
        candidates.extend(_inside(root, p) for p in ['gpx/' + name, 'ndip/gpx/' + name])
    candidates = list(dict.fromkeys(p for p in candidates if p is not None))
    if not candidates and name:
        candidates = [p.resolve() for p in root.rglob(name)
                      if p.is_file() and p.resolve().is_relative_to(root)]
    if not published and not name:
        candidates = list(dict.fromkeys(p for p in [_inside(root, project.get('path')),
                                                    _inside(root, project.get('source_path'))] if p))
    if len(candidates) > 1:
        expected = project.get('published_sha256')
        if expected:
            candidates = [p for p in candidates if file_sha(p) == expected]
        if len(candidates) > 1 and len({file_sha(p) for p in candidates}) == 1:
            candidates = candidates[:1]
    if len(candidates) > 1:
        raise ValueError('Ambiguous cached published GPX; several different files have the same publication name')
    return candidates[0] if candidates else None


def source_from_record(record, payload: dict, scan: dict | None, history: str,
                       *, sha_cache: dict | None = None, root_override: Path | None = None,
                       checkpoint_key: str | None = None) -> dict:
    scan = scan or {}
    result = payload.get('summary') or {}
    index = payload.get('gpx_index') or {}
    project = select_published_project(result, index, checkpoint_key=checkpoint_key)
    root = root_override or record.local_output_dir
    if root is None:
        raise ValueError('RADAR-PD result files are not downloaded yet')
    path = published_project_path(root, project)
    checksum = None
    if path is not None:
        stat = path.stat(); stamp = (str(path), stat.st_size, stat.st_mtime_ns)
        checksum = (sha_cache or {}).get(stamp)
        if checksum is None:
            checksum = file_sha(path)
            if sha_cache is not None:
                sha_cache[stamp] = checksum
        expected = project.get('published_sha256')
        # Legacy indexes hash the internal source, before publication rewrites.
        if expected and checksum != expected:
            raise ValueError('Published GPX checksum changed; reload this RADAR-PD result')
    collection = str(record.output_dataset_ids.get('gpx_projects') or '')
    if path is None and not collection:
        raise ValueError('The indexed published GPX is unavailable locally and has no Galaxy collection')
    if checksum is None:checksum=project.get('published_sha256')
    selection=getattr(record,'inputs',None)
    acquisition=result.get('acquisition') or {}
    provenance_input=(result.get('provenance') or {}).get('input') or {}
    from .acquisition import published_condition_metadata
    metadata={**published_condition_metadata(acquisition),**dict(acquisition.get('metadata') or {})}
    # The published acquisition contract stores these fields directly. Older
    # history records often have no live-watch row or recoverable input contract.
    for key in ('instrument','ipts','run_number','sample_id','sample_name','experiment_number'):
        if acquisition.get(key) is not None:metadata.setdefault(key,acquisition[key])
    for key in ('source_bank','instrument','ipts','product_id','product_kind','member_runs',
                'experiment_number','scan_number'):
        if provenance_input.get(key) is not None:metadata.setdefault(key,provenance_input[key])
    metadata.update(scan.get('metadata') or {})
    scan={**dict(run_number=getattr(selection,'run_number',None),bank=getattr(selection,'bank',''),instrument=getattr(selection,'instrument',''),ipts=getattr(selection,'ipts','')),**scan}
    instrument = str(scan.get('instrument') or metadata.get('instrument') or '')
    ipts = str(scan.get('ipts') or metadata.get('ipts') or '')
    run_number=scan.get('run_number') or metadata.get('run_number')
    experiment_number=scan.get('experiment_number') or metadata.get('experiment_number')
    if instrument=='HB2A':
        # HFIR restarts scan numbers in each SPICE experiment. The published
        # provenance is authoritative; a filename can only recover its IPTS
        # when both independently recorded numbers agree.
        if not run_number:run_number=metadata.get('scan_number')
        if experiment_number:metadata['experiment_number']=experiment_number
        if not ipts:
            named=re.fullmatch(r'(IPTS-[1-9]\d*)_HB2A_EXP([1-9]\d*)_SCAN0*([1-9]\d*)'
                              r'_[a-f0-9]{8,64}(?:_retry[1-9]\d*)?',str(record.name))
            if (named and str(experiment_number)==named[2]
                    and str(run_number)==named[3]):
                ipts=named[1]
    if not ipts:
        # A recovered Live job can have a Galaxy data input and no saved
        # ndip_delivery block. Accept only the unambiguous run-name contract.
        match=re.fullmatch(r'(IPTS-\d+)_([A-Za-z][A-Za-z0-9]*)_(\d+)(?:_(SLICE_[0-9]+(?:P[0-9]+)?|SUM_[A-F0-9]{12}))?(?:_BANK(\d+)(?:_[a-f0-9]{8,64})?)?',str(record.name))
        known_bank=scan.get('bank') or metadata.get('source_bank') or metadata.get('bank')
        bank_agrees=match and (not match.group(5) or not known_bank or str(known_bank)==match.group(5))
        known_product=scan.get('product_id') or metadata.get('product_id')
        product_agrees=match and (not match.group(4) or (instrument.upper()=='NOM' and (not known_product or known_product==match.group(4))))
        if match and bank_agrees and product_agrees and instrument.upper()==match.group(2).upper() and str(run_number or '')==match.group(3):
            ipts=match.group(1)
            if match.group(5):metadata.setdefault('source_bank',int(match.group(5)))
            if match.group(4):metadata.setdefault('product_id',match.group(4))
    job_identity=str(getattr(record,'galaxy_job_id',None) or record.uid)
    exp = experiment_key(history, instrument, ipts, record_uid=job_identity)
    sample_id = str(metadata.get('sample_id') or '').strip()
    sample_name = str(metadata.get('sample_name') or '').strip()
    sample_key = str((scan.get('sample_key') if scan.get('sample_key')!='unassigned' else None) or (('id:' + sample_id) if sample_id else 'scan:' + job_identity))
    scan_sample_label = str(scan.get('sample_label') or '').strip()
    if scan_sample_label.lower() in {'unassigned sample', 'sample not identified'}:
        scan_sample_label = ''
    product_id=scan.get('product_id') or metadata.get('product_id')
    if product_id and (instrument!='NOM' or not isinstance(product_id,str) or
            not re.fullmatch(r'SLICE_[0-9]+(?:P[0-9]+)?|SUM_[A-F0-9]{12}',product_id)):
        raise ValueError('Unsupported or conflicting derived-product identity')
    run_id = str(scan.get('run_id') or (f'{instrument}_{run_number}'+('_'+product_id if product_id else '') if run_number else job_identity))
    if not scan.get('run_id') and instrument=='HB2A' and experiment_number and run_number:
        run_id=f'HB2A_EXP{experiment_number}_SCAN{int(run_number):04d}'
    bank = str(scan.get('bank') or metadata.get('source_bank') or metadata.get('bank') or '')
    scan_key = digest([exp,experiment_number,run_number or job_identity,bank,*([product_id] if product_id else [])])[:24]
    publication = str(project.get('collection_name') or Path(str(project.get('collection_path') or project.get('path') or '')).name)
    # Watch metadata can arrive after the archive. It must not create a second
    # source identity or enroll the same published result a second time.
    # A submitted Live record retains its local pending-* UI handle. Recovery
    # uses the acknowledged Galaxy job ID; both must identify the same GPX.
    uid = digest([history, job_identity, project.get('sha256'), project.get('published_sha256'), publication])[:24]
    scan_label=str(scan.get('scan_label') or record.name)
    if not scan.get('scan_label') and instrument=='HB2A' and experiment_number and run_number:
        scan_label=f'Exp {experiment_number} · Scan {run_number}'
    if bank and 'bank' not in scan_label.lower():scan_label+=' · bank '+bank
    warnings=[]
    if checkpoint_key is not None:
        warnings.append('Explicitly selected candidate checkpoint; not an accepted final model. '
                        'Inspect its native fit and parameters before approving further refinement.')
    for document in (result,scan):
        for field in ('scientific_warnings','warnings'):
            values=document.get(field) or []
            if isinstance(values,(list,tuple)):
                for value in values:
                    text=value.get('message') if isinstance(value,dict) else value
                    if isinstance(text,str) and text.strip():warnings.append(text.strip())
    return dict(id=uid, experiment=exp, experiment_label=(f'{instrument} · {ipts}' if ipts else record.name),
                scan_key=scan_key, record_uid=record.uid, galaxy_job_id=job_identity, run_id=run_id,
                run_number=run_number, bank=bank, sample_key=sample_key,
                sample_label=scan_sample_label or ' · '.join(x for x in [sample_id, sample_name] if x)
                    or ('Sample not recorded' if instrument=='HB2A' else 'Unassigned sample'),
                scan_label=scan_label, metadata=metadata, axis_overrides=scan.get('axis_overrides') or {},
                source_path=str(path) if path else None, source_sha256=checksum,
                internal_source_sha256=project.get('sha256'), collection_id=collection,
                collection_name=publication, published_sha256=project.get('published_sha256'),
                base_rwp=None if checkpoint_key is not None else scan.get('rwp', result.get('final_rwp', result.get('rwp'))),
                scientific_status='needs_review' if checkpoint_key is not None else scan.get('scientific_status') or result.get('scientific_status'),
                **({'explicit_checkpoint': True} if checkpoint_key is not None else {}),
                scientific_warnings=list(dict.fromkeys(warnings)),
                project=project, **({'fallback_record_uid':job_identity} if not ipts else {}))
