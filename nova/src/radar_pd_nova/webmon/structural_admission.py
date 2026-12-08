"""Durable, scope-bound admission evidence for structural Live snapshots.

The journal records only whether a native POST may have happened. A missing,
old, malformed, or conflicting record is not evidence that no job exists.
"""
import json
import os
from pathlib import Path

from gpx_recipe.live.io import atomic_json
from gpx_recipe.locking import file_lock
from gpx_recipe.symmetry.contracts import digest
from .stream import ReviewRequired

PROGRESS_V1='radar-structural-stream-progress/v1'
PROGRESS_V2='radar-structural-stream-progress/v2'
START_SCHEMA='radar-structural-admission-start/v1'
ITEM_SCHEMA='radar-structural-admission-item/v1'
MAX_RECORD_BYTES=64*1024*1024


class AdmissionBlocked(ReviewRequired):
    """Saved evidence cannot establish that another submission is safe."""


def binding(item,protocol,source,payloads,*,root):
    source_fields=('id','source_sha256','dataset_id','collection_id','collection_name','record_uid')
    root=Path(root).resolve()
    def portable(payload):
        value=dict(payload)
        def relative(path):
            try:return str(Path(path).resolve().relative_to(root))
            except (TypeError,ValueError) as exc:
                raise AdmissionBlocked('A structural input or output is outside the captured workspace. No new fit was submitted.') from exc
        for field in ('source','child','instrument','plan','anchor_snapshot','snapshot','directory','destination','temporary'):
            if field in value:value[field]=relative(value[field])
        for field in ('children','directories'):
            if field in value:value[field]=[relative(path) for path in value[field]]
        return value
    return digest(dict(snapshot_id=item.get('id'),revision=item['revision'],receipt=item['receipt'],
        protocol_sha256=digest(protocol),source={k:source[k] for k in source_fields if k in source},
        candidates={key:digest(portable(payloads[key])) for key in sorted(payloads)}))


def _read(path):
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size>MAX_RECORD_BYTES:
            raise ValueError('not a bounded regular file')
        value=json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(value,dict):raise ValueError('not a JSON object')
        return value
    except (OSError,ValueError) as exc:
        raise AdmissionBlocked('Saved structural recovery evidence cannot be read. Restore it or contact support before starting another fit.') from exc


def _durable(path,value):
    """Persist the file and its directory entry before a native POST."""
    try:
        atomic_json(path,value)
        descriptor=os.open(str(Path(path).parent),os.O_RDONLY | getattr(os,'O_DIRECTORY',0))
        try:os.fsync(descriptor)
        finally:os.close(descriptor)
    except OSError as exc:
        raise AdmissionBlocked('Could not persist structural admission evidence. No new fit was submitted; check workspace storage and recover the existing job if one was already running.') from exc


def previous_progress(path,*,scope,snapshot_sha,revision,candidates):
    path=Path(path)
    if not path.exists():return None
    value=_read(path);schema=value.get('schema')
    rows=value.get('rows')
    if (schema not in {PROGRESS_V1,PROGRESS_V2} or value.get('snapshot_sha256')!=snapshot_sha
            or value.get('revision')!=revision or not isinstance(rows,list)
            or value.get('total')!=len(candidates) or len(rows)!=len(candidates)
            or any(not isinstance(row,dict) or not isinstance(row.get('candidate'),str) for row in rows)
            or len({row['candidate'] for row in rows})!=len(rows)
            or {row['candidate'] for row in rows}!=set(candidates)
            or (schema==PROGRESS_V2 and value.get('scope_sha256')!=scope)):
        raise AdmissionBlocked('Saved structural progress belongs to a different or incomplete snapshot scope. No new fit was submitted; restore the original evidence or contact support.')
    return value


class StructuralAdmission:
    def __init__(self,folder,scope,candidates,*,previous,recovering):
        self.folder=Path(folder);self.scope=scope;self.candidates=set(candidates)
        start=self.folder/'admission-start.json'
        try:
            with file_lock(self.folder/'admission-start.lock'):
                if start.exists():
                    value=_read(start)
                    if value.get('schema')!=START_SCHEMA or value.get('scope_sha256')!=scope:
                        raise AdmissionBlocked('Saved structural admission belongs to different inputs. No new fit was submitted; restore the original evidence or contact support.')
                else:
                    # Old progress/handles, explicit recovery, or partial prior
                    # initialization cannot prove that the candidates are new.
                    fresh=(not recovering and previous is None
                        and not any(self.folder.glob('handle-*.json'))
                        and not any(self.folder.glob('admission-item-*.json')))
                    _durable(start,dict(schema=START_SCHEMA,scope_sha256=scope))
                    if fresh:
                        for candidate in sorted(self.candidates):
                            _durable(self._path(candidate),self._document(candidate,'not_submitted'))
        except OSError as exc:
            raise AdmissionBlocked('Structural admission evidence cannot be accessed. Check workspace storage and inspect existing Galaxy jobs before trying again; their status may be unknown.') from exc

    def _path(self,candidate):
        return self.folder/('admission-item-'+digest(candidate)[:24]+'.json')

    def _document(self,candidate,state):
        return dict(schema=ITEM_SCHEMA,scope_sha256=self.scope,candidate=candidate,state=state)

    def state(self,candidate):
        if candidate not in self.candidates:raise AdmissionBlocked('The structural candidate is outside the captured scope.')
        path=self._path(candidate)
        if not path.exists():return 'unknown'
        value=_read(path)
        if (set(value)!={'schema','scope_sha256','candidate','state'} or value['schema']!=ITEM_SCHEMA
                or value['scope_sha256']!=self.scope or value['candidate']!=candidate
                or value['state'] not in {'not_submitted','possibly_submitted'}):
            raise AdmissionBlocked('Saved structural admission evidence is invalid or belongs to another model. No new fit was submitted; restore it or contact support.')
        return value['state']

    def claim(self,candidate):
        """Atomically consume the one pre-submission proof before a POST."""
        path=self._path(candidate)
        try:
            with file_lock(path.with_suffix('.lock')):
                if self.state(candidate)!='not_submitted':
                    raise AdmissionBlocked('This model may already have a Galaxy job, or its admission record is missing. No new fit was submitted; inspect the existing job or contact support.')
                _durable(path,self._document(candidate,'possibly_submitted'))
        except OSError as exc:
            raise AdmissionBlocked('Structural admission evidence cannot be accessed. Check workspace storage and inspect existing Galaxy jobs before trying again; their status may be unknown.') from exc
