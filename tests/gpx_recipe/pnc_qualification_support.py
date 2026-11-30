"""Bounded, data-free support for the opt-in native PNC qualification.

Importing this module loads no GSAS-II module and performs no native work.
The profiler counts original Python entry points without replacing them.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

MAX_OUTPUT_BYTES = 32 * 1024**2
MAXIMA = dict(profile=64, structure_factor=96, scalar_peak=100_000, batch=32,
              batch_kernel_rows=100_000)


def file_record(path):
    path = Path(path)
    return dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
        stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


class Evidence:
    """Publish raw numeric returns before any parity or acceptance assertion."""
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.files = {}

    def arrays(self, name, **values):
        if not name.isidentifier() or name in self.files:
            raise ValueError('Unique simple evidence name required')
        values = {k: np.asarray(v) for k, v in values.items()}
        if any(v.dtype.hasobject for v in values.values()):
            raise ValueError('Numeric evidence only')
        size = sum(v.nbytes for v in values.values())
        existing = sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())
        if size + existing + 65536 > MAX_OUTPUT_BYTES:
            raise ValueError('Qualification evidence exceeds output cap')
        path = self.root / (name + '.npz')
        temporary = path.with_name(path.name + '.tmp')
        with temporary.open('wb') as stream:
            np.savez(stream, **values)
            stream.flush(); os.fsync(stream.fileno())
        temporary.replace(path)
        self.files[name] = dict(file=path.name, **file_record(path), arrays={
            k: dict(shape=list(v.shape), dtype=v.dtype.str) for k, v in values.items()})
        self.seal()

    def seal(self):
        write_json(self.root/'FILES.json', self.files)
        files = [p for p in self.root.rglob('*') if p.is_file()]
        if len(files) > 512 or sum(p.stat().st_size for p in files) > MAX_OUTPUT_BYTES:
            raise ValueError('Complete public qualification output exceeds retention cap')

    def compare(self, name, actual, expected, **values):
        self.arrays(name, actual=actual, expected=expected, **values)
        if (actual.shape != expected.shape or actual.dtype != expected.dtype
                or not np.isfinite(actual).all() or not np.isfinite(expected).all()
                or actual.tobytes() != expected.tobytes()):
            raise AssertionError('Exact native PNC parity failed: ' + name)


class Calls:
    """Track entered/returned native calls, with a durable per-stage ledger.

    scalar_peak counts the pinned getFCJVoigt3 wrapper. Its literal short
    (0.,1.) return makes no Fortran call. Only completed >1-bin wrapper returns
    establish a completed scalar kernel; failed/unknown returns stay separate.
    Batch rows are actual successful C helper kernel rows.
    Python return events include None-returning SF functions; they do not
    imply success on a failed stage. Successful qualification additionally
    requires every stage and numerical gate to finish without exception.
    """
    def __init__(self, root, targets, maxima=None, return_observer=None):
        self.root = Path(root)
        self.maxima = dict(MAXIMA if maxima is None else maxima)
        self.targets = {fn.__code__: name for name, fn in targets.items()}
        self.entered = {name: 0 for name in targets}
        self.returned = self.entered.copy()
        self.batch_kernel_rows = 0
        self.batch_kernel_rows_entered = 0
        self.scalar_returns = dict(completed_long_window=0,literal_short_noop=0,unknown_or_failed=0)
        self.stages = []
        if return_observer is not None and not callable(return_observer):
            raise TypeError('Optional return observer must be callable')
        self.return_observer = return_observer
        self.stage_name = None

    def event(self, frame, event, value):
        name = self.targets[frame.f_code]
        if event == 'call':
            self.entered[name] += 1
            if self.entered[name] > self.maxima[name]:
                raise RuntimeError('Native call cap exceeded before entry: ' + name)
            if name == 'batch':
                self.batch_kernel_rows_entered += len(frame.f_locals['records'].heights)
                if self.batch_kernel_rows_entered > self.maxima['batch_kernel_rows']:
                    raise RuntimeError('Batch kernel-row cap exceeded before entry')
        elif event == 'return':
            self.returned[name] += 1
            if name == 'scalar_peak':
                x = frame.f_locals.get('xdata')
                if (x is not None and len(x)>1 and type(value)is tuple and len(value)==2
                        and np.asarray(value[0]).shape==(len(x),) and np.isfinite(value[0]).all()):
                    self.scalar_returns['completed_long_window'] += 1
                elif (x is not None and len(x)<=1 and type(value)is tuple and len(value)==2
                        and type(value[0])is float and value[0]==0. and not np.signbit(value[0])
                        and type(value[1])is float and value[1]==1.):
                    self.scalar_returns['literal_short_noop'] += 1
                else:
                    self.scalar_returns['unknown_or_failed'] += 1
            if name == 'batch' and value is not None:
                records = frame.f_locals['records']
                self.batch_kernel_rows += len(records.heights)
                if self.batch_kernel_rows > self.maxima['batch_kernel_rows']:
                    raise RuntimeError('Returned batch kernel-row cap exceeded')
            if self.return_observer is not None:
                self.return_observer(name,frame,value)

    def snapshot(self):
        return dict(entered=dict(self.entered), returned=dict(self.returned),
                    batch_kernel_rows=self.batch_kernel_rows,
                    batch_kernel_rows_entered=self.batch_kernel_rows_entered)

    @contextmanager
    def stage(self, name):
        from gpx_recipe.preparation.profile_dispatch import FilteredProfile
        before = self.snapshot(); start = time.monotonic()
        self.stage_name = name
        try:
            with FilteredProfile(self.event, tuple(self.targets)):
                yield
        finally:
            self.stages.append(dict(name=name, before=before, after=self.snapshot(),
                                    seconds=time.monotonic()-start))
            write_json(self.root/'COUNTS.json', dict(self.snapshot(), stages=self.stages,
                                                   maxima=self.maxima,scalar_wrapper_returns=self.scalar_returns))
            self.stage_name = None


class SFReturns:
    """Copy bounded SF inputs/results at return, before driver d overwrites.

    This observer does not replace any scientific function or call one. A
    return event alone does not prove normal completion on a failed run.
    """
    def __init__(self, evidence, *, hit_code, driver_code, stage, maximum=96):
        if type(maximum)is not int or not 1<=maximum<=96:
            raise ValueError('At most96 SF snapshots are permitted')
        self.evidence=evidence;self.hit_code=hit_code;self.driver_code=driver_code
        self.stage=stage;self.maximum=maximum;self.records=[]

    def __call__(self,name,frame,value):
        if name!='structure_factor':return
        if len(self.records)>=self.maximum:raise ValueError('SF snapshot count exceeds bound')
        local=frame.f_locals;refs=local['refDict']['RefList'];g=local['G'];params=local['parmDict']
        if (type(refs)is not np.ndarray or refs.ndim!=2 or refs.shape[1]<12
                or refs.dtype!=np.dtype('float64') or type(g)is not np.ndarray
                or g.shape!=(3,3) or g.dtype!=np.dtype('float64') or type(params)is not dict):
            raise ValueError('SF snapshot layout differs')
        keys=sorted(k for k,v in params.items() if type(k)is str and
                    isinstance(v,(int,float,np.integer,np.floating)) and not isinstance(v,(bool,np.bool_)))
        if len(keys)>4096 or sum(map(len,keys))>32768:raise ValueError('SF parameter metadata exceeds bound')
        arrays=dict(reflections=refs,G=g,parameters=np.asarray([params[k] for k in keys],np.float64))
        parent=frame.f_back;role='other'
        if parent is not None and parent.f_code is self.hit_code:
            role='cache_hit';entry=parent.f_locals['entry']
            arrays['cached_post_profile_d']=entry['ref']['RefList'][:,4]
            arrays['live_pre_profile_d']=parent.f_locals['live'][:,4]
        elif parent is not None and parent.f_code is self.driver_code:role='native_driver'
        if sum(a.nbytes for a in arrays.values())>2*1024**2:raise ValueError('SF snapshot exceeds2MiB')
        output='sf_'+str(len(self.records)+1).zfill(3)
        self.evidence.arrays(output,**{k:np.array(v,copy=True) for k,v in arrays.items()})
        self.records.append(dict(file=output+'.npz',role=role,stage=self.stage(),
            parameter_keys=keys,return_event_only=True,original_functions_unchanged=True))
        write_json(self.evidence.root/'SF-RETURNS.json',dict(records=self.records,
            maximum=self.maximum,native_calls_added=0))


def points_for(source):
    """Three distinct repeated cells plus one singleton; fixed amplitudes."""
    if source.mode_dimensions < 1 or source.cell_dimensions < 1:
        raise ValueError('Fixture must retain both atomic and cell freedom')
    points = np.zeros((7, len(source.radii)), np.float64)
    points[1, 0] = points[3, 0] = points[5, 0] = .01
    for rows, value in (((2, 3), .0001), ((4, 5), -.0001), ((6,), .0002)):
        for row in rows:
            points[row, source.mode_dimensions] = value
    for row in points:
        source.check(row)
    return points


def save_rendered(evidence, value, points, engine):
    """Keep both returned arrays and bypass reasons before any count gate."""
    evidence.arrays('rendered', points=points, q=value['q'], curves=value['curves'],
                    background=value['background'], labels=value['labels'])
    record = dict(renderer=value['renderer'], engine=engine.diagnostics(),
                  native_checks=value['native_checks'], original_only=value['original_only'],
                  regenerated=value['regenerated'], timing_seconds=value['timing_seconds'])
    write_json(evidence.root/'RENDERER.json', record)
    return record['engine']


def assert_rendered(value, source, points):
    x = source.fast.x
    inst = source.fast.slow.hist.data['Instrument Parameters'][0]
    d = np.asarray(source.fast.native.lattice.Pos2dsp(inst, x), np.float64)
    q = 2*np.pi/d; order = np.argsort(q)
    if (value['q'].dtype != np.float64 or not np.array_equal(value['q'], q[order])
            or not np.all(np.diff(value['q']) > 0)
            or value['curves'].shape != (len(points), len(x))
            or not np.isfinite(value['curves']).all()
            or value['labels'].shape != (len(points), 2)
            or value['background'].shape != x.shape
            or not np.isfinite(value['background']).all()):
        raise AssertionError('Renderer lost finite Q/row/label/background contract')
    return order
