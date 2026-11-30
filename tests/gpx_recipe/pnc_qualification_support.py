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

    scalar_peak is the exact pinned getFCJVoigt3 body, which makes one
    pypsvfcjo call. Batch rows are actual successful C helper kernel rows.
    Python return events include None-returning SF functions; they do not
    imply success on a failed stage. Successful qualification additionally
    requires every stage and numerical gate to finish without exception.
    """
    def __init__(self, root, targets, maxima=None):
        self.root = Path(root)
        self.maxima = dict(MAXIMA if maxima is None else maxima)
        self.targets = {fn.__code__: name for name, fn in targets.items()}
        self.entered = {name: 0 for name in targets}
        self.returned = self.entered.copy()
        self.batch_kernel_rows = 0
        self.batch_kernel_rows_entered = 0
        self.stages = []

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
            if name == 'batch' and value is not None:
                records = frame.f_locals['records']
                self.batch_kernel_rows += len(records.heights)
                if self.batch_kernel_rows > self.maxima['batch_kernel_rows']:
                    raise RuntimeError('Returned batch kernel-row cap exceeded')

    def snapshot(self):
        return dict(entered=dict(self.entered), returned=dict(self.returned),
                    batch_kernel_rows=self.batch_kernel_rows,
                    batch_kernel_rows_entered=self.batch_kernel_rows_entered)

    @contextmanager
    def stage(self, name):
        from gpx_recipe.preparation.profile_dispatch import FilteredProfile
        before = self.snapshot(); start = time.monotonic()
        try:
            with FilteredProfile(self.event, tuple(self.targets)):
                yield
        finally:
            self.stages.append(dict(name=name, before=before, after=self.snapshot(),
                                    seconds=time.monotonic()-start))
            write_json(self.root/'COUNTS.json', dict(self.snapshot(), stages=self.stages,
                                                   maxima=self.maxima))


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
