"""Installed-only NativeCW eligibility and tiny invented-peak parity probe.

No runtime build, fallback, GPX, structure factors or full profile is used.
Running this module can execute at most six native peak kernels. Importing it
does not import GSAS-II or perform a capability check.
"""
import argparse
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import platform

import numpy as np

from gpx_recipe.live import native_cw_peak_batch as CW, native_peak_batch as GENERIC

MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_OUTPUT_BYTES = 128 * 1024
MAX_RETURN_BYTES = 16 * 1024


def _load_math():
    """Use the package runtime first; only absent requested modules fall back."""
    try:
        return importlib.import_module('GSASII.GSASIIstrMath')
    except ModuleNotFoundError as error:
        if error.name not in ('GSASII', 'GSASII.GSASIIstrMath'):
            raise
    try:
        return importlib.import_module('GSASIIstrMath')
    except ModuleNotFoundError as error:
        if error.name != 'GSASIIstrMath':
            raise
        raise CW.BatchUnavailable('Installed GSAS-II math module is unavailable') from error


def _file_sha(path):
    path = Path(path)
    if not path.is_file() or not 0 < path.stat().st_size <= MAX_FILE_BYTES:
        return None
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _generic_metadata():
    source, binary, receipt = GENERIC._files()
    out = dict(source_sha256=_file_sha(source), binary_sha256=_file_sha(binary),
               expected_schema=GENERIC.SCHEMA, expected_flags=list(GENERIC.FLAGS),
               expected_abi=GENERIC.ABI, receipt=None)
    if receipt.is_file() and receipt.stat().st_size <= 4096:
        try:
            def nonfinite(value):raise ValueError('Nonfinite receipt JSON')
            value = json.loads(receipt.read_text(), parse_constant=nonfinite)
            if isinstance(value, dict):
                out['receipt'] = {k: value[k] for k in ('schema','source_sha256','binary_sha256','flags') if k in value}
        except (OSError, ValueError):
            out['receipt_unreadable'] = True
    return out


def invented_case():
    """Three peaks, including a zero-height row, on a generated101-bin axis."""
    return (np.linspace(20., 25., 101),
            np.array([[21.00000000001,4.,2.,.01], [21.00000000002,4.,2.,.01], [24.,8.,3.,.02]], np.float64),
            np.array([2.3,0.,-.7], np.float64),
            np.array([[0,65],[0,65],[30,101]], np.int64),
            np.array([[7,0],[7,1],[9,0]], np.int64))


class _Output:
    def __init__(self, path):
        self.root = Path(path)
        self.root.mkdir(parents=True, exist_ok=False)
        self.used = 0
        self.refs = {}

    def put(self, name, raw, *, replace=False):
        old = self.refs.get(name, {}).get('bytes', 0)
        if self.used - old + len(raw) > MAX_OUTPUT_BYTES:
            raise ValueError('Tiny probe output cap exceeded')
        path = self.root / name
        if path.exists() and not replace:
            raise ValueError('Probe output is immutable')
        temporary = path.with_suffix(path.suffix + '.pending')
        with temporary.open('xb') as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
        self.used += len(raw) - old
        self.refs[name] = dict(path=name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        return self.refs[name]

    def json(self, name, value, *, replace=False):
        return self.put(name, (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode(), replace=replace)

    def arrays(self, name, **values):
        import io
        stream = io.BytesIO(); np.savez(stream, **values); return self.put(name, stream.getvalue())


def _retain_return(sink, name, value):
    """Keep bounded primitive arrays before checking their expected contract."""
    description = dict(type=type(value).__name__, retained=False)
    safe = (type(value) is np.ndarray and value.ndim <= 8
            and value.dtype.kind in 'biufc' and value.dtype.itemsize <= 16
            and value.nbytes <= MAX_RETURN_BYTES)
    if type(value) is np.ndarray:
        description.update(dtype=value.dtype.str, shape=list(value.shape), bytes=value.nbytes)
    if safe:
        description.update(retained=True, payload=sink.arrays(name, returned=value))
    else:
        description['reason'] = 'Non-primitive or oversized return; payload not serialized'
    sink.json(Path(name).with_suffix('.json').name, description)
    if not safe:
        raise ValueError('Returned value exceeds safe retention contract')


def probe(output, *, math=None):
    """Inspect installed pins, then compare original scalar arithmetic once.

    ``math`` permits isolated test doubles; it does not bypass any guard. The
    real constructor performs its unchanged capsule, receipt and ABI checks.
    """
    sink = _Output(output)
    counts = dict(scalar_wrapper_entered=0, scalar_wrapper_returned=0,
                  batch_render_entered=0, batch_render_returned=0,
                  batch_confirmed_logical_peaks=0, batch_kernel_upper_bound=0,
                  maximum_peak_kernels=6, SF=0, full_profiles=0, GPX=0)
    result = dict(schema='native-cw-installed-capability/v1', status='unavailable',
                  eligible=False, parity_passed=False, production_enabled=False,
                  generic_receipt_abi_verified=False,
                  invented_input=True, python=platform.python_version(), numpy=np.__version__,
                  expected=dict(wrapper_sha256=CW.WRAPPER_SHA256, driver_sha256=CW.DRIVER_SHA256,
                                pypowder_sha256=CW.BINARY_SHA256), observed={}, counts=counts)
    def save_counts(): sink.json('COUNTS.json', counts, replace='COUNTS.json' in sink.refs)
    phase = 'metadata'
    try:
        if math is None:
            math = _load_math()
        try:
            powder = math.G2pwd
            wrapper, driver, binary = powder.getFCJVoigt3, math.getPowderProfile, powder.pyd.__file__
        except AttributeError as error:
            raise CW.BatchUnavailable('Installed CW entry points are unavailable') from error
        result['observed'] = dict(wrapper_sha256=CW._hash_function(powder.getFCJVoigt3),
                                  driver_sha256=CW._hash_function(math.getPowderProfile),
                                  pypowder_sha256=_file_sha(powder.pyd.__file__))
        result['generic_helper'] = _generic_metadata()
        if result['observed'] != result['expected']:
            raise CW.BatchUnavailable('Installed wrapper/driver/pypowder pins differ')
        result['module_origins'] = dict(probe=__file__, cw=CW.__file__, generic=GENERIC.__file__,
                                       wrapper=inspect.getsourcefile(wrapper),
                                       driver=inspect.getsourcefile(driver), pypowder=str(binary))
        # Do not call build() or weaken these existing strict guards.
        batch = CW.NativeCWPeakBatch(math)
        result['generic_receipt_abi_verified'] = True
        result['verified_generic_receipt'] = dict(batch.receipt)
        result['eligible'] = True
        phase = 'parity'
        x, parameters, heights, bounds, ids = invented_case()
        initial = np.linspace(-3., 2., len(x))
        records = CW.prepare_records(parameters, heights, bounds, ids)
        sink.arrays('inputs.npz', axis=x, parameters=parameters, heights=heights,
                    bounds=bounds, row_ids=ids, initial=initial)
        scalar = initial.copy()
        save_counts()
        for i, (args, height, (lo, hi)) in enumerate(zip(parameters, heights, bounds)):
            counts['scalar_wrapper_entered'] += 1; save_counts()
            fp = powder.getFCJVoigt3(*args, x[lo:hi])[0]
            counts['scalar_wrapper_returned'] += 1
            _retain_return(sink, 'scalar-return-' + str(i+1) + '.npz', fp)
            if fp.dtype != np.dtype('float32') or fp.shape != (hi-lo,) or not np.isfinite(fp).all():
                raise ValueError('Pinned scalar returned an unexpected peak')
            # Preserve the driver's NumPy scalar promotion and ordered add.
            # In particular: never coerce fp to float64 before multiplication.
            scalar[lo:hi] += height * fp
            sink.arrays('scalar-prefix-' + str(i+1) + '.npz', signal=scalar)
            save_counts()
        sink.arrays('scalar.npz', signal=scalar)
        counts['batch_render_entered'] += 1; counts['batch_kernel_upper_bound'] = len(heights); save_counts()
        batched = batch.render(records, x, scope=CW.SCOPE, initial=initial)
        counts['batch_render_returned'] += 1
        counts['batch_confirmed_logical_peaks'] = batch.rows
        _retain_return(sink, 'batch-return.npz', batched); save_counts()
        if (batched.dtype != scalar.dtype or batched.shape != scalar.shape
                or not np.isfinite(batched).all()):
            raise ValueError('Batch returned an invalid dtype, shape or finite-value contract')
        sink.arrays('batch.npz', signal=batched)
        passed = (batched.dtype == scalar.dtype and batched.shape == scalar.shape
                  and batched.tobytes() == scalar.tobytes())
        with np.errstate(over='raise', invalid='raise'):
            maximum_error = float(np.max(np.abs(batched-scalar)))
        result.update(status='passed' if passed else 'parity_failed', parity_passed=passed,
                      compared_dtype=scalar.dtype.str, compared_shape=list(scalar.shape),
                      confirmed_peak_kernels=counts['scalar_wrapper_returned'] + batch.rows,
                      scalar_expression='signal[lo:hi] += height * fp; original NumPy promotion',
                      maximum_absolute_error=maximum_error)
    except Exception as error:
        unsupported = isinstance(error, (CW.BatchUnavailable, OSError))
        result.update(status='unavailable' if phase == 'metadata' and unsupported else 'failed',
                      error_type=type(error).__name__, reason=str(error)[:500])
    finally:
        save_counts()
        result['outputs'] = dict(sink.refs)
        sink.json('RESULT.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = probe(args.output)
    print(json.dumps(dict(status=result['status'], eligible=result['eligible'],
                          parity_passed=result['parity_passed'], counts=result['counts'])))
    return 0 if result['status'] in ('passed','unavailable') else 1


if __name__ == '__main__': raise SystemExit(main())
