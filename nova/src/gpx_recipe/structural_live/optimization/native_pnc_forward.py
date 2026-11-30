"""Guarded PNC forward reuse for repeated exact cells in one example block.

The first state uses the unchanged native driver. Its real peak calls supply
ordered positions, widths and windows; no zero profile is substituted. A
separate batch reproduces that anchor exactly before the records are cached.
Later states still call native StructureFactor2, then sum the captured original
float32 peak kernels without calling their Fortran routines again. This is not an intensity-normalization or scattering model.
"""
from collections import Counter, OrderedDict
import copy
import time
import numpy as np

from ...live import native_cw_peak_batch as CW
from .native_profile_capture import CaptureUnavailable, capture_rietveld_response
from .profile_cache import NativeProfileBank
from .native_cw_window_sum import CWRawCapture

MAXIMUM_BYTES = 64 * 1024**2
MAX_CELLS = 2
# Conservative automatic-dispatch heuristic from one small, matched public
# PNC timing case. This is not a universal speed guarantee or a math change.
MINIMUM_AUTOMATIC_CELL_REPEATS = 32
NATIVE_SUMMARY_KINDS = dict(sumwYo='real', Nobs='count', Nrej='count', Next='count',
    RestraintSum='real', RestraintTerms='count', Restraints='real_map', nRestraints='count_map')


class PNCUnavailable(ValueError):
    pass


def _cell(point, modes):
    return np.ascontiguousarray(point[modes:], dtype=np.float64).tobytes()


def _summary_value(value, kind):
    """Recognize only the non-bank outputs of pinned native errRefine."""
    if kind in ('real_map','count_map'):
        return (type(value)is dict and len(value)<=128
            and all(type(k)is str and 0<len(k)<=128 and _summary_value(v,kind.removesuffix('_map'))
                    for k,v in value.items()))
    if isinstance(value,(bool,np.bool_)):
        return False
    if kind=='count':
        return isinstance(value,(int,np.integer)) and 0<=value<2**63
    if not isinstance(value,(int,float,np.integer,np.floating)):
        return False
    try:return np.isfinite(float(value)) and value>=0
    except (ValueError,OverflowError):return False


def _one_histogram(mapping, name):
    """One actual bank plus typed native result summaries, never extra banks.

    GSASIIstrMath.py 2921902f errRefine writes these eight keys after its
    histogram loop. They do not denote additional histograms or inputs.
    """
    if type(mapping)is not dict or name not in mapping or type(mapping[name])is not dict:
        return False
    return all(k==name or k in NATIVE_SUMMARY_KINDS and _summary_value(v,NATIVE_SUMMARY_KINDS[k])
               for k,v in mapping.items())


def _numeric_bytes(*values):
    """Count retained NumPy backing buffers once, including nested tables.

    This is persistent numeric storage, not total Python object/RSS or the
    temporary native capture workspace. Source-owned live contexts are not
    traversed. Object arrays cannot prove a bounded retained numeric payload.
    """
    seen = set(); buffers = {}
    def visit(value):
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise ValueError('Object arrays cannot enter the numeric PNC cache')
            base = value
            while isinstance(base.base, np.ndarray):
                base = base.base
            owner = base.base if isinstance(base.base, (bytes, bytearray, memoryview)) else base
            size = memoryview(owner).nbytes if isinstance(owner, (bytes, bytearray, memoryview)) else base.nbytes
            buffers[id(owner)] = max(buffers.get(id(owner), 0), size)
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                visit(item)
    for value in values:
        visit(value)
    return sum(buffers.values())


class NativePNCForward:
    def __init__(self, source, repeated_cells, *, maximum_bytes=MAXIMUM_BYTES):
        if type(maximum_bytes) is not int or not 4096 <= maximum_bytes <= MAXIMUM_BYTES:
            raise ValueError('Bounded PNC numeric cache required')
        self.source = source
        self.native = source.fast.native
        self.function = self.native.math.StructureFactor2
        self.dependencies = tuple((name, getattr(self.native.math, name, None)) for name in
            ('GetDij', 'GetIntensityCorr', 'GetReflPos', 'GetSampleSigGam', 'GetAbsorb', 'GetPwdrExt'))
        if any(not callable(function) for _, function in self.dependencies):
            raise PNCUnavailable('Complete native PNC functions required')
        self.repeated_cells = frozenset(repeated_cells)
        self.maximum_bytes = maximum_bytes
        self.entry_budget = maximum_bytes // MAX_CELLS
        self.cache = OrderedDict()
        self.bytes = 0
        self.disabled = False
        self.rejected = set()
        self.requests = self.hits = self.captures = self.native_calls = 0
        self.factor_calls = self.batch_calls = self.evictions = 0
        self.single_bin_noop_windows = 0
        self.bypasses = Counter()
        self.seconds = 0.
        self.batch = CW.for_profile(self.native.math)
        if self.batch is None:
            raise PNCUnavailable('Pinned CW batch is unavailable')
        self._scope()

    def _scope(self):
        s = self.source; n = self.native
        n._check(); self.batch._check()
        name = s.fast.slow.hist.name
        phase_name = s.fast.slow.phase.name
        if len(n.parts) != 1 or not _one_histogram(n.histo_phases[0],name) or set(n.histo_phases[1]) != {phase_name}:
            raise PNCUnavailable('One owned PNC phase and bank required')
        hist = n.histo_phases[0][name]; phase = n.histo_phases[1][phase_name]
        hfx = f":{hist['hId']}:"; pfx = f"{phase['pId']}::"; phfx = f"{phase['pId']}:{hist['hId']}:"
        if (n.controls.get(hfx+'histType') != 'PNC' or n.math.StructureFactor2 is not self.function
                or any(getattr(n.math, name, None) is not function for name, function in self.dependencies)
                or phase['General'].get('Type') != 'nuclear' or phase['General'].get('Modulated')
                or phase['General'].get('doPawley') or n.parms.get(pfx+'isMag')
                or n.parms.get(phfx+'LeBail') or n.parms.get(phfx+'Extinction') != 0.
                or hfx+'Lam1' in n.parms or n.controls.get('PhasePartials')
                or n.controls.get(hfx+'Exclude') or n.math.G2mp.InitMP()[0]
                or any(np.ma.getmaskarray(a).any() for a in hist['Data'][:3])
                or np.any(hist['Data'][1]) or not np.all(np.asarray(hist['Data'][2]) == 1.)
                or s.fast.slow.hist.data['data'][0].get('Dummy') is not True
                or not np.array_equal(n.factor, np.ones_like(n.factor))):
            raise PNCUnavailable('PNC capture requires unmasked, observation-free, linear single-line nuclear scope')
        return name, phase_name, hist, phase, hfx, pfx, phfx

    def _native(self, point, reason):
        self.bypasses[reason] += 1
        self.native_calls += 1
        return self.source.native(point)

    def _batch_curve(self, entry, f2):
        if f2.shape != entry['factors'].shape or f2.dtype != np.float64 or not np.isfinite(f2).all() or np.any(f2 < 0):
            raise ValueError('Complete native squared factors required')
        # Original getPowderProfile evaluates refl[11] * refl[9] first.
        ids = entry['raw_windows'].ordinals
        heights = entry['factors'][ids] * f2[ids]
        signal = entry['raw_windows'].render(heights)
        self.batch_calls += 1
        curve = np.zeros_like(self.source.fast.x, dtype=np.float64)
        curve[self.source.fast.slice] = signal + entry['background']
        return curve

    def _capture(self, point, key, scope):
        s = self.source; n = self.native
        name, phase_name, hist, phase, hfx, pfx, phfx = scope
        refs = hist['Reflection Lists'][phase_name]['RefList']
        lookup = {tuple(row[:3]): i for i, row in enumerate(refs)}
        if len(lookup) != len(refs):
            return self._native(point, 'ambiguous reflection identities')
        try:
            raw_capture = CWRawCapture(self.batch,np.ascontiguousarray(s.fast.x[s.fast.slice],dtype=np.float64),
                maximum_bytes=self.entry_budget)
        except CW.BatchUnavailable as error:
            return self._native(point,str(error))
        rows = []; owned = []
        def observe(hkl, parameters, profile, begin, end, remaining, function):
            if hkl not in lookup or len(rows)*80+80 > remaining:
                raise CaptureUnavailable('PNC record inventory exceeds its capture budget')
            # Pinned getPowderProfile obtains these scalars from searchsorted.
            # Normalize exact integer indices at the native/owned boundary;
            # never truncate floating values or accept booleans as indices.
            if any(isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer))
                    for value in (begin,end)):
                raise CaptureUnavailable('Integral native CW window bounds required')
            begin,end=int(begin),int(end)
            if end-begin==1:
                # The source-bound capture helper has already proved the
                # pinned wrapper's literal scalar-zero/no-Fortran branch.
                # Keep the reflection in ref/F2, but not in the CW batch.
                value=np.asarray(profile)
                if value.shape!=() or value.dtype!=np.dtype('float64') or value.item()!=0. or np.signbit(value.item()):
                    raise CaptureUnavailable('Unproved one-bin PNC return')
                self.single_bin_noop_windows+=1
                return
            try:
                raw_capture.append(lookup[hkl],parameters,profile,begin,end,remaining,function)
            except CW.BatchUnavailable as error:
                raise CaptureUnavailable(str(error)) from error
            rows.append((lookup[hkl], np.asarray(parameters, np.float64).copy(), int(begin), int(end)))
        def evaluate():
            self.native_calls += 1
            value = s.native(point)
            owned.append(value)
            return value
        self.captures += 1
        try:
            _, background, proof, curve = capture_rietveld_response(n.math.getPowderProfile, n.math.G2pwd,
                n.parms, n.histdict, np.asarray(s.fast.x[s.fast.slice], np.float64), hist,
                n.histo_phases[1], n.controls, n.pawley, histogram_name=name,
                phase_name=phase_name, evaluate=evaluate, maximum_bytes=self.entry_budget,
                observe_peak=observe)
        except CaptureUnavailable as error:
            self.rejected.add(key); self.bypasses[str(error)] += 1
            return owned[-1] if owned else self._native(point, 'incomplete native capture')
        try:
            self._scope()
        except (PNCUnavailable,CW.BatchUnavailable) as error:
            # A complete native curve already exists. Preserve it if only
            # fast-path admission fails; do not calculate this point again.
            self.disabled=True;self.rejected.add(key);self.bypasses[str(error)]+=1
            return curve
        refs = hist['Reflection Lists'][phase_name]['RefList']
        indices = [r[0] for r in rows]
        if indices != sorted(set(indices)) or not rows:
            self.rejected.add(key); self.bypasses['unordered or empty capture'] += 1
            return curve
        try:
            raw_windows = raw_capture.seal()
        except CW.BatchUnavailable as error:
            self.rejected.add(key);self.bypasses[str(error)]+=1
            return curve
        axis = raw_windows.axis
        full_background = np.zeros_like(s.fast.x, dtype=np.float64)
        full_background[s.fast.slice] = background
        try:
            bank = NativeProfileBank(s, maximum_bytes=self.entry_budget,
                _snapshot=(curve, refs.copy(), full_background, phase, hist))
        except ValueError as error:
            self.rejected.add(key); self.bypasses[str(error)] += 1
            return curve
        if not bank.linear:
            self.rejected.add(key); self.bypasses['nonlinear captured context'] += 1
            return curve
        a = np.asarray([n.parms[pfx+f'A{i}'] for i in range(6)]) + n.math.GetDij(phfx, phase['General']['SGData'], n.parms)
        entry = dict(bank=bank, ref=copy.deepcopy(hist['Reflection Lists'][phase_name]),
            g=n.lattice.A2Gmat(a)[0], sg=phase['General']['SGData'], hfx=hfx, pfx=pfx,
            factors=refs[:, 11].copy(), parameters=np.array([r[1] for r in rows], np.float64),
            bounds=np.array([[r[2],r[3]] for r in rows], np.int64),
            ids=np.array([[i,0] for i in indices], np.int64), axis=axis.copy(),
            background=np.array(background, np.float64, copy=True), proof=proof, raw_windows=raw_windows)
        try:
            reconstructed = self._batch_curve(entry, np.array(refs[:,9], np.float64, copy=True))
        except CW.BatchUnavailable as error:
            self.rejected.add(key); self.bypasses[str(error)] += 1
            return curve
        if not np.array_equal(reconstructed, curve):
            self.rejected.add(key); self.bypasses['raw-window anchor is not array-identical'] += 1
            return curve
        # The copied reflection dictionary can contain nested form-factor
        # arrays. NativeProfileBank also owns hkls/background copies. Count
        # those buffers, but not its shared source/native context or SG data.
        try:
            size = _numeric_bytes({k:v for k,v in entry.items() if k not in ('bank','sg')},
                                  bank.hkls, bank.background, bank.cache, raw_windows._arrays)
        except ValueError as error:
            self.rejected.add(key); self.bypasses[str(error)] += 1
            return curve
        if size > self.entry_budget:
            self.rejected.add(key); self.bypasses['complete cache entry exceeds budget'] += 1
            return curve
        entry['bytes'] = size
        for value in entry.values():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
        while self.cache and (len(self.cache) >= MAX_CELLS or self.bytes + size > self.maximum_bytes):
            _, old = self.cache.popitem(last=False); self.bytes -= old['bytes']; self.evictions += 1
        self.cache[key] = entry; self.bytes += size
        return curve

    def evaluate(self, point):
        start = time.monotonic(); self.requests += 1
        s = self.source; p = s.check(np.asarray(point, np.float64)); n = self.native
        try:
            if self.disabled or _cell(p, s.mode_dimensions) not in self.repeated_cells:
                return self._native(p, 'cell not selected for repeated-cell reuse')
            try:
                scope = self._scope()
                _, values = s.fast._values(s.theta(p), chemistry_domain=(s.chemistry,p))
                n._prepare_values(values)
                name, phase_name, hist, phase, hfx, pfx, phfx = scope
                a = np.asarray([n.parms[pfx+f'A{i}'] for i in range(6)]) + n.math.GetDij(phfx, phase['General']['SGData'], n.parms)
                key = a.tobytes()
                if key in self.rejected:
                    return self._native(p, 'previously unavailable exact cell')
                if key not in self.cache:
                    return self._capture(p, key, scope)
                entry = self.cache[key]
                try:
                    entry['bank'].check()
                except ValueError as error:
                    raise PNCUnavailable(str(error)) from error
                ref = copy.deepcopy(entry['ref'])
                # The native full path evaluates SF before GetReflPos writes
                # RefList[:,4] again. Reuse the freshly synchronized d values
                # from _prepare_values, not the post-profile cached column.
                live=hist['Reflection Lists'][phase_name]['RefList']
                saved=ref['RefList']
                if (type(live)is not np.ndarray or type(saved)is not np.ndarray
                        or live.dtype!=np.dtype('float64') or saved.dtype!=np.dtype('float64')
                        or live.ndim!=2 or saved.ndim!=2 or live.shape!=saved.shape
                        or live.shape[1]<12 or not np.array_equal(live[:,:3],saved[:,:3])
                        or not np.isfinite(live[:,4]).all() or np.any(live[:,4]<=0)):
                    raise PNCUnavailable('Live pre-SF reflection identities or spacings changed')
                saved[:,4]=live[:,4]
                self.function(ref, entry['g'], hfx, pfx, entry['sg'], n.controls, n.parms.copy())
                self.factor_calls += 1
                result = self._batch_curve(entry, np.array(ref['RefList'][:,9], np.float64, copy=True))
                try:
                    entry['bank'].check()
                except ValueError as error:
                    raise PNCUnavailable(str(error)) from error
                self._scope()
                self.cache.move_to_end(key); self.hits += 1
                return result
            except (PNCUnavailable, CW.BatchUnavailable):
                self.disabled = True
                return self._native(p, 'runtime or captured context unavailable')
        finally:
            self.seconds += time.monotonic() - start

    def diagnostics(self):
        return dict(method='native PNC factors plus original float32 CW window sums', requests=self.requests,
            hits=self.hits, captures=self.captures, full_native_calls=self.native_calls,
            structure_factor_only_calls=self.factor_calls, batch_calls=self.batch_calls,
            batch_calls_semantics="legacy alias for raw window sum calls; no peak recomputation",
            raw_window_sum_calls=self.batch_calls, cached_peak_fortran_calls=0,
            minimum_cell_repeats=MINIMUM_AUTOMATIC_CELL_REPEATS,
            raw_window_cached_bytes=sum(e['raw_windows'].numeric_bytes for e in self.cache.values()),
            single_bin_noop_wrapper_calls=self.single_bin_noop_windows,
            candidate_repeated_cells=len(self.repeated_cells), cache_entries=len(self.cache),
            numeric_cache_bytes=self.bytes, maximum_numeric_cache_bytes=self.maximum_bytes,
            numeric_cache_scope='retained NumPy backing buffers; excludes shared source, Python overhead and temporary capture workspace',
            evictions=self.evictions, disabled=self.disabled, bypasses=dict(self.bypasses), seconds=self.seconds,
            custom_normalization=False, first_cell_batch_anchor_is_extra_work=True,
            real_native_qualification=False)


def for_source(source, points):
    points = np.asarray(points, np.float64)
    if points.ndim != 2 or points.shape[1] != len(source.radii) or not np.isfinite(points).all():
        return None
    counts = Counter(_cell(p, source.mode_dimensions) for p in points)
    repeated = {key for key, count in counts.items() if count >= MINIMUM_AUTOMATIC_CELL_REPEATS}
    if not repeated:
        return None
    try:
        return NativePNCForward(source, repeated)
    except (PNCUnavailable, CW.BatchUnavailable, AttributeError, KeyError, TypeError):
        return None
