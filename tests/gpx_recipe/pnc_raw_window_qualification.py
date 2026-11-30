"""Opt-in real PNC test. Not collected by default; no native import on import.

Execute this file explicitly with pytest only in the reviewed pinned image.
All structure/instrument inputs are public and invented here. This is a
forward-parity test, not a material benchmark or a measured-data test.
"""
from pathlib import Path
import hashlib
import inspect
import os

import numpy as np

from pnc_qualification_support import Evidence, SFReturns, assert_rendered, points_for, save_rendered, write_json

from pnc_raw_qualification_support import RawCalls

STACK = '351a749258b3cb9921107b2ffc4c67ce33be73816876447050311bbf5bcb6b39'
PARENT = '''data_public_pnc_ersi
_cell_length_a 4.195
_cell_length_b 10.353
_cell_length_c 3.779
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'C m c m'
_space_group_IT_number 63
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_U_iso_or_equiv
_atom_site_occupancy
Si1 Si 0 .413 .25 .005 1
Er1 Er 0 .142 .25 .005 1
'''
INSTRUMENT = '''#GSAS-II instrument parameter file
Type:PNC
Bank:1
Lam:1.54
Zero:0
U:.12
V:0
W:.08
X:0
Y:0
Z:0
SH/L:.002
Polariz.:0
Azimuth:0
'''


def fixture(root):
    from GSASII import GSASIIscriptable as G
    from gpx_recipe.preparation.reference import create_reference
    from gpx_recipe.structural_live.native import prepare
    from gpx_recipe.structural_live.service import make_source, SearchSettings
    root.mkdir()
    cif = root/'public-parent.cif'; cif.write_text(PARENT)
    inst = root/'public-profile.instprm'; inst.write_text(INSTRUMENT)
    child = Path(__file__).with_name('data')/'synthetic-ersi-cmcm-isodistort.cif'
    original = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (cif, inst, child)}
    ref = create_reference(cif, inst, root/'reference', kind='PNC', lower=12., upper=125., bins=701)
    project = G.G2Project(gpxfile=ref['path']); hist = project.histogram(0)
    # Deliberately nonzero fixed background tests ordering/addition, not a fit.
    hist.data['Background'][0][2] = 3
    hist.data['Background'][0][3:] = [3., .2, .1]
    project.save()
    prepare(ref['path'], child, [[-1.,0,0],[0,-1.,0],[0,0,1.]], [0,0,0], root/'prepared')
    source = make_source(root/'prepared', root/'context', SearchSettings())
    n = source.fast.native
    # Qualified original control: this changing-cell fixture must not hide
    # peak kernels behind a pre-existing exact-value memo.
    assert n.peak_memo.maximum_bytes == 0
    assert {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (cif, inst, child)} == original
    assert not np.any(source.fast.slow.hist.data['data'][1][1])
    assert np.all(source.fast.slow.hist.data['data'][1][2] == 1.)
    return source, original


def run(output, monkeypatch):
    """Single ordered test, retaining raw arrays and counts on any failure."""
    from GSASII import GSASIIstrMath as math
    from gpx_recipe.symmetry.runtime import native_stack
    from gpx_recipe.structural_live.optimization import native_pnc_forward as pnc
    from gpx_recipe.preparation import structural_examples as examples
    from gpx_recipe.live import native_cw_peak_batch as CW
    from gpx_recipe.structural_live.optimization.native_cw_window_sum import CWRawWindowSum
    evidence = Evidence(output)
    result = dict(schema='radar-public-PNC-raw-window-qualification/v1', status='failed',
                  observations_included=False, training=False, fitting=False,
                  native_qualification=False, cases={})
    calls = RawCalls(output, dict(profile=math.getPowderProfile,
        structure_factor=math.StructureFactor2, scalar_peak=math.G2pwd.getFCJVoigt3,
        batch=CW.NativeCWPeakBatch.render,raw_sum=CWRawWindowSum.render))
    calls.return_observer=SFReturns(evidence,hit_code=pnc.NativePNCForward.evaluate.__code__,
        driver_code=math.getPowderProfile.__code__,stage=lambda:calls.stage_name)
    def record(name, value):
        result['cases'][name] = value
        write_json(Path(output)/'RESULT.json', result)
    try:
        runtime = native_stack(); write_json(Path(output)/'RUNTIME.json', runtime)
        assert runtime['native_stack_sha256'] == STACK
        assert hashlib.sha256(inspect.getsource(math.getPowderProfile).encode()).hexdigest() == CW.DRIVER_SHA256
        assert CW.for_profile(math) is not None  # No unavailable-as-pass path.
        with calls.stage('public_fixture_and_native_preparation'):
            source, original = fixture(Path(output)/'fixture')
        evidence.seal()
        write_json(Path(output)/'PUBLIC-INPUTS.json', original)
        points = points_for(source)
        captured = []
        original_factory = pnc.for_source
        def keep_engine(s, rows):
            engine = original_factory(s, rows)
            assert engine is not None
            captured.append(engine)
            return engine
        with monkeypatch.context() as patch:
            patch.setattr(pnc, 'for_source', keep_engine)
            before = calls.snapshot()
            with calls.stage('renderer_fixed_and_mixed_cells'):
                value = examples.render_native(source, points, kind='PNC', check_indices={0,6}, progress=lambda *a: None)
        engine = captured[0]
        diag = save_rendered(evidence, value, points, engine)
        record('fixed_and_mixed', diag)
        delta = {k: calls.entered[k]-before['entered'][k] for k in calls.entered}
        assert {k: delta[k] for k in ('profile', 'structure_factor', 'batch','raw_sum')} == dict(
            profile=6, structure_factor=9, batch=0,raw_sum=6)
        order = assert_rendered(value, source, points)
        assert diag['captures'] == 3 and diag['hits'] == 3 and diag['evictions'] == 1
        assert diag['cache_entries'] == 2 and diag['numeric_cache_bytes'] <= pnc.MAXIMUM_BYTES
        assert diag['raw_window_sum_calls']==6 and diag['cached_peak_fortran_calls']==0
        assert value['native_checks'] == 2 and not value['original_only'] and value['regenerated'] == 0
        with calls.stage('independent_full_native_reference'):
            expected = np.array([source.native(point)[order] for point in points])
        evidence.compare('full_native_parity', value['curves'], expected)
        native_hist = source.fast.native.histo_phases[0][source.fast.slow.hist.name]
        evidence.compare('background_parity', value['background'], np.asarray(native_hist['Data'][4])[order])
        # Mutating a fixed profile term after an admitted anchor must disable
        # its cached path. The fallback and reference use the same new term.
        last = points[4:6]
        hfx = f":{native_hist['hId']}:"
        source.fast.native.parms[hfx+'W'] += .01
        with calls.stage('profile_mutation_fallback'):
            changed = engine.evaluate(last[1])
            expected = source.native(last[1])
        evidence.compare('changed_profile', changed, expected)
        assert engine.disabled
        record('changed_profile', engine.diagnostics())
        # A real mask is an unsupported fast scope, not a mask to be erased.
        with calls.stage('masked_fixture_preparation'):
            masked, _ = fixture(Path(output)/'masked-fixture')
        evidence.seal()
        mh = masked.fast.native.histo_phases[0][masked.fast.slow.hist.name]
        original_x = np.asarray(mh['Data'][0]).copy()
        mask = np.zeros(len(original_x), bool); mask[len(mask)//2] = True
        mh['Data'][0] = np.ma.array(original_x, mask=mask)
        mpoints = points_for(masked)[:2]
        assert pnc.for_source(masked, mpoints) is None
        with calls.stage('masked_renderer_and_reference'):
            mv = examples.render_native(masked, mpoints, kind='PNC', check_indices=set(), progress=lambda *a: None)
            mo = assert_rendered(mv, masked, mpoints)
            expected = np.array([masked.native(point)[mo] for point in mpoints])
        evidence.compare('masked_native_parity', mv['curves'], expected, mask=mask)
        assert mv['renderer']['method'] == 'original native profile'
        assert np.array_equal(np.ma.getmaskarray(mh['Data'][0]), mask)
        record('masked', dict(original_native=True, mask_preserved=True))
        # Fault injection is confined to the returned batch array; original
        # native and SF functions/pins stay unchanged. Bad anchors cannot enter
        # the cache or cause the completed native profile to be repeated.
        with calls.stage('bad_anchor_fixture_preparation'):
            bad_source, _ = fixture(Path(output)/'bad-anchor-fixture')
        evidence.seal()
        bpoints = points_for(bad_source)[:2]
        bad = pnc.for_source(bad_source, bpoints); assert bad is not None
        native_render = CWRawWindowSum.render
        def corrupt(*args, **kwargs):
            raw = native_render(*args, **kwargs)
            evidence.arrays('anchor_raw_sum', signal=raw)
            result = raw.copy(); result[0] += 1.
            return result
        with monkeypatch.context() as patch:
            patch.setattr(CWRawWindowSum, 'render', corrupt)
            with calls.stage('bad_anchor_native_then_fallback'):
                anchor = bad.evaluate(bpoints[0]); following = bad.evaluate(bpoints[1])
        assert bad.captures == 1 and bad.native_calls == 2 and not bad.cache and bad.rejected
        with calls.stage('bad_anchor_independent_reference'):
            expected = np.array([bad_source.native(point) for point in bpoints])
        evidence.compare('rejected_anchor_parity', np.array([anchor, following]), expected)
        record('rejected_anchor', bad.diagnostics())
        assert calls.entered['profile'] > 0 and calls.entered['structure_factor'] > calls.entered['profile']
        assert calls.entered['scalar_peak'] > 0 and calls.batch_kernel_rows == 0
        assert calls.entered['batch']==0 and calls.entered['raw_sum']==7
        assert calls.raw_sum_rows_entered==calls.raw_sum_rows_completed
        assert calls.raw_sum_points_entered==calls.raw_sum_points_completed
        assert calls.scalar_returns['unknown_or_failed']==0
        assert calls.entered == calls.returned
        result.update(status='passed', native_qualification=True,
            scope='One public invented ordinary PNC nuclear structure and fixed ADP/profile; no PNT/PXC/Ka2/texture claim')
    except BaseException as error:
        result['error'] = dict(type=type(error).__name__, message=str(error))
        raise
    finally:
        result['counts'] = calls.snapshot(); evidence.seal()
        write_json(Path(output)/'RESULT.json', result)


def test_real_PNC_raw_windows_public_fixture(tmp_path, monkeypatch):
    """Explicit invocation is required; never silently skip absent native ABI."""
    target = Path(os.environ.get('PNC_QUALIFICATION_OUTPUT', str(tmp_path/'evidence')))
    run(target, monkeypatch)
