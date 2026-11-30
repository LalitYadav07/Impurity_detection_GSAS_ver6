"""Explicit installed-native bulk PNC policy test; not collected by default.

Uses a public invented structure. Native execution requires a separate
reviewed image job. Importing this file performs no native calculation.
"""
import os
from pathlib import Path

import numpy as np

from pnc_public_fixture import fixture
from pnc_production_contract import ProductionCalls,ProfileReturns,STAGES,check_stage,points,retained_native,native_time_budget,bound_output
from pnc_qualification_support import Evidence,SFReturns,assert_rendered,write_json


def run(output,monkeypatch):
    from GSASII import GSASIIstrMath as math
    from gpx_recipe.preparation import structural_examples as examples
    from gpx_recipe.preparation.structural_rendering_status import summarize
    from gpx_recipe.structural_live.optimization import native_pnc_forward as pnc
    from gpx_recipe.structural_live.optimization.native_cw_window_sum import CWRawWindowSum
    from gpx_recipe.live import native_cw_peak_batch as CW
    output=Path(output);evidence=Evidence(output)
    result=dict(schema='radar-installed-bulk-PNC-native/v1',status='failed',native_qualification=False,
                observations_included=False,training=False,fitting=False,cases={})
    calls=ProductionCalls(output,dict(profile=math.getPowderProfile,structure_factor=math.StructureFactor2,
        scalar_peak=math.G2pwd.getFCJVoigt3,batch=CW.NativeCWPeakBatch.render,raw_sum=CWRawWindowSum.render))
    sf_returns=SFReturns(evidence,hit_code=pnc.NativePNCForward.evaluate.__code__,
        driver_code=math.getPowderProfile.__code__,stage=lambda:calls.stage_name)
    profile_returns=ProfileReturns(evidence)
    def retain_return(name,frame,value):
        sf_returns(name,frame,value);profile_returns(name,frame,value)
    calls.return_observer=retain_return
    original=None;source=None;wrapped=None
    def publish(name,value):
        result['cases'][name]=value;write_json(output/'RESULT.json',result)
    def render_rows(s,rows,name,checks):
        value=examples.render_native(s,rows,kind='PNC',check_indices=checks,progress=lambda *a:None)
        evidence.arrays(name,points=rows,q=value['q'],curves=value['curves'],background=value['background'],labels=value['labels'])
        publish(name,{k:value[k]for k in ('renderer','native_checks','regenerated','original_only')})
        return value
    try:
        from pnc_production_preflight import main as preflight
        preflight(Path(__file__).with_name('controls')/'pnc-production-source-manifest.json',
                  Path(__file__).parent,output/'PREFLIGHT.json')
        before=calls.snapshot()
        with calls.stage('fresh_public_fixture'):source,inputs=fixture(output/'fixture')
        write_json(output/'PUBLIC-INPUTS.json',inputs);check_stage(calls,before,'fresh_public_fixture')
        p=points(source);evidence.arrays('requested32',points=p)
        original,wrapped,returned=retained_native(source,evidence);source.native=wrapped
        engines=[];factory=pnc.for_source
        def keep(s,rows):
            engine=factory(s,rows)
            if engine is not None:
                engines.append(engine)
                class SavedEngine:
                    def evaluate(self,point):
                        value=engine.evaluate(point)
                        evidence.arrays('raw_return_'+str(engine.requests).zfill(3),point=point,signal=value)
                        return value
                    def diagnostics(self):return engine.diagnostics()
                return SavedEngine()
            return None
        before=calls.snapshot()
        with monkeypatch.context() as patch:
            patch.setattr(pnc,'for_source',keep)
            with calls.stage('bulk32_raw_and_checks'):value=render_rows(source,p,'bulk32',{0,31})
        check_stage(calls,before,'bulk32_raw_and_checks')
        assert len(engines)==1
        engine=engines[0];d=engine.diagnostics()
        assert d['captures']==1 and d['hits']==31 and d['cache_entries']==1 and d['evictions']==0
        assert d['minimum_cell_repeats']==32 and d['raw_window_sum_calls']==32 and d['cached_peak_fortran_calls']==0
        assert not d['bypasses'] and not d['disabled'] and d['numeric_cache_bytes']<=64*1024**2
        assert value['native_checks']==2 and value['regenerated']==0 and not value['original_only']
        order=assert_rendered(value,source,p)
        before=calls.snapshot()
        with calls.stage('independent_bulk32_reference'):
            expected=np.array([source.native(point)[order]for point in p])
        check_stage(calls,before,'independent_bulk32_reference')
        evidence.compare('bulk32_parity',value['curves'],expected)
        h=source.fast.native.histo_phases[0][source.fast.slow.hist.name]
        evidence.compare('background_parity',value['background'],np.asarray(h['Data'][4])[order])
        status=summarize(dict(examples=32,renderer=d,independent_native_anchor_checks=2,
            regenerated_examples=0,original_profile_fallback=False,rendering_timing_seconds=value['timing_seconds']))
        write_json(output/'RENDERING-STATUS.json',status)
        assert status['schema']=='radar-structural-rendering-status/v2'
        # Test all31 request rows for ineligibility, but calculate only the
        # two declared endpoint probes. Do not imply31 fallback curves ran.
        before=calls.snapshot();short=p[:31]
        assert factory(source,short)is None and calls.snapshot()==before
        sample=short[[0,-1]]
        with calls.stage('below31_two_fallback_and_reference'):
            small=render_rows(source,sample,'below31_two_fallback',set())
            expected=np.array([source.native(point)[order]for point in sample])
        check_stage(calls,before,'below31_two_fallback_and_reference')
        evidence.compare('below31_endpoint_parity',small['curves'],expected)
        assert small['renderer']=={'method':'original native profile'}
        publish('below31_scope',dict(request_rows=31,executed_fallback_rows=2,independent_rows=2))
        original_axis=h['Data'][0];mask=np.zeros(len(original_axis),bool);mask[len(mask)//2]=True
        try:
            h['Data'][0]=np.ma.array(np.asarray(original_axis),mask=mask)
            before=calls.snapshot();assert factory(source,p)is None and calls.snapshot()==before
            with calls.stage('masked32_two_fallback_and_reference'):
                masked=render_rows(source,p[[0,-1]],'masked32_two_fallback',set())
                expected=np.array([source.native(point)[order]for point in p[[0,-1]]])
            check_stage(calls,before,'masked32_two_fallback_and_reference')
            evidence.compare('masked_endpoint_parity',masked['curves'],expected,mask=mask)
            assert np.array_equal(np.ma.getmaskarray(h['Data'][0]),mask)
            assert masked['renderer']=={'method':'original native profile'}
        finally:h['Data'][0]=original_axis
        hfx=f":{h['hId']}:";source.fast.native.parms[hfx+'W']+=.01
        before=calls.snapshot()
        with calls.stage('changed_profile_fallback_and_reference'):
            changed=engine.evaluate(p[-1]);expected=source.native(p[-1])
        check_stage(calls,before,'changed_profile_fallback_and_reference')
        evidence.compare('profile_change_parity',changed,expected);assert engine.disabled
        publish('changed_profile',engine.diagnostics())
        snapshot=calls.snapshot()
        assert snapshot['entered']==snapshot['returned']
        assert snapshot['entered']['profile']==47 and snapshot['entered']['structure_factor']==78
        assert snapshot['entered']['raw_sum']==32 and snapshot['entered']['batch']==0
        assert snapshot['unknown_scalar_returns']==0
        assert snapshot['raw_rows_entered']==snapshot['raw_rows_completed']
        assert snapshot['raw_points_entered']==snapshot['raw_points_completed']
        assert returned[0]==45  # All non-setup native returns retained once.
        assert profile_returns.count==47
        result.update(status='passed',native_qualification=True,
            scope='One invented PNC structure;32 full eligible rows,31-row admission-only check with2fallback endpoints, masked32 admission-only check with2endpoints; no broad performance or other-probe claim.')
    except BaseException as error:
        result['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        if source is not None and original is not None and source.native is wrapped:source.native=original
        result['counts']=calls.snapshot();evidence.seal();write_json(output/'RESULT.json',result)
        bound_output(output)


def test_real_installed_bulk_PNC_policy(tmp_path,monkeypatch):
    output=Path(os.environ.get('PNC_QUALIFICATION_OUTPUT',str(tmp_path/'evidence')))
    with native_time_budget():run(output,monkeypatch)
