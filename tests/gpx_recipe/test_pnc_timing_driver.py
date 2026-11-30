"""Synthetic timing/seam tests; no GSAS-II, native helpers or real inputs."""
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

import pnc_timing_driver as d
import pnc_timing_isolation as isolation


class Source:
    mode_dimensions=2;cell_dimensions=3
    radii=np.ones(5)
    def __init__(self):
        x=np.linspace(12.,125.,701);bg=np.full(701,.25)
        hist=NS(name='bank',data={'data':[{'Dummy':True},[x,np.zeros(701),np.ones(701)]],
                                      'Instrument Parameters':[{}]})
        native=NS(lattice=NS(Pos2dsp=lambda inst,axis:1/axis),
            histo_phases=[{'bank':{'Data':[x,None,None,None,bg]}},{}])
        self.fast=NS(x=x,slow=NS(hist=hist),native=native)
        self.native_count=0
    def check(self,p):
        p=np.asarray(p);assert p.shape==(5,) and np.isfinite(p).all();return p
    def native(self,p):
        self.native_count+=1
        return np.linspace(1.,2.,701)+p[0]+2*p[2]


def fixture(path):
    path.mkdir()
    return Source(),{'public':'synthetic-no-science'},dict(entered=dict(profile=2,SF=2),returned=dict(profile=2,SF=2))


def fake_factory(variant):
    def create(source,rows):
        keys=[tuple(p[2:]) for p in rows]
        repeated={key for key in keys if keys.count(key)>1}
        if not repeated:return None
        class Engine:
            def __init__(self):
                self.captures=0;self.hits=0;self.full=0;self.cache=[];self.bypasses={};self.evictions=0
            def evaluate(self,p):
                key=tuple(p[2:])
                if key not in repeated:
                    self.full+=1
                    reason='cell not selected for repeated-cell reuse'
                    self.bypasses[reason]=self.bypasses.get(reason,0)+1
                    return source.native(p)
                if key not in self.cache:
                    self.captures+=1;self.full+=1
                    if len(self.cache)==2:self.cache.pop(0);self.evictions+=1
                    self.cache.append(key)
                    return source.native(p)
                self.hits+=1
                return np.linspace(1.,2.,701)+p[0]+2*p[2]
            def diagnostics(self):
                return dict(captures=self.captures,hits=self.hits,disabled=False,
                    full_native_calls=self.full,structure_factor_only_calls=self.hits,
                    batch_calls=self.captures+self.hits,raw_window_sum_calls=self.captures+self.hits,
                    cached_peak_fortran_calls=0,cache_entries=len(self.cache),numeric_cache_bytes=100,
                    evictions=self.evictions,
                    bypasses=dict(self.bypasses))
        return Engine()
    return create


@pytest.fixture
def examples(monkeypatch):
    from gpx_recipe.preparation import structural_examples
    monkeypatch.setattr(structural_examples,'geometry_labels',lambda s,p:np.array([63,63],np.int32))
    return structural_examples


def test_exact_roster_and_native_budget():
    rows=d.roster()
    assert len(rows)==len({r['id'] for r in rows})==45
    assert len({r['child'] for r in rows})==15
    assert sum(r['expected']['rows'] for r in rows)==720
    assert sum(r['expected']['total_profiles'] for r in rows)==500
    assert sum(r['expected']['SF'] for r in rows)==850
    assert sum(r['expected']['batch_calls'] for r in rows)==200
    assert sum(r['expected']['raw_sum_calls'] for r in rows)==200
    assert {v:sum(r['expected']['total_profiles'] for r in rows if r['variant']==v)
            for v in d.VARIANTS}==dict(native=270,records=115,raw=115)


@pytest.mark.parametrize('workload',d.WORKLOADS)
def test_points_exact_cell_multiplicity_and_immutable(workload):
    source=Source();p=d.points(workload,source)
    counts=sorted([sum(np.array_equal(row[2:],other[2:]) for other in p) for row in p])
    assert counts=={'repeated32':[32]*32,'paired8':[2]*8,'unique8':[1]*8}[workload]
    assert not p.flags.writeable and np.all(p[:,1]==0) and np.all(p[:,3:]==0)


def test_renderer_clone_leaves_installed_raw_factory_and_math_unmodified(examples):
    from gpx_recipe.structural_live.optimization import native_pnc_forward
    original_fn=examples.render_native;original_factory=native_pnc_forward.for_source
    original_labels=examples.geometry_labels
    source=Source();rows=d.points('unique8',source)
    clone=isolation.isolated_renderer(examples,isolation.native_factory)
    value=clone(source,rows,kind='PNC',check_indices=set(),progress=lambda *a:None)
    assert value['renderer']=={'method':'original native profile'} and source.native_count==8
    assert examples.render_native is original_fn and examples.geometry_labels is original_labels
    assert native_pnc_forward.for_source is original_factory
    assert clone.__globals__ is not examples.__dict__


def test_records_loaded_under_private_alias_only():
    from gpx_recipe.structural_live.optimization import native_pnc_forward
    before=native_pnc_forward.for_source
    path=Path(__file__).with_name('controls')/'pnc_records_7c27.py'
    module=isolation.load_records(path)
    assert module.__name__==isolation.RECORDS_ALIAS
    assert importlib.import_module('gpx_recipe.structural_live.optimization.native_pnc_forward').for_source is before
    assert module.for_source is not before and isolation.load_records(path) is module


def test_changed_control_hash_fails_before_import(tmp_path):
    p=tmp_path/'control.py';p.write_text("raise AssertionError('must not import')")
    with pytest.raises(ValueError,match='differs'):isolation.load_records(p)


def test_alias_owned_by_other_source_rejected(monkeypatch,tmp_path):
    path=Path(__file__).with_name('controls')/'pnc_records_7c27.py'
    monkeypatch.setitem(sys.modules,isolation.RECORDS_ALIAS,NS(__file__=str(tmp_path/'other.py')))
    with pytest.raises(ValueError,match='another source'):isolation.load_records(path)


def test_shared_dependency_identity_is_exact(tmp_path):
    p=tmp_path/'dep.py';p.write_text('x=1\n');manifest={'dep.py':isolation.file_record(p)}
    assert isolation.verify_tree(tmp_path,manifest)==1
    p.write_text('x=2\n')
    with pytest.raises(ValueError,match='changed'):isolation.verify_tree(tmp_path,manifest)


def test_extra_dependency_not_hidden_by_partial_manifest(tmp_path):
    p=tmp_path/'dep.py';p.write_text('x=1\n');manifest={'dep.py':isolation.file_record(p)}
    (tmp_path/'extra.py').write_text('x=2\n')
    with pytest.raises(ValueError,match='inventory'):isolation.verify_tree(tmp_path,manifest)


@pytest.mark.parametrize('relative',['../escape.py','/absolute.py'])
def test_dependency_paths_cannot_escape(tmp_path,relative):
    with pytest.raises(ValueError):isolation.verify_tree(tmp_path,{relative:{}})


def test_actual_shared_source_closure_matches_7c27():
    root=Path(__file__).resolve().parents[2]
    m=json.loads((Path(__file__).with_name('controls')/'pnc-timing-source-isolation.json').read_text())
    assert isolation.verify_tree(root/'nova/src/gpx_recipe',m['current_files'])==460
    assert len(m['shared_files'])==458
    assert set(m['permitted_changed_files'])=={
        'nova/src/gpx_recipe/structural_live/optimization/native_pnc_forward.py',
        'nova/src/gpx_recipe/structural_live/optimization/native_cw_window_sum.py'}
    for key,value in m['shared_files'].items():assert m['current_files'][key]==value


@pytest.mark.parametrize('setup_calls',[2,3])
def test_setup_counter_uses_same_preparation_entry_and_rejects_extra(monkeypatch,tmp_path,setup_calls):
    # Both functions are pure stand-ins. This tests the actual setup counter,
    # imports and context teardown, with no installed GSAS or native work.
    def sf():return None
    def profile():sf();return None
    import types
    gsas=types.ModuleType('GSASII');gsas.GSASIIstrMath=NS(getPowderProfile=profile,StructureFactor2=sf)
    monkeypatch.setitem(sys.modules,'GSASII',gsas)
    import pnc_raw_window_qualification as native_test
    def make(root):
        for _ in range(setup_calls):profile()
        return Source(),{}
    monkeypatch.setattr(native_test,'fixture',make)
    if setup_calls==2:
        _,_,proof=d.prepare_fixture(tmp_path/'setup')
        assert proof==dict(entered=dict(profile=2,SF=2),returned=dict(profile=2,SF=2))
    else:
        with pytest.raises(RuntimeError,match='exceeded2'):d.prepare_fixture(tmp_path/'setup')
    assert sys.getprofile() is None


@pytest.mark.parametrize('variant',d.VARIANTS)
@pytest.mark.parametrize('workload',d.WORKLOADS)
def test_real_renderer_seam_with_synthetic_source(tmp_path,examples,variant,workload):
    factory=isolation.native_factory if variant=='native' else fake_factory(variant)
    out=tmp_path/'case'
    result=d.run_case(out,variant,workload,fixture=fixture,examples=examples,factory=factory,
                      deadline=d.Deadline(240),profile_allocation=64)
    assert result['state']=='returned_case_gates_passed'
    assert result['native_entered']==result['native_completed']==d.expected(variant,workload)['profiles']
    assert result['rows_durable']==d.expected(variant,workload)['rows']
    assert np.load(out/'complete.npy').all()
    assert all(x['equal'] for x in d.compare_saved(out/'RETURN.npz',out/'RETURN.npz').values())
    assert not any(name.startswith('GSASII') for name in sys.modules)


def test_saved_outputs_agree_all_variants_and_contexts_are_fresh(tmp_path,examples):
    made=[]
    def fresh(path):
        value=fixture(path);made.append(value[0]);return value
    for variant in d.VARIANTS:
        d.run_case(tmp_path/variant,variant,'paired8',fixture=fresh,examples=examples,
                   factory=isolation.native_factory if variant=='native' else fake_factory(variant),
                   deadline=d.Deadline(240),profile_allocation=64)
    assert len({id(x) for x in made})==3
    assert all('native' not in s.__dict__ for s in made)
    for variant in ['records','raw']:
        assert all(x['equal'] for x in d.compare_saved(tmp_path/'native/RETURN.npz',tmp_path/variant/'RETURN.npz').values())


def test_failure_preserves_actual_returned_arrays_and_original_error(tmp_path,examples):
    def bad_factory(s,p):
        engine=fake_factory('raw')(s,p)
        old=engine.diagnostics
        def wrong():value=old();value['hits']=0;return value
        engine.diagnostics=wrong
        return engine
    out=tmp_path/'failed'
    with pytest.raises(ValueError,match='Expected repeated-cell'):
        d.run_case(out,'raw','repeated32',fixture=fixture,examples=examples,factory=bad_factory,
                   deadline=d.Deadline(240),profile_allocation=64)
    assert (out/'RETURN.npz').is_file() and np.load(out/'complete.npy').all()
    record=json.loads((out/'CASE.json').read_text())
    assert record['state']=='incomplete' and record['error']['message']=='Expected repeated-cell cache was not used'


def test_timeout_after_first_row_retains_prefix(tmp_path,examples):
    class Stop:
        n=0
        def check(self):
            self.n+=1
            if self.n==2:raise TimeoutError('test stop')
    out=tmp_path/'failed'
    with pytest.raises(TimeoutError,match='test stop'):
        d.run_case(out,'native','unique8',fixture=fixture,examples=examples,factory=isolation.native_factory,
                   deadline=Stop(),profile_allocation=64)
    record=json.loads((out/'CASE.json').read_text())
    assert record['rows_durable']==1 and record['native_completed']==1
    assert np.load(out/'complete.npy').tolist()==[True]+[False]*7
    assert np.isfinite(np.load(out/'curves.npy')[0]).all()


def test_native_count_cap_precedes_call_and_restores_method():
    s=Source();calls=d.ForwardCalls(1);original=s.native
    with pytest.raises(RuntimeError,match='before entry'):
        with calls.own(s):s.native(np.zeros(5));s.native(np.zeros(5))
    assert s.native==original and s.native_count==1 and calls.entered==calls.completed==1


def test_same_nan_bytes_are_not_valid_parity(tmp_path):
    p=tmp_path/'value.npz'
    np.savez(p,points=np.array([0.]),q=np.array([np.nan]),curves=np.array([0.]),labels=np.array([1]),background=np.array([0.]))
    assert not d.compare_saved(p,p)['q']['equal']


def test_output_retention_rejects_symlink(tmp_path):
    (tmp_path/'link').symlink_to('/dev/null')
    with pytest.raises(ValueError,match='symbolic'):d.retention(tmp_path)


def test_secondary_finalization_failure_does_not_mask_original(tmp_path,examples,monkeypatch):
    def denied(*args):raise RuntimeError('secondary retention failure')
    monkeypatch.setattr(d,'retention',denied)
    def wrong_fixture(path):raise ValueError('original fixture error')
    with pytest.raises(ValueError,match='original fixture error'):
        d.run_case(tmp_path/'case','native','unique8',fixture=wrong_fixture,
            examples=examples,factory=isolation.native_factory,deadline=d.Deadline(240),profile_allocation=64)
    record=json.loads((tmp_path/'case/CASE.json').read_text())
    assert record['error']['message']=='original fixture error'
    assert record['finalization_error']['message']=='secondary retention failure'


def test_independent_check_cpu_is_not_added_to_forward_cpu():
    source=Source();calls=d.ForwardCalls(10)
    factory=calls.factory(fake_factory('raw'))
    engine=factory(source,d.points('repeated32',source))
    with calls.own(source):
        engine.evaluate(np.zeros(5))
        forward=calls.forward_cpu_ns
        source.native(np.zeros(5))
    assert calls.forward_cpu_ns==forward and calls.check_cpu_ns>0
