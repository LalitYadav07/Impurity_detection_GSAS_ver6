"""Exact prepared equality suppresses advice only, after physical admission."""
import copy
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

torch=pytest.importorskip('torch')
from gpx_recipe.preparation import structural_attention_weights as weights
from gpx_recipe.preparation import structural_paired_ranker as paired
from gpx_recipe.preparation import structural_readout_health as health
from gpx_recipe.preparation.structural_ranking_result import validate


def ranker(monkeypatch,kind):
    model=object.__new__(paired.Ranker)
    model.metadata=dict(parent_sha256='a'*64,instrument_sha256='b'*64,
        reference_kind=kind,classes=[12,166],candidate_groups={'parent':12,'child':166})
    model.edges=np.linspace(1.,3.,65)
    model.mean=np.asarray([.2,.3,.4],np.float32).reshape(3,1)
    model.scale=np.ones((3,1),np.float32)
    model.support_prototypes=np.zeros((1,3*64),np.float32)
    model.support_limit=100.
    model.routes={'12':['parent'],'166':['child']}
    model.mode_spec=None;model.model=object();calls=[]
    def forward(network,feature,**kwargs):
        assert network is model.model
        calls.append(feature.numpy().copy())
        return torch.tensor([[.25,1.25]]),torch.tensor([True])
    monkeypatch.setattr(health,'forward',forward)
    return model,calls


def inputs(kind):
    q=np.linspace(1.,3.,129);foreground=np.linspace(2.,4.,len(q))
    reference=dict(q=q.copy(),intensity=foreground+8.,background=np.full_like(q,8.))
    if kind==weights.FIXED_REFERENCE_KIND:
        reference.update(kind='measured_before_transition',parent_sha256='a'*64,
            instrument_sha256='b'*64,source_sha256='c'*64)
    return q,foreground+2.,dict(background=np.full_like(q,2.),reference=reference,
        parent_sha256='a'*64,instrument_sha256='b'*64)


@pytest.mark.parametrize('kind',sorted(weights.REFERENCE_KINDS))
def test_identical_foregrounds_do_not_call_model_before_or_after_affine(monkeypatch,kind):
    model,calls=ranker(monkeypatch,kind);q,y,kw=inputs(kind)
    original=(q.copy(),y.copy(),copy.deepcopy(kw))
    result=model.rank(q,y,**kw)
    assert not calls and result['ranking_available'] is False
    assert 'no difference' in result['reason']
    assert result['candidate_order']==['child','parent']
    assert all(row['model_score'] is None for row in result['families'])
    assert result['candidate_pruning_authorized'] is False
    assert result['complete_native_search_required'] is True
    for actual,expected in ((q,original[0]),(y,original[1]),
            (kw['reference']['intensity'],original[2]['reference']['intensity']),
            (kw['background'],original[2]['background'])):
        np.testing.assert_array_equal(actual,expected)


@pytest.mark.parametrize('kind',sorted(weights.REFERENCE_KINDS))
def test_changed_pair_preserves_scores_and_order(monkeypatch,kind):
    model,calls=ranker(monkeypatch,kind);q,y,kw=inputs(kind)
    y=y.copy();y[40:70]+=1.
    result=model.rank(q,y,**kw)
    assert len(calls)==1 and result['ranking_available'] is True
    assert result['candidate_order']==['child','parent']
    expected=torch.tensor([.25,1.25]).softmax(0).numpy()
    assert [(r['space_group'],r['candidate_ids'])for r in result['families']]==[(166,['child']),(12,['parent'])]
    np.testing.assert_array_equal([r['model_score']for r in result['families']],expected[::-1])


@pytest.mark.parametrize('change',['parent','instrument','grid','gap','nonfinite'])
def test_invalid_admission_cannot_become_a_no_change_answer(monkeypatch,change):
    model,calls=ranker(monkeypatch,weights.REFERENCE_KIND);q,y,kw=inputs(weights.REFERENCE_KIND)
    if change=='parent':kw['parent_sha256']='f'*64
    elif change=='instrument':kw['instrument_sha256']='f'*64
    elif change=='grid':q=q[::-1]
    elif change=='gap':kw['valid']=np.r_[np.ones(40,bool),np.zeros(10,bool),np.ones(79,bool)]
    else:y=y.copy();y[10]=np.nan
    with pytest.raises(ValueError):model.rank(q,y,**kw)
    assert calls==[]


@pytest.mark.parametrize('change',['before','difference'])
def test_both_exact_equality_conditions_are_required(monkeypatch,change):
    model,calls=ranker(monkeypatch,weights.REFERENCE_KIND)
    value=np.ones((3,64),np.float32);value[2]=0.
    if change=='before':value[0,3]=np.nextafter(value[0,3],np.float32(2.))
    else:value[2,3]=np.nextafter(np.float32(0.),np.float32(1.))
    result=model._rank_features(dict(features=value,coverage=np.ones(64,np.float32)))
    assert result['ranking_available'] is True and len(calls)==1


def worker_unavailable_case(tmp_path,monkeypatch,compatible):
    """Shared mocked worker return; no dependency on the separately packaged UI."""
    from gpx_recipe.preparation import structural_ranking_native as native
    from gpx_recipe.preparation import structural_ranking_hints as hints
    from gpx_recipe.preparation import structural_hints,reference,structural_domain
    from gpx_recipe.structural_live import native as runtime
    from gpx_recipe.symmetry import worker
    checked=[];reason='The reference and current pattern have no difference in the supported Q bins; retain the reference and every native hypothesis'
    protocol=dict(kind='structural',source=dict(path='source.gpx',sha256='a'*64),
        implementation_sha256='b'*64,magnetic_function_sha256='c'*64,
        parent_phase='parent',histogram='bank',parent_setting_sha256='d'*64,
        candidates=[dict(id='parent'),dict(id='child')])
    (tmp_path/'source.gpx').write_text('owned mocked source')
    metadata=tmp_path/'model.json';metadata.write_text(json.dumps(dict(schema=weights.SCHEMA)))
    entry=dict(entry='e'*24,grid={},files=dict(parent={'sha256':'a'*64},instrument={'sha256':'f'*64}))
    doc=dict(snapshot_sha256='1'*64,ranking_models=dict(entries=[entry]))
    phase=SimpleNamespace(data={'General':{'SGData':{}},'Histograms':{'bank':{'Use':True}}},name='parent')
    histogram=SimpleNamespace(name='bank')
    project=SimpleNamespace(phase=lambda name:phase,histogram=lambda name:histogram,phases=lambda:[phase])
    monkeypatch.setattr(native,'validate_protocol',lambda p:p)
    monkeypatch.setattr(native,'verify_inputs',lambda *a:checked.append('inputs'))
    monkeypatch.setattr(native,'package_signature',lambda:'b'*64)
    monkeypatch.setattr(structural_hints,'read',lambda *a:doc)
    monkeypatch.setattr(hints,'checked_files',lambda *a:dict(model=metadata,parent=tmp_path/'parent.cif',instrument=tmp_path/'bank.instprm'))
    monkeypatch.setattr(runtime,'modules',lambda:(SimpleNamespace(G2Project=lambda **k:project),))
    monkeypatch.setattr(runtime,'require_nuclear_runtime',lambda:checked.append('runtime'))
    monkeypatch.setattr(worker,'require_runtime',lambda *a:None)
    monkeypatch.setattr(worker,'runtime_identity',lambda:{})
    monkeypatch.setitem(sys.modules,'gsas_magnetic_preflight',SimpleNamespace(setting_fingerprint=lambda v:'d'*64))
    monkeypatch.setattr(native,'require_unconstrained_project',lambda *a:checked.append('constraints'))
    monkeypatch.setattr(reference,'create_reference',lambda *a,**k:dict(path='mocked',parent_phase='parent',histogram='bank'))
    monkeypatch.setattr(structural_domain,'maximum_parent_metric',lambda *a:.001)
    def check(*a,**k):
        checked.append('physical_context')
        if not compatible:raise ValueError('Prepared bank profile differs')
    monkeypatch.setattr(native,'require_compatible',check)
    def observe(*a,**k):
        checked.append('observed')
        return dict(q=[1.,2.],intensity=[3.,4.],background=[0.,0.],reference={})
    monkeypatch.setattr(native,'observed_features',observe)
    def unavailable(*a,**k):
        checked.append('rank')
        return dict(ranking_available=False,support=None,reason=reason)
    monkeypatch.setattr(hints,'rank',unavailable)
    result=native.rank_gpx(tmp_path,protocol,tmp_path/'output')
    return result,protocol,checked,reason


@pytest.mark.parametrize('compatible',[True,False])
def test_worker_preserves_unavailable_reason_without_bypassing_checks(tmp_path,monkeypatch,compatible):
    import builtins
    original_import=builtins.__import__
    def worker_import(name,*args,**kwargs):
        if name=='radar_pd_nova' or name.startswith('radar_pd_nova.'):
            raise AssertionError('Worker test must not depend on the UI package')
        return original_import(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',worker_import)
    result,protocol,checked,reason=worker_unavailable_case(tmp_path,monkeypatch,compatible)
    validate(result,protocol)
    assert result['ranking_available'] is False and result['candidate_order']==['parent','child']
    assert result['families']==[] and result['entry_id'] is result['bank'] is None
    assert result['candidate_pruning_authorized'] is False and result['complete_native_search_required'] is True
    assert checked[:3]==['inputs','runtime','constraints'] and checked[-1]=='inputs'
    assert result['checks'][0]['status']==('inference_unavailable'if compatible else'incompatible')
    if compatible:
        assert checked.index('physical_context')<checked.index('observed')<checked.index('rank')
        assert result['checks'][0]['reason']==reason
        assert reason in result['reason']
    else:
        assert 'rank'not in checked and 'observed'not in checked
        assert result['checks'][0]['reason']=='Prepared bank profile differs'
        assert 'Prepared bank profile differs'in result['reason']
        assert 'no difference'not in result['reason']
