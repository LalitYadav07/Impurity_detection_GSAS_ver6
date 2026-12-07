from copy import deepcopy
import pytest
from gpx_recipe.tof_profile import capabilities, capability_records, gamma_domain, gaussian_domain
from gpx_recipe.contracts import validate_plan, stage_table
from gpx_recipe.execution import parameter_matches_target
from gpx_recipe.schema import response_schema
from test_contracts import context, plan


def test_release_is_available_native_tof_term_and_exact_histogram(context, plan):
    context['histograms'][0].update(native_id=3,instrument={'Type':'PNT','X':0,'Y':-1,
        'sig-0':1.,'sig-1':0.,'sig-2':0.,'sig-q':0.})
    t={'kind':'instrument_profile','histogram':'h0','parameter':'X'}
    plan['stages']=[dict(id='width',title='TOF width',cycles=20,free=[t],constraints=[])]
    validate_plan(plan,context)
    assert stage_table(plan)[0]['free']==['instrument_profile:h0:X']
    row={'name':':3:X','group':'instrument_profile','phase_id':None,'histogram_id':3,'family':'X'}
    assert parameter_matches_target(row,t,context)
    for wrong in ({'family':'Y'},{'histogram_id':4},{'phase_id':2}):
        assert not parameter_matches_target({**row,**wrong},t,context)
    t['parameter']='Z'
    with pytest.raises(ValueError,match='native TOF'):validate_plan(plan,context)
    t['parameter']=['X']
    with pytest.raises(ValueError,match='native TOF'):validate_plan(plan,context)
    t['parameter']='X';context['histograms'][0]['instrument']['Type']='PNC'
    with pytest.raises(ValueError):validate_plan(plan,context)


def test_no_joint_sample_width_release(context,plan):
    context['histograms'][0]['instrument']={'Type':'PNT','X':0,
        'sig-0':1.,'sig-1':0.,'sig-2':0.,'sig-q':0.}
    context['phases'][0]['histogram_phase_models']={'h0':{'Size':['isotropic']}}
    plan['stages'][0]['free']=[dict(kind='instrument_profile',histogram='h0',parameter='X'),dict(kind='sample_size',phase='p0',histogram='h0')]
    with pytest.raises(ValueError,match='confounded'):validate_plan(plan,context)


def test_signed_coefficients_and_interior_width_minimum():
    assert gamma_domain({'X':5.25,'Y':-.2},.2,4)['gamma_min']>0
    with pytest.raises(ValueError,match='negative'):gamma_domain({'Z':3,'X':-4,'Y':1},1,3)
    full={'Type':'PNT','X':0,'Y':-1,'sig-0':1.,'sig-1':0.,'sig-2':0.,'sig-q':0.}
    assert capabilities({'instrument':full})['X']==0.
    assert capabilities({'instrument':full})['Y']==-1.
    assert not capabilities({'instrument':{'Type':'PNT','X':0,'Y':-1}})
    assert not capabilities({'instrument':{'Type':'PNC','X':1}})


def test_profile_and_atom_x_are_different_schema_targets():
    kinds=response_schema()['properties']['stages']['items']['properties']['free']['items']['anyOf']
    assert any(t['properties']['kind']['enum']==['instrument_profile'] for t in kinds)
    assert any(t['properties']['kind']['enum']==['atom'] for t in kinds)


def test_literal_profile_terms_preserve_each_coefficient_and_bank():
    from gpx_recipe.intent import literal_stage_cards
    ctx={'histograms':[{'key':'h0','name':'bank1'},{'key':'h1','name':'bank2'}], 'phases':[]}
    cards=literal_stage_cards('Complete free set.\nStage 1: Free: h0 TOF instrument profile X; h0 TOF instrument profile Y; h1 TOF instrument profile Z.',ctx)
    assert cards[0]['literal_free']==[
        {'kind':'instrument_profile','histogram':'h0','parameter':'X'},
        {'kind':'instrument_profile','histogram':'h0','parameter':'Y'},
        {'kind':'instrument_profile','histogram':'h1','parameter':'Z'}]


def test_gaussian_keys_are_per_histogram_and_never_invent_sig3(context, plan):
    histogram = context['histograms'][0]
    histogram.update(native_id=3, instrument={'Type':'PNT', 'sig-0':100., 'sig-1':2.,
                                               'sig-2':.2, 'sig-q':.5, 'X':0.})
    for key in ('sig-0', 'sig-1', 'sig-2', 'sig-q'):
        plan['stages']=[dict(id='width',title='TOF width',cycles=20,
            free=[dict(kind='instrument_profile',histogram='h0',parameter=key)],constraints=[])]
        assert validate_plan(plan,context)
    plan['stages'][0]['free'][0]['parameter']='sig-3'
    with pytest.raises(ValueError, match='no sig-3'):
        validate_plan(plan,context)
    histogram['instrument'].pop('sig-q')
    assert 'sig-0' not in capabilities(histogram)
    assert not next(x for x in capability_records(histogram) if x['native_key']=='sig-q')['present']
    plan['stages'][0]['free'][0]['parameter']='X'
    with pytest.raises(ValueError, match='missing or nonfinite: sig-q'):
        validate_plan(plan,context)


def test_gaussian_variance_checks_interior_and_exact_native_terms():
    assert gaussian_domain({'sig-0':4.,'sig-1':1.,'sig-2':0.,'sig-q':1.}, .5, 4)['variance_min'] > 0
    with pytest.raises(ValueError, match='non-positive'):
        gaussian_domain({'sig-0':1.,'sig-1':1.,'sig-2':0.,'sig-q':-3.}, .1, 4)
    with pytest.raises(ValueError, match='missing sig-q'):
        gaussian_domain({'sig-0':1.,'sig-1':1.,'sig-2':0.}, .1, 4)


def test_ambiguous_sigma3_requests_clarification_without_model_substitution(context):
    from gpx_recipe.planner import make_plan
    result=make_plan('Refine σ0, σ1, σ2 and σ3 instrument profile.', context)
    assert result['status']=='needs_input' and not result['calls'] and not result['plan']['stages']
    assert 'no sig-3' in result['plan']['questions'][-1]
    assert make_plan('Refine σ₃ instrument width.',context)['status']=='needs_input'


def test_literal_gaussian_free_set_retains_exact_keys():
    from gpx_recipe.intent import literal_stage_cards
    ctx={'histograms':[{'key':'h0','name':'bank1'}], 'phases':[]}
    cards=literal_stage_cards('Complete free set.\nStage 1: Free: h0 TOF instrument profile sig-0; h0 TOF instrument profile sig-q.',ctx)
    assert [t['parameter'] for t in cards[0]['literal_free']] == ['sig-0','sig-q']


def test_planner_never_substitutes_lorentzian_width_for_sigma_request():
    from gpx_recipe.planner import check_gaussian_profile_intent
    proposed={'stages':[{'free':[{'kind':'instrument_profile','histogram':'h0','parameter':'X'}]}]}
    with pytest.raises(ValueError,match='substitutes Lorentzian X'):
        check_gaussian_profile_intent('Refine σ0 and sig-1, not X, Y, Z.',proposed,[])
    with pytest.raises(ValueError,match='substitutes Lorentzian X'):
        check_gaussian_profile_intent('Refine σ0; do not refine profile X.',proposed,[])
    check_gaussian_profile_intent('Refine σ0 and refine instrument profile X.',proposed,[])
