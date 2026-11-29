import copy
import numpy as np
import pytest
from benchmarks.structural_campaign import invariant_native_parameters as N
from benchmarks.structural_campaign import parent_candidate_contract as C


def fixture(atomic=3,a0=.25):
    at=dict(source_positions=[['0','0','0']],child_dimensions=atomic,parent_dimensions=min(1,atomic),normalized_basis=np.eye(3)[:,:atomic].tolist(),normalized_basis_units='parent_fractional_displacement_per_angstrom')
    mt=dict(child_dimensions=6,parent_dimensions=1,normalized_basis=np.eye(6).tolist(),normalized_basis_units='reciprocal_angstrom_squared_per_dimensionless_coordinate',coordinate_units='dimensionless_relative_reciprocal_metric_trace')
    md=dict(schema='radar-invariant-coordinate-candidate/v1',native_qualified=False,training_admitted=False,static_definition=dict(atomic=at,metric=mt),dimensions=dict(atomic=atomic,metric=6));q=dict(metadata=md,identity=C.digest(md))
    model_ref={'path':'source-model.json','bytes':1,'sha256':'d'*64}
    basis=[['2','0','0'],['0','1','0'],['0','0','1']]
    mapping=dict(source_basis_rows=basis,source_model_ref=model_ref,source_basis_sha256=C.digest(dict(basis_rows=basis,source_model_ref=model_ref)),query_identity=q['identity'],native_qualified=False,training_admitted=False,query_reference_role='CURRENT',source_baseline_is_query_zero=False,sites=2,parent_indices=[0,0],source_occupancy=[1.,1.],source_uiso=[.01,.01],native_species=['O-2','O-2'],query_reference_state_identity='a'*64)
    p={f'0::A{i}':x for i,x in enumerate([a0,1.,1.,0.,0.,0.])};p['0::Vol']=float(1/np.sqrt(a0));p.update({'0:0:Scale':.5,':0:Zero':0.,'1::A0':42.})
    for i,x in enumerate([0.,.5]):
        p.update({f'0::Atype:{i}':'O-2',f'0::Amul:{i}':1.,f'0::AI/A:{i}':'I',f'0::Afrac:{i}':1.,f'0::AUiso:{i}':.01})
        for k,v in zip('xyz',[x,0.,-0.]):p[f'0::A{k}:{i}']=v;p[f'0::dA{k}:{i}']=-0.
    mapping['native_phase_id']=0;mapping['parameter_snapshot_sha256']=N.state_digest(p)
    eff=dict(positions=np.array([[0.,0.,-0.],[.5,0.,-0.]]),native_a=np.array([a0,1.,1.,0.,0.,0.]),occupancy=np.ones(2),uiso=np.array([.01,.01]))
    kwargs=dict(query=q,mapping=mapping,source_basis_rows=[['2','0','0'],['0','1','0'],['0','0','1']],effective_fields=eff,parameters=p,phase_id=0,source_refs={'source_model':model_ref,'snapshot':{'path':'snapshot.json','bytes':1,'sha256':'b'*64}},expected_fixed_sha256=N.state_digest(N.fixed_parameters(p)),atomic_abs_A=np.full(atomic,.01),metric_abs=np.full(6,.1))
    return kwargs


def test_zero_preserves_all_parameter_bits_and_input():
    f=fixture();before=N.state_digest(f['parameters']);b=N.prepare(**f);r=N.evaluate(b,np.zeros(3),np.zeros(6))
    assert r['zero_byte_identity']and not r['changed_keys']and N.state_digest(r['parameters'])==before==N.state_digest(f['parameters'])
    assert np.signbit(r['parameters']['0::dAz:0'])


def test_nonzero_parent_and_child_columns_and_source_order():
    f=fixture();b=N.prepare(**f);r=N.evaluate(b,[.001,.002,.003],np.zeros(6))
    assert np.allclose(r['effective_fields']['positions'],f['effective_fields']['positions']+[.0005,.002,.003],rtol=0,atol=1e-16)
    assert r['parameters']['0:0:Scale']==.5 and r['parameters']['1::A0']==42 and all('dA'in k for k in r['changed_keys'])


def test_nonorthogonal_source_basis():
    f=fixture();f['source_basis_rows']=[['2','0','0'],['1','1','0'],['0','0','1']];f['mapping']['source_basis_rows']=f['source_basis_rows'];f['mapping']['source_basis_sha256']=C.digest(dict(basis_rows=f['source_basis_rows'],source_model_ref=f['mapping']['source_model_ref']));b=N.prepare(**f);r=N.evaluate(b,[.002,.003,0.],np.zeros(6))
    s=np.array(f['source_basis_rows'],float).T
    delta=r['effective_fields']['positions']-f['effective_fields']['positions']
    assert np.allclose(delta@s.T,[.002,.003,0.],atol=1e-16,rtol=0)


def test_zero_atomic_space_is_supported():
    f=fixture(0);b=N.prepare(**f);r=N.evaluate(b,[],np.zeros(6));assert not r['changed_keys']


def test_metric_changes_A_and_matching_volume_only():
    f=fixture();b=N.prepare(**f);r=N.evaluate(b,np.zeros(3),[.001,0,0,0,0,0])
    assert set(r['changed_keys'])=={'0::A0','0::Vol'}
    a=r['effective_fields']['native_a'];assert r['parameters']['0::Vol']==1/np.sqrt(np.linalg.det(N.tensor(a)))


@pytest.mark.parametrize('field,value',[('phase_id',True),('phase_id',-1),('expected_fixed_sha256','c'*64)])
def test_bad_admission(field,value):
    f=fixture();f[field]=value
    with pytest.raises((ValueError,TypeError)):N.prepare(**f)


@pytest.mark.parametrize('field,value',[('Afrac',.5),('AUiso',.02),('Amul',2.),('Atype','O'),('AI/A','A'),('AU11',.1)])
def test_wrong_native_scattering_fields(field,value):
    f=fixture();f['parameters'][f'0::{field}:0']=value;f['expected_fixed_sha256']=N.state_digest(N.fixed_parameters(f['parameters']));f['mapping']['parameter_snapshot_sha256']=N.state_digest(f['parameters'])
    with pytest.raises(ValueError):N.prepare(**f)


def test_reject_reference_or_query_mismatch():
    f=fixture();f['mapping']['query_reference_role']='BEFORE'
    with pytest.raises(ValueError,match='CURRENT'):N.prepare(**f)
    f=fixture();f['query']['metadata']['dimensions']['atomic']=99
    with pytest.raises(ValueError):N.prepare(**f)


@pytest.mark.parametrize('q',[[True,False,False],[np.nan,0,0],['0','0','0'],[1j,0,0],[.1,0,0]])
def test_invalid_coordinates_fail_closed(q):
    b=N.prepare(**fixture())
    with pytest.raises(ValueError):N.evaluate(b,q,np.zeros(6))


def test_nonpositive_metric_rejected_without_mutation():
    f=fixture(a0=.01);b=N.prepare(**f);before=b.identity
    with pytest.raises(ValueError,match='Positive'):N.evaluate(b,np.zeros(3),[-.09,0,0,0,0,0])
    assert b.identity==before


def test_binding_rejects_mutation_and_does_not_alias_inputs():
    f=fixture();b=N.prepare(**f);f['parameters']['0:0:Scale']=2
    assert N.evaluate(b,np.zeros(3),np.zeros(6))['parameters']['0:0:Scale']==.5
    b._parameters['0:0:Scale']=3
    with pytest.raises(ValueError,match='changed'):N.evaluate(b,np.zeros(3),np.zeros(6))


def test_wrong_units_and_dimensions():
    f=fixture();f['query']['metadata']['static_definition']['atomic']['normalized_basis_units']='fractional';f['query']['identity']=C.digest(f['query']['metadata']);f['mapping']['query_identity']=f['query']['identity']
    with pytest.raises(ValueError,match='units'):N.prepare(**f)


@pytest.mark.parametrize('key',['0::Ax:0','0::Afrac:0','0::A0'])
def test_native_boolean_scalar_rejected(key):
    f=fixture();f['parameters'][key]=True
    f['expected_fixed_sha256']=N.state_digest(N.fixed_parameters(f['parameters']));f['mapping']['parameter_snapshot_sha256']=N.state_digest(f['parameters'])
    with pytest.raises(ValueError):N.prepare(**f)

def test_wrong_native_volume_is_rejected():
    f=fixture();f['parameters']['0::Vol']=3.;f['mapping']['parameter_snapshot_sha256']=N.state_digest(f['parameters'])
    with pytest.raises(ValueError,match='volume'):N.prepare(**f)


def test_wrong_invertible_source_transform_rejected():
    f=fixture();f['source_basis_rows']=[['2','0','0'],['1','1','0'],['0','0','1']]
    with pytest.raises(ValueError,match='authenticated source transform'):N.prepare(**f)

def test_changed_source_basis_certificate_rejected():
    f=fixture();f['mapping']['source_basis_sha256']='e'*64
    with pytest.raises(ValueError,match='certificate'):N.prepare(**f)

def test_actual_mapped_rational_field_spellings():
    f=fixture();f['mapping']['source_occupancy']=['1','1'];f['mapping']['source_uiso']=['1/100','1/100']
    b=N.prepare(**f);assert N.evaluate(b,np.zeros(3),np.zeros(6))['zero_byte_identity']


def test_identical_other_phase_cannot_replace_admitted_phase():
    f=fixture();other={k.replace('0::','1::',1):v for k,v in f['parameters'].items()if k.startswith('0::')}
    f['parameters'].update(other);f['mapping']['parameter_snapshot_sha256']=N.state_digest(f['parameters']);f['expected_fixed_sha256']=N.state_digest(N.fixed_parameters(f['parameters']));f['phase_id']=1
    with pytest.raises(ValueError,match='Phase identity'):N.prepare(**f)


def test_native_boolean_multiplicity_rejected():
    f=fixture();f['parameters']['0::Amul:0']=True;f['mapping']['parameter_snapshot_sha256']=N.state_digest(f['parameters']);f['expected_fixed_sha256']=N.state_digest(N.fixed_parameters(f['parameters']))
    with pytest.raises(ValueError,match='Finite real native'):N.prepare(**f)
