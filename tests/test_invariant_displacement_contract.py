from copy import deepcopy
from itertools import product
from itertools import permutations
from fractions import Fraction as F
import math
import numpy as np
import pytest
from benchmarks.structural_campaign import parent_candidate_contract as C
from benchmarks.structural_campaign import parent_metric_boundary as B
from benchmarks.structural_campaign import invariant_displacement_contract as D


def fixture(*,fixed=False,affine=False):
    rotations=[[[s[i]if i==j else 0 for j in range(3)]for i in range(3)]for s in product((-1,1),repeat=3)]
    positions=[[0,0,0]]if fixed else[['1/4',0,0],['3/4',0,0]]
    translations=[[0,0,0]for _ in rotations]
    if affine:
        rotations=[C.plain(C.E),C.plain(B.NEGATIVE_IDENTITY)]
        translations=[[0,0,0],['1/2',0,0]];positions=[['1/8',0,0],['3/8',0,0]]
    frame=dict(source_sha256='a'*64,rotations=rotations,translations=translations,
               positions=positions,lattice=[[2,0,0],[0,3,0],[0,0,4]])
    chart=dict(source_parent_sha256='a'*64,parent_primitive_basis=C.plain(C.E),
        subgroup=dict(number=1,basis_rows=C.plain(C.E),origin=[0,0,0],operations=[dict(rotation=C.plain(C.E),translation=[0,0,0])]))
    h=B.derive(frame,chart,parent_frame_sha256='b'*64)
    fields=dict(species=['O']*len(positions),occupancy=['1']*len(positions),uiso=['1/100']*len(positions))
    refs={k:dict(path=k+'.json',bytes=100,sha256=('b'if k=='parent_frame'else'c')*64)for k in ('parent_frame','hypothesis','site_fields')}
    return frame,h,fields,refs


def call(items):return D.compile_space(*items[:3],authenticated_refs=items[3])


def test_parent_and_child_complement_are_complete_and_normalized():
    r=call(fixture())
    assert (r['parent_dimensions'],r['child_dimensions'],r['child_only_dimensions'])==(1,3,2)
    assert r['child_character_dimension']==3 and r['parent_character_dimension']==1
    assert r['child_constraint_rank']==3 and r['parent_constraint_rank']==5
    assert r['parent_gauge_basis']==r['child_gauge_basis']==()
    assert r['normalized_basis_units']=='parent_fractional_displacement_per_angstrom'
    assert not r['irrep_labels_assigned']and not r['training_admitted']
    b=np.asarray(r['normalized_basis']).reshape(2,3,3);g=np.diag([4,9,16])
    for i,j in product(range(3),repeat=2):
        value=math.fsum(float(b[a,k,i]*g[k,l]*b[a,l,j]/2)for a,k,l in product(range(2),range(3),range(3)))
        assert value==pytest.approx(float(i==j),abs=2e-15)


def test_fixed_inversion_site_has_real_zero_dimension_artifact():
    r=call(fixture(fixed=True))
    assert r['child_dimensions']==r['parent_dimensions']==0
    assert r['exact_combined_basis']==((),(),())
    assert r['normalized_basis_shape']==(3,0)and r['normalized_gram']==()


def test_affine_inversion_origin_is_preserved():
    r=call(fixture(affine=True))
    assert (r['parent_dimensions'],r['child_dimensions'])==(3,3)
    assert r['child_permutations'][0]==(1,0)


@pytest.mark.parametrize('key,value',[('species',['O','Si']),('occupancy',['1','1/2']),('uiso',['1/100','1/50'])])
def test_full_scattering_field_mapping_is_required(key,value):
    data=list(fixture());data[2][key]=value
    with pytest.raises(ValueError,match='field-preserving'):call(data)


@pytest.mark.parametrize('value',[True,.01,'nan','1e-2',F(1,2**130)])
def test_scalar_source_boundary_rejects_unbounded_or_inexact_values(value):
    data=list(fixture());data[2]['uiso']=[value]*2
    with pytest.raises(ValueError):call(data)


def test_wrong_parent_ref_and_changed_frame_fail():
    data=list(fixture());data[3]['parent_frame']['sha256']='f'*64
    with pytest.raises(ValueError,match='file reference'):call(data)
    data=list(fixture());data[0]['lattice'][0][0]=9
    with pytest.raises(ValueError,match='content differs'):call(data)


def test_target_energy_and_folds_are_not_api_fields():
    data=list(fixture());data[2]['energy']=1.
    with pytest.raises(ValueError,match='Only complete'):call(data)
    data=list(fixture());data[3]['fold']=0
    with pytest.raises(ValueError,match='reference roles'):call(data)


def test_result_is_immutable_and_source_changes_change_identity():
    a=call(fixture());data=list(fixture());data[2]['uiso']=['1/50']*2;b=call(data)
    assert a['identity']!=b['identity']
    with pytest.raises(TypeError):a['child_dimensions']=7


def test_nonzero_translation_gauge_is_rejected_explicitly():
    frame,h,fields,refs=fixture(fixed=True)
    frame['rotations']=[C.plain(C.E)];frame['translations']=[[0,0,0]]
    h=C.plain(h);h['operations']=[dict(rotation=C.plain(C.E),translation=[0,0,0])]
    h['parent_frame_content_digest']=C.digest(frame);h.pop('identity');h['identity']=C.digest(h)
    with pytest.raises(ValueError,match='Nonzero rigid-translation gauge'):
        D.compile_space(frame,h,fields,authenticated_refs=refs)


def test_independent_direct_constraints_reject_corrupt_orbit_basis(monkeypatch):
    original=D.orbit.build
    class Corrupt:
        def __init__(self,base):self.base=base;self.dimensions=base.dimensions
        def dense(self,**kwargs):return [[F(0)]*self.dimensions for _ in self.base.dense(**kwargs)]
        def summary(self):return self.base.summary()
    monkeypatch.setattr(D.orbit,'build',lambda **kw:Corrupt(original(**kw)))
    with pytest.raises(ValueError,match='dimensions disagree'):call(fixture())


def test_site_order_changes_only_row_order_and_permutations():
    data=list(fixture());a=call(data)
    data[0]['positions'].reverse();h=C.plain(data[1]);h['parent_frame_content_digest']=C.digest(data[0]);h.pop('identity');h['identity']=C.digest(h);data[1]=h
    b=call(data)
    assert a['child_dimensions']==b['child_dimensions']and a['parent_dimensions']==b['parent_dimensions']
    x=np.asarray(a['normalized_basis']);y=np.asarray(b['normalized_basis']).reshape(2,3,3)[::-1].reshape(6,3)
    assert np.linalg.matrix_rank(np.c_[x,y],tol=1e-12)==3


def test_negative_or_singular_lattice_rejected_before_normalization():
    data=list(fixture());data[0]['lattice'][0]=[0,0,0]
    h=C.plain(data[1]);h['parent_frame_content_digest']=C.digest(data[0]);h.pop('identity');h['identity']=C.digest(h);data[1]=h
    with pytest.raises(ValueError,match='Positive finite'):call(data)


def rebound_frame(data):
    h=C.plain(data[1]);h['parent_frame_content_digest']=C.digest(data[0]);h.pop('identity');h['identity']=C.digest(h);data[1]=h
    return data


def test_sheared_literal_parent_requests_certified_metric_witness():
    data=list(fixture());data[0]['lattice']=[[2,.125,0],[0,3,0],[0,0,4]]
    with pytest.raises(ValueError,match='needs a certified metric witness'):call(rebound_frame(data))


def test_nonisometric_cubic_parent_requests_certified_metric_witness():
    data=list(fixture(fixed=True));rotations=[]
    for perm in permutations(range(3)):
        for signs in product((-1,1),repeat=3):
            rotations.append([[signs[i]if j==perm[i]else 0 for j in range(3)]for i in range(3)])
    data[0]['rotations']=rotations;data[0]['translations']=[[0,0,0]for _ in rotations]
    with pytest.raises(ValueError,match='needs a certified metric witness'):call(rebound_frame(data))


def test_offdiagonal_literal_metric_is_valid_for_inversion_parent():
    data=list(fixture(affine=True));data[0]['lattice']=[[2,.25,0],[0,3,.5],[.125,0,4]]
    r=call(rebound_frame(data))
    assert r['literal_parent_metric_isometry_exact']and r['child_dimensions']==3
