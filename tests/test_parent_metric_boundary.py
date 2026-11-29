from copy import deepcopy
from itertools import product
from fractions import Fraction
import pytest
from benchmarks.structural_campaign import parent_candidate_contract as C
from benchmarks.structural_campaign import parent_metric_boundary as B


def fixture(centred=False):
    rotations=[[[a,0,0],[0,b,0],[0,0,c]]for a,b,c in product((-1,1),repeat=3)]
    centres=[[0,0,0]]+([['1/2','1/2','1/2']]if centred else [])
    frame=dict(source_sha256='a'*64,rotations=[r for r in rotations for _ in centres],translations=[t for _ in rotations for t in centres])
    basis=[['1/2','1/2','-1/2'],['-1/2','1/2','1/2'],['1/2','-1/2','1/2']]if centred else C.plain(C.E)
    chart=dict(source_parent_sha256='a'*64,parent_primitive_basis=basis,
        subgroup=dict(number=1,basis_rows=[[3,0,0],[0,1,0],[0,0,1]],origin=[0,0,0],
        operations=[dict(rotation=C.plain(C.E),translation=[0,0,0])]))
    return frame,chart


def test_identity_source_gains_only_parent_inversion_and_translations():
    frame,chart=fixture();v=B.derive(frame,chart,parent_frame_sha256='b'*64)
    assert v['point_operation_count']==2 and v['operation_count']==2
    assert v['primitive_index']==(1,1) and v['original_primitive_index']==(3,1)
    assert v['space_group_number']is None and not v['state_membership_verified']


def test_all_proper_diagonal_source_operations_gain_centrosymmetric_closure():
    frame,chart=fixture();chart['subgroup']['basis_rows']=C.plain(C.E)
    chart['subgroup']['operations']=[dict(rotation=r,translation=[0,0,0])for r in frame['rotations']if C.det(C.mat(r))==1]
    v=B.derive(frame,chart,parent_frame_sha256='b'*64)
    assert v['point_operation_count']==8 and v['operation_count']==8


def test_centered_parent_restores_its_primitive_lattice():
    frame,chart=fixture(True);v=B.derive(frame,chart,parent_frame_sha256='b'*64)
    assert v['parent_translation_count']==2 and v['operation_count']==4 and v['primitive_index']==(1,1)
    assert v['original_primitive_index']==(6,1)


def test_no_inversion_is_not_invented():
    frame,chart=fixture();frame['rotations']=[C.plain(C.E)];frame['translations']=[[0,0,0]]
    with pytest.raises(ValueError,match='no authenticated inversion'):B.derive(frame,chart,parent_frame_sha256='b'*64)


def test_bad_source_containment_fails_before_closure():
    frame,chart=fixture();chart['source_parent_sha256']='f'*64
    with pytest.raises(ValueError,match='Certified source'):B.derive(frame,chart,parent_frame_sha256='b'*64)


def test_source_sg_number_does_not_generate_operations():
    frame,chart=fixture();a=B.derive(frame,chart,parent_frame_sha256='b'*64)
    chart['subgroup']['number']=230;b=B.derive(frame,chart,parent_frame_sha256='b'*64)
    assert a['operations']==b['operations'] and a['space_group_number']is b['space_group_number']is None


def test_order_invariance_and_immutable_result():
    frame,chart=fixture();a=B.derive(frame,chart,parent_frame_sha256='b'*64)
    reversed_frame=deepcopy(frame);reversed_frame['rotations'].reverse();reversed_frame['translations'].reverse()
    b=B.derive(reversed_frame,chart,parent_frame_sha256='b'*64)
    assert a['operations']==b['operations']
    with pytest.raises(TypeError):a['primitive_index']=[9,1]


def test_exact_metric_span_checks_all_directions_not_a_sample():
    frame,chart=fixture();chart['subgroup']['basis_rows']=C.plain(C.E)
    chart['subgroup']['operations']=[dict(rotation=r,translation=[0,0,0])for r in frame['rotations']]
    h=B.derive(frame,chart,parent_frame_sha256='b'*64)
    diagonal=[[1,0,0],[0,1,0],[0,0,1],[0,0,0],[0,0,0],[0,0,0]]
    assert B.certify_metric_span(h,basis_rows=C.plain(C.E),exact_child_basis=diagonal)['all_directions_invariant']
    diagonal[3][0]=1
    with pytest.raises(ValueError,match='does not preserve'):
        B.certify_metric_span(h,basis_rows=C.plain(C.E),exact_child_basis=diagonal)


def test_inversion_preserves_general_triclinic_metric_span():
    frame,chart=fixture();h=B.derive(frame,chart,parent_frame_sha256='b'*64)
    assert B.certify_metric_span(h,basis_rows=[[1,1,0],[0,1,0],[0,0,1]],
        exact_child_basis=[[int(i==j)for j in range(6)]for i in range(6)])['directions']==6


def site_fixture():
    frame,chart=fixture();frame['positions']=[['1/4',0,0],['3/4',0,0]]
    return frame,B.derive(frame,chart,parent_frame_sha256='b'*64)


def test_exact_isotropic_parent_fields_and_nonzero_inversion_translation():
    frame,h=site_fixture()
    u=Fraction.from_float(.05192710661669811)
    v=B.certify_parent_sites(h,frame,species=['O','O'],occupancy=[1,1],uiso=[u,u])
    assert v['permutations']==((0,1),(1,0))or set(v['permutations'])=={(0,1),(1,0)}
    assert v['isotope_species_occupancy_uiso_invariant'] and not v['displaced_state_membership']


@pytest.mark.parametrize('key,value',[('species',['O','Si']),('occupancy',[1,'1/2']),('uiso',[0,'1/10'])])
def test_species_occupancy_and_thermal_mismatch_rejected(key,value):
    frame,h=site_fixture();args=dict(species=['O','O'],occupancy=[1,1],uiso=[0,0]);args[key]=value
    with pytest.raises(ValueError,match='fields not invariant'):B.certify_parent_sites(h,frame,**args)


def test_changed_frame_and_bad_metric_shape_rejected():
    frame,h=site_fixture();frame['positions'][0]=[0,0,0]
    with pytest.raises(ValueError,match='bound parent'):B.certify_parent_sites(h,frame,species=['O','O'],occupancy=[1,1],uiso=[0,0])
    with pytest.raises(ValueError,match='Six coefficient'):B.certify_metric_span(h,basis_rows=C.plain(C.E),exact_child_basis=[])


def test_inversion_translation_is_retained_exactly():
    frame,chart=fixture()
    frame['rotations']=[C.plain(C.E),C.plain(B.NEGATIVE_IDENTITY)]
    frame['translations']=[[0,0,0],['1/2',0,0]]
    frame['positions']=[['1/8',0,0],['3/8',0,0]]
    h=B.derive(frame,chart,parent_frame_sha256='b'*64)
    assert h['operations'][0]['translation']==('1/2','0','0')
    assert B.certify_parent_sites(h,frame,species=['O','O'],occupancy=[1,1],uiso=[0,0])['parent_sites']==2


def test_mutated_hypothesis_does_not_keep_stale_identity():
    frame,h=site_fixture();bad=C.plain(h);bad['operations'][0]['translation'][0]='1/3'
    with pytest.raises(ValueError,match='identity changed'):
        B.certify_parent_sites(bad,frame,species=['O','O'],occupancy=[1,1],uiso=[0,0])


def test_zero_metric_column_is_not_a_direction():
    frame,chart=fixture();h=B.derive(frame,chart,parent_frame_sha256='b'*64)
    with pytest.raises(ValueError,match='Independent nonzero'):
        B.certify_metric_span(h,basis_rows=C.plain(C.E),exact_child_basis=[[0]for _ in range(6)])


def test_duplicate_metric_columns_do_not_inflate_dimension():
    frame,chart=fixture();h=B.derive(frame,chart,parent_frame_sha256='b'*64)
    with pytest.raises(ValueError,match='Independent nonzero'):
        B.certify_metric_span(h,basis_rows=C.plain(C.E),exact_child_basis=[[1,1]]+[[0,0]for _ in range(5)])
