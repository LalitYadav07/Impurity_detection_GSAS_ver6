from collections import Counter
from fractions import Fraction as F
from itertools import permutations, product
import json

import pytest

from benchmarks.structural_campaign import gamma_realizability as R
from benchmarks.structural_campaign import gamma_subgroup_candidates as G
from benchmarks.structural_campaign import metric_stabilizer_candidates as M
from benchmarks.structural_campaign import parent_candidate_contract as C
from benchmarks.structural_campaign import invariant_subspace as I


def cubic():
    return sorted({C.mat([[s[i] if p[i] == j else 0 for j in range(3)] for i in range(3)])
                   for p in permutations(range(3)) for s in product((-1, 1), repeat=3)})


def packet(rotations, positions=None, translations=None, species=None, occupancy=None,
           uiso=None, lattice=None, maximum=4096, primitive=C.E):
    positions = positions or [(0, 0, 0)]
    translations = translations or [C.Z] * len(rotations)
    frame = dict(rotations=C.plain(rotations), translations=C.plain(translations),
                 positions=C.plain(positions), lattice=lattice or [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    raw = json.dumps(frame).encode()
    reference = dict(path='frame.json', bytes=len(raw), sha256=R.hashlib.sha256(raw).hexdigest())
    fields = dict(schema=R.FIELD_SCHEMA, parent_frame_sha256=reference['sha256'],
        site_order_sha256=C.digest(frame['positions']), species=species or ['X'] * len(positions),
        occupancy=occupancy or ['1'] * len(positions), uiso=uiso or ['0'] * len(positions))
    field_raw = json.dumps(fields).encode()
    field_ref = dict(path='fields.json', bytes=len(field_raw), sha256=R.hashlib.sha256(field_raw).hexdigest())
    gamma = G.enumerate_candidates(parent_frame_bytes=raw,parent_frame_reference=reference,
        parent_primitive_basis=C.plain(primitive),max_groups=maximum)
    gamma_raw = json.dumps(C.plain(gamma)).encode()
    gamma_ref = dict(path='gamma.json',bytes=len(gamma_raw),sha256=R.hashlib.sha256(gamma_raw).hexdigest())
    return dict(parent_frame_bytes=raw,parent_frame_reference=reference,
        site_fields_bytes=field_raw,site_fields_reference=field_ref,
        enumeration_bytes=gamma_raw,enumeration_reference=gamma_ref)


def audit(rotations, **kwargs):
    return R.audit(**packet(rotations, **kwargs))


def c4():
    r=C.mat([[0,-1,0],[1,0,0],[0,0,1]])
    return [C.E,r,C.mm(r,r),C.mm(C.mm(r,r),r)]


def test_monatomic_cubic_quotient_recovers_metric_only_faithful_spaces():
    args=packet(cubic());result=R.audit(**args)
    metric=M.enumerate_candidates(parent_frame_bytes=args['parent_frame_bytes'],
        parent_frame_reference=args['parent_frame_reference'],parent_primitive_basis=C.plain(C.E))
    assert len(result['candidates'])==98
    faithful={r['action_identity'] for r in result['candidates'] if r['generic_parent_relative_stabilizer_is_original']}
    assert faithful=={r['action_identity']for r in metric['candidates']}
    assert sum(r['forced_alias_in_this_parameter_space']for r in result['candidates'])==76
    assert result['raw_coordinate_dimension']==9 and result['quotient_coordinate_dimension']==6
    assert all(r['internal_displacement_dimension']==0 for r in result['candidates'])
    assert result['all_original_hypotheses_retained'] and not result['training_admitted']


def test_one_atom_inversion_is_not_broken_by_uniform_translation():
    neg=C.mat([[-1,0,0],[0,-1,0],[0,0,-1]])
    result=audit([C.E,neg]);alias=next(r for r in result['candidates']if r['forced_alias_in_this_parameter_space'])
    assert alias['raw_fixed_dimension']==9 and alias['fixed_dimension']==6
    assert alias['fixed_acoustic_dimension']==3 and len(alias['stabilizer_operations'])==2
    assert not alias['globally_absent'] and not alias['occupational_or_adp_ordering_considered']


def test_acoustic_fixed_dimension_varies_zero_one_two_three():
    points=[(0,0,0),(0,0,F(1,2))]
    value=audit(c4(),positions=points,species=['A','B'])
    assert {r['fixed_acoustic_dimension']for r in value['candidates']}=={1,3}
    neg=C.mat([[-1,0,0],[0,-1,0],[0,0,-1]])
    value=audit([C.E,neg],positions=[(F(1,4),0,0),(F(3,4),0,0)])
    assert {r['fixed_acoustic_dimension']for r in value['candidates']}=={0,3}
    mirror=C.mat([[-1,0,0],[0,1,0],[0,0,1]])
    value=audit([C.E,mirror])
    assert {r['fixed_acoustic_dimension']for r in value['candidates']}=={2,3}


def test_reynolds_projectors_match_direct_equivariance_nullspaces():
    args=packet(c4(),positions=[(0,0,0),(0,0,F(1,2))],species=['A','B'])
    result=R.audit(**args);actions=result['sparse_parent_actions'];n=result['raw_coordinate_dimension']
    operations=C.operations(
        [dict(rotation=r,translation=t)for r,t in zip(json.loads(args['parent_frame_bytes'])['rotations'],
                                                      json.loads(args['parent_frame_bytes'])['translations'])])[0]
    actions=[tuple(tuple((j,F(x))for j,x in row)for row in op) for op in actions]
    q=tuple(tuple(F(x)for x in row)for row in result['exact_acoustic_projector'])
    original=json.loads(args['enumeration_bytes']);by_id={c['action_identity']:c for c in original['candidates']}
    for row in result['candidates']:
        hs=C.operations(by_id[row['action_identity']]['definition']['child_operations'])[0]
        equations=[]
        for op in hs:
            dense=R._dense(actions[operations.index(op)],n)
            equations.extend(tuple(x-F(i==j)for j,x in enumerate(v))for i,v in enumerate(dense))
        equations.extend(tuple(F(i==j)-x for j,x in enumerate(v))for i,v in enumerate(q))
        basis,_=I._nullspace(equations,n)
        assert tuple(tuple(F(x)for x in b)for b in row['exact_image_basis'])==tuple(basis)


@pytest.mark.parametrize('field,values',[('species',['A','B']),('occupancy',['1','1/2']),('uiso',['0','1/10'])])
def test_immutable_fields_are_independently_preserved(field,values):
    r=C.mat([[-1,0,0],[0,-1,0],[0,0,1]])
    kwargs={field:values}
    with pytest.raises(ValueError,match='site image'):
        audit([C.E,r],positions=[(F(1,4),0,0),(F(3,4),0,0)],**kwargs)


def test_partial_occupancies_are_supported_when_parent_preserves_them():
    r=C.mat([[-1,0,0],[0,-1,0],[0,0,1]])
    result=audit([C.E,r],positions=[(F(1,4),0,0),(F(3,4),0,0)],occupancy=['1/2','1/2'])
    assert len(result['candidates'])==2


def test_source_field_binary_precision_is_retained_without_operation_rounding():
    value=str(F(7,2**59))
    result=audit([C.E],uiso=[value])
    assert result['source_fields']['uiso']==(value,)


@pytest.mark.parametrize('field,value',[
    ('uiso',str(2**129)),('uiso',float('nan')),('uiso','-1/10'),
    ('occupancy','0'),('occupancy','3/2')])
def test_invalid_or_oversized_source_fields_are_rejected(field,value):
    with pytest.raises(ValueError):
        audit([C.E],**{field:[value]})


def test_noninvariant_acoustic_weights_rejected():
    r=C.mat([[-1,0,0],[0,-1,0],[0,0,1]])
    args=packet([C.E,r],positions=[(F(1,4),0,0),(F(3,4),0,0)])
    with pytest.raises(ValueError,match='weights must be invariant'):R.audit(**args,acoustic_weights=['1','2'])


def test_invariant_nonuniform_weights_change_gauge_not_dimensions():
    args=packet(c4(),positions=[(0,0,0),(0,0,F(1,2))],species=['A','B'])
    a,b=R.audit(**args),R.audit(**args,acoustic_weights=['1','2'])
    assert a['parameter_space_id']!=b['parameter_space_id']
    assert Counter((r['fixed_dimension'],r['forced_alias_in_this_parameter_space'])for r in a['candidates'])==Counter(
        (r['fixed_dimension'],r['forced_alias_in_this_parameter_space'])for r in b['candidates'])


def test_origin_change_preserves_dimensions_without_merging_literal_actions():
    rot=c4();points=[(0,0,0),(0,0,F(1,2))];o=(F(1,7),F(2,9),F(1,11))
    a=audit(rot,positions=points,species=['A','B'])
    shifted=[C.mod(tuple(x-y for x,y in zip(p,o)))for p in points]
    translations=[C.mod(tuple(x-y for x,y in zip(C.mv(r,o),o)))for r in rot]
    b=audit(rot,positions=shifted,translations=translations,species=['A','B'])
    stats=lambda value:Counter((r['fixed_dimension'],r['fixed_acoustic_dimension'],r['forced_alias_in_this_parameter_space'])for r in value['candidates'])
    assert stats(a)==stats(b) and a['parameter_space_id']!=b['parameter_space_id']


def test_sheared_coordinates_preserve_dimensions_and_gauge_proof():
    transform=C.mat([[1,1,0],[0,1,0],[0,0,1]])
    rot=c4();points=[(0,0,0),(0,0,F(1,2))]
    a=audit(rot,positions=points,species=['A','B'])
    b=audit([C.mm(C.mm(C.inv(transform),r),transform)for r in rot],positions=points,
        species=['A','B'],lattice=[[1,0,0],[1,1,0],[0,0,1]])
    assert sorted(r['fixed_dimension']for r in a['candidates'])==sorted(r['fixed_dimension']for r in b['candidates'])


def test_fixed_field_scope_and_source_binding_are_required():
    args=packet([C.E]);fields=json.loads(args['site_fields_bytes']);fields['mask']=[True]
    raw=json.dumps(fields).encode();args['site_fields_bytes']=raw
    args['site_fields_reference']=dict(path='fields.json',bytes=len(raw),sha256=R.hashlib.sha256(raw).hexdigest())
    with pytest.raises(ValueError,match='fixed isotropic fields'):R.audit(**args)
    args=packet([C.E]);args['site_fields_reference']['sha256']='0'*64
    with pytest.raises(ValueError,match='source bytes'):R.audit(**args)


def test_exact_parent_metric_isometry_is_not_silently_projected():
    with pytest.raises(ValueError,match='isometry witness'):
        audit(c4(),lattice=[[1,0,0],[0,2,0],[0,0,1]])


def test_small_site_cap_is_separate_from_128_site_features():
    with pytest.raises(ValueError,match='eight unique'):
        audit([C.E],positions=[(F(i,10),0,0)for i in range(9)])


def test_eight_site_coordinate_boundary_keeps_all_27_internal_and_metric_axes():
    result=audit(c4(),positions=[(0,0,F(i,8))for i in range(8)])
    assert result['raw_coordinate_dimension']==30
    assert result['quotient_coordinate_dimension']==27
    assert max(r['fixed_dimension']for r in result['candidates'])==27
    assert result['parent_representation_verified'] and result['acoustic_translation_kernel_verified']


def test_incomplete_inventory_retains_hypothesis_without_false_catalogue_claim():
    neg=C.mat([[-1,0,0],[0,-1,0],[0,0,-1]])
    result=audit([C.E,neg],maximum=1)
    assert not result['input_catalogue_complete'] and result['all_original_hypotheses_retained']
    assert len(result['candidates'])==1
    assert result['candidates'][0]['stabilizer_action_identity'] is None
    assert result['candidates'][0]['forced_alias_in_this_parameter_space']


def test_centering_and_nonsymmorphic_fibres_remain_in_every_stabilizer():
    r=C.mat([[-1,0,0],[0,1,0],[0,0,-1]])
    center=(F(1,2),F(1,2),F(0));screw=(F(0),F(1,2),F(0))
    cs=C.mod(tuple(a+b for a,b in zip(center,screw)))
    primitive=C.mat([[F(1,2),0,0],[F(1,2),1,0],[0,0,1]])
    result=audit([C.E,C.E,r,r],translations=[C.Z,center,screw,cs],
        positions=[C.Z,center,screw,cs],primitive=primitive)
    assert len(result['candidates'])==2
    for row in result['candidates']:
        ops,centers=C.operations(row['stabilizer_operations'])
        assert centers=={C.Z,center}
        assert len(ops)in (2,4)


def test_duplicate_or_missing_exact_site_images_are_rejected():
    with pytest.raises(ValueError,match='eight unique'):
        audit([C.E],positions=[C.Z,C.Z])
    r=C.mat([[-1,0,0],[0,-1,0],[0,0,1]])
    with pytest.raises(ValueError,match='site image'):
        audit([C.E,r],positions=[(F(1,4),0,0)])
