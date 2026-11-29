from fractions import Fraction as F
import pytest
from benchmarks.structural_campaign import parent_candidate_contract as C
from benchmarks.structural_campaign import affine_coset_action as A


def case(parent,child,lattice,origin=C.Z,primitive=C.E):
    frame=dict(source_sha256='1'*64,rotations=[C.plain(r)for r,t in parent],
        translations=[C.plain(t)for r,t in parent])
    _,centers=C.operations(C.wire(child))
    d=dict(parent_frame_sha256='2'*64,parent_frame_content_sha256=C.digest(frame),
        parent_primitive_basis=C.plain(primitive),child_basis_rows=C.plain(C.transpose(lattice)),
        child_origin=C.plain(origin),child_operations=C.wire(child),
        child_centerings=C.plain(sorted(centers)),
        child_lattice_in_parent_primitive=C.plain(C.mm(C.inv(primitive),lattice)))
    return frame,d


@pytest.mark.parametrize('period',[1,2,3,6])
def test_pure_translation_supercell(period):
    e=[(C.E,C.Z)];l=C.mat([[period,0,0],[0,1,0],[0,0,1]])
    f,d=case(e,e,l);action=A.build_coset_action(f,d,C.digest(d))
    assert action.degree==period and action.primitive_translation_index==period
    result=A.enumerate_intermediate_blocks(action)
    assert result.complete
    assert sorted(len(x.base_block)for x in result.systems)==[i for i in range(1,period+1)if period%i==0]


def test_non_normal_mirror_subgroup_cosets():
    mirror=C.mat([[-1,0,0],[0,1,0],[0,0,1]])
    parent=[(C.E,C.Z),(mirror,C.Z)]
    f,d=case(parent,parent,C.mat([[3,0,0],[0,1,0],[0,0,1]]))
    action=A.build_coset_action(f,d,C.digest(d));result=A.enumerate_intermediate_blocks(action)
    assert action.degree==3 and result.complete
    assert [len(x.base_block)for x in result.systems]==[1,3]
    # Inversion fixes only the origin modulo3. Merely checking degree and
    # subgroup counts cannot distinguish this action from an incorrect C3.
    p=action.permutations[action.generators.index((mirror,C.Z))]
    assert sum(i==j for i,j in enumerate(p))==1
    inverse=C.inv(C.mat([[3,0,0],[0,1,0],[0,0,1]]))
    for g in action.representatives:
        for h in action.subgroup_generators:
            assert A._coset_key(A.multiply(g,h),inverse,parent)==A._coset_key(g,inverse,parent)


def test_nonsymmorphic_generator_retains_integer_translation_carry():
    half=(F(0),F(0),F(1,2));rotation=C.mat([[-1,0,0],[0,-1,0],[0,0,1]])
    parent=[(C.E,C.Z),(rotation,half)]
    f,d=case(parent,[(C.E,C.Z)],C.mat([[1,0,0],[0,1,0],[0,0,2]]))
    action=A.build_coset_action(f,d,C.digest(d));result=A.enumerate_intermediate_blocks(action)
    assert action.degree==4
    assert [len(x.base_block)for x in result.systems]==[1,2,4]


def test_literal_nonzero_subgroup_origin_is_preserved():
    mirror=C.mat([[-1,0,0],[0,1,0],[0,0,1]])
    parent=[(C.E,C.Z),(mirror,C.Z)]
    f,d=case(parent,parent,C.mat([[2,0,0],[0,1,0],[0,0,1]]),origin=(F(1,2),F(0),F(0)))
    action=A.build_coset_action(f,d,C.digest(d))
    assert action.degree==2
    assert (mirror,(F(1),F(0),F(0)))in action.subgroup_generators


def test_centered_parent_and_primitive_child_same_full_translation_group():
    primitive=C.mat([[F(1,2),0,0],[0,1,0],[0,0,1]])
    parent=[(C.E,C.Z),(C.E,(F(1,2),F(0),F(0)))]
    f,d=case(parent,[(C.E,C.Z)],primitive,primitive=primitive)
    action=A.build_coset_action(f,d,C.digest(d))
    assert action.degree==1 and action.primitive_translation_index==1


def test_centered_child_represents_primitive_translation_exactly():
    e=(C.E,C.Z);center=(C.E,(F(1,2),F(0),F(0)))
    f,d=case([e],[e,center],C.mat([[2,0,0],[0,1,0],[0,0,1]]))
    action=A.build_coset_action(f,d,C.digest(d))
    assert action.degree==1 and action.primitive_translation_index==1
    lifted=A.lift_intermediate_action(f,d,action,A.enumerate_intermediate_blocks(action).systems[0])
    assert lifted['primitive_translation_index']==(1,1)


def test_nontrivial_rotation_and_origin_right_coset_invariance():
    r=C.mat([[0,-1,0],[1,0,0],[0,0,1]]);r2=C.mm(r,r);r3=C.mm(r2,r)
    parent=[(x,C.Z)for x in [C.E,r,r2,r3]]
    lattice=C.mat([[3,0,0],[0,3,0],[0,0,1]])
    f,d=case(parent,[(C.E,C.Z),(r2,C.Z)],lattice,origin=(F(1,2),F(1,2),F(0)))
    action=A.build_coset_action(f,d,C.digest(d));inverse=C.inv(lattice)
    assert action.degree==18
    for g in action.representatives:
        for h in action.subgroup_generators:
            assert A._coset_key(A.multiply(g,h),inverse,action.subgroup_generators)==A._coset_key(g,inverse,action.subgroup_generators)
    blocks=A.enumerate_intermediate_blocks(action)
    assert blocks.complete
    lifted=[A.lift_intermediate_action(f,d,action,b)for b in blocks.systems]
    assert len({v['action_identity']for v in lifted})==len(lifted)


@pytest.mark.parametrize('change',['frame','index','origin','center','identity'])
def test_broken_binding_or_containment_rejected(change):
    f,d=case([(C.E,C.Z)],[(C.E,C.Z)],C.E)
    if change=='frame':d['parent_frame_content_sha256']='0'*64
    elif change=='index':d['child_lattice_in_parent_primitive']=[[2,0,0],[0,1,0],[0,0,1]]
    elif change=='center':d['child_centerings']=[[0,0,0],[F(1,2),0,0]]
    elif change=='origin':d['child_basis_rows']=[[F(1,2),0,0],[0,1,0],[0,0,1]]
    identity=C.digest(d)if change!='identity'else '3'*64
    with pytest.raises(ValueError):A.build_coset_action(f,d,identity)


def test_explicit_degree_cap():
    e=[(C.E,C.Z)];f,d=case(e,e,C.mat([[3,0,0],[0,1,0],[0,0,1]]))
    with pytest.raises(ValueError):A.build_coset_action(f,d,C.digest(d),maximum_cosets=2)


@pytest.mark.parametrize('lattice',[
    [[3,0,0],[0,3,0],[0,0,3]],
    [[3,1,0],[0,2,0],[0,0,1]],
])
def test_exact_translation_lifts_are_distinct_and_certified(lattice):
    e=[(C.E,C.Z)];f,d=case(e,e,C.mat(lattice));action=A.build_coset_action(f,d,C.digest(d))
    blocks=A.enumerate_intermediate_blocks(action)
    lifted=[A.lift_intermediate_action(f,d,action,b)for b in blocks.systems]
    assert len({x['action_identity']for x in lifted})==len(lifted)
    assert {x['parent_group_index']for x in lifted}=={b.number_of_blocks for b in blocks.systems}
    assert all(x['space_group_number']is None and not x['observed_symmetry_established']for x in lifted)
    if action.degree==27:
        assert len(lifted)==28


def test_nonsymmorphic_intermediate_lifts_and_origin():
    rotation=C.mat([[-1,0,0],[0,-1,0],[0,0,1]])
    parent=[(C.E,C.Z),(rotation,(F(0),F(0),F(1,2)))]
    f,d=case(parent,[(C.E,C.Z)],C.mat([[1,0,0],[0,1,0],[0,0,2]]))
    action=A.build_coset_action(f,d,C.digest(d))
    lifted=[A.lift_intermediate_action(f,d,action,b)for b in A.enumerate_intermediate_blocks(action).systems]
    assert sorted(x['parent_group_index']for x in lifted)==[1,2,4]
    parent_lift=next(x for x in lifted if x['parent_group_index']==1)
    assert len(parent_lift['definition']['child_operations'])==2
