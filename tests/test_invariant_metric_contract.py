import numpy as np
import pytest
from benchmarks.structural_campaign import invariant_metric_contract as M
from benchmarks.structural_campaign import parent_candidate_contract as C
from test_invariant_displacement_contract import fixture,rebound_frame

def args():
    f,h,_,r=fixture();return f,h,{k:r[k]for k in ('parent_frame','hypothesis')}
def test_full_symmetric_child_and_diagonal_parent():
    f,h,r=args();m=M.compile_metric(f,h,authenticated_refs=r)
    assert (m['parent_dimensions'],m['child_dimensions'],m['child_only_dimensions'])==(3,6,3)
    assert m['child_constraint_rank']==0 and m['parent_constraint_rank']==3
    b=np.array(m['normalized_basis']);g=np.array(m['baseline_reciprocal_metric']);inv=np.linalg.inv(g)
    directions=[np.array(M.tensor(v))for v in b.T]
    gram=np.array([[np.trace(inv@a@inv@c)for c in directions]for a in directions])
    assert np.allclose(gram,np.eye(6),atol=1e-14)
    assert m['normalized_basis_units']=='reciprocal_angstrom_squared_per_dimensionless_coordinate'
    assert not m['finite_real_strain']and not m['irrep_labels_assigned']
def test_symmetric_offdiagonal_factor_two():
    v=[C.q(x)for x in [1,2,3,4,5,6]]
    assert M.coefficients(M.tensor(v))==tuple(v)
    assert M.tensor(v)[0][1]==2
def test_changed_source_and_unknown_role_rejected():
    f,h,r=args();r['extra']=r['parent_frame']
    with pytest.raises(ValueError,match='roles'):M.compile_metric(f,h,authenticated_refs=r)
    f,h,r=args();f['lattice'][0][0]=8
    with pytest.raises(ValueError,match='content'):M.compile_metric(f,h,authenticated_refs=r)
def test_offdiagonal_inversion_lattice_has_full_six_dimensions():
    x=list(fixture(affine=True));x[0]['lattice']=[[2,.25,0],[0,3,.5],[.125,0,4]];f,h,_,r=rebound_frame(x)
    m=M.compile_metric(f,h,authenticated_refs={k:r[k]for k in ('parent_frame','hypothesis')})
    assert m['parent_dimensions']==m['child_dimensions']==6
    assert m['child_only_dimensions']==0
def test_record_immutable_and_no_dependent_columns():
    f,h,r=args();m=M.compile_metric(f,h,authenticated_refs=r)
    assert np.linalg.matrix_rank(np.array(m['normalized_basis']))==6
    with pytest.raises(TypeError):m['child_dimensions']=1
