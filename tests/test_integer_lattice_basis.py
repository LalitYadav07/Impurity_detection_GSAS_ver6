import random
import pytest
from benchmarks.structural_campaign.integer_lattice_basis import basis
from benchmarks.structural_campaign import parent_candidate_contract as C


def test_primitive_redundant_and_signed_generators():
    v=[(1,0,0),(0,1,0),(0,0,1),(3,4,-5),(-1,0,0)]
    assert basis(v).columns==((1,0,0),(0,1,0),(0,0,1))


def test_mixed_generator_reduces_index():
    result=basis([(2,0,0),(0,3,0),(0,0,4),(1,1,0)])
    assert abs(C.det(C.mat(C.transpose(result.columns))))==4


def test_random_reordered_generators_have_same_canonical_basis():
    rng=random.Random(217)
    for _ in range(30):
        values=[(rng.randint(1,10),0,0),(0,rng.randint(1,10),0),(0,0,rng.randint(1,10))]
        values += [tuple(rng.randint(-10,10)for _ in range(3))for _ in range(7)]
        before=basis(values);rng.shuffle(values);after=basis(values)
        assert before.columns==after.columns


@pytest.mark.parametrize('v',[[(1,0,0)]*3,[(1,0,0),(0,1,0),(1,1,0)],[(1.,0,0),(0,1,0),(0,0,1)],[(True,0,0),(0,1,0),(0,0,1)],[]])
def test_bad_or_rank_deficient_lattice_rejected(v):
    with pytest.raises(ValueError):basis(v)
