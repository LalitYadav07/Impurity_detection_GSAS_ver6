import hashlib
import inspect
from fractions import Fraction
import pytest
from benchmarks.structural_campaign import structural_label_identity as I


def test_exact_reference_function_source_is_preserved():
    assert hashlib.sha256(inspect.getsource(I._label).encode()).hexdigest()=="46dcbe8961dfa4ac661c36c17e6e5a715bb983aed1c5f785db9b3698bf619c7b"


@pytest.mark.parametrize('sg',[1,15,136,221,230])
@pytest.mark.parametrize('ratio',[(1,1),(2,1),(1,3),(4096,4095),(4095,4096)])
def test_reduced_bounded_labels_keep_all_three_fields(sg,ratio):
    v=(sg,*ratio)
    assert I._label(v)==v and I._label(list(v))==v
    assert Fraction(*ratio).numerator==ratio[0]


@pytest.mark.parametrize('v',[(True,1,1),(1,True,1),(1,1,False),(1,2,2),(0,1,1),(231,1,1),(1,0,1),(1,1,0),(1,4097,1),(1,1,4097),(1,1.,1),(1,1),(1,1,1,1),'1,1,1'])
def test_invalid_reference_labels_still_reject(v):
    with pytest.raises(ValueError):I._label(v)
