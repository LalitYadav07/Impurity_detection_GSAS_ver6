from fractions import Fraction
import json

import numpy as np
import pytest

from benchmarks.structural_campaign import coarse_action_features as F
from benchmarks.structural_campaign import parent_candidate_contract as C
from test_coarse_action_features import inputs


X = Fraction('3125716112856279/10000000000000000')


def parent_vector(positions):
    args = inputs(positions=positions)
    return F._parent_vector(json.loads(args['parent_frame_bytes']),
                            json.loads(args['parent_fields_bytes']),
                            args['parent_frame_reference'])


def test_source_point_retains_full_precision_and_periodic_images():
    assert F._source_point([str(X), 0, 0]) == (X, 0, 0)
    assert F._source_point([str(X + 2), -1, '0']) == (X, 0, 0)
    assert X.denominator > 10**12
    with pytest.raises(ValueError, match='Rational bound'):
        C.vec([str(X), 0, 0])


def test_full_precision_inversion_images_and_order_are_exact():
    positions = [[str(X), 0, 0], [str(1-X), 0, 0]]
    a = parent_vector(positions)
    b = parent_vector(list(reversed(positions)))
    assert a.shape == (F.PARENT_WIDTH-3,) and np.isfinite(a).all()
    assert a.tobytes() == b.tobytes()


def test_tiny_unmatched_site_change_is_not_rounded_back():
    with pytest.raises(ValueError, match='field-preserving site image'):
        parent_vector([[str(X), 0, 0], [str(1-X+Fraction(1, 10**17)), 0, 0]])


@pytest.mark.parametrize('point', [
    ['1/10000000000000000000000000', 0, 0],
    ['1e21', 0, 0], ['NaN', 0, 0], [True, 0, 0], [0.25, 0, 0],
    [0, 0], [0, 0, 0, 0],
])
def test_source_position_input_remains_bounded_and_exact(point):
    with pytest.raises((ValueError, ZeroDivisionError)):
        F._source_point(point)


def test_operator_and_basis_precision_limits_are_unchanged():
    with pytest.raises(ValueError, match='Rational bound'):
        C.mat([['1/10000000000000000', 0, 0], [0, 1, 0], [0, 0, 1]])


def test_legacy_source_position_representation_is_unchanged():
    for p in ([0, 0, 0], ['1/4', '-1/2', 2], ['1/999999', 0, 0]):
        assert F._source_point(p) == C.mod(C.vec(p))
