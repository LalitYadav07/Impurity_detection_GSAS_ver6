from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from benchmarks.structural_campaign import exact_no_change as G


def inputs(rows=1, bins=64):
    x = np.zeros((rows, 3, bins), dtype=np.float32)
    x[:, 0] = x[:, 1] = np.linspace(-.5, .8, bins, dtype=np.float32)
    return x, np.ones((rows, bins), dtype=np.bool_)


def assess(x, mask):
    return G.assess(x, mask, input_stage=G.PRE_AFFINE_STAGE)


def test_identical_prepared_curves_are_ineligible_without_a_parent_label():
    x, m = inputs()
    row, = assess(x, m)
    assert row == G.RankingEligibility(0, False, 'no_change', 64)
    assert not hasattr(row, 'space_group') and not hasattr(row, 'probability')
    with pytest.raises(FrozenInstanceError):
        row.eligible = True


@pytest.mark.parametrize('channel', [0, 1, 2])
def test_any_exact_supported_difference_is_eligible(channel):
    x, m = inputs()
    x[0, channel, 5] += np.float32(.125)
    assert assess(x, m)[0] == G.RankingEligibility(0, True, 'changed', 64)


def test_nonzero_subnormal_has_no_hidden_tolerance():
    x, m = inputs()
    x[0, 2, 0] = np.nextafter(np.float32(0), np.float32(1))
    assert assess(x, m)[0].eligible


def test_signed_zero_is_numerically_zero():
    x, m = inputs()
    x[0, 2] = np.float32(-0.)
    assert assess(x, m)[0].reason == 'no_change'


def test_invalid_bins_are_ignored_without_modification_or_arithmetic():
    x, m = inputs();m[:, :10] = False
    x[0, :, :10] = [[np.nan]*10, [np.inf]*10, [-np.inf]*10]
    before_x=x.tobytes();before_m=m.tobytes()
    with np.errstate(all='raise'):
        row, = assess(x, m)
    assert not row.eligible and row.supported_bins == 54
    assert x.tobytes() == before_x and m.tobytes() == before_m


def test_partial_batch_keeps_every_row_and_no_support_is_not_no_change():
    x, m = inputs(4)
    x[1, 1, 3] += 1
    x[2, 2, 7] = 1
    m[3] = False;x[3] = np.nan
    rows = assess(x, m)
    assert tuple(r.row_index for r in rows) == (0, 1, 2, 3)
    assert tuple(r.eligible for r in rows) == (False, True, True, False)
    assert tuple(r.reason for r in rows) == ('no_change','changed','changed','no_supported_bins')
    assert isinstance(rows, tuple)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_nonfinite_supported_values_reject_the_batch(bad):
    x, m = inputs(2);x[1, 0, 2] = bad
    with pytest.raises(ValueError, match='row 1'):
        assess(x, m)


@pytest.mark.parametrize('shape', [(0,3,64),(33,3,64),(1,2,64),(1,3,63),(1,3,8193),(3,64)])
def test_shape_bounds(shape):
    x=np.zeros(shape,np.float32);m=np.ones((shape[0],shape[-1]),np.bool_)
    with pytest.raises(ValueError):assess(x,m)


@pytest.mark.parametrize('kind', ['float64','int32'])
def test_wrong_feature_dtype(kind):
    x,m=inputs()
    with pytest.raises(ValueError):assess(x.astype(kind),m)


def test_explicit_boolean_mask_required():
    x,m=inputs()
    for bad in (m.astype(np.uint8),m[0],m[:,:63],m.tolist()):
        with pytest.raises(ValueError):assess(x,bad)


def test_hidden_masked_array_state_is_rejected():
    x,m=inputs()
    with pytest.raises(ValueError):assess(np.ma.array(x),m)
    with pytest.raises(ValueError):assess(x,np.ma.array(m))


def test_pre_affine_stage_must_be_explicit():
    x,m=inputs()
    for bad in ('train_affine','raw_counts',None,True):
        with pytest.raises(ValueError):G.assess(x,m,input_stage=bad)
    with pytest.raises(TypeError):G.assess(x,m)


def test_readonly_and_noncontiguous_inputs_are_not_mutated():
    x,m=inputs(2,128);x=x[:,:,::2];m=m[:,::2]
    x.setflags(write=False);m.setflags(write=False)
    before_x=x.tobytes();before_m=m.tobytes();rows=assess(x,m)
    assert all(not r.eligible for r in rows)
    assert x.tobytes()==before_x and m.tobytes()==before_m


def test_maximum_supported_input_is_bounded_and_retained():
    x,m=inputs(G.MAX_ROWS,G.MAX_BINS)
    assert len(assess(x,m))==32
