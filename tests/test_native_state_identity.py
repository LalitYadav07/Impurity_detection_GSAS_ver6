"""Compatibility contract for the isolated research native-state fingerprint."""
import numpy as np
import pytest
from benchmarks.structural_campaign.native_state_identity import state_digest


def test_existing_native_dictionary_wire_digest_is_preserved():
    value = {'mixed': [1, 2.5, None, True, 'x'],
             3: np.ma.array([1., 2.], mask=[False, True]),
             'nested': {'b': 2, 'a': 1}}
    assert state_digest(value) == '800d215b6d528fd053e256c532ea92cc68c40d204dbe1e1094a777fd8061eead'
    assert state_digest(dict(reversed(list(value.items())))) == state_digest(value)


def test_native_variable_key_does_not_depend_on_current_index_table():
    index = {'current': 1}
    def initialize(self):
        self.phase = 31; self.histogram = 72; self.name = 'X'
    cls = type('G2VarObj', (), {'__module__': 'GSASIIobj', '__init__': initialize,
                              '__hash__': lambda self: index['current']})
    key = cls(); value = {key: [1., False]}; before = state_digest(value)
    index['current'] = 2
    with pytest.raises(KeyError): value[key]
    assert state_digest(value) == before
    next(iter(value.values()))[0] = 2.
    assert state_digest(value) != before


def test_dtype_mask_and_signed_zero_remain_distinct():
    assert state_digest(np.array([1], dtype='f4')) != state_digest(np.array([1], dtype='f8'))
    assert state_digest(np.ma.array([1.], mask=[True])) != state_digest(np.ma.array([1.], mask=[False]))
    assert state_digest(-0.) != state_digest(0.)


def test_cycles_and_object_arrays_are_rejected():
    value = []; value.append(value)
    with pytest.raises(ValueError, match='Cyclic'): state_digest(value)
    with pytest.raises(ValueError, match='dtype'): state_digest(np.array([{}], dtype=object))
