from types import SimpleNamespace

import pytest

from radar_pd_nova.symmetry_controller import SymmetryMixin, _model_k, _model_number


@pytest.mark.parametrize('value,field', [('nan','Adequate Rwp (%)'), ('abc','Maximum moment'),
                                          ('1.5','Refinement cycles')])
def test_invalid_model_number_identifies_the_field(value, field):
    with pytest.raises(ValueError, match=field.replace('(', r'\(').replace(')', r'\)')):
        _model_number(value, field, 0, 100, integer=field=='Refinement cycles')


def test_k_error_identifies_component_and_example():
    assert _model_k('0, 0, 1/2') == ['0', '0', '1/2']
    with pytest.raises(ValueError, match='component 3.*denominators'):
        _model_k('0, 0, 1/0')
    with pytest.raises(ValueError, match='three comma-separated'):
        _model_k('0, 0')


def test_parent_selection_shows_only_inspected_gpx_sites_and_resets_on_change():
    state = SimpleNamespace(sx_parent='model A', sx_sites=['old'], sx_form_factors='old', sx_lande='old')
    app = SymmetryMixin()
    app.server = SimpleNamespace(state=state)
    app._symmetry_draft = {'context': {'phases': [
        {'name': 'model A', 'type': 'nuclear', 'space_group': 'P 1',
         'histograms': ['PWDR bank 2'],
         'atoms': [{'label': 'Fe1', 'type': 'Fe', 'occupancy': .7},
                   {'label': 'Te1', 'type': 'Te', 'occupancy': 1.}]},
        {'name': 'model B', 'type': 'nuclear', 'space_group': 'P -1',
         'histograms': [], 'atoms': [{'label': 'Ge1', 'type': 'Ge', 'occupancy': .5}]},
    ]}}
    app._symmetry_parent_changed()
    assert 'PWDR bank 2' in state.sx_parent_info
    assert 'may include disabled' in state.sx_parent_info
    assert state.sx_parent_atoms == [
        {'label': 'Fe1', 'species': 'Fe', 'occupancy': .7},
        {'label': 'Te1', 'species': 'Te', 'occupancy': 1.}]
    assert state.sx_sites == []
    state.sx_parent = 'model B'
    app._symmetry_parent_changed()
    assert 'none recorded' in state.sx_parent_info
    assert [row['label'] for row in state.sx_parent_atoms] == ['Ge1']
    state.sx_parent = ''
    app._symmetry_parent_changed()
    assert state.sx_parent_info == '' and state.sx_parent_atoms == []
