from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
import numpy as np
import pytest
from benchmarks.structural_campaign import coarse_action_features as F
from benchmarks.structural_campaign import parent_candidate_contract as C
from test_coarse_candidate_action_contract import fixture, encoded, op, I, NEG


def inputs(*, probe='PNT', charts=None, species=None, positions=None):
    parent = dict(source_sha256='b' * 64, rotations=[I, NEG], translations=[[0, 0, 0]] * 2,
                  positions=positions or [['1/4', 0, 0], ['3/4', 0, 0]], lattice=[[2, 0, 0], [0, 3, 0], [0, 0, 4]])
    charts = charts or [dict(number=1, basis_rows=[[3, 0, 0], [0, 1, 0], [0, 0, 1]],
                            origin=[0, 0, 0], operations=[op()]),
                        dict(number=2, basis_rows=[[3, 0, 0], [0, 1, 0], [0, 0, 1]],
                            origin=[1, 0, 0], operations=[op(), op(NEG)])]
    document, parent_blob, parent_ref = fixture(charts, parent)
    blob, ref = encoded(document, 'catalogue.json')
    n = len(parent['positions'])
    fields = dict(schema=F.PARENT_SCHEMA, parent_frame=parent_ref, source_parent_sha256=parent['source_sha256'],
        units=dict(positions='parent_fractional', lattice='angstrom', occupancy='fraction', uiso='angstrom_squared'),
        fields=dict(species=species or ['O'] * n, occupancy=['1'] * n, uiso=['1/100'] * n))
    field_blob, field_ref = encoded(fields, 'parent-fields.json')
    convention = 'nuclear_xray' if probe == 'PXC' else 'nuclear_neutron_natural'
    source = dict(parent_frame=parent_ref, instrument=dict(type=probe), scattering=convention)
    source_blob, source_ref = encoded(source, 'probe-source.json')
    record = dict(schema=F.PROBE_SCHEMA, parent_frame=parent_ref, source_context=source_ref,
        histogram_type=probe, type_path=['instrument', 'type'], parent_path=['parent_frame'],
        scattering_convention=convention, scattering_path=['scattering'])
    probe_blob, probe_ref = encoded(record, 'probe.json')
    return dict(catalogue_bytes=blob, catalogue_reference=ref, parent_frame_bytes=parent_blob,
        parent_frame_reference=parent_ref, parent_fields_bytes=field_blob, parent_fields_reference=field_ref,
        probe_bytes=probe_blob, probe_reference=probe_ref, probe_source_bytes=source_blob, probe_source_reference=source_ref)


def change_json(kwargs, role, function):
    value = __import__('json').loads(kwargs[role + '_bytes'])
    function(value)
    kwargs[role + '_bytes'], kwargs[role + '_reference'] = encoded(value, role + '.json')


def test_complete_action_features_keep_all_records_and_probe():
    args = inputs()
    result = F.compile_features(**args)
    result.check()
    assert len(result.actions) == 2 and not result.unscored
    assert result.parent_features.shape == (F.PARENT_WIDTH,)
    assert result.parent_features[-3:].tolist() == [0, 1, 0]
    assert len(result.metadata['fine_record_ids']) == 2
    assert not result.metadata['trained']


@pytest.mark.parametrize('sites', [9, 20, 28, 128])
def test_linear_parent_representation_accepts_bounded_larger_site_counts(sites):
    result = F.compile_features(**inputs(positions=[[f'{i}/{sites}', 0, 0] for i in range(sites)]))
    assert result.parent_features.shape == (1411,) and len(result.actions) == 2
    assert result.parent_features[127] == sites / 8
    assert result.metadata['max_parent_sites'] == 128 and F.D.MAX_SITES == 8


def test_parent_above128_remains_explicitly_unscored():
    result = F.compile_features(**inputs(positions=[[f'{i}/129', 0, 0] for i in range(129)]))
    assert result.parent_features is None and not result.actions
    assert len(result.unscored) == 2 and all('up to128' in r['reason'] for r in result.unscored)


def test_small_parent_prefix_preserves_original_fine_descriptor_values():
    args = inputs(); frame = __import__('json').loads(args['parent_frame_bytes'])
    fields = __import__('json').loads(args['parent_fields_bytes'])['fields']
    row = __import__('json').loads(args['catalogue_bytes'])['candidates'][0]
    _, chart = F.A._metadata(row, args['parent_frame_reference'])
    atom = dict(source_positions=frame['positions'], source_species=fields['species'],
        source_occupancy=fields['occupancy'], source_uiso=fields['uiso'], lattice_rows=frame['lattice'],
        exact_combined_basis=[[] for _ in range(6)], parent_dimensions=0)
    prior, _, _ = F.D._numeric(dict(atomic=atom, metric=dict(exact_combined_basis=[[] for _ in range(6)],
        parent_dimensions=0), chart=chart))
    result = F.compile_features(**args)
    assert prior.shape == (208,) and np.array_equal(result.parent_features[:208], prior)
    assert np.count_nonzero(result.parent_features[208:-3]) == 0
    assert result.parent_features[-3:].tolist() == [0, 1, 0]


def test_larger_parent_site_permutation_retains_canonical_numeric_values():
    positions = [[f'{i}/20', 0, 0] for i in range(20)]
    a = F.compile_features(**inputs(positions=positions))
    b = F.compile_features(**inputs(positions=list(reversed(positions))))
    assert a.context_key != b.context_key
    assert np.array_equal(a.parent_features, b.parent_features)
    assert all(np.array_equal(x.values, y.values) for x, y in zip(a.actions, b.actions))


def test_child_origin_phases_distinguish_parent_translation_domains():
    a = dict(number=2, basis_rows=[[3, 0, 0], [0, 1, 0], [0, 0, 1]], origin=[0, 0, 0], operations=[op(), op(NEG)])
    b = deepcopy(a); b['origin'] = [1, 0, 0]
    result = F.compile_features(**inputs(charts=[a, b]))
    assert len(result.actions) == 2
    phases = [x.values[18:24] for x in result.actions]
    assert not np.array_equal(*phases)
    assert any(np.isclose(p[0], np.sqrt(3) / 2) for p in phases)


def test_centering_and_non_gamma_lattice_remain_numeric_inputs():
    a = dict(number=1, basis_rows=[[2, 0, 0], [0, 1, 0], [0, 0, 1]], origin=[0, 0, 0], operations=[op()])
    b = deepcopy(a); b['operations'].append(op(translation=('1/2', 0, 0)))
    result = F.compile_features(**inputs(charts=[a, b]))
    assert {a.group[1] for a in result.actions} == {1, 2}
    assert not np.array_equal(result.actions[0].values, result.actions[1].values)


def test_candidate_and_operation_order_cannot_change_packet():
    args = inputs()
    first = F.compile_features(**args)
    document = __import__('json').loads(args['catalogue_bytes'])
    # Regenerating metadata with reversed Seitz order must include its own
    # source certificate; the simpler row permutation changes only indexing.
    document['candidates'].reverse()
    from test_coarse_candidate_action_contract import regroup
    regroup(document)
    args['catalogue_bytes'], args['catalogue_reference'] = encoded(document, 'catalogue.json')
    second = F.compile_features(**args)
    assert [a.key for a in first.actions] == [a.key for a in second.actions]
    assert all(np.array_equal(a.values, b.values) and np.array_equal(a.operations, b.operations)
               for a, b in zip(first.actions, second.actions))


@pytest.mark.parametrize('kind, vector', [('PXC', [1, 0, 0]), ('PNT', [0, 1, 0]), ('PNC', [0, 0, 1])])
def test_explicit_source_probe_not_parent_identity(kind, vector):
    result = F.compile_features(**inputs(probe=kind))
    assert result.parent_features[-3:].tolist() == vector


def test_probe_kind_cannot_override_actual_source():
    args = inputs()
    change_json(args, 'probe', lambda p: p.update(histogram_type='PNC'))
    with pytest.raises(ValueError, match='type/scattering'):
        F.compile_features(**args)


def test_scattering_convention_must_match_source():
    args = inputs()
    source = __import__('json').loads(args['probe_source_bytes']); source['scattering'] = 'explicit_isotope'
    args['probe_source_bytes'], args['probe_source_reference'] = encoded(source, 'probe-source.json')
    change_json(args, 'probe', lambda p: p.update(source_context=args['probe_source_reference']))
    with pytest.raises(ValueError, match='type/scattering'):
        F.compile_features(**args)


def test_wrong_parent_probe_link_is_rejected():
    args = inputs()
    source = __import__('json').loads(args['probe_source_bytes']); source['parent_frame'] = 'e' * 64
    args['probe_source_bytes'], args['probe_source_reference'] = encoded(source, 'probe-source.json')
    change_json(args, 'probe', lambda p: p.update(source_context=args['probe_source_reference']))
    with pytest.raises(ValueError, match='different parent'):
        F.compile_features(**args)


def test_parent_units_and_binding_are_required():
    args = inputs()
    change_json(args, 'parent_fields', lambda p: p['units'].update(uiso='B'))
    with pytest.raises(ValueError, match='parent-reference'):
        F.compile_features(**args)
    args = inputs()
    change_json(args, 'parent_fields', lambda p: p.update(source_parent_sha256='f' * 64))
    with pytest.raises(ValueError, match='parent-reference'):
        F.compile_features(**args)


@pytest.mark.parametrize('field,text', [('species', 'OO'), ('occupancy', '11'), ('uiso', '00')])
def test_character_iterables_cannot_impersonate_parent_site_lists(field, text):
    args = inputs()
    change_json(args, 'parent_fields', lambda p: p['fields'].update({field: text}))
    with pytest.raises(ValueError, match='explicit JSON lists'):
        F.compile_features(**args)


def test_ionic_parent_keeps_declared_charge_and_binary_uiso():
    args = inputs(species=['Pr3+', 'Pr3+'])
    change_json(args, 'parent_fields', lambda p: p['fields'].update(uiso=[str(Fraction.from_float(.01))] * 2))
    result = F.compile_features(**args)
    assert result.parent_features[129] == 3 / len(F.D.ELEMENTS)
    assert result.parent_features[129 + F.D.SITE_WIDTH] == 3 / len(F.D.ELEMENTS)


@pytest.mark.parametrize('species', [['57Fe', '57Fe'], ['Fe/Mg', 'Fe/Mg']])
def test_unsupported_parent_fields_leave_all_actions_unscored(species):
    result = F.compile_features(**inputs(species=species))
    assert result.parent_features is None and not result.actions and len(result.unscored) == 2
    assert len(result.metadata['fine_record_ids']) == 2
    assert {tuple(r['declared_group']) for r in result.unscored} == {(1, 3, 1), (2, 3, 1)}


def test_colocated_parent_is_not_silently_merged():
    result = F.compile_features(**inputs(positions=[[0, 0, 0], [0, 0, 0]]))
    assert not result.actions and result.parent_features is None
    assert all('distinct-site' in v['reason'] for v in result.unscored)


def test_parent_field_symmetry_mismatch_is_not_ignored():
    with pytest.raises(ValueError, match='field-preserving'):
        F.compile_features(**inputs(species=['O', 'Si']))


def test_source_hash_mutation_and_array_replacement_are_rejected():
    args = inputs(); original = args['parent_fields_bytes']; args['parent_fields_bytes'] += b' '
    with pytest.raises(ValueError, match='Source bytes'):
        F.compile_features(**args)
    args['parent_fields_bytes'] = original
    result = F.compile_features(**args)
    with pytest.raises(ValueError):
        result.parent_features.setflags(write=True)
    wrong = np.frombuffer(np.zeros(F.PARENT_WIDTH).tobytes(), dtype=np.float64)
    with pytest.raises(ValueError, match='changed'):
        replace(result, parent_features=wrong).check()


def test_group_conflicts_remain_explicitly_unscored():
    a = dict(number=1, basis_rows=I, origin=[0, 0, 0], operations=[op()])
    b = deepcopy(a); b['number'] = 2
    result = F.compile_features(**inputs(charts=[a, b]))
    assert result.parent_features is not None and not result.actions and len(result.unscored) == 2
    assert all('Conflicting' in v['reason'] for v in result.unscored)
    assert {tuple(v['declared_group']) for v in result.unscored} == {(1, 1, 1), (2, 1, 1)}


def test_unresolved_action_preserves_none_instead_of_inventing_a_group():
    rotation = [[-1, 0, 0], [0, 1, 0], [0, 0, -1]]
    chart = dict(number=3, basis_rows=I, origin=[0, 0, 0], operations=[op(), op(rotation)])
    result = F.compile_features(**inputs(charts=[chart]))
    assert not result.actions and len(result.unscored) == 1
    assert result.unscored[0]['declared_group'] is None
