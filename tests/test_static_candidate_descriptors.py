from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from types import MappingProxyType
import numpy as np
import pytest

from benchmarks.structural_campaign import parent_candidate_contract as C
from benchmarks.structural_campaign import parent_metric_boundary as B
from benchmarks.structural_campaign import invariant_displacement_contract as A
from benchmarks.structural_campaign import invariant_metric_contract as M
from benchmarks.structural_campaign import invariant_candidate_contract as Q
from benchmarks.structural_campaign import static_candidate_descriptors as D
from test_invariant_displacement_contract import fixture
from test_invariant_candidate_contract import put, owner


def make_query(root, prefix='child', *, fixed=False, full_parent=False, source_fields=None):
    frame, _, fields, _ = fixture(fixed=fixed)
    if source_fields is not None:
        fields = deepcopy(source_fields)
    pf = put(root, 'frame.json', frame)
    operations = ([dict(rotation=r, translation=t) for r, t in zip(frame['rotations'], frame['translations'])]
                  if full_parent else [dict(rotation=C.plain(C.E), translation=[0, 0, 0])])
    chart = dict(source_parent_sha256=frame['source_sha256'], parent_primitive_basis=C.plain(C.E),
                 subgroup=dict(number=47 if full_parent else 2, basis_rows=C.plain(C.E), origin=[0, 0, 0], operations=operations))
    h = B.derive(frame, chart, parent_frame_sha256=pf['sha256'])
    hf = put(root, prefix + '/hypothesis.json', dict(rows=[dict(hypothesis=h)]))
    ff = put(root, 'fields.json', fields)
    atomic = A.compile_space(frame, h, fields, authenticated_refs=dict(parent_frame=pf, hypothesis=hf, site_fields=ff))
    metric = M.compile_metric(frame, h, authenticated_refs=dict(parent_frame=pf, hypothesis=hf))
    ao, ar = owner(root, prefix + '/atomic', atomic, Q.ATOMIC_RESULT)
    mo, mr = owner(root, prefix + '/metric', metric, Q.METRIC_RESULT)
    ops = B._checked(h)
    tr = put(root, prefix + '/types.json', dict(schema='radar-four-operation-hypothesis-types/v1', success=True,
        observed_labels_used=False, atomic_positions_passed=False, spglib_version='2.8.0',
        rows=[dict(hypothesis_identity=h['identity'], operation_sha256=h['operations_sha256'], parent_frame=pf,
            arguments=dict(rotations=[[[int(x) for x in row] for row in r] for r, t in ops],
                translations=[[float(x) for x in t] for r, t in ops], lattice=frame['lattice'], symprec=1e-7),
            type=dict(number=47 if full_parent else 2))]))
    kw = dict(parent_frame=pf, atomic_owner=ao, atomic_model=ar, metric_owner=mo, metric_model=mr, group_type=tr)
    return Q.compile_invariant_query(root, **kw), kw


def catalogue(root, *, fixed=False, duplicate=False, second=True):
    pairs = [make_query(root, fixed=fixed)]
    if second:
        pairs.append(make_query(root, 'parent', fixed=fixed, full_parent=True))
    if duplicate:
        pairs.append(make_query(root, 'alias', fixed=fixed))
    pid = pairs[0][0].metadata['parent_frame']['sha256']
    empty = C.Inventory(pid, (), MappingProxyType({}), C.freeze({}))
    inventory = Q.extend_inventory_queries(empty, [q for q, _ in pairs])
    return D.compile_catalogue(root, inventory, [kw for _, kw in pairs]), inventory, pairs


def test_authentic_query_compiles_static_arrays_without_label_or_provenance_features(tmp_path):
    c, _, _ = catalogue(tmp_path)
    c.check()
    assert c.parent_features.shape == (D.PARENT_WIDTH,)
    assert len(c.descriptors) == 2 and not c.unscored
    assert all(d.features.shape == (D.CANDIDATE_WIDTH,) for d in c.descriptors)
    assert not D.description()['feature_complete_identity']
    assert 'SG/index labels' in D.description()['excluded']


def test_zero_atomic_dimension_is_supported_without_fake_modes(tmp_path):
    c, _, _ = catalogue(tmp_path, fixed=True)
    start = 15
    assert all(np.count_nonzero(d.features[start:start + 2 * 24 ** 2]) == 0 for d in c.descriptors)


def test_duplicate_artifacts_and_inventory_order_do_not_change_numeric_scores_or_prior(tmp_path):
    c, inventory, pairs = catalogue(tmp_path, duplicate=True)
    reversed_inventory = replace(inventory, candidates=tuple(reversed(inventory.candidates)))
    d = D.compile_catalogue(tmp_path, reversed_inventory, [kw for _, kw in reversed(pairs)])
    assert c.identity == d.identity
    assert len(c.descriptors) == 2 and sorted(len(x.aliases) for x in c.descriptors) == [1, 2]


def test_operation_order_is_not_a_numeric_feature(tmp_path):
    c, _, pairs = catalogue(tmp_path)
    static = C.plain(pairs[0][0].metadata['static_definition'])
    expected = D._numeric(static)
    static['chart']['subgroup']['operations'].reverse()
    actual = D._numeric(static)
    assert all(np.array_equal(x, y) for x, y in zip(expected, actual))


def test_sign_rotation_and_rational_scaling_do_not_change_subspace_projector():
    first = [[1, 0], [0, 1], [1, 1]]
    changed = [[2, 3], [-1, 4], [1, 7]]
    assert np.array_equal(D._projector(first, 3, 2), D._projector(changed, 3, 2))
    assert np.array_equal(D._projector(first, 3, 2), D._projector([[-x for x in row] for row in first], 3, 2))


def test_exact_projector_rejects_dependent_columns_and_accepts_empty_space():
    with pytest.raises(ValueError, match='Dependent'):
        D._projector([[1, 2], [2, 4]], 2, 2)
    assert np.array_equal(D._projector([[], [], []], 3, 0), np.zeros((3, 3)))


def test_full_numeric_descriptor_is_invariant_to_basis_column_gauge(tmp_path):
    _, _, pairs = catalogue(tmp_path)
    static = C.plain(pairs[0][0].metadata['static_definition'])
    expected = D._numeric(static)
    for component in ('atomic', 'metric'):
        b = static[component]['exact_combined_basis']
        p = static[component]['parent_dimensions']
        for row in b:
            row[:] = [str(-C.q(v)) for v in row]
            if len(row) - p >= 2:
                row[p] = str(C.q(row[p]) + 2 * C.q(row[p + 1]))
    actual = D._numeric(static)
    assert all(np.array_equal(x, y) for x, y in zip(expected, actual))


def test_joint_source_site_and_basis_permutation_is_canonical(tmp_path):
    _, _, pairs = catalogue(tmp_path)
    static = C.plain(pairs[0][0].metadata['static_definition'])
    expected = D._numeric(static)
    a = static['atomic']
    for key in ('source_positions', 'source_species', 'source_occupancy', 'source_uiso'):
        a[key].reverse()
    a['exact_combined_basis'] = a['exact_combined_basis'][3:] + a['exact_combined_basis'][:3]
    actual = D._numeric(static)
    assert all(np.array_equal(x, y) for x, y in zip(expected, actual))


def test_sg_declaration_never_changes_numeric_descriptor(tmp_path):
    _, _, pairs = catalogue(tmp_path)
    static = C.plain(pairs[0][0].metadata['static_definition'])
    expected = D._numeric(static)
    static['chart']['subgroup']['number'] = 15
    assert all(np.array_equal(x, y) for x, y in zip(expected, D._numeric(static)))


def test_origin_is_an_explicit_candidate_input_not_silently_merged(tmp_path):
    _, _, pairs = catalogue(tmp_path)
    static = C.plain(pairs[0][0].metadata['static_definition'])
    old = D._numeric(static)
    static['chart']['subgroup']['origin'] = ['1/4', 0, 0]
    new = D._numeric(static)
    assert np.array_equal(old[0], new[0]) and not np.array_equal(old[1], new[1])


def test_named_chart_without_numeric_basis_is_unscored_not_sg_fallback(tmp_path):
    legacy = C.Candidate('d' * 64, C.freeze({}), C.freeze({}), (15, 2, 1), 'e' * 64)
    inventory = C.Inventory('a' * 64, (legacy,), MappingProxyType({(15, 2, 1): (0,)}), C.freeze({}))
    result = D.compile_catalogue(tmp_path, inventory, [])
    assert result.parent_features is None and not result.descriptors
    assert result.unscored[0]['coarse_group'] == (15, 2, 1)
    assert 'No authenticated' in result.unscored[0]['reason']


def test_query_must_belong_to_chosen_inventory(tmp_path):
    c, inventory, pairs = catalogue(tmp_path)
    different = replace(inventory, candidates=(inventory.candidates[0],))
    with pytest.raises(ValueError, match='absent/different'):
        D.compile_catalogue(tmp_path, different, [kw for _, kw in pairs])


def test_source_corruption_is_rejected_before_descriptor_creation(tmp_path):
    _, inventory, pairs = catalogue(tmp_path)
    (tmp_path / pairs[0][1]['atomic_model']['path']).write_text('{}')
    with pytest.raises(ValueError, match='hash/size'):
        D.compile_catalogue(tmp_path, inventory, [kw for _, kw in pairs])


def test_feature_arrays_are_immutable_and_replacement_is_detected(tmp_path):
    c, _, _ = catalogue(tmp_path)
    with pytest.raises(ValueError):
        c.parent_features.setflags(write=True)
    wrong = np.frombuffer(np.ones(D.PARENT_WIDTH).tobytes(), dtype=np.float64)
    with pytest.raises(ValueError, match='changed'):
        replace(c, parent_features=wrong).check()


def test_scored_and_unscored_can_coexist_without_hiding_coverage(tmp_path):
    c, inventory, pairs = catalogue(tmp_path)
    extra = C.Candidate('d' * 64, C.freeze({}), C.freeze({}), (15, 2, 1), 'e' * 64)
    inventory = replace(inventory, candidates=inventory.candidates + (extra,))
    result = D.compile_catalogue(tmp_path, inventory, [kw for _, kw in pairs])
    assert len(result.descriptors) == 2 and len(result.unscored) == 1


def test_reference_internal_coordinates_are_not_discarded(tmp_path):
    _, _, pairs = catalogue(tmp_path)
    static = C.plain(pairs[0][0].metadata['static_definition'])
    expected = D._numeric(static)[0]
    static['atomic']['source_positions'] = [['1/8', 0, 0], ['7/8', 0, 0]]
    assert not np.array_equal(expected, D._numeric(static)[0])


def test_full_large_inventory_is_preserved_with_only_few_numeric_queries(tmp_path):
    _, inventory, pairs = catalogue(tmp_path)
    extra = tuple(C.Candidate(f'{i:064x}', C.freeze({}), C.freeze({}), (15, 2, 1), C.digest(['static', i]))
                  for i in range(1, 575))
    inventory = replace(inventory, candidates=inventory.candidates + extra)
    result = D.compile_catalogue(tmp_path, inventory, [kw for _, kw in pairs])
    assert len(inventory.candidates) == 576
    assert len(result.descriptors) == 2 and len(result.unscored) == 574
    assert {x['artifact_identity'] for x in result.unscored} == {x.identity for x in extra}
    assert len(result.provenance['candidate_identities']) == 576


def test_authenticated_native_source_binary_ratios_use_source_field_parser(tmp_path):
    fields = dict(species=['O', 'O'], uiso=[str(Fraction.from_float(.01))] * 2,
                  occupancy=[str(Fraction.from_float(.1))] * 2)
    query, bindings = make_query(tmp_path, source_fields=fields)
    empty = C.Inventory(bindings['parent_frame']['sha256'], (), MappingProxyType({}), C.freeze({}))
    inventory = Q.extend_inventory_queries(empty, [query])
    result = D.compile_catalogue(tmp_path, inventory, [bindings])
    assert len(result.descriptors) == 1 and not result.unscored
    assert np.isfinite(result.parent_features).all()
    assert result.parent_id == empty.parent_id


@pytest.mark.parametrize('label, expected', [
    ('O', ('O', 0)), ('Pr3+', ('Pr', 3)), ('Pr+3', ('Pr', 3)),
    ('Fe2+', ('Fe', 2)), ('Fe+2', ('Fe', 2)),
    ('O2-', ('O', -2)), ('O-2', ('O', -2)), ('H+', None),
])
def test_species_parser_preserves_explicit_charge_and_requires_magnitude(label, expected):
    if expected is None:
        with pytest.raises(D.UnsupportedDescriptor):
            D.species_fields(label)
    else:
        assert D.species_fields(label) == expected


@pytest.mark.parametrize('label', ['57Fe', 'Fe_57', 'D', 'Fe2.5+', 'Fe0+', 'Fe119+',
                                    ' Fe2+', 'Fe2+ ', 'Xx2+', 'Fe/Mg', None])
def test_ambiguous_isotope_or_unbounded_species_stays_unsupported(label):
    with pytest.raises(D.UnsupportedDescriptor):
        D.species_fields(label)


def test_authenticated_ionic_source_is_encoded_without_changing_its_fields(tmp_path):
    fields = dict(species=['Pr3+', 'Pr3+'], uiso=['1/100'] * 2, occupancy=['1'] * 2)
    original = deepcopy(fields)
    query, bindings = make_query(tmp_path, source_fields=fields)
    inventory = Q.extend_inventory_queries(
        C.Inventory(bindings['parent_frame']['sha256'], (), MappingProxyType({}), C.freeze({})), [query])
    result = D.compile_catalogue(tmp_path, inventory, [bindings])
    assert len(result.descriptors) == 1 and not result.unscored
    assert result.parent_features[D.ELEMENTS.index('Pr')] == 1.
    for site in range(2):
        assert result.parent_features[128 + site * D.SITE_WIDTH + 1] == 3 / len(D.ELEMENTS)
    assert fields == original
    assert tuple(query.metadata['static_definition']['atomic']['source_species']) == ('Pr3+', 'Pr3+')


def test_charge_changes_site_features_without_becoming_a_different_element(tmp_path):
    _, _, pairs = catalogue(tmp_path, second=False)
    static = C.plain(pairs[0][0].metadata['static_definition'])
    neutral = D._numeric(static)
    static['atomic']['source_species'] = ['O2-', 'O2-']
    charged = D._numeric(static)
    assert np.array_equal(neutral[0][:128], charged[0][:128])
    assert np.array_equal(neutral[1], charged[1]) and np.array_equal(neutral[2], charged[2])
    differences = np.flatnonzero(neutral[0] != charged[0])
    assert differences.tolist() == [129, 129 + D.SITE_WIDTH]
    static['atomic']['source_species'] = ['O-2', 'O-2']
    assert all(np.array_equal(a, b) for a, b in zip(charged, D._numeric(static)))


def test_unsupported_isotope_retains_catalogue_identity_instead_of_being_stripped(tmp_path):
    fields = dict(species=['57Fe', '57Fe'], uiso=['1/100'] * 2, occupancy=['1'] * 2)
    query, bindings = make_query(tmp_path, source_fields=fields)
    inventory = Q.extend_inventory_queries(
        C.Inventory(bindings['parent_frame']['sha256'], (), MappingProxyType({}), C.freeze({})), [query])
    result = D.compile_catalogue(tmp_path, inventory, [bindings])
    assert not result.descriptors and result.parent_features is None
    assert result.unscored[0]['artifact_identity'] == query.identity
    assert 'isotope' in result.unscored[0]['reason']
