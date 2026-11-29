from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import pytest
from benchmarks.structural_campaign import parent_candidate_contract as C
from benchmarks.structural_campaign import coarse_candidate_action_contract as A

I = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
NEG = [[-1, 0, 0], [0, -1, 0], [0, 0, -1]]


def encoded(value, path):
    blob = (json.dumps(C.plain(value), sort_keys=True, separators=(',', ':')) + '\n').encode()
    return blob, dict(path=path, bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest())


def op(rotation=I, translation=(0, 0, 0)):
    return dict(rotation=deepcopy(rotation), translation=list(translation))


def fixture(charts=None, parent=None):
    parent = deepcopy(parent or dict(source_sha256='b' * 64, rotations=[I], translations=[[0, 0, 0]]))
    parent_blob, parent_ref = encoded(parent, 'frame.json')
    charts = deepcopy(charts or [dict(number=1, basis_rows=[[2, 0, 0], [0, 1, 0], [0, 0, 1]],
                                     origin=[0, 0, 0], operations=[op()], group_index=999)])
    records = []
    for i, sub in enumerate(charts):
        chart = dict(parent_primitive_basis=I, parent_record_sha256='c' * 64, source_child_sha256='d' * 64,
                     source_parent_sha256=parent['source_sha256'], subgroup_record_sha256='e' * 64, subgroup=sub)
        raw = dict(parent_frame=parent_ref, model=dict(path=f'model-{i}.json', bytes=1, sha256=f'{i+1:064x}'),
                   model_sha256=f'{i+2:064x}', chart=chart)
        mode = dict(local_ids=[f'local-{i}'], keys=[[parent_ref['sha256'], f'local-{i}']],
                    original_known=[True], units='occupancy_weighted_reference_Cartesian_angstrom_squared')
        metadata = C.candidate_metadata(parent_ref['sha256'], raw, mode)
        cert = C.certify_primitive_index(chart, parent, parent_frame_sha256=parent_ref['sha256'])
        group = [sub['number'], *cert['index']] if cert['status'] == 'certified' else None
        records.append(dict(identity=C.digest(metadata), metadata=metadata, index_certificate=C.plain(cert),
                            coarse_group=group, static_descriptor_identity=C.digest(['fine', i])))
    document = dict(schema=C.SCHEMA, scope='sampled_candidate_inventory', training_admitted=False,
                    parent_id=parent_ref['sha256'], candidates=records, source_provenance={'kept': 'exactly'})
    regroup(document)
    return document, parent_blob, parent_ref


def regroup(document):
    groups = {}
    for i, row in enumerate(document['candidates']):
        if row['coarse_group'] is not None:
            groups.setdefault(tuple(row['coarse_group']), []).append(i)
    document['groups'] = [dict(key=list(k), candidate_indices=v) for k, v in sorted(groups.items())]


def run(data):
    document, parent_blob, parent_ref = data
    blob, ref = encoded(document, 'catalogue.json')
    return A.compile_actions(catalogue_bytes=blob, catalogue_reference=ref,
                             parent_frame_bytes=parent_blob, parent_frame_reference=parent_ref)


def test_replays_primitive_certificate_and_retains_entire_fine_record():
    data = fixture()
    result = run(data)
    assert len(result.actions) == 1 and result.certificate_checks == 1
    assert result.actions[0].declared_groups == ((1, 2, 1),)
    assert result.actions[0].definition['child_lattice_in_parent_primitive'][0][0] == '2'
    assert C.plain(result.source_catalogue) == data[0]
    assert result.layout()['sg_classification'] == 'declared_source_only'
    assert not result.record()['physical_field_admissibility_proved']


def test_centering_and_non_gamma_child_lattice_are_not_erased():
    a = fixture()[0]['candidates'][0]['metadata']['chart']['subgroup']
    b = deepcopy(a); b['operations'].append(op(translation=('1/2', 0, 0)))
    r = run(fixture([a, b]))
    assert len(r.actions) == 2
    assert {x.declared_groups[0] for x in r.actions} == {(1, 2, 1), (1, 1, 1)}
    assert sorted(len(x.definition['child_centerings']) for x in r.actions) == [1, 2]


def test_equal_index_different_embedding_stays_distinct():
    a = fixture()[0]['candidates'][0]['metadata']['chart']['subgroup']
    b = deepcopy(a); b['basis_rows'] = [[1, 0, 0], [0, 2, 0], [0, 0, 1]]
    r = run(fixture([a, b]))
    assert len(r.actions) == 2 and r.actions[0].declared_groups == r.actions[1].declared_groups


def test_noninteger_origin_is_not_normalized_away():
    a = fixture()[0]['candidates'][0]['metadata']['chart']['subgroup']
    b = deepcopy(a); b['origin'] = ['1/2', 0, 0]
    assert len(run(fixture([a, b])).actions) == 2


def test_parent_integer_origin_is_retained_without_transport_proof():
    a = fixture()[0]['candidates'][0]['metadata']['chart']['subgroup']
    b = deepcopy(a); b['origin'] = [1, 0, 0]
    r = run(fixture([a, b]))
    assert len(r.actions) == 2


def test_non_gamma_inversion_domains_are_not_merged_by_parent_period():
    parent = dict(source_sha256='b' * 64, rotations=[I, NEG], translations=[[0, 0, 0]] * 2)
    a = dict(number=2, basis_rows=[[3, 0, 0], [0, 1, 0], [0, 0, 1]], origin=[0, 0, 0],
             operations=[op(), op(NEG)])
    b = deepcopy(a); b['origin'] = [1, 0, 0]
    result = run(fixture([a, b], parent=parent))
    assert len(result.actions) == 2
    # The parent-frame inversion translations differ by2, outside the child
    # translation lattice3Z; equality modulo the parent lattice is insufficient.
    assert Fraction(2, 3).denominator != 1


def test_operation_and_candidate_order_preserve_action_layout():
    a = fixture()[0]['candidates'][0]['metadata']['chart']['subgroup']
    a['operations'].append(op(translation=('1/2', 0, 0)))
    b = deepcopy(a); b['operations'].reverse()
    data = fixture([a, b]); first = run(data)
    data[0]['candidates'].reverse(); regroup(data[0]); second = run(data)
    assert first.layout() == second.layout()
    assert len(first.actions) == 1 and first.distinct_seitz_sets_checked == 2


def test_duplicate_records_and_different_modes_do_not_weight_actions():
    a = fixture()[0]['candidates'][0]['metadata']['chart']['subgroup']
    data = fixture([a, a]); first = run(data)
    data[0]['candidates'].append(deepcopy(data[0]['candidates'][0])); regroup(data[0]); second = run(data)
    assert len(first.actions) == 1 and first.layout() == second.layout()
    assert len(second.source_catalogue['candidates']) == 3
    keys = [r['metadata']['mode_identity']['keys'][0][1] for r in first.source_catalogue['candidates']]
    assert keys == ['local-0', 'local-1']


def test_same_action_conflicting_declared_groups_are_visible_unscored():
    a = fixture()[0]['candidates'][0]['metadata']['chart']['subgroup']
    b = deepcopy(a); b['number'] = 2
    r = run(fixture([a, b]))
    assert len(r.actions) == 1 and r.actions[0].label_conflict
    assert r.actions[0].declared_groups == ((1, 2, 1), (2, 2, 1))
    assert not r.layout()['action_keys'] and len(r.layout()['conflicting_actions']) == 1


def test_unresolved_source_action_remains_visible_without_fabricated_group():
    a = fixture()[0]['candidates'][0]['metadata']['chart']['subgroup']
    a['operations'].append(op(NEG))
    result = run(fixture([a]))
    assert not result.actions and len(result.unresolved) == 1
    assert result.unresolved[0]['declared_group'] is None
    assert 'not in literal parent frame' in result.unresolved[0]['reason']


def test_operation_extra_fields_cannot_bypass_checked_cache():
    a = fixture()[0]['candidates'][0]['metadata']['chart']['subgroup']
    a['operations'][0]['energy'] = 5
    result = run(fixture([a]))
    assert len(result.unresolved) == 1 and not result.actions


def test_forged_self_consistent_certificate_is_recomputed_not_trusted():
    data = fixture(); cert = data[0]['candidates'][0]['index_certificate']
    cert['index'] = [1, 1]; cert.pop('identity'); cert['identity'] = C.digest(cert)
    with pytest.raises(ValueError, match='replay exactly'):
        run(data)


def test_group_index_cannot_override_primitive_index():
    r = run(fixture())
    assert r.actions[0].declared_groups == ((1, 2, 1),)
    data = fixture(); data[0]['candidates'][0]['coarse_group'] = [1, 999, 1]; regroup(data[0])
    with pytest.raises(ValueError, match='differs from independent'):
        run(data)


def test_boolean_declared_index_is_not_an_integer_witness():
    a = fixture()[0]['candidates'][0]['metadata']['chart']['subgroup']
    a['basis_rows'] = I; a['primitive_translation_index'] = True
    with pytest.raises(ValueError, match='Declared primitive index'):
        run(fixture([a]))


def test_boolean_space_group_is_not_an_integer_label():
    a = fixture()[0]['candidates'][0]['metadata']['chart']['subgroup']
    a['number'] = True
    data = fixture([a]); data[0]['candidates'][0]['coarse_group'][0] = 1; regroup(data[0])
    with pytest.raises(ValueError, match='Exact SG'):
        run(data)


def test_boolean_group_index_cannot_impersonate_zero():
    data = fixture(); data[0]['groups'][0]['candidate_indices'] = [False]
    with pytest.raises(ValueError, match='Typed source group indices'):
        run(data)


def test_corrupted_source_bytes_fail_before_parsing():
    data = fixture(); blob, ref = encoded(data[0], 'catalogue.json')
    with pytest.raises(ValueError, match='Source bytes'):
        A.compile_actions(catalogue_bytes=blob + b' ', catalogue_reference=ref,
                          parent_frame_bytes=data[1], parent_frame_reference=data[2])


def test_parent_content_and_reference_must_match_every_source_record():
    data = fixture(); parent = json.loads(data[1]); parent['extra'] = 'new content'
    data = (data[0], *encoded(parent, 'frame.json'))
    with pytest.raises(ValueError, match='catalogue/frame'):
        run(data)


def test_missing_source_group_entry_is_rejected():
    data = fixture(); data[0]['groups'] = []
    with pytest.raises(ValueError, match='every retained row'):
        run(data)


def test_dynamic_metadata_cannot_enter_action_contract():
    data = fixture(); row = data[0]['candidates'][0]
    row['metadata']['current_xyz'] = [0, 0, 0]; row['identity'] = C.digest(row['metadata'])
    with pytest.raises(ValueError, match='metadata contract'):
        run(data)


def test_mode_namespace_is_preserved_and_validated():
    data = fixture(); row = data[0]['candidates'][0]
    row['metadata']['mode_identity']['keys'][0][0] = '0' * 64
    row['identity'] = C.digest(row['metadata'])
    with pytest.raises(ValueError, match='namespace'):
        run(data)


def test_duplicate_json_keys_are_not_silently_overwritten():
    _, parent_blob, parent_ref = fixture(); blob = b'{"schema":1,"schema":2}'
    ref = dict(path='bad.json', bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest())
    with pytest.raises(ValueError, match='Duplicate JSON'):
        A.compile_actions(catalogue_bytes=blob, catalogue_reference=ref,
                          parent_frame_bytes=parent_blob, parent_frame_reference=parent_ref)


def test_free_inventory_object_is_not_an_authenticated_input():
    _, parent_blob, parent_ref = fixture()
    with pytest.raises(ValueError, match='explicit JSON bytes'):
        A.compile_actions(catalogue_bytes={}, catalogue_reference=dict(path='x.json', bytes=0, sha256='a'*64),
                          parent_frame_bytes=parent_blob, parent_frame_reference=parent_ref)


def test_all_records_are_immutable_and_no_numeric_features_are_emitted():
    result = run(fixture())
    with pytest.raises(TypeError):
        result.source_catalogue['candidates'][0]['metadata']['mode_identity']['units'] = 'bad'
    with pytest.raises(TypeError):
        result.actions[0].definition['child_origin'] = [0, 0, 0]
    assert not result.layout()['numeric_features_created'] and not result.record()['native_qualified']
