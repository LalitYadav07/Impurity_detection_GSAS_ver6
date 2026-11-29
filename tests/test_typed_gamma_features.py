from copy import deepcopy
from dataclasses import replace
import json
import numpy as np
import pytest
from benchmarks.structural_campaign import coarse_action_features as F
from benchmarks.structural_campaign import typed_gamma_features as G
from benchmarks.structural_campaign import gamma_subgroup_candidates as E
from benchmarks.structural_campaign import parent_candidate_contract as C
from test_coarse_action_features import inputs
from test_coarse_candidate_action_contract import encoded, op, I, NEG


def source(args):
    """Synthetic inversion group; fixed toy type records, never a naming call."""
    enumeration = C.plain(E.enumerate_candidates(parent_frame_bytes=args['parent_frame_bytes'],
        parent_frame_reference=args['parent_frame_reference'], parent_primitive_basis=I))
    rows = []
    for row in enumeration['candidates']:
        definition = row['definition']; identity = row['action_identity']
        operations, metric, index = G.T.checked_action(definition, identity)
        number = 1 if len(operations) == 1 else 2
        label = dict(number=number, international_short='P1' if number == 1 else 'P-1',
            hall_number=number, hall_symbol='P 1' if number == 1 else '-P 1', choice='')
        naming = dict(schema=G.T.SCHEMA, action_identity=identity, status='identified', group_type=label,
            reason=None, naming_results=[label, label], naming_tolerances=list(G.T.TOLERANCES),
            spglib_version=G.T.EXPECTED_SPGLIB, primitive_translation_index=[1, 1],
            operations_sha256=C.digest(C.wire(operations)), normalized_operations_sha256=C.digest(C.wire(operations)),
            naming_metric=C.plain(metric), parent_frame=args['parent_frame_reference'], parent_frame_orientation=1,
            source_child_frame_orientation=1, source_to_right_handed_fractional_transform=I,
            invariant_metric_used_for_naming_only=True, physical_cell_replaced=False,
            classification_scope='international type of the supplied exact action', source_SG_labels_used=False,
            atomic_positions_used=False, maximal_observed_symmetry_established=False,
            experimental_structure_established=False, training_target_admitted=False,
            model_calls=0, diffraction_calls=0, spglib_type_calls=2)
        rows.append(dict(action_identity=identity, naming=naming))
    audit = dict(complete=True, parents=[dict(parent='irrelevant display label',
        enumeration_identity=enumeration['identity'], rows=rows)], type_calls=2*len(rows),
        native_calls=0, model_calls=0, observation_rows_read=0, seconds=0, training_admitted=False,
        scope='synthetic test metadata')
    gb, gr = encoded(enumeration, 'gamma.json'); tb, tr = encoded(audit, 'types.json')
    return dict(parent_frame_bytes=args['parent_frame_bytes'], parent_frame_reference=args['parent_frame_reference'],
        gamma_bytes=gb, gamma_reference=gr, type_audit_bytes=tb, type_audit_reference=tr)


def mutate(s, role, fn, *, rebind_gamma=False):
    s = deepcopy(s); value = json.loads(s[role+'_bytes']); fn(value)
    if role == 'gamma':
        value.pop('identity'); value['identity'] = C.digest(value)
    s[role+'_bytes'], s[role+'_reference'] = encoded(value, role+'.json')
    if role == 'gamma' and rebind_gamma:
        a = json.loads(s['type_audit_bytes']);a['parents'][0]['enumeration_identity'] = value['identity']
        s['type_audit_bytes'], s['type_audit_reference'] = encoded(a, 'type_audit.json')
    return s


def test_extension_preserves_every_existing_array_and_fine_record():
    args=inputs();base=F.compile_features(**args);before=C.plain(F._record(base));new=G.augment_features(base,**source(args))
    assert new.schema==G.SCHEMA and base.schema==F.SCHEMA
    assert len(new.actions)==len(base.actions)+2 and new.parent_features is base.parent_features
    indexed={a.key:a for a in new.actions}
    assert all(indexed[a.key] is a for a in base.actions)
    assert C.plain(F._record(base))==before
    for key in base.metadata:
        assert new.metadata[key]==base.metadata[key]
    assert set(new.metadata) - set(base.metadata) == {'typed_gamma_provenance'}
    assert sum(not a.aliases for a in new.actions)==2
    assert not new.metadata['trained'] and new.unscored is base.unscored


def test_exact_overlap_gets_provenance_only():
    args=inputs(charts=[dict(number=1,basis_rows=I,origin=[0,0,0],operations=[op()]),
        dict(number=2,basis_rows=I,origin=[0,0,0],operations=[op(),op(NEG)])])
    base=F.compile_features(**args);new=G.augment_features(base,**source(args))
    assert len(new.actions)==2 and all(a is b for a,b in zip(new.actions,base.actions))
    assert all(a.aliases for a in new.actions) and len(new.metadata['typed_gamma_provenance']['rows'])==2


def test_original_v2_record_schema_and_digest_stay_unchanged():
    base=F.compile_features(**inputs())
    record=dict(schema=F.SCHEMA, context_key=base.context_key,metadata=base.metadata,unscored=base.unscored,
        parent=F._array_id(base.parent_features),actions=[dict(key=a.key,group=a.group,
        values=F._array_id(a.values),operations=F._array_id(a.operations),aliases=a.aliases)for a in base.actions])
    assert record==F._record(base) and C.digest(record)==base.identity


def test_dry_admission_does_not_construct_numeric_features(monkeypatch):
    args=inputs();s=source(args)
    monkeypatch.setattr(F,'_action_values',lambda *_:(_ for _ in ()).throw(AssertionError('No numeric construction')))
    value=G.admit_typed_gamma(**s);assert not value['numeric_features_created'] and len(value['rows'])==2


@pytest.mark.parametrize('role',['parent_frame','gamma','type_audit'])
def test_reference_bytes_mismatch_rejected(role):
    args=inputs();s=source(args);s[role+'_bytes']+=b' '
    with pytest.raises(ValueError,match='Source bytes'):G.augment_features(F.compile_features(**args),**s)


@pytest.mark.parametrize('field,value',[('complete',False),('training_admitted',True),('source_labels_used',True)])
def test_incomplete_or_dynamic_gamma_rejected(field,value):
    args=inputs();s=mutate(source(args),'gamma',lambda d:d.update({field:value}),rebind_gamma=True)
    with pytest.raises(ValueError,match='Complete bounded'):G.admit_typed_gamma(**s)


def test_duplicate_type_sources_rejected():
    args=inputs();s=mutate(source(args),'type_audit',lambda a:(a['parents'].append(deepcopy(a['parents'][0])),a.update(type_calls=8)))
    with pytest.raises(ValueError,match='Exactly one'):G.admit_typed_gamma(**s)


def test_duplicate_or_missing_action_rejected():
    args=inputs();s=mutate(source(args),'type_audit',lambda a:a['parents'][0]['rows'].__setitem__(1,a['parents'][0]['rows'][0]))
    with pytest.raises(ValueError,match='Duplicate'):G.admit_typed_gamma(**s)


def test_wrong_parent_and_non_gamma_embedding_rejected():
    args=inputs();s=source(args)
    other=inputs(positions=[['1/3',0,0],['2/3',0,0]])
    s.update(parent_frame_bytes=other['parent_frame_bytes'],parent_frame_reference=other['parent_frame_reference'])
    with pytest.raises(ValueError,match='parent-bound'):G.admit_typed_gamma(**s)
    s=mutate(source(args),'gamma',lambda d:d['candidates'][0]['definition'].update(child_origin=['1/2',0,0]),rebind_gamma=True)
    with pytest.raises(ValueError,match='embedding'):G.admit_typed_gamma(**s)


@pytest.mark.parametrize('field,value',[('status','unresolved'),('source_SG_labels_used',True),('parent_frame',{}),
    ('operations_sha256','a'*64),('primitive_translation_index',[2,1]),('spglib_version','0.0'),('model_calls',1)])
def test_unqualified_type_record_rejected(field,value):
    args=inputs();s=mutate(source(args),'type_audit',lambda a:a['parents'][0]['rows'][0]['naming'].update({field:value}))
    with pytest.raises(ValueError):G.admit_typed_gamma(**s)


def test_conflicting_existing_declared_group_is_not_overwritten():
    args=inputs(charts=[dict(number=2,basis_rows=I,origin=[0,0,0],operations=[op()])])
    base=F.compile_features(**args)
    with pytest.raises(ValueError,match='conflicts'):G.augment_features(base,**source(args))
    assert base.actions[0].group==(2,1,1)


def test_bound_is_union_not_only_number_of_new_actions(monkeypatch):
    args=inputs();base=F.compile_features(**args);s=source(args);monkeypatch.setattr(F,'MAX_ACTIONS',3)
    with pytest.raises(ValueError,match='4099'):G.augment_features(base,**s)


def test_second_augmentation_and_untyped_coarse_only_carrier_rejected():
    args=inputs();base=F.compile_features(**args);new=G.augment_features(base,**source(args))
    with pytest.raises(ValueError,match='original v2'):G.augment_features(new,**source(args))
    original=F.FeatureCatalogue(new.context_key,new.parent_features,new.actions,new.unscored,new.metadata,'')
    with pytest.raises(ValueError,match='validated typed'):original.check()


def test_original_type_cannot_hide_a_repeated_typed_source():
    args=inputs();base=F.compile_features(**args);metadata=C.plain(base.metadata)
    metadata['typed_gamma_provenance']={}
    provisional=replace(base,metadata=C.freeze(metadata),identity='')
    repeated=replace(provisional,identity=C.digest(F._record(provisional)))
    with pytest.raises(ValueError,match='Repeated'):G.augment_features(repeated,**source(args))


def test_immutable_provenance_and_array_tampering_rejected():
    args=inputs();new=G.augment_features(F.compile_features(**args),**source(args))
    with pytest.raises(TypeError):new.metadata['typed_gamma_provenance']['rows'][0]['group']=(230,1,1)
    bad=replace(new,actions=new.actions[:-1]);
    with pytest.raises(ValueError):bad.check()
    with pytest.raises(ValueError):new.actions[-1].values.setflags(write=True)


def test_toy_loss_accepts_typed_carrier_and_preserves_old_checkpoint_meanings():
    torch=pytest.importorskip('torch')
    from benchmarks.structural_campaign import coarse_action_ranker as S
    from benchmarks.structural_campaign import ragged_candidate_ranker as R
    args=inputs();base=F.compile_features(**args);new=G.augment_features(base,**source(args))
    old=torch.get_num_threads();torch.set_num_threads(1)
    try:
        torch.manual_seed(5);m=S.network(R.input_contract(np.linspace(.5,8,129),transform_identity='a'*64))
        before=m.get_extra_state();x=torch.zeros((1,3,128));valid=torch.ones((1,128),dtype=torch.bool)
        out=m(x,valid,row_contexts=[new.context_key],catalogues={new.context_key:new})
        loss=S.weak_loss(out,[[(1,1,1)]])['weighted_mean'];loss.backward()
        assert torch.isfinite(loss) and before==m.get_extra_state() and before['features_schema']==F.SCHEMA
        assert out.contexts[0].scores.shape==(1,4)
        class Unknown(F.FeatureCatalogue):pass
        bogus=Unknown(base.context_key,base.parent_features,base.actions,base.unscored,base.metadata,base.identity)
        with pytest.raises(ValueError,match='context differs'):m(x,valid,row_contexts=[base.context_key],catalogues={base.context_key:bogus})
    finally:torch.set_num_threads(old)
