"""Pure synthetic dispatch/manifest checks; no model construction or weights."""
import copy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.structural_campaign import coarse_inference_bundle as B
from benchmarks.structural_campaign import coarse_action_features as F
from benchmarks.structural_campaign import coarse_action_ranker as S
from benchmarks.structural_campaign import parent_candidate_contract as C
from benchmarks.structural_campaign import ragged_candidate_ranker as R
from benchmarks.structural_campaign import typed_intermediate_features as I
from test_coarse_action_features import inputs
from test_typed_intermediate_features import inventory


H='1'*64


def wire(cat):
    value=dict(schema=cat.schema,context_key=list(cat.context_key),identity=cat.identity,
        parent_features=cat.parent_features.tolist(),metadata=C.plain(cat.metadata),
        unscored=C.plain(cat.unscored),actions=[dict(key=list(a.key),group=list(a.group),
            values=a.values.tolist(),operations=a.operations.tolist(),aliases=list(a.aliases))for a in cat.actions])
    data=B._blob(value)
    desc=dict(file='catalogue-0.json',bytes=len(data),sha256=B._sha(data),identity=cat.identity,
        context_key=list(cat.context_key),parent_id=cat.context_key[0],probe=C.plain(cat.metadata['probe']),
        actions=len(cat.actions),catalogue_schema=cat.schema)
    return value,data,desc


def catalogue(kind):
    base=F.compile_features(**inputs(probe='PXC' if kind=='F' else 'PNT'))
    return base if kind=='F' else I.augment_features(base,inventories=[inventory(period=2)])


def public():
    contract=R.input_contract(np.linspace(.5,12.,65),transform_identity=H)
    kwargs=dict(input_contract=dict(identity=contract.identity,q_edges=contract.q_edges.tolist(),transform_identity=H),
        architecture=dict(name=S.ARCHITECTURE,head_kind='bilinear'),source_hashes=B.runtime_sources(),
        runtime=dict(torch='synthetic',numpy=np.__version__))
    payload=B.ModelPayload({'weight':np.arange(4,dtype=np.float32)},
        {'_extra_state':B.semantic_state(contract.identity)},H,H)
    return payload,kwargs


@pytest.mark.parametrize('kind,expected_type',[('F',F.FeatureCatalogue),('I',I.TypedIntermediateCatalogue)])
def test_exact_type_and_numeric_identity_roundtrip(kind,expected_type):
    original=catalogue(kind);value,_,desc=wire(original);restored=B._catalogue(value,desc)
    assert type(restored) is expected_type
    assert restored.identity==original.identity and restored.context_key==original.context_key
    assert C.plain(restored.metadata)==C.plain(original.metadata)
    assert C.plain(restored.unscored)==C.plain(original.unscored)
    assert restored.parent_features.tobytes()==original.parent_features.tobytes()
    for before,after in zip(original.actions,restored.actions):
        assert before.key==after.key and before.group==after.group and before.aliases==after.aliases
        assert before.values.tobytes()==after.values.tobytes() and before.operations.tobytes()==after.operations.tobytes()
        assert not after.values.flags.writeable and not after.operations.flags.writeable


def test_mixed_explicit_catalogues_keep_payload_and_model_bytes(tmp_path):
    payload,kw=public();cats=[catalogue('F'),catalogue('I')];entries=[wire(c)for c in cats]
    digest=B.write_bundle(tmp_path,payload,**kw,catalogues=[(d,b)for _,b,d in entries],provenance={'source_owner_sha256':H})
    record,loaded=B.read_bundle(tmp_path,digest)
    assert record['schema']==B.SCHEMA and record['schema']!='radar-coarse-model-only-inference/v1'
    assert loaded.arrays['weight'].tobytes()==payload.arrays['weight'].tobytes()
    for index,(cat,(_,data,_))in enumerate(zip(cats,entries)):
        descriptor=record['catalogues'][index]
        assert descriptor['catalogue_schema']==cat.schema
        assert (tmp_path/descriptor['file']).read_bytes()==data
        restored=B._catalogue(B._json(data),descriptor)
        assert type(restored) is type(cat) and restored.identity==cat.identity


@pytest.mark.parametrize('schema',[None,True,1,{},'unknown','radar-coarse-action-numeric-features/v3-typed-gamma'])
def test_unsupported_schema_fails_before_array_construction(schema):
    value,_,desc=wire(catalogue('F'));desc['catalogue_schema']=schema
    with pytest.raises(ValueError,match='schema'):B._catalogue(value,desc)


def test_missing_schema_is_not_inferred():
    value,_,desc=wire(catalogue('F'));del desc['catalogue_schema']
    with pytest.raises(ValueError,match='descriptor'):B._catalogue(value,desc)


@pytest.mark.parametrize('kind,other',[('F',I.SCHEMA),('I',F.SCHEMA)])
def test_payload_descriptor_schema_mismatch_rejected(kind,other,tmp_path):
    value,data,desc=wire(catalogue(kind));desc['catalogue_schema']=other
    with pytest.raises(ValueError,match='schema'):B._catalogue(value,desc)
    payload,kw=public()
    with pytest.raises(ValueError,match='schema'):B.write_bundle(tmp_path,payload,**kw,
        catalogues=[(desc,data)],provenance={'source_owner_sha256':H})
    assert list(tmp_path.iterdir())==[]


def test_legacy_manifest_not_silently_migrated(tmp_path):
    payload,kw=public();_,data,desc=wire(catalogue('I'))
    B.write_bundle(tmp_path,payload,**kw,catalogues=[(desc,data)],provenance={'source_owner_sha256':H})
    path=tmp_path/'manifest.json';record=B._json(path.read_bytes());record['schema']='radar-coarse-model-only-inference/v1'
    del record['catalogues'][0]['catalogue_schema'];raw=B._blob(record);path.write_bytes(raw)
    with pytest.raises(ValueError,match='schema'):B.read_bundle(tmp_path,B._sha(raw))
    assert path.read_bytes()==raw


@pytest.mark.parametrize('field',['identity','context_key','probe'])
def test_F_descriptor_bindings_still_fail_closed(field):
    value,_,desc=wire(catalogue('F'))
    if field=='identity':desc[field]=H
    elif field=='context_key':desc[field][1]=H
    else:desc[field]['record']['histogram_type']='PNT'
    with pytest.raises(ValueError):B._catalogue(value,desc)


def test_F_fine_modes_not_admitted_remain_not_admitted():
    cat=catalogue('F');metadata=C.plain(cat.metadata)
    for row in metadata['fine_mode_identities']:
        row['mode_identity'].update(local_ids=[],keys=[],original_known=[],status='not_admitted')
    candidate=replace(cat,metadata=C.freeze(metadata),identity='')
    cat=replace(candidate,identity=C.digest(F._record(candidate)));cat.check()
    value,_,desc=wire(cat);restored=B._catalogue(value,desc)
    assert type(restored) is F.FeatureCatalogue
    assert all(r['mode_identity']['status']=='not_admitted' and not r['mode_identity']['keys']
        for r in restored.metadata['fine_mode_identities'])


def test_F_cannot_disguise_unbound_coarse_only_actions():
    cat=catalogue('F');changed=replace(cat,actions=(replace(cat.actions[0],aliases=()),)+cat.actions[1:],identity='')
    changed=replace(changed,identity=C.digest(F._record(changed)))
    value,_,desc=wire(changed)
    with pytest.raises(ValueError,match='typed carrier'):B._catalogue(value,desc)


def test_unknown_manifest_descriptor_schema_rejected_on_read(tmp_path):
    payload,kw=public();_,data,desc=wire(catalogue('F'))
    B.write_bundle(tmp_path,payload,**kw,catalogues=[(desc,data)],provenance={'source_owner_sha256':H})
    path=tmp_path/'manifest.json';record=B._json(path.read_bytes());record['catalogues'][0]['catalogue_schema']='unknown'
    raw=B._blob(record);path.write_bytes(raw)
    with pytest.raises(ValueError,match='schema'):B.read_bundle(tmp_path,B._sha(raw))


def test_catalogue_model_sources_do_not_depend_on_schema_text():
    source=B.runtime_sources()
    assert all(len(v)==64 for v in source.values())
    assert B.__name__ in source
