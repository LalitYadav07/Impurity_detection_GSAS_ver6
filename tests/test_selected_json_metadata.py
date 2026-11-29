import hashlib
import io
import json
import pytest
from benchmarks.structural_campaign import selected_json_metadata as S


def select(raw,indices=(1,),paths=(('sample_id',),),**kwargs):
    return S.select_scalars(io.BytesIO(raw),indices=list(indices),field_paths=list(paths),
        expected_bytes=len(raw),expected_sha256=hashlib.sha256(raw).hexdigest(),**kwargs)


def test_unselected_and_nested_contributor_values_never_reach_decoder(monkeypatch):
    rows=[{'sample_id':'FORBIDDEN_TEST','secrets':[{'value':'FORBIDDEN_UNSELECTED'}]},
          {'sample_id':'allowed','weight':1.,'original_source_rows':[{'secret':'FORBIDDEN_NESTED'}],
           'other':{'secret':'FORBIDDEN_OTHER'},'details':{'kind':'atomic','unused':'FORBIDDEN_UNUSED'}}]
    raw=json.dumps(rows).encode();real=S.json.loads;calls=[]
    def decode(value,*args,**kwargs):
        assert b'FORBIDDEN'not in value
        calls.append(value);return real(value,*args,**kwargs)
    monkeypatch.setattr(S.json,'loads',decode)
    out=select(raw,paths=(('sample_id',),('weight',),('details','kind')))
    assert out['selected_rows'][0]['fields']=={'sample_id':'allowed','weight':1.,'details/kind':'atomic'}
    assert out['unselected_values_decoded']==out['nested_contributor_values_decoded']==0
    assert out['decoded_scalar_leaves']==3 and out['skipped_rows']==1
    assert calls


@pytest.mark.parametrize('blocked',sorted(S.BLOCKED_SEGMENTS))
def test_contributor_whitelist_rejected(blocked):
    with pytest.raises(ValueError,match='contributor'):
        select(b'[{}]',indices=(0,),paths=((blocked,'sample_id'),))


def test_exact_byte_spans_and_missing_fields():
    raw=b' [ {"sample_id":"skip"}, {"sample_id":"wanted", "kind":null} ] '
    out=select(raw,paths=(('sample_id',),('kind',),('missing',)))
    row=out['selected_rows'][0]
    assert raw[slice(*row['byte_span'])]==b'{"sample_id":"wanted", "kind":null}'
    assert raw[slice(*row['field_spans']['sample_id'])]==b'"wanted"'
    assert row['fields']['kind']is None and row['missing_fields']==['missing']


@pytest.mark.parametrize('chunk',[1,2,3,7,64])
def test_streaming_escapes_utf8_and_nested_skips(chunk):
    raw=json.dumps([{'x':'é𝄞','n':[1,{'a':'a\\\"[]{}'}]},{'sample_id':'héllo𝄞','v':-1.25e+4}],ensure_ascii=False).encode()
    out=select(raw,paths=(('sample_id',),('v',)),chunk_bytes=chunk)
    assert out['selected_rows'][0]['fields']=={'sample_id':'héllo𝄞','v':-12500.}


@pytest.mark.parametrize('raw',[b'[{},',b'[{}, {"sample_id":01}]',b'[{}, {"sample_id":NaN}]',
 b'[{}, {"sample_id":1e}]',b'[{}, {"sample_id":"bad\\x"}]',b'[{}, {"sample_id":"bad\n"}]',
 b'[{}, {"sample_id":"a","sample_id":"b"}]',b'[{}, {"sample_id":[]}]',b'[{}, {"sample_id":{}}]',
 b'[{}, {"sample_id":1}] trailing',b'{"rows":[{},{}]}',b'[{}, {"sample_id":"\xff"}]'])
def test_malformed_or_unsupported_input_fails(raw):
    with pytest.raises((ValueError,UnicodeDecodeError)):
        select(raw)


@pytest.mark.parametrize('indices',[(1,1),(1,0),(True,),(-1,),(200000,),()])
def test_invalid_selection_rejected(indices):
    with pytest.raises(ValueError):select(b'[{},{}]',indices=indices)


def test_missing_requested_index_and_source_mutation_rejected():
    with pytest.raises(ValueError,match='absent'):select(b'[{}]')
    with pytest.raises(ValueError,match='bytes differ'):
        S.select_scalars(io.BytesIO(b'[{}]'),indices=[0],field_paths=[('x',)],expected_bytes=4,expected_sha256='0'*64)
    with pytest.raises(ValueError,match='byte count'):
        S.select_scalars(io.BytesIO(b'[{}] '),indices=[0],field_paths=[('x',)],expected_bytes=4,expected_sha256='0'*64)


@pytest.mark.parametrize('paths',[(('a',),('a','b')),(('a','b'),('a',)),(('a',),('a',)),(('a.b',),)])
def test_ambiguous_or_invalid_paths_rejected(paths):
    with pytest.raises(ValueError):select(b'[{}]',indices=(0,),paths=paths)


def test_limits_bound_depth_scalar_and_selected_record():
    with pytest.raises(ValueError,match='nesting'):
        select(b'[{"a":[[[1]]]},{}]',max_depth=2)
    with pytest.raises(ValueError,match='scalar'):
        select(b'[{"x":"longstring"},{}]',max_scalar_bytes=8)
    with pytest.raises(ValueError,match='record'):
        select(b'[{}, {"sample_id":"wanted","x":[1,2,3]}]',max_selected_record_bytes=10)


def test_strict_identity_aliases_include_index_fold_weight():
    raw=b'[{"sample_id":"s","raw_row_index":0,"original_fold":1,"weight":1.0}]'
    row=select(raw,indices=(0,),paths=(('sample_id',),('raw_row_index',),('original_fold',),('weight',)))['selected_rows'][0]
    expected={'table_row':0,'sample_id':'s','raw_row_index':0,'original_fold':1,'original_weight':1}
    rules={key:dict(expected=key,required=True,numeric=False)for key in ('sample_id','raw_row_index','original_fold')}
    rules['weight']=dict(expected='original_weight',required=False,numeric=True)
    assert S.validate_identity(row,expected,rules)
    for key,value in [('sample_id','different'),('raw_row_index',1),('original_fold',0),('weight',True)]:
        bad=dict(row,fields=dict(row['fields'],**{key:value}))
        with pytest.raises(ValueError):S.validate_identity(bad,expected,rules)
    with pytest.raises(ValueError):S.validate_identity(row,dict(expected,table_row=True),rules)


def test_optional_absent_identity_does_not_invent_value():
    row=select(b'[{"sample_id":"s"}]',indices=(0,))['selected_rows'][0]
    assert S.validate_identity(row,{'table_row':0,'sample_id':'s','weight':1},{
        'sample_id':dict(expected='sample_id',required=True,numeric=False),
        'weight':dict(expected='weight',required=False,numeric=True)})
    assert 'weight'not in row['fields']


def test_escaped_duplicate_selected_key_rejected():
    with pytest.raises(ValueError,match='Duplicate key'):
        select(b'[{"sample_id":"a","sample\\u005fid":"b"}]',indices=(0,))


def test_selected_scalar_overflow_and_boolean_fold_rejected():
    with pytest.raises(ValueError,match='finite scalar'):
        select(b'[{"sample_id":1e999}]',indices=(0,))
    row=select(b'[{"sample_id":"s","original_fold":true}]',indices=(0,),
               paths=(('sample_id',),('original_fold',)))['selected_rows'][0]
    with pytest.raises(ValueError,match='identity differs'):
        S.validate_identity(row,{'table_row':0,'original_fold':1},
            {'original_fold':dict(expected='original_fold',required=True,numeric=False)})


@pytest.mark.parametrize('material,extras',[
    ('CaTiO3',{'synthetic_derived_control':True,'joint_null':True}),
    ('PrFeAsO',{'pair_kind':'source_bound_zero_added_OP_control','joint_null':True}),
    ('VO2',{'original_fold':1,'requested_fold':1,'population':'crossed_support','joint_null':False}),
])
def test_writer_shaped_identity_fields_and_literal_tags(material,extras):
    # Synthetic shapes are taken from the source writers, not original tables.
    value=dict(sample_id='sample',material=material,ordinal=7,source_model_sha256='a'*64,**extras)
    paths=[(key,)for key in value]
    row=select(json.dumps([value]).encode(),indices=(0,),paths=paths)['selected_rows'][0]
    expected=dict(table_row=0,sample_id='sample',material=material,ordinal=7,model_sha256='a'*64,original_fold=1)
    rules={key:dict(expected=('model_sha256'if key=='source_model_sha256'else key),required=True,numeric=False)
           for key in ('sample_id','material','ordinal','source_model_sha256')}
    if material=='VO2':
        rules.update({key:dict(expected='original_fold',required=True,numeric=False)for key in ('original_fold','requested_fold')})
    assert S.validate_identity(row,expected,rules)
    assert all(row['fields'][key]==value[key]for key in extras)
    assert 'above_2pct'not in row['fields']


@pytest.mark.parametrize('chunk',[1,7,1024])
def test_null_optional_ancestor_leaves_descendants_absent(chunk,monkeypatch):
    raw=b'[{"ordinal":0,"manifest":null,"arrays":null,"owner":"a"},{"ordinal":1,"manifest":{"path":"saved.json"},"owner":"b"}]'
    original=S.json.loads
    def decode(v,*a,**k):
        assert v!=b'null', 'Absent ancestor must be skipped, not decoded as a selected leaf'
        return original(v,*a,**k)
    monkeypatch.setattr(S.json,'loads',decode)
    out=select(raw,indices=(0,1),paths=(('ordinal',),('manifest','path'),('arrays','path'),('owner',)),chunk_bytes=chunk)
    first,second=out['selected_rows']
    assert first['fields']=={'ordinal':0,'owner':'a'}
    assert first['missing_fields']==['manifest/path','arrays/path']
    assert second['fields']=={'ordinal':1,'manifest/path':'saved.json','owner':'b'}
    assert out['decoded_scalar_leaves']==5

@pytest.mark.parametrize('value',[b'false',b'true',b'0',b'"null"',b'[]'])
def test_non_object_non_null_ancestor_remains_structural_error(value):
    with pytest.raises(ValueError):
        select(b'[{"manifest":'+value+b'}]',indices=(0,),paths=(('manifest','path'),))

def test_null_leaf_still_returned_and_invalid_null_word_rejected():
    value=select(b'[{"manifest":null}]',indices=(0,),paths=(('manifest',),))
    assert value['selected_rows'][0]['fields']=={'manifest':None}
    with pytest.raises(ValueError):
        select(b'[{"manifest":nulll}]',indices=(0,),paths=(('manifest','path'),))
