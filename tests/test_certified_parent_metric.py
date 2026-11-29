"""Synthetic-only certificate routing, portability and legacy-byte controls."""
import ast
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
import hashlib,json,math
from pathlib import Path
import numpy as np
import pytest
from benchmarks.structural_campaign import source_hex_metric as H
from benchmarks.structural_campaign import source_metric_geometry as M
from benchmarks.structural_campaign import coarse_action_features as F
from test_source_hex_metric import fixture as hex_fixture,ref,blob
from test_coarse_candidate_action_contract import fixture,encoded,op,I,NEG
from test_coarse_action_features import inputs


def synthetic(inversion=False):
    raw=hex_fixture()[0]
    if inversion:raw=raw.replace(b"'-y,x-y,z'\n'-x+y,-x,z'",b"'-x,-y,-z'")
    sr=ref(raw,'source.cif');parent=M.parent(raw,sr['sha256'])
    frame=dict(source_sha256=sr['sha256'],lattice=M.lattice(parent['cell']).tolist(),positions=[['0','0','0']],rotations=[x['rotation']for x in parent['operations']],translations=[x['translation']for x in parent['operations']])
    charts=[dict(number=1,basis_rows=I,origin=[0,0,0],operations=[op()])]
    doc,fb,fr=fixture(charts,frame);cb,cr=encoded(doc,'catalogue.json')
    fields=dict(schema=F.PARENT_SCHEMA,parent_frame=fr,source_parent_sha256=sr['sha256'],units=dict(positions='parent_fractional',lattice='angstrom',occupancy='fraction',uiso='angstrom_squared'),fields=dict(species=['Si'],occupancy=['1'],uiso=['1/100']))
    pb,pr=encoded(fields,'fields.json');source=dict(parent_frame=fr,kind='PXC',scattering='nuclear_xray');sb,sref=encoded(source,'probe-source.json')
    probe=dict(schema=F.PROBE_SCHEMA,parent_frame=fr,source_context=sref,histogram_type='PXC',type_path=['kind'],parent_path=['parent_frame'],scattering_convention='nuclear_xray',scattering_path=['scattering']);qb,qr=encoded(probe,'probe.json')
    mapping=blob(dict(schema=H.MAP_SCHEMA,source=sr,frame=fr,basis_columns=[['1','0','0'],['0','1','0'],['0','0','1']],origin=['0']*3,lattice_producer=dict(name=H.PRODUCER,function_sha256=H.PRODUCER_SHA256)))
    six=(raw,sr,fb,fr,mapping,ref(mapping,'map.json'))
    args=dict(catalogue_bytes=cb,catalogue_reference=cr,parent_frame_bytes=fb,parent_frame_reference=fr,parent_fields_bytes=pb,parent_fields_reference=pr,probe_bytes=qb,probe_reference=qr,probe_source_bytes=sb,probe_source_reference=sref)
    return args,H.create(*six),six


def test_portable_extraction_exact_ast_manifest_and_import_closure():
    path=Path(M.__file__);text=path.read_text();tree=ast.parse(text);nodes={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    manifest=json.loads(path.with_name('source_metric_geometry_manifest.json').read_bytes())
    assert len(manifest['functions'])==28
    for row in manifest['functions']:
        n=nodes[row['name']];first=min([n.lineno]+[x.lineno for x in n.decorator_list]);source='\n'.join(text.splitlines()[first-1:n.end_lineno])+'\n'
        assert hashlib.sha256(source.encode()).hexdigest()==row['extracted_text_sha256']
        for before,after in row['renames'].items():source=source.replace(after,before)
        def norm(n):
            if isinstance(n,ast.AST):return {'node':type(n).__name__,'fields':{k:norm(getattr(n,k))for k in n._fields if k!='type_params'}}
            if isinstance(n,list):return [norm(x)for x in n]
            return n
        assert hashlib.sha256(json.dumps(norm(ast.parse(source)),sort_keys=True,separators=(',',':')).encode()).hexdigest()==row['original_ast_sha256']
    modules=[]
    for n in tree.body:
        if isinstance(n,ast.Import):modules += [x.name for x in n.names]
        elif isinstance(n,ast.ImportFrom):modules.append(n.module)
    assert set(modules)<=set(['fractions','functools','types','hashlib','json','math','re','shlex','numpy','source_rational'])
    assert not any(n.name in('build','AtomicModel','compile_space')for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)))


def test_saved_certificate_roundtrip_and_invalid_payload_rejected():
    _,w,args=synthetic();raw=blob(w.to_dict());loaded=H.load(raw,ref(raw,'witness.json'),*args)
    assert loaded.sha256==w.sha256
    v=json.loads(raw);v['direct_metric'][0][0]='1';bad=blob(v)
    with pytest.raises(ValueError):H.load(bad,ref(bad,'witness.json'),*args)


def test_hex_route_uses_exact_gram_and_certified_volume():
    args,w,six=synthetic()
    with pytest.raises(ValueError,match='certified metric'):F.compile_features(**args)
    result=F.compile_features(**args,source_metric=w);result.check()
    d=w.to_dict();g=[[Fraction(x)for x in row]for row in d['direct_metric']];trace=sum(g[i][i]for i in range(3));offset=len(F.D.ELEMENTS)
    assert result.parent_features[offset:offset+6].tolist()==[float(g[i][j]/trace)for i,j in((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))]
    assert result.parent_features[offset+6]==math.log(d['reconstruction']['rounded_volume']['value'])
    assert result.metadata['source_metric']['witness_identity']==w.sha256
    assert result.parent_features.shape==(1411,)and len(result.actions)==1
    assert six[2]==args['parent_frame_bytes']


@pytest.mark.parametrize('bad',[False,{},np.eye(3)])
def test_invalid_supplied_evidence_never_falls_back(bad):
    with pytest.raises(ValueError,match='typed source metric'):F.compile_features(**inputs(),source_metric=bad)


def test_other_frame_evidence_rejected_before_numeric_admission():
    args,w,_=synthetic();other=deepcopy(args);frame=json.loads(other['parent_frame_bytes']);frame['positions']=[['1/2','0','0']];fb,fr=encoded(frame,'different.json')
    with pytest.raises(ValueError,match='different frame'):w.for_frame(frame,fr)
    assert F.compile_features(**inputs()).parent_features is not None


def test_exact_transport_copy_retains_original_and_current_refs():
    args,w,_=synthetic();frame=json.loads(args['parent_frame_bytes']);rr=dict(args['parent_frame_reference'],path='copied/frame.json');g,v,m=w.for_frame(frame,rr)
    assert m['original_frame']==args['parent_frame_reference']and m['frame']==rr
    assert g and v>0


@pytest.mark.parametrize('probe',['PXC','PNT','PNC'])
def test_no_evidence_legacy_vectors_and_context_hashes_unchanged(probe):
    import importlib.util,sys
    fixture=Path(__file__).parent/'fixtures/coarse_parent_features_abab492.py'
    raw=fixture.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='c31fd3c3d96aeec126761420991fdbe8973b4cac10bac531852a6573b907742f'
    name='benchmarks.structural_campaign._legacy_metric_test'
    spec=importlib.util.spec_from_file_location(name,fixture)
    old=importlib.util.module_from_spec(spec);sys.modules[name]=old;spec.loader.exec_module(old)
    args=inputs(probe=probe);before=old.compile_features(**args);after=F.compile_features(**args)
    assert after.identity==before.identity and after.context_key==before.context_key
    assert after.parent_features.tobytes()==before.parent_features.tobytes()
    assert F.C.plain(F._record(after))==F.C.plain(old._record(before))
    assert 'source_metric'not in after.metadata


def test_typed_gamma_preserves_certified_parent_context():
    from benchmarks.structural_campaign import typed_gamma_features as G
    from test_typed_gamma_features import source
    args,w,_=synthetic(inversion=True);base=F.compile_features(**args,source_metric=w)
    new=G.augment_features(base,**source(args));new.check()
    assert new.parent_features is base.parent_features and new.context_key==base.context_key
    assert new.metadata['source_metric']==base.metadata['source_metric']


def test_typed_intermediate_preserves_certified_parent_context():
    from benchmarks.structural_campaign import typed_intermediate_features as T
    from test_typed_intermediate_features import inventory
    args,w,_=synthetic(inversion=True);base=F.compile_features(**args,source_metric=w);frame=json.loads(args['parent_frame_bytes'])
    new=T.augment_features(base,inventories=[inventory(parent=frame)]);new.check()
    assert new.parent_features is base.parent_features and new.context_key==base.context_key
    assert new.metadata['source_metric']==base.metadata['source_metric']
