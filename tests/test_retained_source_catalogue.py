from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
import json
import numpy as np
import pytest
from benchmarks.structural_campaign import retained_source_catalogue as R
from benchmarks.structural_campaign import coarse_candidate_action_contract as A
from benchmarks.structural_campaign import coarse_action_features as F
from benchmarks.structural_campaign import parent_candidate_contract as C
from benchmarks.structural_campaign import source_hex_metric as H
from test_certified_parent_metric import synthetic
from test_coarse_candidate_action_contract import encoded,I,op


def data():
    args,w,_=synthetic(inversion=True);frame=json.loads(args['parent_frame_bytes']);rows=[];models={};dispositions=[]
    owner={k:dict(path='owner/'+k+'.json',bytes=1,sha256='a'*64)for k in('plan','intent','completion','result')}
    for i,period in enumerate((1,2)):
        source_id=f'{i+1:064x}';sub=dict(schema='radar-atomic-subgroup-record/v1',number=1,symbol='P1',basis_rows=[[period,0,0],[0,1,0],[0,0,1]],origin=[0,0,0],operations=[op()],parent_sha256=frame['source_sha256'],source_sha256='c'*64)
        model=dict(schema='radar-generic-atomic-model/v3',source_parent_sha256=frame['source_sha256'],parent_record_sha256=w.to_dict()['source_parent_record_sha256'],source_child_sha256='c'*64,subgroup_record_sha256=C.digest(sub),subgroup=sub,parent_primitive_basis=I,operations=sub['operations'],physical_dimensions=2,positions=frame['positions'],lattice_rows_angstrom=frame['lattice'],sites=[dict(site=dict(species='Si',occupancy='1',uiso='1/100'))])
        model['model_sha256']=C.digest(model);mb,mr=encoded(model,'models/'+source_id+'.json')
        proof=dict(model_sha256=model['model_sha256'],target_sha256=frame['source_sha256'],native_calls=0,classifier_calls=0,model_calls=0,random_draws=0);pb,pr=encoded(proof,'proofs/'+source_id+'.json')
        alias=dict(global_row_id=i,alias='source-'+str(i),original_row_sha256='d'*64)
        rows.append(dict(candidate_id=source_id,model_sha256=model['model_sha256'],declared_space_group=1,physical_dimensions=2,original_aliases=[alias],files={'model.json':mr,'proof.json':pr},source_owner=owner))
        models[source_id]=R.ModelInput(mb,mr,pb,pr);dispositions.append(dict(alias,status='eligible',candidate_id=source_id))
    dispositions.append(dict(global_row_id=2,status='outside_axis_repeat_scope',alias='excluded'))
    index=dict(schema='radar-retained-atomic-source-index/v1',complete=True,training_admitted=False,native_qualified=False,candidates=2,aliases=2,outside=1,fields=rows,dispositions=dispositions)
    ib,ir=encoded(index,'index.json')
    return args,w,dict(index_bytes=ib,index_reference=ir,parent_frame_bytes=args['parent_frame_bytes'],parent_frame_reference=args['parent_frame_reference'],models=models,source_metric=w)


def mutate_index(kw,fn):
    kw=dict(kw);d=json.loads(kw['index_bytes']);fn(d);kw['index_bytes'],kw['index_reference']=encoded(d,'index.json');return kw


def test_retained_source_keeps_models_aliases_exclusions_and_no_fine_claim():
    args,w,kw=data();source,_,_,_=R.materialize(**kw)
    assert source['scope']=='bounded_predeclared_retained_models'
    assert len(source['candidates'])==2 and len(source['source_provenance']['dispositions'])==3
    assert source['source_provenance']['outside']==1
    assert all(x['metadata']['mode_identity']['keys']==[]and x['metadata']['mode_identity']['status']=='not_admitted'for x in source['candidates'])
    assert all(x['source_physical_dimensions']==2 and x['fine_modes_admitted']is False for x in source['source_provenance']['records'])
    actions=A.compile_retained_actions(**kw);assert len(actions.actions)==2 and not actions.unresolved
    field_args={k:v for k,v in args.items()if k.startswith(('parent_fields','probe'))}
    features=F.compile_retained_features(**kw,**field_args);features.check()
    assert len(features.actions)==2 and features.parent_features.shape==(1411,)
    assert features.metadata['retained_source_provenance']['outside']==1
    assert all(r['mode_identity']['status']=='not_admitted'for r in features.metadata['fine_mode_identities'])


@pytest.mark.parametrize('fn',[lambda d:d['fields'].pop(),lambda d:d['fields'][0]['original_aliases'].clear(),lambda d:d['dispositions'][0].update(candidate_id='f'*64),lambda d:d.update(complete=False),lambda d:d.update(aliases=3),lambda d:d.update(outside=True)])
def test_source_roster_change_rejected(fn):
    _,_,kw=data()
    with pytest.raises(ValueError):R.materialize(**mutate_index(kw,fn))


def test_source_bytes_and_model_identity_rejected():
    _,_,kw=data();key=next(iter(kw['models']));bad=dict(kw);bad['models']=dict(kw['models']);bad['models'][key]=replace(bad['models'][key],model_bytes=bad['models'][key].model_bytes+b' ')
    with pytest.raises(ValueError,match='bytes'):R.materialize(**bad)


def test_empty_mode_status_cannot_be_changed_to_zero_or_namespaced():
    _,_,kw=data();doc,_,frame,pref=R.materialize(**kw)
    doc['candidates'][0]['metadata']['mode_identity']['status']='namespaced'
    doc['candidates'][0]['identity']=C.digest(doc['candidates'][0]['metadata'])
    with pytest.raises(ValueError,match='never zero'):A._compile_validated_source(doc,kw['index_reference'],frame,pref)


def test_parent_fields_require_literal_qualified_model_view():
    args,w,kw=data();item=next(iter(kw['models'].values()));model=json.loads(item.model_bytes);frame=json.loads(args['parent_frame_bytes']);frame['original_model']=item.model_reference;frame['sites']=model['sites'];fb,fr=encoded(frame,'bound-frame.json');source=w._source;sr=w.to_dict()['references']['source'];mapping=dict(schema=H.MAP_SCHEMA,source=sr,frame=fr,basis_columns=[['1','0','0'],['0','1','0'],['0','0','1']],origin=['0']*3,lattice_producer=dict(name=H.PRODUCER,function_sha256=H.PRODUCER_SHA256));mb,mr=encoded(mapping,'map.json');metric=H.create(source,sr,fb,fr,mb,mr)
    fields,proof=R.parent_fields(model_bytes=item.model_bytes,model_reference=item.model_reference,frame_bytes=fb,frame_reference=fr,source_metric=metric)
    assert fields['fields']==dict(species=['Si'],occupancy=['1'],uiso=['1/100'])and proof['coordinates_recomputed']is False
    frame['sites']=[];bb,br=encoded(frame,'bad.json')
    with pytest.raises(ValueError):R.parent_fields(model_bytes=item.model_bytes,model_reference=item.model_reference,frame_bytes=bb,frame_reference=br,source_metric=metric)


def serialized_parent(value=0.01,occupancy='1'):
    """Twelve literal site records, with threefold-related field copies."""
    from test_coarse_candidate_action_contract import fixture
    args,w,_=synthetic();frame=json.loads(args['parent_frame_bytes']);points=[];sites=[]
    for i,species in enumerate(('Na','Ni','O','O')):
        seed=(Fraction(i+1,11),Fraction(0),Fraction(i+1,13))
        for rotation,translation in zip(frame['rotations'],frame['translations']):
            point=C.mod(tuple(a+b for a,b in zip(C.mv(C.mat(rotation),seed),C.vec(translation))))
            points.append([str(x)for x in point])
            sites.append(dict(site=dict(species=species,occupancy=occupancy,uiso=value)))
    assert len(points)==12
    _,_,kw=data();model=json.loads(next(iter(kw['models'].values())).model_bytes)
    model.update(positions=points,sites=sites,lattice_rows_angstrom=frame['lattice'],source_parent_sha256=frame['source_sha256'])
    model.pop('model_sha256');model['model_sha256']=C.digest(model)
    raw,mref=encoded(model,'models/reference.json');frame.update(positions=points,sites=sites,original_model=mref)
    doc,fb,fr=fixture([dict(number=1,basis_rows=I,origin=[0,0,0],operations=[op()])],frame)
    cb,cr=encoded(doc,'catalogue.json');sr=w.to_dict()['references']['source']
    mapping=dict(schema=H.MAP_SCHEMA,source=sr,frame=fr,basis_columns=[['1','0','0'],['0','1','0'],['0','0','1']],origin=['0']*3,lattice_producer=dict(name=H.PRODUCER,function_sha256=H.PRODUCER_SHA256))
    mb,mr=encoded(mapping,'map.json');metric=H.create(w._source,sr,fb,fr,mb,mr)
    source=dict(parent_frame=fr,kind='PXC',scattering='nuclear_xray');sb,sref=encoded(source,'probe-source.json')
    probe=dict(schema=F.PROBE_SCHEMA,parent_frame=fr,source_context=sref,histogram_type='PXC',type_path=['kind'],parent_path=['parent_frame'],scattering_convention='nuclear_xray',scattering_path=['scattering'])
    qb,qr=encoded(probe,'probe.json')
    bound=dict(model_bytes=raw,model_reference=mref,frame_bytes=fb,frame_reference=fr,source_metric=metric)
    consumer=dict(catalogue_bytes=cb,catalogue_reference=cr,parent_frame_bytes=fb,parent_frame_reference=fr,probe_bytes=qb,probe_reference=qr,probe_source_bytes=sb,probe_source_reference=sref,source_metric=metric)
    return bound,consumer


def test_serialized_float_parent_fields_reach_public_numeric_consumer():
    bound,args=serialized_parent(occupancy=0.1);raw=bound['model_bytes'];frame=bound['frame_bytes']
    fields,proof=R.parent_fields(**bound);token=str(Fraction.from_float(0.01))
    assert fields['fields']['uiso']==[token]*12
    assert fields['fields']['occupancy']==[str(Fraction.from_float(0.1))]*12
    assert proof['floating_scalars']==24 and proof['physical_exactness_claim']is False
    assert proof['model']==bound['model_reference']and proof['model_identity']==json.loads(raw)['model_sha256']
    fb,fr=encoded(fields,'fields.json');result=F.compile_features(**args,parent_fields_bytes=fb,parent_fields_reference=fr)
    result.check();assert result.parent_features.shape==(1411,)and len(result.actions)==1
    assert bound['model_bytes']==raw and bound['frame_bytes']==frame
    assert all(s['site']['uiso']==0.01 for s in json.loads(raw)['sites'])


@pytest.mark.parametrize('value',[1,'1','1/100'])
def test_exact_field_tokens_remain_unchanged(value):
    bound,_=serialized_parent(value);fields,proof=R.parent_fields(**bound)
    assert fields['fields']['uiso']==[value]*12 and proof['floating_scalars']==0


@pytest.mark.parametrize('value',[True,False,'0.01','1e-2',None])
def test_invalid_field_values_rejected_through_bound_projection(value):
    bound,_=serialized_parent(value)
    with pytest.raises(ValueError):R.parent_fields(**bound)


@pytest.mark.parametrize('value',[float('nan'),float('inf'),-float('inf')])
def test_nonfinite_stored_scalars_rejected(value):
    with pytest.raises(ValueError,match='Finite'):R._field_scalar(value)


def test_probe_uses_literal_pxc_nuclear_published_source():
    args,_,_=data();phase=dict(kind='nuclear',modulated=False);pb,pr=encoded(phase,'import/warm/native-phase.json');result=dict(scientific_success=True,rows=[dict(scan='warm',source=dict(source_sha256=json.loads(args['parent_frame_bytes'])['source_sha256']),comparison=dict(source_fields_preserved=True),instrument=[{'Type':['PXC','PXC',False]}],HAP={'LeBail':False})],files={'warm/native-phase.json':dict(pr,path='native-phase.json')});rb,rr=encoded(result,'import/result.json')
    out=R.xray_probe(result_bytes=rb,result_reference=rr,phase_bytes=pb,phase_reference=pr,frame_bytes=args['parent_frame_bytes'],frame_reference=args['parent_frame_reference'],scan='warm')
    assert out['histogram_type']=='PXC'and out['scattering_convention']=='nuclear_xray'
    result['rows'][0]['instrument'][0]['Type'][1]='PNT';rb,rr=encoded(result,'import/result.json')
    with pytest.raises(ValueError):R.xray_probe(result_bytes=rb,result_reference=rr,phase_bytes=pb,phase_reference=pr,frame_bytes=args['parent_frame_bytes'],frame_reference=args['parent_frame_reference'],scan='warm')
