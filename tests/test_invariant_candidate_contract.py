import hashlib,json
from pathlib import Path
from types import MappingProxyType
import pytest
from benchmarks.structural_campaign import parent_candidate_contract as C
from benchmarks.structural_campaign import parent_metric_boundary as B
from benchmarks.structural_campaign import invariant_displacement_contract as A
from benchmarks.structural_campaign import invariant_metric_contract as M
from benchmarks.structural_campaign import invariant_candidate_contract as Q
from test_invariant_displacement_contract import fixture


def put(root,path,value):
    f=root/path;f.parent.mkdir(parents=True,exist_ok=True)
    b=(json.dumps(C.plain(value),sort_keys=True,indent=2)+'\n').encode();f.write_bytes(b)
    return dict(path=path,bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def owner(root,prefix,model,schema):
    modelref=put(root,prefix+'/attempt/spaces/model.json',model)
    pref=put(root,prefix+'/plan.json',{})
    iref=put(root,prefix+'/attempt/intent.json',dict(task_id=prefix,token=prefix,spec_sha256='a'*64))
    rref=put(root,prefix+'/attempt/spaces/result.json',dict(schema=schema,scientific_success=True,
        plan_sha256=pref['sha256'],native_calls=0,classifier_calls=0,new_training_rows=0,
        outputs={'model.json':dict(modelref,path='model.json')}))
    cref=put(root,prefix+'/attempt/completion.json',dict(task_id=prefix,token=prefix,spec_sha256='a'*64,
        exit_code=0,execution_status='succeeded',scientific_success=True,interrupted=False,lingering_processes=[],
        scientific_result=dict(rref,path='spaces/result.json')))
    return dict(plan=pref,intent=iref,completion=cref,result=rref),modelref
def setup(root,*,fixed=False):
    frame,_,fields,_=fixture(fixed=fixed);pf=put(root,'frame.json',frame)
    chart=dict(source_parent_sha256=frame['source_sha256'],parent_primitive_basis=C.plain(C.E),
        subgroup=dict(number=1,basis_rows=C.plain(C.E),origin=[0,0,0],operations=[dict(rotation=C.plain(C.E),translation=[0,0,0])]))
    h=B.derive(frame,chart,parent_frame_sha256=pf['sha256']);hf=put(root,'hypothesis.json',dict(rows=[dict(hypothesis=h)]));ff=put(root,'fields.json',fields)
    atomic=A.compile_space(frame,h,fields,authenticated_refs=dict(parent_frame=pf,hypothesis=hf,site_fields=ff))
    metric=M.compile_metric(frame,h,authenticated_refs=dict(parent_frame=pf,hypothesis=hf))
    ao,ar=owner(root,'atomic',atomic,Q.ATOMIC_RESULT);mo,mr=owner(root,'metric',metric,Q.METRIC_RESULT)
    ops=B._checked(h)
    tr=put(root,'types.json',dict(schema='radar-four-operation-hypothesis-types/v1',success=True,
        observed_labels_used=False,atomic_positions_passed=False,spglib_version='2.8.0',
        rows=[dict(hypothesis_identity=h['identity'],operation_sha256=h['operations_sha256'],parent_frame=pf,
            arguments=dict(rotations=[[[int(x)for x in row]for row in r]for r,t in ops],translations=[[float(x)for x in t]for r,t in ops],lattice=frame['lattice'],symprec=1e-7),type=dict(number=2))]))
    return dict(parent_frame=pf,atomic_owner=ao,atomic_model=ar,metric_owner=mo,metric_model=mr,group_type=tr)
def query(root,kwargs):return Q.compile_invariant_query(root,**kwargs)


def test_genuine_owner_bound_query_has_real_mixed_coordinate_spaces(tmp_path):
    kw=setup(tmp_path);q=query(tmp_path,kw)
    assert q.coarse_group==(2,1,1)and q.metadata['dimensions']==dict(atomic=3,atomic_parent=1,atomic_child_only=2,metric=6,metric_parent=3,metric_child_only=3)
    assert q.metadata['fine_chart_truth']=='unknown'and not q.metadata['numeric_features_admitted']
    assert 'mode_identity'not in q.metadata and 'irrep'not in q.metadata


def test_zero_atomic_query_still_retains_cell_metric(tmp_path):
    q=query(tmp_path,setup(tmp_path,fixed=True))
    assert q.metadata['dimensions']['atomic']==0 and q.metadata['dimensions']['metric']==6


def test_incomplete_or_failed_owner_refused(tmp_path):
    kw=setup(tmp_path);bad=dict(kw['atomic_owner']);bad.pop('intent');kw['atomic_owner']=bad
    with pytest.raises(ValueError,match='owner4'):query(tmp_path,kw)
    kw=setup(tmp_path);c=Q.read(tmp_path,kw['atomic_owner']['completion']);c['exit_code']=1
    kw['atomic_owner']['completion']=put(tmp_path,c['task_id']+'/attempt/completion.json',c)
    with pytest.raises(ValueError,match='closed successfully'):query(tmp_path,kw)


def test_unowned_artifact_even_with_identical_bytes_is_refused(tmp_path):
    kw=setup(tmp_path);value=Q.read(tmp_path,kw['atomic_model']);kw['atomic_model']=put(tmp_path,'elsewhere.json',value)
    with pytest.raises(ValueError,match='closed-owner output'):query(tmp_path,kw)


def test_source_hash_mutation_refused(tmp_path):
    kw=setup(tmp_path);(tmp_path/kw['atomic_model']['path']).write_text('{}')
    with pytest.raises(ValueError,match='hash/size'):query(tmp_path,kw)


def test_actual_type_arguments_must_match_exact_operations(tmp_path):
    kw=setup(tmp_path);v=Q.read(tmp_path,kw['group_type']);v['rows'][0]['arguments']['translations'][0][0]=.125
    kw['group_type']=put(tmp_path,'other-types.json',v)
    with pytest.raises(ValueError,match='API arguments'):query(tmp_path,kw)


def test_wrong_atomic_units_rejected_even_when_owner_is_consistent(tmp_path):
    kw=setup(tmp_path);v=Q.read(tmp_path,kw['atomic_model']);v['coordinate_units']='dimensionless';v.pop('identity');v['identity']=C.digest(v)
    kw['atomic_owner'],kw['atomic_model']=owner(tmp_path,'wrong-units',v,Q.ATOMIC_RESULT)
    with pytest.raises(ValueError,match='convention'):query(tmp_path,kw)


def test_claimed_dimension_cannot_hide_missing_columns(tmp_path):
    kw=setup(tmp_path);v=Q.read(tmp_path,kw['metric_model']);v['exact_combined_basis'][0]=[0]*6;v.pop('identity');v['identity']=C.digest(v)
    kw['metric_owner'],kw['metric_model']=owner(tmp_path,'bad-rank',v,Q.METRIC_RESULT)
    with pytest.raises(ValueError,match='independent columns'):query(tmp_path,kw)


def test_duplicate_artifacts_do_not_change_static_prior_or_old_inventory(tmp_path):
    kw=setup(tmp_path);q=query(tmp_path,kw);value=Q.read(tmp_path,kw['atomic_model']);kw2=dict(kw)
    kw2['atomic_owner'],kw2['atomic_model']=owner(tmp_path,'another-owner',value,Q.ATOMIC_RESULT);q2=query(tmp_path,kw2)
    assert q.identity!=q2.identity and q.static_descriptor_identity==q2.static_descriptor_identity
    pid=kw['parent_frame']['sha256'];old=C.Candidate('e'*64,C.freeze({}),C.freeze({}),(47,9,1),'d'*64)
    original=C.Inventory(pid,(old,),MappingProxyType({(47,9,1):(0,)}),C.freeze({'original_source':{'fold':0}}))
    new=Q.extend_inventory_queries(original,[q,q2,q]);layout=new.loss_layout()
    assert len(new.candidates)==3 and len(layout['candidate_keys'])==2
    assert sorted(map(len,layout['artifact_aliases']))==[1,2]
    assert original.candidates==(old,)and original.groups=={(47,9,1):(0,)}
    assert new.provenance is original.provenance
    assert new.weak_set([(2,1,1)]).all_covered and not original.weak_set([(2,1,1)]).any_covered
    permuted=Q.extend_inventory_queries(original,[q2,q]);assert permuted.loss_layout()==layout


def test_cross_parent_or_claimed_trained_query_refused(tmp_path):
    kw=setup(tmp_path);q=query(tmp_path,kw);base=C.Inventory('f'*64,(),MappingProxyType({}),C.freeze({}))
    with pytest.raises(ValueError,match='same-parent'):Q.extend_inventory_queries(base,[q])


def test_source_positions_cannot_be_replaced_by_current_geometry(tmp_path):
    kw=setup(tmp_path);v=Q.read(tmp_path,kw['atomic_model'])
    v['source_positions'][0][0]='1/8';v.pop('identity');v['identity']=C.digest(v)
    kw['atomic_owner'],kw['atomic_model']=owner(tmp_path,'changed-source',v,Q.ATOMIC_RESULT)
    with pytest.raises((ValueError,KeyError)):query(tmp_path,kw)


def test_primitive_label_cannot_be_changed_after_compilation(tmp_path):
    kw=setup(tmp_path);q=query(tmp_path,kw);bad=C.Candidate(q.identity,q.metadata,q.index_certificate,(2,2,1),q.static_descriptor_identity)
    base=C.Inventory(kw['parent_frame']['sha256'],(),MappingProxyType({}),C.freeze({}))
    with pytest.raises(ValueError,match='certificate differs'):Q.extend_inventory_queries(base,[bad])


def test_normalized_atomic_basis_cannot_rotate_out_of_invariant_space(tmp_path):
    kw=setup(tmp_path);v=Q.read(tmp_path,kw['atomic_model'])
    for k in range(3):v['normalized_basis'][3+k][0]=v['normalized_basis'][k][0]
    v.pop('identity');v['identity']=C.digest(v)
    kw['atomic_owner'],kw['atomic_model']=owner(tmp_path,'wrong-normalized-atoms',v,Q.ATOMIC_RESULT)
    with pytest.raises(ValueError,match='Normalized atomic'):query(tmp_path,kw)


def test_normalized_metric_parent_prefix_cannot_be_child_only(tmp_path):
    kw=setup(tmp_path);v=Q.read(tmp_path,kw['metric_model'])
    for row in v['normalized_basis']:row[0],row[3]=row[3],row[0]
    v.pop('identity');v['identity']=C.digest(v)
    kw['metric_owner'],kw['metric_model']=owner(tmp_path,'wrong-normalized-metric',v,Q.METRIC_RESULT)
    with pytest.raises(ValueError,match='Normalized metric'):query(tmp_path,kw)


@pytest.mark.parametrize('field,value',[('source_species',['Si','Si']),('source_occupancy',['1/2','1/2']),('source_uiso',['1/50','1/50'])])
def test_atomic_fields_must_match_original_source_not_only_permute(tmp_path,field,value):
    kw=setup(tmp_path);v=Q.read(tmp_path,kw['atomic_model']);v[field]=value;v.pop('identity');v['identity']=C.digest(v)
    kw['atomic_owner'],kw['atomic_model']=owner(tmp_path,'changed-fields',v,Q.ATOMIC_RESULT)
    with pytest.raises(ValueError,match='authenticated source frame'):query(tmp_path,kw)
