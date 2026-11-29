from copy import deepcopy
from fractions import Fraction as F
import pytest
from benchmarks.structural_campaign import parent_candidate_contract as C

I=[[1,0,0],[0,1,0],[0,0,1]]
def op(r=I,t=(0,0,0)):return dict(rotation=r,translation=list(t))
def fixture():
    pid='a'*64;parent=dict(source_sha256='b'*64,rotations=[I],translations=[[0,0,0]])
    chart=dict(parent_primitive_basis=I,parent_record_sha256='c'*64,source_child_sha256='d'*64,source_parent_sha256='b'*64,subgroup_record_sha256='e'*64,subgroup=dict(schema='source',number=1,symbol='P1',basis_rows=[[2,0,0],[0,1,0],[0,0,1]],origin=[0,0,0],operations=[op()],group_index=999))
    ref=lambda name,h:dict(path=name,bytes=1,sha256=h*64)
    model='f'*64;s=dict(parent_id=pid,ordinal=1,model_sha256=model,fold=0,candidate_identity=dict(model=ref('model.json','1'),model_sha256=model,parent_frame=ref('frame.json','a'),chart=chart,energies=ref('energy.npz','2'),mode_record=ref('record.json','3')),mode_dictionary=dict(local_ids=['local'],keys=[[pid,'local']],original_known=[True],units='occupancy_weighted_reference_Cartesian_angstrom_squared'))
    s['source_id']=C.digest([pid,s['ordinal'],model]);return pid,parent,s
def test_index_not_group_index():
    pid,p,s=fixture();i=C.compile_inventory(pid,p,[s]);c=i.candidates[0]
    assert c.coarse_group==(1,2,1) and c.index_certificate['index']==(2,1)
def test_centering_changes_primitive_index():
    pid,p,s=fixture();s['candidate_identity']['chart']['subgroup']['operations']+=[op(t=('1/2',0,0))]
    c=C.compile_inventory(pid,p,[s]).candidates[0];assert c.coarse_group==(1,1,1)
def test_kdp_centering_determinant_two_still_index_one():
    p=dict(source_sha256='b'*64,rotations=[I,I],translations=[[0,0,0],['1/2','1/2','1/2']]);_,_,s=fixture();h=s['candidate_identity']['chart'];h['parent_primitive_basis']=[['-1/2','1/2','1/2'],['1/2','-1/2','1/2'],['1/2','1/2','-1/2']];h['subgroup']['basis_rows']=[[1,1,0],[1,-1,0],[0,0,-1]];h['subgroup']['operations']=[op(t=t)for t in [(0,0,0),(0,'1/2','1/2'),('1/2',0,'1/2'),('1/2','1/2',0)]]
    cert=C.certify_primitive_index(h,p,parent_frame_sha256='a'*64);assert cert['status']=='certified'and cert['index']==(1,1)
def test_parent_frame_mismatch_unresolved():
    pid,p,s=fixture();p['source_sha256']='0'*64;i=C.compile_inventory(pid,p,[s]);assert i.candidates[0].coarse_group is None and not i.weak_set([(1,2,1)]).any_covered
def test_actual_parent_content_is_bound_separately_from_claimed_file_hash():
    pid,p,s=fixture();a=C.certify_primitive_index(s['candidate_identity']['chart'],p,parent_frame_sha256=pid);p['note']='different parsed frame';b=C.certify_primitive_index(s['candidate_identity']['chart'],p,parent_frame_sha256=pid)
    assert a['parent_frame_content_digest']!=b['parent_frame_content_digest']and a['identity']!=b['identity']
def test_space_group_authority_remains_declared():
    pid,p,s=fixture();c=C.compile_inventory(pid,p,[s]).candidates[0]
    assert not c.index_certificate['space_group_classified']and c.metadata['SG_authority']=='declared_source_subgroup'
def test_noncontained_centering_unresolved():
    pid,p,s=fixture();s['candidate_identity']['chart']['subgroup']['operations']+=[op(t=(0,'1/2',0))]
    assert C.compile_inventory(pid,p,[s]).candidates[0].index_certificate['status']=='unresolved'
def test_incomplete_operation_fibre_unresolved():
    pid,p,s=fixture();s['candidate_identity']['chart']['subgroup']['operations']+=[op(t=('1/3',0,0))]
    assert C.compile_inventory(pid,p,[s]).candidates[0].coarse_group is None
def test_exact_duplicate_and_permutation_invariance():
    pid,p,s=fixture();t=deepcopy(s);t['ordinal']=2;t['source_id']=C.digest([pid,2,t['model_sha256']])
    a=C.compile_inventory(pid,p,[s,t,s]);b=C.compile_inventory(pid,p,[t,s]);assert len(a.candidates)==1 and a.candidates==b.candidates and a.groups==b.groups and len(a.provenance)==2
def test_same_sg_index_different_origin_stays_distinct():
    pid,p,s=fixture();t=deepcopy(s);t['ordinal']=2;t['source_id']=C.digest([pid,2,t['model_sha256']]);t['candidate_identity']['chart']['subgroup']['origin']=['1/2',0,0]
    i=C.compile_inventory(pid,p,[s,t]);assert len(i.candidates)==2 and len(i.groups[(1,2,1)])==2
def test_dynamic_fields_cannot_change_static_identity():
    pid,p,s=fixture();t=deepcopy(s);t['candidate_identity']['energies']['sha256']='4'*64;t['candidate_identity']['mode_record']['sha256']='5'*64;t['mode_dictionary']['original_known']=[False];t['fold']=1
    a=C.compile_inventory(pid,p,[s]);b=C.compile_inventory(pid,p,[t]);assert a.candidates==b.candidates
    assert a.feature_encoding=='not_implemented_or_qualified' and not hasattr(a,'numeric_features')
def test_dynamic_chart_field_rejected():
    pid,p,s=fixture();s['candidate_identity']['chart']['current_xyz']=[1,2,3]
    with pytest.raises(ValueError):C.compile_inventory(pid,p,[s])
def test_extra_operation_fields_cannot_become_features():
    pid,p,s=fixture();s['candidate_identity']['chart']['subgroup']['operations'][0]['energy']=1
    assert C.compile_inventory(pid,p,[s]).candidates[0].coarse_group is None
def test_chart_digest_requires_real_sha256():
    pid,p,s=fixture();s['candidate_identity']['chart']['parent_record_sha256']='not-a-hash'
    with pytest.raises(ValueError):C.compile_inventory(pid,p,[s])
def test_test_source_rejected():
    pid,p,s=fixture();s['fold']=2
    with pytest.raises(ValueError):C.compile_inventory(pid,p,[s])
def test_coverage_reports_missing_any_and_all():
    pid,p,s=fixture();i=C.compile_inventory(pid,p,[s]);a=i.weak_set([(1,2,1),(15,2,1)]);b=i.weak_set([(15,2,1)])
    assert a.any_covered and not a.all_covered and a.missing==((15,2,1),)
    assert not b.any_covered and not b.all_covered
def test_audit_rows_never_drops_partial_labels():
    pid,p,s=fixture();i=C.compile_inventory(pid,p,[s]);row=dict(parent_id=pid,source_id=s['source_id'],raw_row_index=0,original_fold=0,effective_fold=0,raw_joint_targets=[[1,2,1]],alias_union_joint_targets=[[1,2,1],[15,2,1]])
    a=C.audit_rows(i,[row]);assert a['counts']['rows']==1 and a['counts']['partial_coverage']==1 and a['missing_groups'][0]['group']==(15,2,1)
def test_immutable_metadata():
    pid,p,s=fixture();i=C.compile_inventory(pid,p,[s])
    with pytest.raises(TypeError):i.candidates[0].metadata['chart']['subgroup']['number']=2
def definitions(pid):
    d=dict(parent_frame_sha256=pid,sector_identity=dict(registry_frame_sha256='7'*64,kind='source_sector'),normalization=dict(frame_sha256=pid,registry_frame_sha256='7'*64,parent_primitive_basis=I,units='occupancy_weighted_reference_Cartesian_angstrom_squared'))
    return {'local':dict(key=[pid,'local'],definition=d,definition_sha256=C.digest(d))}
def test_static_tokens_do_not_gain_weight_from_distinct_source_artifacts():
    pid,p,s=fixture();t=deepcopy(s);t['ordinal']=2;t['model_sha256']='8'*64;t['candidate_identity']['model_sha256']='8'*64;t['candidate_identity']['model']['sha256']='9'*64;t['source_id']=C.digest([pid,2,t['model_sha256']])
    i=C.compile_inventory(pid,p,[s,t],mode_definitions=definitions(pid));assert len(i.candidates)==2 and len({c.static_descriptor_identity for c in i.candidates})==1
    assert len(i.loss_layout()['candidate_keys'])==1 and len(i.loss_layout()['artifact_aliases'][0])==2
def test_static_tokens_preserve_distinct_origins():
    pid,p,s=fixture();t=deepcopy(s);t['ordinal']=2;t['source_id']=C.digest([pid,2,t['model_sha256']]);t['candidate_identity']['chart']['subgroup']['origin']=['1/2',0,0]
    i=C.compile_inventory(pid,p,[s,t],mode_definitions=definitions(pid));assert len({c.static_descriptor_identity for c in i.candidates})==2
def test_loss_layout_refuses_unresolved_static_definitions():
    pid,p,s=fixture();i=C.compile_inventory(pid,p,[s])
    with pytest.raises(ValueError):i.loss_layout()
def test_static_tokens_bind_complete_mode_normalization():
    pid,p,s=fixture();a=definitions(pid);b=deepcopy(a);b['local']['definition']['normalization']['extra']='different';b['local']['definition_sha256']=C.digest(b['local']['definition'])
    x=C.compile_inventory(pid,p,[s],mode_definitions=a);y=C.compile_inventory(pid,p,[s],mode_definitions=b);assert x.candidates[0].static_descriptor_identity!=y.candidates[0].static_descriptor_identity
def test_query_has_no_fabricated_source_or_fold():
    pid,p,s=fixture();q=C.compile_query(pid,p,s['candidate_identity'],s['mode_dictionary'])
    assert q.coarse_group==(1,2,1) and 'source_id'not in q.metadata and 'fold'not in q.metadata
def test_declared_index_cannot_override_certificate():
    pid,p,s=fixture();s['candidate_identity']['chart']['subgroup']['primitive_translation_index']=7
    with pytest.raises(ValueError):C.compile_inventory(pid,p,[s])
@pytest.mark.parametrize('bad',[True,1.,'1e1000000000','1.0','1/0'])
def test_bounded_rational_parser(bad):
    with pytest.raises((ValueError,ZeroDivisionError)):C.q(bad)
def test_exact_rational_parser():assert C.q('-2/4')==F(-1,2)
def test_cu15_index2_is_representable_without_output_vocabulary():
    pid,p,s=fixture();r2=[[-1,0,0],[0,1,0],[0,0,-1]];ri=[[-1,0,0],[0,-1,0],[0,0,-1]];rm=[[1,0,0],[0,-1,0],[0,0,1]]
    rotations=[I,r2,ri,rm];p['rotations']=[r for r in rotations for _ in (0,1)];p['translations']=[t for _ in rotations for t in [(0,0,0),('1/2','1/2',0)]]
    h=s['candidate_identity']['chart'];h['parent_primitive_basis']=[['1/2','-1/2',0],['1/2','1/2',0],[0,0,1]];h['subgroup']['basis_rows']=[[1,0,0],[0,1,0],[0,0,2]];h['subgroup']['number']=15
    h['subgroup']['operations']=[op(r,t)for r,u in zip(rotations,[(0,0,0),(0,0,'1/2'),(0,0,0),(0,0,'1/2')])for t in [u,[F(u[j])+F(v)for j,v in enumerate(('1/2','1/2',0))]]]
    assert C.compile_inventory(pid,p,[s]).weak_set([(15,2,1)]).all_covered
