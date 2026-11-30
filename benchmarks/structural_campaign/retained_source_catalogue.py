"""Bounded owned-model catalogue projection, distinct from sampled training data.

Callers authenticate the index/model/proof references through closed owners.
This module checks bytes and algebraic ancestry; it never assigns mode IDs,
training folds or observed truth. Fine coordinates remain explicitly unadmitted.
"""
from dataclasses import dataclass
from pathlib import PurePosixPath
from collections.abc import Mapping
from fractions import Fraction
import hashlib,json,math
from . import parent_candidate_contract as C
from .source_hex_metric import SourceHexMetric

SCHEMA='radar-retained-source-action-catalogue/v1'
INDEX_SCHEMAS=('radar-retained-atomic-source-index/v1','radar-nanio2-all293-warm-rebased-fields/v1')
MAX_RECORDS=4096
MAX_SOURCE_ROWS=100000

@dataclass(frozen=True)
class ModelInput:
    model_bytes:bytes
    model_reference:dict
    proof_bytes:bytes
    proof_reference:dict

def _read(raw,reference,limit):
    ref=C._ref(reference)
    if type(raw)is not bytes or not 0<len(raw)<=limit or len(raw)!=ref['bytes']or hashlib.sha256(raw).hexdigest()!=ref['sha256']:
        raise ValueError('Exact bounded source bytes required')
    def pairs(items):
        out={}
        for k,v in items:
            if k in out:raise ValueError('Duplicate source JSON key')
            out[k]=v
        return out
    def invalid(_):raise ValueError('Nonfinite source JSON')
    value=json.loads(raw,object_pairs_hook=pairs,parse_constant=invalid)
    if type(value)is not dict:raise ValueError('Source JSON object required')
    return value,ref

def _model(value):
    if value.get('schema')!='radar-generic-atomic-model/v3':raise ValueError('Typed retained atomic model required')
    copy=dict(value);identity=copy.pop('model_sha256',None)
    if C.digest(copy)!=C._sha(identity):raise ValueError('Retained model semantic hash differs')
    return identity

def materialize(*,index_bytes,index_reference,parent_frame_bytes,parent_frame_reference,models,source_metric):
    index,iref=_read(index_bytes,index_reference,16*1024**2)
    frame,pref=_read(parent_frame_bytes,parent_frame_reference,2*1024**2)
    if type(source_metric)is not SourceHexMetric:raise ValueError('Typed certified source metric required')
    source_metric.for_frame(frame,pref)
    parent_record=source_metric.to_dict()['source_parent_record_sha256']
    if (index.get('schema')not in INDEX_SCHEMAS or index.get('complete')is not True
        or index.get('training_admitted')is not False or index.get('native_qualified')is not False):
        raise ValueError('Complete unadmitted retained-source index required')
    if index.get('target_cif',{}).get('sha256') not in (None,frame['source_sha256']):
        raise ValueError('Index belongs to another source parent')
    rows=index['fields'];dispositions=index['dispositions']
    if (not isinstance(rows,list)or not 1<=len(rows)<=MAX_RECORDS or type(index['candidates'])is not int
        or index['candidates']!=len(rows)or not isinstance(models,Mapping)
        or not isinstance(dispositions,list)or not 1<=len(dispositions)<=MAX_SOURCE_ROWS):
        raise ValueError('Bounded complete retained roster required')
    ids=[C._sha(r['candidate_id'])for r in rows]
    if len(set(ids))!=len(ids)or set(models)!=set(ids):raise ValueError('Every retained source model required exactly once')
    source_rows={}
    for d in dispositions:
        n=d['global_row_id']
        if type(n)is not int or n<0 or n in source_rows or d['status']not in('eligible','outside_axis_repeat_scope'):
            raise ValueError('Exact original disposition rows required')
        source_rows[n]=d
    if set(source_rows)!=set(range(len(dispositions))):raise ValueError('Original row identities incomplete')
    candidates=[];provenance=[];seen_aliases=set();groups={};operation_cache={}
    for row in rows:
        if set(row['source_owner'])!={'plan','intent','completion','result'}:
            raise ValueError('Exact source owner references required')
        for ref in row['source_owner'].values():C._ref(ref)
        item=models[row['candidate_id']]
        if type(item)is not ModelInput or item.model_reference!=row['files']['model.json']or item.proof_reference!=row['files']['proof.json']:
            raise ValueError('Model/proof absent from original index')
        model,_=_read(item.model_bytes,item.model_reference,4*1024**2)
        proof,_=_read(item.proof_bytes,item.proof_reference,512*1024)
        identity=_model(model)
        if (identity!=row['model_sha256']or proof.get('model_sha256')!=identity
            or proof.get('target_sha256')!=frame['source_sha256']
            or model['source_parent_sha256']!=frame['source_sha256']or model['parent_record_sha256']!=parent_record
            or model['operations']!=model['subgroup']['operations']
            or C.digest(model['subgroup'])!=model['subgroup_record_sha256']
            or model['source_child_sha256']!=model['subgroup']['source_sha256']):raise ValueError('Retained source/model ancestry differs')
        if any(proof.get(k)!=0 for k in ('native_calls','classifier_calls','model_calls','random_draws')):
            raise ValueError('Retained proof is not source-only')
        dimension=model['physical_dimensions']
        if type(dimension)is not int or not 0<=dimension<=65536 or row['physical_dimensions']!=dimension:
            raise ValueError('Literal source dimension metadata differs')
        if type(row['declared_space_group'])is not int or row['declared_space_group']!=model['subgroup']['number']:
            raise ValueError('Original declared group differs')
        aliases=row['original_aliases']
        if not isinstance(aliases,list)or not aliases:raise ValueError('Every original source alias required')
        for alias in aliases:
            n=alias['global_row_id'];original=source_rows.get(n)
            if type(n)is not int or n in seen_aliases or original is None or original['status']!='eligible' or original['candidate_id']!=row['candidate_id']:
                raise ValueError('Original alias membership differs')
            if {k:v for k,v in original.items()if k not in('status','candidate_id')}!=alias:
                raise ValueError('Original alias metadata changed')
            seen_aliases.add(n)
        chart={k:model[k]for k in ('parent_primitive_basis','parent_record_sha256','source_child_sha256','source_parent_sha256','subgroup','subgroup_record_sha256')}
        raw=dict(parent_frame=pref,model=item.model_reference,model_sha256=identity,chart=chart)
        # Empty keys mean not admitted, not that this model has no coordinates.
        mode=dict(local_ids=[],keys=[],original_known=[],units='occupancy_weighted_reference_Cartesian_angstrom_squared')
        md=C.candidate_metadata(pref['sha256'],raw,mode)
        cert=C.plain(C.certify_primitive_index(chart,frame,parent_frame_sha256=pref['sha256'],_operation_cache=operation_cache))
        group=[model['subgroup']['number'],*cert['index']]if cert['status']=='certified'else None
        record=dict(identity=C.digest(md),metadata=md,index_certificate=cert,coarse_group=group,static_descriptor_identity=None)
        candidates.append(record)
        if group is not None:groups.setdefault(tuple(group),[]).append(len(candidates)-1)
        provenance.append(dict(source_id=row['candidate_id'],candidate_identity=record['identity'],model=item.model_reference,
            model_identity=identity,proof=item.proof_reference,source_owner=row['source_owner'],original_aliases=aliases,
            source_physical_dimensions=dimension,fine_modes_admitted=False))
    eligible={n for n,d in source_rows.items()if d['status']=='eligible'}
    if eligible!=seen_aliases or type(index['aliases'])is not int or type(index['outside'])is not int or index['aliases']!=len(eligible)or index['outside']!=len(dispositions)-len(eligible):
        raise ValueError('Original source coverage changed')
    doc=dict(schema=SCHEMA,scope='bounded_predeclared_retained_models',training_admitted=False,parent_id=pref['sha256'],
        candidates=candidates,groups=[dict(key=list(k),candidate_indices=v)for k,v in sorted(groups.items())],
        source_provenance=dict(index=iref,records=provenance,dispositions=dispositions,ownership='caller_closed_owner_required',
            fine_modes='not_admitted; source dimensions are metadata, not zero modes',source_rows=len(dispositions),aliases=len(eligible),outside=len(dispositions)-len(eligible),
            declared_space_groups=len({r['declared_space_group']for r in rows}),declared_sg_index_groups=len(groups),
            unresolved_indices=sum(r['coarse_group']is None for r in candidates),sg_classification='declared_source_only'))
    return doc,iref,frame,pref

def _field_scalar(value):
    """Represent stored binary floats exactly, without asserting physical exactness."""
    from .invariant_displacement_contract import _ratio
    if type(value)is float:
        if not math.isfinite(value):raise ValueError('Finite stored scalar required')
        value=str(Fraction.from_float(value))
    _ratio(value)
    return value


def parent_fields(*,model_bytes,model_reference,frame_bytes,frame_reference,source_metric):
    from . import coarse_action_features as F
    model,mref=_read(model_bytes,model_reference,4*1024**2);_model(model)
    frame,pref=_read(frame_bytes,frame_reference,2*1024**2)
    if type(source_metric)is not SourceHexMetric:raise ValueError('Typed source metric required')
    source_metric.for_frame(frame,pref)
    if (frame.get('original_model')!=mref or frame['source_sha256']!=model['source_parent_sha256']
        or frame['positions']!=model['positions']or frame['lattice']!=model['lattice_rows_angstrom']or frame['sites']!=model['sites']):
        raise ValueError('Literal parent field projection differs')
    fields={k:[]for k in('species','occupancy','uiso')}
    for site in model['sites']:
        fields['species'].append(site['site']['species'])
        for k in ('occupancy','uiso'):fields[k].append(_field_scalar(site['site'][k]))
    record=dict(schema=F.PARENT_SCHEMA,parent_frame=pref,source_parent_sha256=frame['source_sha256'],fields=fields,
        units=dict(positions='parent_fractional',lattice='angstrom',occupancy='fraction',uiso='angstrom_squared'))
    return record,dict(model=mref,model_identity=model['model_sha256'],frame=pref,site_order='literal retained model order',coordinates_recomputed=False,
        scalar_representation='finite stored binary floats to exact fraction strings; int/fraction tokens unchanged',
        floating_scalars=sum(type(s['site'][k])is float for s in model['sites']for k in('occupancy','uiso')),
        physical_exactness_claim=False)

def xray_probe(*,result_bytes,result_reference,phase_bytes,phase_reference,frame_bytes,frame_reference,scan):
    from . import coarse_action_features as F
    result,rref=_read(result_bytes,result_reference,1024**2);phase,phref=_read(phase_bytes,phase_reference,512*1024);frame,pref=_read(frame_bytes,frame_reference,2*1024**2)
    rows=[(i,r)for i,r in enumerate(result['rows'])if r['scan']==scan]
    if len(rows)!=1:raise ValueError('One explicit source scan required')
    i,row=rows[0]
    if (result.get('scientific_success')is not True or row['source']['source_sha256']!=frame['source_sha256']
        or row.get('comparison',{}).get('source_fields_preserved')is not True
        or phase['kind']!='nuclear'or phase['modulated']is not False or row['instrument'][0]['Type'][:2]!=['PXC','PXC']
        or row['HAP']['LeBail']is not False):raise ValueError('Explicit nuclear X-ray source predicate required')
    published=result['files'].get(scan+'/native-phase.json')
    if (not published or any(published[k]!=phref[k]for k in('bytes','sha256'))
        or str(PurePosixPath(rref['path']).parent/scan/published['path'])!=phref['path']):
        raise ValueError('Source phase not published in import result')
    context=dict(parent_frame=pref,histogram_type='PXC',scattering_convention='nuclear_xray',
        import_result=rref,native_phase=phref,source_scan=scan,source_row=i,predicate='nuclear/unmodulated/PXC/non-LeBail')
    return context
