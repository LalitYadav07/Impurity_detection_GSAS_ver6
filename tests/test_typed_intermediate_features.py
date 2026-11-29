from copy import deepcopy
from dataclasses import asdict
import json
import numpy as np
import pytest
from benchmarks.structural_campaign import parent_candidate_contract as C
from benchmarks.structural_campaign import coarse_action_features as F
from benchmarks.structural_campaign import coarse_candidate_action_contract as A
from benchmarks.structural_campaign import typed_gamma_features as G
from benchmarks.structural_campaign import typed_intermediate_features as I
from benchmarks.structural_campaign import affine_coset_action as L
from test_coarse_action_features import inputs
from test_coarse_candidate_action_contract import encoded,op,NEG,fixture,regroup
from test_typed_gamma_features import source as gamma_source


def naming(definition,identity,frame_ref):
    operations,metric,index=G.T.checked_action(definition,identity)
    number=1 if len(operations)==1 else 2
    if len(operations)>1 and not any(r==C.mat(NEG)for r,t in operations):
        number=4 if any(r!=C.E and t[2]!=0 for r,t in operations)else 3
    label=dict(number=number,international_short={1:'P1',2:'P-1',3:'P2',4:'P21'}[number],
        hall_number=number,hall_symbol={1:'P 1',2:'-P 1',3:'P 2',4:'P 2yb'}[number],choice='')
    return dict(schema=G.T.SCHEMA,action_identity=identity,status='identified',group_type=label,reason=None,naming_results=[label,label],naming_tolerances=list(G.T.TOLERANCES),spglib_version=G.T.EXPECTED_SPGLIB,primitive_translation_index=[index.numerator,index.denominator],operations_sha256=C.digest(C.wire(operations)),normalized_operations_sha256=C.digest(C.wire(operations)),naming_metric=C.plain(metric),parent_frame=frame_ref,parent_frame_orientation=1,source_child_frame_orientation=1,source_to_right_handed_fractional_transform=C.plain(C.E),invariant_metric_used_for_naming_only=True,physical_cell_replaced=False,classification_scope='international type of the supplied exact action',source_SG_labels_used=False,atomic_positions_used=False,maximal_observed_symmetry_established=False,experimental_structure_established=False,training_target_admitted=False,model_calls=0,diffraction_calls=0,spglib_type_calls=2)


def inventory(period=4,inversion=False,origin=(0,0,0),suffix='a',basis=None,centered=False,parent=None,primitive=None):
    ops=[op(),op(NEG)]if inversion else[op()]
    if centered:ops += [op(translation=('1/2',0,0))]
    chart=dict(number=2 if inversion else 1,basis_rows=basis or [[period,0,0],[0,1,0],[0,0,1]],origin=list(origin),operations=ops)
    if parent is None:args=inputs(charts=[chart])
    else:
        document,pb,pr=fixture([chart],parent)
        if primitive is not None:
            for row in document['candidates']:
                row['metadata']['chart']['parent_primitive_basis']=primitive
                proof=C.certify_primitive_index(row['metadata']['chart'],parent,parent_frame_sha256=pr['sha256'])
                row['index_certificate']=C.plain(proof);row['coarse_group']=[chart['number'],*proof['index']]
                row['identity']=C.digest(row['metadata'])
            regroup(document)
        cb,cr=encoded(document,'catalogue.json');args=dict(catalogue_bytes=cb,catalogue_reference=cr,parent_frame_bytes=pb,parent_frame_reference=pr)
    raw=A.compile_actions(catalogue_bytes=args['catalogue_bytes'],catalogue_reference=args['catalogue_reference'],parent_frame_bytes=args['parent_frame_bytes'],parent_frame_reference=args['parent_frame_reference']);a=raw.actions[0]
    sb,sr=encoded(C.plain(raw.record()),'actions-'+suffix+'.json');frame=json.loads(args['parent_frame_bytes']);action=L.build_coset_action(frame,a.definition,a.identity);blocks=L.enumerate_intermediate_blocks(action)
    cb,cr=encoded(C.plain(asdict(action)),'coset-'+suffix+'.json');bb,br=encoded(C.plain(asdict(blocks)),'blocks-'+suffix+'.json');pairs=[]
    for j,block in enumerate(blocks.systems):
        value=C.plain(L.lift_intermediate_action(frame,a.definition,action,block));lb,lr=encoded(value,f'lift-{suffix}-{j}.json');nb,nr=encoded(naming(value['definition'],value['action_identity'],args['parent_frame_reference']),f'name-{suffix}-{j}.json');pairs.append(dict(lift_bytes=lb,lift_reference=lr,naming_bytes=nb,naming_reference=nr))
    return dict(parent_frame_bytes=args['parent_frame_bytes'],parent_frame_reference=args['parent_frame_reference'],source_actions_bytes=sb,source_actions_reference=sr,source_action_identity=a.identity,coset_bytes=cb,coset_reference=cr,blocks_bytes=bb,blocks_reference=br,lifts=pairs)


def mutate(source,part,fn,index=0):
    s=deepcopy(source)
    if part in('lift','naming'):
        row=s['lifts'][index];value=json.loads(row[part+'_bytes']);fn(value);row[part+'_bytes'],row[part+'_reference']=encoded(value,part+'-changed.json')
    else:
        value=json.loads(s[part+'_bytes']);fn(value);s[part+'_bytes'],s[part+'_reference']=encoded(value,part+'-changed.json')
    return s


def test_non_gamma_keeps_source_arrays_and_fine_records():
    base=F.compile_features(**inputs());before=C.plain(F._record(base));new=I.augment_features(base,inventories=[inventory()]);new.check()
    assert new.schema==I.SCHEMA and any(a.group[1]>1 for a in new.actions)
    assert all(next(a for a in new.actions if a.key==b.key)is b for b in base.actions)
    assert new.parent_features is base.parent_features and C.plain(F._record(base))==before
    assert all(new.metadata[k]==v for k,v in base.metadata.items())
    assert set(new.metadata)-set(base.metadata)=={'typed_intermediate_provenance'}
    assert all(not a.aliases for a in new.actions if a.key not in{b.key for b in base.actions})


def test_gamma_metadata_is_unchanged():
    args=inputs();base=G.augment_features(F.compile_features(**args),**gamma_source(args));new=I.augment_features(base,inventories=[inventory()])
    assert new.metadata['typed_gamma_provenance']==base.metadata['typed_gamma_provenance']
    assert all(next(a for a in new.actions if a.key==b.key)is b for b in base.actions)


def test_cumulative_and_batch_are_identical():
    base=F.compile_features(**inputs());a=inventory(suffix='a');b=inventory(period=2,inversion=True,suffix='b');first=I.augment_features(base,inventories=[a]);sequential=I.augment_features(first,inventories=[b]);batch=I.augment_features(base,inventories=[b,a])
    assert sequential.identity==batch.identity and len(sequential.metadata['typed_intermediate_provenance'])==2
    assert first.metadata['typed_intermediate_provenance'][0]in sequential.metadata['typed_intermediate_provenance']
    assert len({a.key for a in sequential.actions})==len(sequential.actions)


def test_same_inventory_rejected_with_different_paths():
    base=F.compile_features(**inputs());a=inventory();first=I.augment_features(base,inventories=[a]);changed=inventory(suffix='copy')
    with pytest.raises(ValueError,match='twice'):I.augment_features(first,inventories=[changed])
    with pytest.raises(ValueError,match='twice'):I.augment_features(base,inventories=[a,a])


def test_inventory_identity_ignores_proof_order_and_search_counters():
    a=inventory();b=mutate(a,'blocks',lambda v:(v['systems'].reverse(),v.update(attempted_joins=v['attempted_joins']+1)))
    assert I.admit_inventory(**a)['inventory_identity']==I.admit_inventory(**b)['inventory_identity']


def test_nonzero_source_origin_preserved():
    admitted=I.admit_inventory(**inventory(inversion=True,origin=('1/2',0,0)))
    assert admitted['rows']and any(a['group'][1]>1 for a in admitted['rows'])


def test_skew_source_and_centered_child_primitive_indices():
    skew=I.admit_inventory(**inventory(basis=[[2,1,0],[0,2,0],[0,0,1]]))
    centered=I.admit_inventory(**inventory(centered=True))
    assert max(r['group'][1]for r in skew['rows'])==4
    assert max(r['group'][1]for r in centered['rows'])==2


def test_mismatched_coset_certificate_rejected():
    with pytest.raises(ValueError,match='coset'):I.admit_inventory(**mutate(inventory(),'coset',lambda c:c.update(degree=99)))


def test_saved_nonsymmorphic_integer_carry_and_centered_parent():
    identity=C.plain(C.E);rotation=[[-1,0,0],[0,-1,0],[0,0,1]]
    parent=dict(source_sha256='b'*64,rotations=[identity,rotation],translations=[[0,0,0],[0,0,'1/2']],lattice=[[2,0,0],[0,3,0],[0,0,4]])
    screw=inventory(parent=parent,basis=[[1,0,0],[0,1,0],[0,0,2]])
    assert len(I.admit_inventory(**screw)['rows'])>=3
    parent=dict(source_sha256='b'*64,rotations=[identity,identity,NEG,NEG],translations=[[0,0,0],['1/2',0,0],[0,0,0],['1/2',0,0]],lattice=[[2,0,0],[0,3,0],[0,0,4]])
    centered=inventory(parent=parent,period=1,primitive=[['1/2',0,0],[0,1,0],[0,0,1]])
    assert max(r['group'][1]for r in I.admit_inventory(**centered)['rows'])==2


def test_metadata_admission_has_no_numeric_or_naming_calls(monkeypatch):
    source=inventory();monkeypatch.setattr(F,'_action_values',lambda *_:(_ for _ in()).throw(AssertionError('Numeric feature')));monkeypatch.setattr(G.T,'classify',lambda *_a,**_k:(_ for _ in()).throw(AssertionError('Naming')))
    assert I.admit_inventory(**source)['rows']


def test_parent_operation_certification_is_cached_only_within_one_inventory(monkeypatch):
    source=inventory(period=4)
    frame=json.loads(source['parent_frame_bytes'])
    key=C.digest([dict(rotation=r,translation=t)for r,t in zip(frame['rotations'],frame['translations'])])
    original=C.operations;events=[];caches=[]
    def counted(values,cache=None):
        if cache is not None and C.digest(values)==key:
            events.append(key in cache)
            caches.append(cache)
        return original(values,cache)
    monkeypatch.setattr(C,'operations',counted)
    first=I.admit_inventory(**source)
    assert events[0] is False and sum(not hit for hit in events)==1
    assert sum(events)>=len(first['rows'])
    first_cache=caches[0];events.clear();caches.clear()
    second=I.admit_inventory(**source)
    assert events[0] is False and caches[0]is not first_cache
    assert C.plain(first)==C.plain(second)


@pytest.mark.parametrize('field,value',[('complete',False),('unexpanded_base_blocks',[[0]])])
def test_incomplete_block_owner_rejected(field,value):
    with pytest.raises(ValueError,match='Complete'):I.admit_inventory(**mutate(inventory(),'blocks',lambda v:v.update({field:value})))


@pytest.mark.parametrize('change',['span','index','origin','source'])
def test_broken_lift_rejected(change):
    def edit(v):
        if change=='span':v['integer_basis'][0][0]+=1
        elif change=='index':v['primitive_translation_index']=[99,1]
        elif change=='origin':v['definition']['child_origin']=['1/2',0,0]
        else:v['source_action_identity']='a'*64
    with pytest.raises(ValueError,match='witness|identity'):I.admit_inventory(**mutate(inventory(),'lift',edit))


def test_admission_never_calls_producers_or_naming(monkeypatch):
    from benchmarks.structural_campaign import intermediate_block_systems as B
    from benchmarks.structural_campaign import integer_lattice_basis as Z
    source=inventory()
    def forbidden(*_args,**_kwargs):raise AssertionError('Cached producer was called')
    for module,name in [(L,'build_coset_action'),(L,'lift_intermediate_action'),(L,'enumerate_intermediate_blocks'),
                        (L,'_coset_key'),(B,'enumerate_blocks'),(B,'_validate'),(Z,'basis'),(G.T,'classify'),(F,'_action_values')]:
        monkeypatch.setattr(module,name,forbidden)
    assert I.admit_inventory(**source)['rows']


def test_duplicate_coset_representative_is_rejected():
    source=mutate(inventory(),'coset',lambda c:c['representatives'].__setitem__(1,c['representatives'][0]))
    with pytest.raises(ValueError,match='distinct'):I.admit_inventory(**source)


def test_false_generator_permutation_is_rejected():
    def change(c):
        p=c['permutations'][0];p[0],p[1]=p[1],p[0]
    with pytest.raises(ValueError,match='permutation'):I.admit_inventory(**mutate(inventory(),'coset',change))


@pytest.mark.parametrize('missing',['point','translation'])
def test_incomplete_recorded_generators_are_rejected(missing):
    def change(c):
        for i,(r,t)in enumerate(c['generators']):
            if (missing=='point'and C.mat(r)!=C.E)or(missing=='translation'and C.mat(r)==C.E):
                del c['generators'][i];del c['permutations'][i];return
        raise AssertionError('Required toy generator was absent')
    with pytest.raises(ValueError,match='generate|translations'):I.admit_inventory(**mutate(inventory(),'coset',change))


def test_coset_representatives_must_lie_in_parent():
    def change(c):c['representatives'][1][1]=['1/3',0,0]
    with pytest.raises(ValueError,match='parent coset'):I.admit_inventory(**mutate(inventory(),'coset',change))


def test_base_representative_must_be_the_source_coset():
    def change(c):c['representatives'][0],c['representatives'][1]=c['representatives'][1],c['representatives'][0]
    with pytest.raises(ValueError,match='parent coset'):I.admit_inventory(**mutate(inventory(),'coset',change))


def test_integer_coordinate_witness_is_checked():
    def change(v):v['integer_generator_coordinates'][0][0]+=1
    with pytest.raises(ValueError,match='integer basis'):I.admit_inventory(**mutate(inventory(),'lift',change))


def test_valid_lifts_cannot_be_attached_to_different_blocks():
    source=inventory();a=json.loads(source['lifts'][0]['lift_bytes']);b=json.loads(source['lifts'][1]['lift_bytes'])
    source=mutate(source,'lift',lambda v:v.update(base_block=b['base_block']),index=0)
    source=mutate(source,'lift',lambda v:v.update(base_block=a['base_block']),index=1)
    with pytest.raises(ValueError,match='membership'):I.admit_inventory(**source)


def test_missing_block_lift_rejected():
    source=inventory();source['lifts']=source['lifts'][:-1]
    with pytest.raises(ValueError,match='Every block'):I.admit_inventory(**source)


def test_wrong_type_index_rejected():
    with pytest.raises(ValueError,match='index'):I.admit_inventory(**mutate(inventory(),'naming',lambda v:v.update(primitive_translation_index=[999,1])))


def test_wrong_source_identity_rejected():
    source=inventory();source['source_action_identity']='e'*64
    with pytest.raises(ValueError,match='original source'):I.admit_inventory(**source)


def test_union_bound_does_not_truncate(monkeypatch):
    base=F.compile_features(**inputs());source=inventory();monkeypatch.setattr(F,'MAX_ACTIONS',2)
    with pytest.raises(ValueError,match='4099'):I.augment_features(base,inventories=[source])


def test_provenance_rows_can_exceed_unique_action_cap(monkeypatch):
    from test_coarse_candidate_action_contract import I as ID
    charts=[dict(number=1,basis_rows=ID,origin=[0,0,0],operations=[op()]),
            dict(number=2,basis_rows=ID,origin=[0,0,0],operations=[op(),op(NEG)])]
    base=F.compile_features(**inputs(charts=charts));sources=[inventory(),inventory(period=2,inversion=True,suffix='b')]
    first=I.augment_features(base,inventories=sources)
    total=sum(len(p['rows'])for p in first.metadata['typed_intermediate_provenance'])
    assert total>len(first.actions)
    monkeypatch.setattr(F,'MAX_ACTIONS',len(first.actions))
    assert I.augment_features(base,inventories=sources).identity==first.identity


@pytest.mark.parametrize('limit',['MAX_PROVENANCE_ROWS','MAX_PROVENANCE_BYTES'])
def test_separate_provenance_caps_do_not_truncate(monkeypatch,limit):
    base=F.compile_features(**inputs());source=inventory();monkeypatch.setattr(I,limit,1)
    with pytest.raises(ValueError,match='provenance'):I.augment_features(base,inventories=[source])


def test_conflicting_original_group_is_not_overwritten():
    chart=dict(number=2,basis_rows=[[4,0,0],[0,1,0],[0,0,1]],origin=[0,0,0],operations=[op()])
    base=F.compile_features(**inputs(charts=[chart]))
    with pytest.raises(ValueError,match='conflicts'):I.augment_features(base,inventories=[inventory()])
    assert base.actions[0].group==(2,4,1)


def test_toy_ranker_accepts_new_type():
    torch=pytest.importorskip('torch')
    from benchmarks.structural_campaign import coarse_action_ranker as S
    from benchmarks.structural_campaign import ragged_candidate_ranker as R
    base=F.compile_features(**inputs());new=I.augment_features(base,inventories=[inventory()]);old=torch.get_num_threads();torch.set_num_threads(1)
    try:
        m=S.network(R.input_contract(np.linspace(.5,8,129),transform_identity='a'*64));x=torch.zeros((1,3,128));mask=torch.ones((1,128),dtype=torch.bool);out=m(x,mask,row_contexts=[new.context_key],catalogues={new.context_key:new});loss=S.weak_loss(out,[[list(new.actions[0].group)]])['weighted_mean'];loss.backward();assert torch.isfinite(loss)
    finally:torch.set_num_threads(old)
