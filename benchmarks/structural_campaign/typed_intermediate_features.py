"""Typed H<=K<=G coarse actions with independent naming and no fake modes.

The caller authenticates all artifact owners. Exact coset/lift certificates are
replayed here; no naming, diffraction, observations, fitting or training occurs.
Multiple source-H inventories retain separate provenance but share one numeric
entry for the same literal parent-embedded action.
"""
from dataclasses import dataclass
import json
from . import coarse_action_features as F
from . import coarse_candidate_action_contract as A
from . import typed_gamma_features as G
from . import intermediate_block_systems as B
from . import parent_candidate_contract as C

SCHEMA='radar-coarse-action-numeric-features/v4-typed-intermediate-provenance'
PROVENANCE_SCHEMA='radar-typed-intermediate-coarse-provenance/v1'
MAX_INVENTORIES=128
MAX_RECORDS=B.MAX_SYSTEMS
MAX_PROVENANCE_ROWS=65536
MAX_PROVENANCE_BYTES=256*1024**2
MAX_INPUT_BYTES=512*1024**2


def need(value,message):
    if not value:raise ValueError(message)


def _provenance_size(value):
    return len(json.dumps(C.plain(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode())


def _certificate(frame,definition,operation_cache=None):
    chart=dict(parent_primitive_basis=definition['parent_primitive_basis'],
        source_parent_sha256=frame['source_sha256'],subgroup=dict(
        operations=definition['child_operations'],basis_rows=definition['child_basis_rows'],
        origin=definition['child_origin']))
    proof=C.certify_primitive_index(chart,frame,parent_frame_sha256=definition['parent_frame_sha256'],
        _operation_cache=operation_cache)
    need(proof['status']=='certified','Parent containment certificate is not certified')
    return proof


def _proof_identity(proof):
    body=C.plain(proof);identity=body.pop('identity',None)
    need(identity==C.digest(body),'Primitive certificate identity differs')
    return identity


@dataclass(frozen=True)
class TypedIntermediateCatalogue(F.FeatureCatalogue):
    @property
    def schema(self):return SCHEMA

    def check(self):
        super().check()
        allowed=G.check_gamma_provenance(self) if 'typed_gamma_provenance'in self.metadata else set()
        inventories=self.metadata.get('typed_intermediate_provenance')
        need(isinstance(inventories,tuple)and 1<=len(inventories)<=MAX_INVENTORIES,'Bounded intermediate provenance required')
        seen=set();count=0;actions={a.key[1]:a for a in self.actions}
        for source in inventories:
            need(set(source)=={'schema','inventory_identity','parent_frame','source_actions','source_action_identity',
                'coset','blocks','rows','owner_authentication','scope'},'Intermediate provenance fields differ')
            identity=C._sha(source['inventory_identity']);need(identity not in seen,'Duplicate intermediate inventory')
            seen.add(identity);C._sha(source['source_action_identity'])
            need(identity==C.digest(dict(parent_frame=source['parent_frame']['sha256'],
                source_action_identity=source['source_action_identity'])),'Intermediate inventory identity differs')
            need(source['schema']==PROVENANCE_SCHEMA and source['parent_frame']==self.metadata['parent_frame_reference']
                and source['owner_authentication']=='caller_required'
                and source['scope']=='Certified intermediate actions, not observed symmetry','Intermediate provenance parent/scope differs')
            for key in ['parent_frame','source_actions','coset','blocks']:C._ref(source[key])
            local=set()
            for row in source['rows']:
                need(set(row)=={'action_identity','group','lift','naming','naming_identity','containment_certificate'},'Intermediate row provenance differs')
                a=C._sha(row['action_identity']);C._sha(row['naming_identity']);C._ref(row['lift']);C._ref(row['naming'])
                need(a not in local and a in actions,'Duplicate or missing intermediate action')
                local.add(a);group=C.group_key(row['group'])
                need(actions[a].group==group,'Intermediate typed group differs')
                proof=row['containment_certificate'];_proof_identity(proof)
                need(proof['status']=='certified'and C.group_key((group[0],*proof['index']))==group,'Intermediate primitive index differs')
            need(local,'Empty intermediate inventory');count+=len(local);allowed.update(local)
        need(count<=MAX_PROVENANCE_ROWS,'Intermediate provenance record cap exceeded')
        need(_provenance_size(inventories)<=MAX_PROVENANCE_BYTES,'Intermediate provenance byte cap exceeded')
        need(all(a.aliases or a.key[1]in allowed for a in self.actions),'Coarse-only action has no typed provenance')


def _affine(value):
    need(isinstance(value,(list,tuple))and len(value)==2,'Exact affine pair required')
    return C.mat(value[0]),C.vec(value[1])


def _multiply(left,right):
    r,t=left;s,u=right
    return C.mm(r,s),tuple(a+b for a,b in zip(t,C.mv(r,u)))


def _inverse(value):
    r,t=value;inverse=C.inv(r)
    return inverse,tuple(-x for x in C.mv(inverse,t))


def _group(definition):
    operations,centers=C.operations(definition['child_operations'])
    need(set(C.vec(t)for t in definition['child_centerings'])==centers,'Child centering witness differs')
    lattice=C.transpose(C.mat(definition['child_basis_rows']))
    return lattice,C.inv(lattice),C.vec(definition['child_origin']),set(operations)


def _member(value,group):
    lattice,inverse,origin,operations=group;r,t=value
    child_r=C.mm(C.mm(inverse,r),lattice)
    child_t=C.mv(inverse,tuple(a-b+c for a,b,c in zip(t,origin,C.mv(r,origin))))
    return (child_r,C.mod(child_t))in operations


def _embed(value,group):
    lattice,inverse,origin,_=group;r,t=value
    parent_r=C.mm(C.mm(lattice,r),inverse)
    parent_t=tuple(a+b-c for a,b,c in zip(C.mv(lattice,t),origin,C.mv(parent_r,origin)))
    return parent_r,parent_t


def _coset_witness(frame,definition,source_id,source_proof,record):
    """Check a complete saved transversal and its action; do not enumerate it."""
    keys={'parent_frame_identity','subgroup_action_identity','primitive_translation_index','degree',
          'generators','representatives','permutations','subgroup_generators'}
    need(set(record)==keys and record['parent_frame_identity']==C.digest(frame)
        and record['subgroup_action_identity']==source_id,'Coset parent/source identity differs')
    parent,_=C.operations([dict(rotation=r,translation=t)for r,t in zip(frame['rotations'],frame['translations'])])
    need(len(frame['rotations'])==len(frame['translations']),'Complete parent operations required')
    h=_group(definition);lattice,inverse,origin,operations=h
    degree=abs(C.det(lattice))*len(parent)/len(operations)
    need(degree.denominator==1 and type(record['degree'])is int and record['degree']==degree
        and 1<=record['degree']<=B.MAX_DEGREE,'Certified coset count differs')
    need(type(record['primitive_translation_index'])is int and record['primitive_translation_index']==source_proof['index'][0]
        and source_proof['index'][1]==1,'Source primitive index differs')
    n=record['degree'];generators=tuple(_affine(v)for v in record['generators'])
    need(1<=len(generators)<=B.MAX_GENERATORS and len(set(generators))==len(generators),'Bounded distinct generators required')
    parent_set=set(parent);in_parent=lambda g:(g[0],C.mod(g[1]))in parent_set
    need(all(in_parent(g)for g in generators),'Generator is outside parent')
    translations=tuple((C.E,tuple(C.q(int(i==j))for i in range(3)))for j in range(3))
    need(set(translations)<=set(generators),'Recorded generators must include the parent unit translations')
    # Validate generation of the small finite parent/Z^3 quotient only. There
    # is no G/H traversal, no coset discovery and no subgroup search here.
    finite={(C.E,C.Z)}
    for _ in range(len(parent)):
        expanded=finite|{(r,C.mod(t))for g in generators for r,t in [_multiply(g,x)for x in finite]}
        if expanded==finite:break
        finite=expanded
    need(finite==parent_set,'Recorded generators do not generate the parent quotient')
    reps=tuple(_affine(v)for v in record['representatives'])
    need(len(reps)==n and reps[0]==(C.E,C.Z)and all(in_parent(g)for g in reps),'Complete parent coset representatives required')
    embedded=tuple(_embed(v,h)for v in sorted(operations));inverses=tuple(_inverse(g)for g in reps)
    permutations=record['permutations']
    need(isinstance(permutations,list)and len(permutations)==len(generators),'One recorded action per generator required')
    for g,p in zip(generators,permutations):
        need(isinstance(p,list)and all(type(i)is int for i in p)and sorted(p)==list(range(n)),'Exact recorded permutation required')
        need(all(_member(_multiply(inverses[p[i]],_multiply(g,x)),h)for i,x in enumerate(reps)),
            'Generator permutation membership does not establish distinct saved cosets')
    # The image {rep_i H} is nonempty and closed under the recorded generators
    # by the membership equations above. Those generators generate G, so the
    # image is all G/H. There are exactly [G:H] entries; hence they are distinct.
    # This establishes a complete transversal without a coset search or the
    # producer's canonical-key routine.
    htranslations=tuple((C.E,tuple(lattice[i][j]for i in range(3)))for j in range(3))
    hgenerators=tuple(_affine(v)for v in record['subgroup_generators'])
    need(len(set(hgenerators))==len(hgenerators)and set(hgenerators)==set(embedded+htranslations),
        'Source-H generator certificate differs')
    return h,reps,tuple(tuple(p)for p in permutations),hgenerators


def _block(value,permutations,n):
    need(isinstance(value,dict)and set(value)=={'partition','base_block','number_of_blocks'},'Exact block fields required')
    p=value['partition'];need(isinstance(p,list)and len(p)==n and all(type(x)is int and 0<=x<n for x in p),'Exact saved partition required')
    blocks={}
    for i,label in enumerate(p):blocks.setdefault(label,[]).append(i)
    need(all(label==min(v)for label,v in blocks.items())and len({len(v)for v in blocks.values()})==1,'Canonical equal-size blocks required')
    base=tuple(blocks.get(0,()))
    need(isinstance(value['base_block'],list)and all(type(i)is int for i in value['base_block'])
        and value['base_block']==list(base)and type(value['number_of_blocks'])is int
        and value['number_of_blocks']==len(blocks),'Block witness count differs')
    for g in permutations:
        image={}
        for i,label in enumerate(p):
            target=p[g[i]]
            need(image.setdefault(label,target)==target,'Saved block is not invariant')
        need(len(set(image.values()))==len(blocks),'Generator does not permute the saved blocks')
    return base,len(blocks)


def _integers(value,*,maximum_bits=512):
    need(isinstance(value,(list,tuple))and len(value)==3 and all(type(x)is int and abs(x).bit_length()<=maximum_bits for x in value),'Bounded exact integer vector required')
    return tuple(value)


def _span_witness(value,definition,group,certificate):
    """Verify both supplied Z-span inclusions directly, without HNF."""
    raw=value['translation_generators'];need(isinstance(raw,list)and 3<=len(raw)<=4096,'Bounded translation generators required')
    vectors=tuple(_integers(v,maximum_bits=128)for v in raw)
    columns=tuple(_integers(v)for v in value['integer_basis']);need(len(columns)==3,'Three integer basis columns required')
    basis=C.transpose(C.mat(columns));need(C.det(basis)!=0,'Integer basis is singular')
    combinations=value['integer_basis_combinations'];coordinates=value['integer_generator_coordinates']
    need(isinstance(combinations,list)and len(combinations)==3 and isinstance(coordinates,list)and len(coordinates)==len(vectors),'Two-sided integer span witnesses required')
    for column,witness in zip(columns,combinations):
        need(isinstance(witness,list)and len(witness)<=len(vectors),'Bounded integer combinations required');seen=set();result=[0,0,0]
        for pair in witness:
            need(isinstance(pair,list)and len(pair)==2 and type(pair[0])is int and 0<=pair[0]<len(vectors)
                and pair[0]not in seen and type(pair[1])is int and abs(pair[1]).bit_length()<=512,'Integer combination entry differs')
            seen.add(pair[0]);result=[a+pair[1]*b for a,b in zip(result,vectors[pair[0]])]
        need(tuple(result)==column,'Basis combination witness differs')
    for vector,coordinate in zip(vectors,coordinates):
        need(C.mv(basis,_integers(coordinate))==vector,'Generator is not in the supplied integer basis')
    primitive=C.mat(definition['parent_primitive_basis']);physical=C.mm(primitive,basis);physical_inverse=C.inv(physical)
    need(abs(C.det(basis))==C.q(certificate['index'][0])/C.q(certificate['index'][1]),'Integer basis primitive index differs')
    need(all(_member((C.E,tuple(physical[i][j]for i in range(3))),group)for j in range(3)),'Integer basis leaves K translations')
    lattice,_,_,operations=group
    translations=[tuple(lattice[i][j]for i in range(3))for j in range(3)]
    translations += [C.mv(lattice,t)for r,t in operations if r==C.E]
    need(all(all(v.denominator==1 for v in C.mv(physical_inverse,t))for t in translations),'K translations leave supplied integer basis')


def admit_inventory(*,parent_frame_bytes,parent_frame_reference,source_actions_bytes,source_actions_reference,
                    source_action_identity,coset_bytes,coset_reference,blocks_bytes,blocks_reference,lifts):
    """Validate saved witnesses only; ownership supplies completeness authority."""
    frame,frame_ref=A._read(parent_frame_bytes,parent_frame_reference,A.MAX_FRAME_BYTES)
    frame_identity=C.digest(frame)
    operation_cache={}
    # The parent is identical for every retained K in this inventory. Validate
    # and canonicalize its operation list once rather than once for every K.
    parent_operations,_=C.operations([dict(rotation=r,translation=t)
        for r,t in zip(frame['rotations'],frame['translations'])],operation_cache)
    parent_order=len(parent_operations)
    source,source_ref=A._read(source_actions_bytes,source_actions_reference,A.MAX_CATALOGUE_BYTES)
    need(source.get('schema')==A.SCHEMA and source.get('parent_id')==frame_ref['sha256']
        and source.get('source_references',{}).get('parent_frame')==frame_ref
        and source.get('numeric_features_created')is False and source.get('training_admitted')is False,
        'Source action inventory parent/schema differs')
    values=source.get('actions');need(isinstance(values,list)and 1<=len(values)<=F.MAX_ACTIONS,'Bounded source action inventory required')
    matches=[a for a in values if a.get('identity')==C._sha(source_action_identity)]
    need(len(matches)==1,'One original source action required');definition=matches[0]['definition']
    need(C.digest(definition)==source_action_identity and definition['parent_frame_sha256']==frame_ref['sha256']
        and definition['parent_frame_content_sha256']==frame_identity,'Original source action identity differs')
    G.T.checked_action(definition,source_action_identity);source_proof=_certificate(frame,definition,operation_cache)
    coset,coset_ref=A._read(coset_bytes,coset_reference,8*1024**2)
    h,reps,permutations,hgenerators=_coset_witness(frame,definition,source_action_identity,source_proof,coset)
    blocks,blocks_ref=A._read(blocks_bytes,blocks_reference,8*1024**2)
    need(set(blocks)=={'degree','generators','systems','complete','unexpanded_base_blocks','attempted_joins','successful_unions'}
        and blocks['complete']is True and blocks['unexpanded_base_blocks']==[]
        and type(blocks['degree'])is int and blocks['degree']==len(reps),
        'Complete matching block inventory required')
    need(blocks['generators']==C.plain(tuple(sorted(set(permutations)))),'Block generator witness differs')
    systems=blocks['systems'];need(isinstance(systems,list)and 1<=len(systems)<=MAX_RECORDS,'Bounded block systems required')
    need(isinstance(lifts,(list,tuple))and len(lifts)==len(systems),'Every block requires one lift and prior type record')
    parsed={}
    for value in systems:
        base,count=_block(value,permutations,len(reps));need(base not in parsed,'Duplicate saved block');parsed[base]=count
    need((0,)in parsed and tuple(range(len(reps)))in parsed,'Intermediate inventory omits an endpoint')
    rows=[];seen=set();paired=set();input_bytes=len(coset_bytes)+len(blocks_bytes)
    lift_fields={'action_identity','base_block','definition','integer_basis','integer_basis_combinations',
        'integer_generator_coordinates','observed_symmetry_established','original_origin_preserved_in_operations',
        'parent_group_index','primitive_translation_index','source_action_identity','space_group_number',
        'training_admitted','translation_generators'}
    for raw in lifts:
        need(isinstance(raw,dict)and set(raw)=={'lift_bytes','lift_reference','naming_bytes','naming_reference'},'Explicit lift/naming bytes and references required')
        input_bytes+=len(raw['lift_bytes'])+len(raw['naming_bytes']);need(input_bytes<=64*1024**2,'Intermediate input byte cap exceeded')
        value,lift_ref=A._read(raw['lift_bytes'],raw['lift_reference'],4*1024**2);name,name_ref=A._read(raw['naming_bytes'],raw['naming_reference'],64*1024)
        need(set(value)==lift_fields,'Exact saved lift witness fields required')
        need(isinstance(value['base_block'],list)and all(type(i)is int for i in value['base_block']),
            'Exact lift block indices required')
        key=tuple(value['base_block']);need(key in parsed and key not in paired,'Lift/block identity differs');paired.add(key)
        need(value['source_action_identity']==source_action_identity and value['space_group_number']is None
            and value['observed_symmetry_established']is False and value['training_admitted']is False
            and value['original_origin_preserved_in_operations']is True,'Saved lift source/scope witness differs')
        identity=C._sha(value['action_identity']);need(identity not in seen,'Duplicate literal lifted action');seen.add(identity)
        target=value['definition'];G.T.checked_action(target,identity)
        need(target['parent_frame_sha256']==frame_ref['sha256']and target['parent_frame_content_sha256']==frame_identity
            and target['parent_primitive_basis']==definition['parent_primitive_basis'],'Lift parent witness differs')
        proof=_certificate(frame,target,operation_cache);_proof_identity(proof);k=_group(target)
        need(all(_member(g,k)for g in hgenerators),'H generators are not contained in K')
        need(tuple(i for i,g in enumerate(reps)if _member(g,k))==key,'K membership differs from the saved base block')
        index=abs(C.det(k[0]))*parent_order/len(k[3])
        need(type(value['parent_group_index'])is int and index==parsed[key]==value['parent_group_index']
            and index*len(key)==len(reps),'K group index differs from its block')
        _span_witness(value,target,k,proof)
        group=G._naming(name,target,identity,parent_frame_bytes,frame_ref)
        need(isinstance(value['primitive_translation_index'],list)
            and all(type(i)is int for i in value['primitive_translation_index'])
            and list(group[1:])==C.plain(proof['index'])==value['primitive_translation_index'],'Primitive index/naming witness differs')
        rows.append(dict(action_identity=identity,definition=target,group=group,lift=lift_ref,naming=name_ref,
            naming_identity=C.digest(name),containment_certificate=proof))
    need(paired==set(parsed),'A block lift was omitted')
    identity=C.digest(dict(parent_frame=frame_ref['sha256'],source_action_identity=source_action_identity))
    return C.freeze(dict(schema=PROVENANCE_SCHEMA,inventory_identity=identity,parent_frame=frame_ref,
        source_actions=source_ref,source_action_identity=source_action_identity,coset=coset_ref,blocks=blocks_ref,
        rows=sorted(rows,key=lambda x:x['action_identity']),owner_authentication='caller_required',
        scope='Certified intermediate actions, not observed symmetry'))


def augment_features(base,*,inventories):
    """Append one or more H inventories, retaining every previous provenance."""
    need(type(base)in(F.FeatureCatalogue,G.TypedGammaCatalogue,TypedIntermediateCatalogue),'Explicit validated coarse carrier required')
    base.check();need(base.parent_features is not None,'Numeric parent required')
    need(isinstance(inventories,(list,tuple))and 1<=len(inventories)<=MAX_INVENTORIES,'Bounded source inventory batch required')
    old=list(base.metadata.get('typed_intermediate_provenance',()))
    need(type(base)is TypedIntermediateCatalogue or not old,'Intermediate provenance on an untyped carrier')
    known={p['inventory_identity']for p in old};provenance=old[:];pending={};existing={a.key[1]:a for a in base.actions}
    inputs={}
    def count_inputs(source):
        references=[source[k]for k in ['parent_frame','source_actions','coset','blocks']]
        references += [row[k]for row in source['rows']for k in ['lift','naming']]
        for ref in references:
            previous=inputs.setdefault(ref['path'],ref)
            need(previous==ref,'One source path has conflicting immutable references')
        need(sum(ref['bytes']for ref in inputs.values())<=MAX_INPUT_BYTES,'Unique intermediate input byte cap exceeded')
    for source in old:count_inputs(source)
    count=sum(len(p['rows'])for p in old)
    for source in inventories:
        admitted=admit_inventory(**source);identity=admitted['inventory_identity']
        count_inputs(admitted)
        need(admitted['parent_frame']==base.metadata['parent_frame_reference'],'Intermediate source belongs to another parent')
        need(identity not in known,'Same intermediate inventory supplied twice');known.add(identity)
        count+=len(admitted['rows']);need(count<=MAX_PROVENANCE_ROWS and len(known)<=MAX_INVENTORIES,'Intermediate provenance cap exceeded')
        rows=[]
        for row in admitted['rows']:
            a=row['action_identity'];group=C.group_key(row['group'])
            if a in existing:need(existing[a].group==group,'Typed intermediate conflicts with original group')
            elif a in pending:need(pending[a]['group']==group,'Intermediate sources disagree on group')
            else:pending[a]=dict(group=group,definition=row['definition'])
            rows.append({k:v for k,v in row.items()if k!='definition'})
        record=C.plain(admitted);record['rows']=rows;provenance.append(record)
    need(len(existing)+len(pending)<=F.MAX_ACTIONS,'Complete4099 action bound exceeded')
    need(_provenance_size(provenance)<=MAX_PROVENANCE_BYTES,'Intermediate provenance byte cap exceeded')
    additions=[]
    for identity,row in sorted(pending.items()):
        values,operations=F._action_values(row['definition'])
        additions.append(F.ActionFeatures((base.context_key[0],identity),row['group'],values,operations,()))
    metadata=C.plain(base.metadata);metadata['typed_intermediate_provenance']=sorted(provenance,key=lambda p:p['inventory_identity'])
    actions=tuple(sorted(base.actions+tuple(additions),key=lambda a:a.key));meta=C.freeze(metadata)
    provisional=TypedIntermediateCatalogue(base.context_key,base.parent_features,actions,base.unscored,meta,'')
    result=TypedIntermediateCatalogue(provisional.context_key,provisional.parent_features,provisional.actions,
        provisional.unscored,provisional.metadata,C.digest(F._record(provisional)))
    result.check();return result
