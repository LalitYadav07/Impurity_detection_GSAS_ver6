"""Metadata-only sampled candidate inventories, with no learned features.

Candidate charts describe symmetry hypotheses, not unique labels for rows
generated within their invariant spaces.  All chart-level truth stays unknown.
The independent lattice certificate below uses full exact Seitz inventories;
it never reads group_index, row labels, energies, or distorted coordinates.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from types import MappingProxyType
import hashlib
import json
import re

SCHEMA = 'radar-parent-candidate-inventory/v1'
INDEX_SCHEMA = 'radar-exact-candidate-primitive-index/v1'
MAX_SOURCES = 4096
MAX_ROWS = 100000
MAX_OPS = 384
_SHA = re.compile('[0-9a-f]{64}\\Z')
_RATIONAL = re.compile(r'[+-]?[0-9]+(?:/[1-9][0-9]*)?\Z')
E = ((F(1),F(0),F(0)),(F(0),F(1),F(0)),(F(0),F(0),F(1)))
Z = (F(0),)*3

def plain(v):
    if isinstance(v,F):return str(v)
    if hasattr(v,'items'):return {k:plain(x)for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [plain(x)for x in v]
    return v

def freeze(v):
    if isinstance(v,dict):return MappingProxyType({k:freeze(x)for k,x in v.items()})
    if isinstance(v,list):return tuple(freeze(x)for x in v)
    return v

def digest(v):return hashlib.sha256(json.dumps(plain(v),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def _sha(v):
    if not isinstance(v,str)or not _SHA.fullmatch(v):raise ValueError('Exact SHA256 required')
    return v
def _ref(v):
    if not hasattr(v,'keys')or set(v)!={'path','bytes','sha256'}:raise ValueError('Exact artifact reference required')
    if not isinstance(v['path'],str)or not v['path']or v['path'].startswith('/')or any(x in ('.','..')for x in v['path'].split('/')):raise ValueError('Confined relative artifact required')
    if type(v['bytes'])is not int or v['bytes']<0:raise ValueError('Nonnegative artifact size required')
    _sha(v['sha256']);return plain(v)
def q(v):
    if type(v)not in (int,str,F)or(type(v)is str and len(v)>128):raise ValueError('Bounded exact rational required')
    if type(v)is str and not _RATIONAL.fullmatch(v):raise ValueError('Integer/fraction syntax only; no decimal/exponent expansion')
    x=F(v)
    if x.denominator>10**12 or max(abs(x.numerator).bit_length(),x.denominator.bit_length())>128:raise ValueError('Rational bound exceeded')
    return x
def vec(v):
    if not isinstance(v,(list,tuple))or len(v)!=3:raise ValueError('Exact three-vector required')
    return tuple(q(x)for x in v)
def mat(v):
    if not isinstance(v,(list,tuple))or len(v)!=3:raise ValueError('Exact three-matrix required')
    return tuple(vec(x)for x in v)
def det(a):return sum(a[0][j]*(a[1][(j+1)%3]*a[2][(j+2)%3]-a[1][(j+2)%3]*a[2][(j+1)%3])for j in range(3))
def inv(a):
    d=det(a)
    if not d:raise ValueError('Singular basis')
    return tuple(tuple((a[(j+1)%3][(i+1)%3]*a[(j+2)%3][(i+2)%3]-a[(j+1)%3][(i+2)%3]*a[(j+2)%3][(i+1)%3])/d for j in range(3))for i in range(3))
def mm(a,b):return tuple(tuple(sum(a[i][k]*b[k][j]for k in range(3))for j in range(3))for i in range(3))
def mv(a,v):return tuple(sum(a[i][j]*v[j]for j in range(3))for i in range(3))
def transpose(a):return tuple(zip(*a))
def mod(v):return tuple(x%1 for x in v)
def integral(a):return all(x.denominator==1 for row in a for x in row)
def wire(ops):return [dict(rotation=[[str(x)for x in row]for row in r],translation=[str(x)for x in t])for r,t in ops]

def operations(values,cache=None):
    """Certify a finite Seitz quotient using translation fibres and point lifts."""
    if not isinstance(values,(tuple,list))or not 1<=len(values)<=MAX_OPS:raise ValueError('Bounded full operation inventory required')
    key=digest(values)
    if cache is not None and key in cache:return cache[key]
    ops=[]
    for x in values:
        if not hasattr(x,'keys')or set(x)!={'rotation','translation'}:raise ValueError('Exact static Seitz fields required')
        r,t=mat(x['rotation']),mod(vec(x['translation']))
        if not integral(r)or abs(det(r))!=1:raise ValueError('Integral unimodular rotation required')
        ops.append((r,t))
    values=set(ops)
    if len(values)!=len(ops)or(E,Z)not in values:raise ValueError('Unique full operations and identity required')
    centres={t for r,t in values if r==E}
    if any(mod(tuple(a+b for a,b in zip(u,v)))not in centres for u in centres for v in centres):raise ValueError('Translation subgroup is incomplete')
    fibres={}
    for r,t in values:fibres.setdefault(r,set()).add(t)
    if len(fibres)>48:raise ValueError('Three-dimensional point-group bound exceeded')
    lifts={r:min(ts)for r,ts in fibres.items()}
    for r,ts in fibres.items():
        if ts!={mod(tuple(a+b for a,b in zip(lifts[r],c)))for c in centres}:raise ValueError('Incomplete centering fibre')
        if {mod(mv(r,c))for c in centres}!=centres:raise ValueError('Rotation fails translation subgroup')
    for r,t in lifts.items():
        for s,u in lifts.items():
            rs=mm(r,s)
            if rs not in lifts:raise ValueError('Point inventory is not closed')
            delta=mod(tuple(a+b-c for a,b,c in zip(t,mv(r,u),lifts[rs])))
            if delta not in centres:raise ValueError('Affine lift product not in inventory')
    result=tuple(sorted(values)),frozenset(centres)
    if cache is not None:cache[key]=result
    return result

def certify_primitive_index(chart,parent_frame,*,parent_frame_sha256,_operation_cache=None):
    """Exact independent lattice/containment certificate, or explicit unresolved.

    basis_rows are child axes in the source conventional parent; columns of B
    are the source parent's primitive translations, matching atomic_builder.
    The frame must name that literal source. No SG classification is performed.
    The caller authenticates file bytes. The content digest below separately
    binds the actual parsed frame supplied to this pure function.
    """
    _sha(parent_frame_sha256)
    base=dict(schema=INDEX_SCHEMA,parent_frame_sha256=parent_frame_sha256,parent_frame_content_digest=digest(parent_frame),chart_sha256=digest(chart),space_group_classified=False)
    try:
        if parent_frame['source_sha256']!=chart['source_parent_sha256']:raise ValueError('Parent source/frame mismatch')
        parent_values=[dict(rotation=r,translation=t)for r,t in zip(parent_frame['rotations'],parent_frame['translations'])]
        if len(parent_values)!=len(parent_frame['rotations'])or len(parent_values)!=len(parent_frame['translations']):raise ValueError('Parent operation lengths differ')
        pops,pc=operations(parent_values,_operation_cache);sub=chart['subgroup'];cops,cc=operations(sub['operations'],_operation_cache)
        b=mat(chart['parent_primitive_basis']);bi=inv(b);s=transpose(mat(sub['basis_rows']));si=inv(s);o=vec(sub['origin'])
        if not integral(bi)or abs(det(bi))!=len(pc)or any(any(x.denominator!=1 for x in mv(bi,c))for c in pc):raise ValueError('Primitive parent basis not proved by full translation subgroup')
        lattice=mm(bi,s)
        if not integral(lattice)or not det(lattice):raise ValueError('Child conventional lattice not contained in parent primitive lattice')
        if any(any(x.denominator!=1 for x in mv(lattice,c))for c in cc):raise ValueError('Child centering leaves parent translations')
        parent_set=set(pops)
        for r,t in cops:
            rp=mm(mm(s,r),si);tp=mod(tuple(a+b-c for a,b,c in zip(mv(s,t),o,mv(rp,o))))
            if(rp,tp)not in parent_set:raise ValueError('Child operation not in literal parent frame')
        index=abs(det(lattice))/len(cc)
        if index<1 or index.denominator!=1 or index>4096:raise ValueError('Unsupported primitive subgroup index')
        base.update(status='certified',index=[index.numerator,index.denominator],parent_centering_count=len(pc),child_centering_count=len(cc),parent_basis_determinant=str(det(b)),child_basis_determinant=str(det(s)),child_lattice_in_parent_primitive=[[str(x)for x in row]for row in lattice],parent_operations_sha256=digest(wire(pops)),child_operations_sha256=digest(wire(cops)),containment_exact=True,derivation='abs(det(inv(B_parent) @ transpose(child_basis_rows)))/child_centering_count')
    except (ValueError,KeyError,TypeError,ZeroDivisionError)as error:
        base.update(status='unresolved',index=None,reason=str(error))
    base['identity']=digest(base);return freeze(base)

def group_key(value):
    if not isinstance(value,(list,tuple))or len(value)!=3 or any(type(x)is not int for x in value):raise ValueError('Exact SG/numerator/denominator triple required')
    sg,n,d=value
    if not 1<=sg<=230 or min(n,d)<=0 or max(n,d)>4096 or F(n,d).numerator!=n or F(n,d).denominator!=d:raise ValueError('Bounded reduced compatibility key required')
    return sg,n,d

@dataclass(frozen=True)
class Candidate:
    identity: str
    metadata: object
    index_certificate: object
    coarse_group: object
    static_descriptor_identity: object = None

@dataclass(frozen=True)
class WeakSet:
    requested: tuple
    present: tuple
    missing: tuple
    any_covered: bool
    all_covered: bool
    fine_chart_truth: str = 'unknown'

@dataclass(frozen=True)
class Inventory:
    parent_id: str
    candidates: tuple
    groups: object
    provenance: object
    status: str = 'sampled_candidate_inventory'
    training_admitted: bool = False
    feature_encoding: str = 'not_implemented_or_qualified'

    def weak_set(self,labels):
        wanted=tuple(sorted(set(group_key(x)for x in labels)))
        if not wanted:raise ValueError('At least one known compatible group required')
        found=tuple(x for x in wanted if x in self.groups);missing=tuple(x for x in wanted if x not in self.groups)
        return WeakSet(wanted,found,missing,bool(found),not missing)

    def loss_layout(self):
        """Unique static-token keys, never sampler/artifact multiplicities.

        This is metadata, not physical-equivalence or feature qualification.
        Missing static definitions fail closed before a later scorer uses it.
        """
        aliases={};groups={}
        for j,c in enumerate(self.candidates):
            if c.static_descriptor_identity is None or c.coarse_group is None:raise ValueError('Static definitions/index unresolved; loss layout unavailable')
            key=c.static_descriptor_identity
            if key in groups and groups[key]!=c.coarse_group:raise ValueError('Same static descriptor has conflicting declared coarse group')
            groups[key]=c.coarse_group;aliases.setdefault(key,[]).append(j)
        keys=tuple(sorted(aliases))
        return freeze(dict(candidate_keys=[list((self.parent_id,k))for k in keys],coarse_groups=[list(groups[k])for k in keys],artifact_aliases=[aliases[k]for k in keys],physical_equivalence_proved=False,training_admitted=False))

def static_descriptor_identity(metadata,parent_frame,certificate,definitions,cache=None):
    """Exact static-token identity; source files and sampler labels excluded."""
    if definitions is None or certificate['status']!='certified':return None
    pid=metadata['parent_frame']['sha256'];mode=metadata['mode_identity'];items=[]
    for key in mode['keys']:
        local=key[1]
        if local not in definitions:raise ValueError('Mode definition missing from authenticated parent dictionary')
        item=definitions[local];definition=item['definition']
        if item['key']!=key or definition['parent_frame_sha256']!=pid or item['definition_sha256']!=digest(definition):raise ValueError('Mode definition binding differs')
        norm=definition['normalization']
        if norm['frame_sha256']!=pid or norm['units']!=mode['units']:raise ValueError('Mode normalization differs')
        registry=_sha(norm['registry_frame_sha256'])
        if definition['sector_identity']['registry_frame_sha256']!=registry or mat(norm['parent_primitive_basis'])!=mat(metadata['chart']['parent_primitive_basis']):raise ValueError('Mode registry/primitive frame differs')
        items.append(dict(key=key,definition_sha256=item['definition_sha256']))
    chart=metadata['chart'];sub=chart['subgroup'];ops,_=operations(sub['operations'],cache)
    record=dict(parent_frame_sha256=pid,parent_frame_content_digest=digest(parent_frame),parent_primitive_basis=[[str(x)for x in row]for row in mat(chart['parent_primitive_basis'])],basis_rows=[[str(x)for x in row]for row in mat(sub['basis_rows'])],origin=[str(x)for x in vec(sub['origin'])],operations=wire(ops),declared_SG=sub['number'],primitive_index=plain(certificate['index']),mode_definitions=sorted(items,key=lambda x:x['key']),units=mode['units'])
    return digest(record)

def candidate_metadata(parent_id,raw,mode):
    """Explicit static whitelist shared by sampled inventory and query admission."""
    _sha(parent_id);model=_sha(raw['model_sha256']);chart=plain(raw['chart'])
    if raw['parent_frame']['sha256']!=parent_id:raise ValueError('Candidate frame mismatch')
    if set(chart)!={'parent_primitive_basis','parent_record_sha256','source_child_sha256','source_parent_sha256','subgroup','subgroup_record_sha256'}:raise ValueError('Static chart field whitelist differs')
    for key in ('parent_record_sha256','source_child_sha256','source_parent_sha256','subgroup_record_sha256'):_sha(chart[key])
    allowed={'schema','number','symbol','source_sha256','parent_sha256','basis_rows','origin','operations','group_index','primitive_translation_index'}
    if not set(chart['subgroup']).issubset(allowed):raise ValueError('Dynamic or unknown subgroup field forbidden')
    for key in ('parent_sha256','source_sha256'):
        if key in chart['subgroup']:_sha(chart['subgroup'][key])
    local=mode['local_ids']
    if mode['keys']!=[[parent_id,x]for x in local]or len(set(local))!=len(local)or any(not isinstance(x,str)or not x for x in local)or len(mode['original_known'])!=len(local)or any(type(x)is not bool for x in mode['original_known']):raise ValueError('Parent mode namespace differs')
    if mode['units']!='occupancy_weighted_reference_Cartesian_angstrom_squared':raise ValueError('Separate mode-unit contract required')
    return dict(parent_frame=_ref(raw['parent_frame']),model=_ref(raw['model']),model_semantic_sha256=model,chart=chart,SG_authority='declared_source_subgroup',mode_identity=dict(keys=plain(mode['keys']),units=mode['units'],status='namespaced'if local else'not_admitted'),fine_chart_truth='unknown',numeric_features_admitted=False)

def compile_query(parent_id,parent_frame,candidate_identity,mode_dictionary):
    """Admit an untrained query without fabricating a source ID or TRAIN fold."""
    metadata=candidate_metadata(parent_id,candidate_identity,mode_dictionary);chart=metadata['chart'];cert=certify_primitive_index(chart,parent_frame,parent_frame_sha256=parent_id);sg=chart['subgroup']['number']
    if type(sg)is not int or not 1<=sg<=230:raise ValueError('Declared query SG required')
    key=(sg,*cert['index'])if cert['status']=='certified'else None
    return Candidate(digest(metadata),freeze(metadata),cert,key)

def compile_inventory(parent_id,parent_frame,sources,*,mode_definitions=None):
    """Whitelist static identity fields; never load model/energy/feature arrays."""
    _sha(parent_id)
    if not isinstance(sources,(list,tuple))or not 1<=len(sources)<=MAX_SOURCES:raise ValueError('Bounded nonempty sampled source inventory required')
    candidates={};provenance={};operation_cache={};certificate_cache={}
    for source in sources:
        source=plain(source)
        if source['parent_id']!=parent_id:raise ValueError('Cross-parent source')
        sid=_sha(source['source_id']);model=_sha(source['model_sha256']);ordinal=source['ordinal']
        if type(ordinal)is not int or ordinal<0 or sid!=digest([parent_id,ordinal,model]):raise ValueError('Original source identity mismatch')
        if type(source['fold'])is not int or source['fold']not in (0,1):raise ValueError('TEST source forbidden')
        raw=source['candidate_identity'];mode=source['mode_dictionary'];metadata=candidate_metadata(parent_id,raw,mode);chart=metadata['chart']
        if raw['model_sha256']!=model:raise ValueError('Candidate model mismatch')
        # Dynamic energies, mode_record, known masks, source/fold and row labels
        # cannot enter this whitelist even when supplied in the input record.
        identity=digest(metadata)
        structural={k:chart[k]for k in ('source_parent_sha256','parent_primitive_basis')}
        structural['subgroup']={k:chart['subgroup'][k]for k in ('basis_rows','origin','operations')}
        cache_key=digest(structural)
        if cache_key not in certificate_cache:
            certificate_cache[cache_key]=plain(certify_primitive_index(chart,parent_frame,parent_frame_sha256=parent_id,_operation_cache=operation_cache))
        certificate=dict(certificate_cache[cache_key]);certificate['chart_sha256']=digest(chart);certificate.pop('identity',None);certificate['identity']=digest(certificate);cert=freeze(certificate)
        sg=chart['subgroup']['number']
        if type(sg)is not int or not 1<=sg<=230:raise ValueError('Declared source SG required')
        key=(sg,*cert['index'])if cert['status']=='certified'else None
        stated=chart['subgroup'].get('primitive_translation_index')
        if stated is not None and(type(stated)is not int or(key is not None and (stated,1)!=key[1:])):raise ValueError('Declared source primitive index contradicts independent certificate')
        static_id=static_descriptor_identity(metadata,parent_frame,cert,mode_definitions,operation_cache)
        candidate=Candidate(identity,freeze(metadata),cert,key,static_id)
        if identity in candidates and candidates[identity]!=candidate:raise ValueError('Conflicting candidate identity')
        candidates[identity]=candidate
        record=dict(candidate_id=identity,ordinal=ordinal,original_fold=source['fold'],original_known=plain(mode['original_known']))
        if sid in provenance and provenance[sid]!=record:raise ValueError('Conflicting original source provenance')
        provenance[sid]=record
    ordered=tuple(candidates[k]for k in sorted(candidates));groups={}
    for i,c in enumerate(ordered):
        if c.coarse_group is not None:groups.setdefault(c.coarse_group,[]).append(i)
    return Inventory(parent_id,ordered,MappingProxyType({k:tuple(v)for k,v in sorted(groups.items())}),freeze(provenance))

def audit_rows(inventory,rows):
    if not isinstance(rows,(list,tuple))or len(rows)>MAX_ROWS:raise ValueError('Bounded row metadata required')
    seen=set();counts=dict(rows=0,any_covered=0,all_covered=0,no_coverage=0,partial_coverage=0,ambiguous_coarse_sets=0)
    missing={}
    for row in rows:
        i=row['raw_row_index']
        if type(i)is not int or i<0 or i in seen or row['parent_id']!=inventory.parent_id:raise ValueError('Unique parent row identity required')
        seen.add(i);source=inventory.provenance.get(row['source_id'])
        if source is None or row['original_fold']!=source['original_fold']or type(row['original_fold'])is not int or row['original_fold']not in (0,1):raise ValueError('Original row/source fold differs')
        if type(row['effective_fold'])is not int or row['effective_fold']not in (-1,row['original_fold']):raise ValueError('Effective fold changed')
        raw={group_key(x)for x in row['raw_joint_targets']};labels={group_key(x)for x in row['alias_union_joint_targets']}
        if not raw or not raw.issubset(labels):raise ValueError('Alias union lost original compatibility')
        weak=inventory.weak_set(sorted(labels));counts['rows']+=1;counts['any_covered']+=weak.any_covered;counts['all_covered']+=weak.all_covered;counts['no_coverage']+=not weak.any_covered;counts['partial_coverage']+=weak.any_covered and not weak.all_covered;counts['ambiguous_coarse_sets']+=len(labels)>1
        for key in weak.missing:missing[key]=missing.get(key,0)+1
    return freeze(dict(counts=counts,missing_groups=[dict(group=list(k),rows=n)for k,n in sorted(missing.items())],fine_chart_truth='unknown',training_admitted=False,catalogue_scope=inventory.status))
