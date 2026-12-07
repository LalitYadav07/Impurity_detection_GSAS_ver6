"""Closed, relocatable symmetry-job contracts; standard library only.

The native scientific image intentionally does not inherit NOVA's UI dependency
stack. Every accepted object is normalized before hashing or execution.
"""
from __future__ import annotations
from fractions import Fraction
import hashlib,json,math,re
from pathlib import PurePosixPath
from ..structural_live.defaults import DEFAULT_CELL_RADIUS, DEFAULT_FIT_SECONDS


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def structural_cell_budget(candidate, policy):
    """Enforce the reviewed expansion before any native preparation."""
    matrix=candidate['transformation_matrix']
    if len(matrix)!=3 or any(len(row)!=3 for row in matrix):
        raise ValueError('A finite nonsingular 3 by 3 child transformation is required')
    a,b,c=matrix
    try:
        if not all(math.isfinite(v) for row in matrix for v in row):raise ValueError
        determinant=abs(a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0]))
        maximum=number(policy['maximum_cell_multiplier'],1,64,integer=True)
    except (TypeError,ValueError):
        raise ValueError('A finite nonsingular child transformation and cell-expansion budget are required') from None
    if not math.isfinite(determinant) or determinant<=1e-12:
        raise ValueError('A finite nonsingular child transformation is required')
    if determinant>maximum+1e-10:
        raise ValueError('Candidate exceeds the declared cell-expansion budget')
    return determinant


def fields(value,required,defaults=None):
    defaults=defaults or {}
    if not isinstance(value,dict):raise ValueError('A contract object must be a JSON object')
    if set(value)-set(required)-set(defaults):raise ValueError('Unknown fields in closed contract: '+str(sorted(set(value)-set(required)-set(defaults))))
    if set(required)-set(value):raise ValueError('Missing contract fields: '+str(sorted(set(required)-set(value))))
    return {**defaults,**value}


def text(value,*,pattern=None,maximum=200):
    if not isinstance(value,str) or not 1<=len(value)<=maximum or any(ord(c)<32 for c in value) or (pattern and not re.fullmatch(pattern,value)):
        raise ValueError('Invalid contract string')
    return value


def number(value,low,high,*,positive=False,integer=False):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not low<=value<=high or (positive and value==low) or (integer and not isinstance(value,int)):
        raise ValueError('Nonfinite, mistyped or out-of-budget contract number')
    return int(value) if integer else float(value)


def boolean(value):
    if type(value) is not bool:raise ValueError('A contract flag must be a JSON boolean')
    return value


def choices(value,allowed):
    if value not in allowed:raise ValueError('Unsupported declared choice: '+str(value))
    return value


def vector(value):
    if not isinstance(value,list) or len(value)!=3:raise ValueError('Three finite components are required')
    return [number(x,-1e8,1e8) for x in value]


def asset(value):
    value=fields(value,['path','sha256']);path=text(value['path'],maximum=500);p=PurePosixPath(path)
    if p.is_absolute() or any(c in path for c in ['\\',':','\x00']) or '..' in p.parts or p.as_posix()!=path:
        raise ValueError('Use a normalized job-relative asset path')
    if p.parts[0] in {'job.json','worker.py','result.json','results','runtime'}:raise ValueError('Asset path is reserved for the job runner')
    return dict(path=path,sha256=text(value['sha256'],pattern=r'[a-f0-9]{64}'))


def validate_candidate(value):
    c=fields(value,['id','transformation_matrix','origin_shift'],dict(magnetic_space_group=None,bns_number=None,bns_lattice='',child=None,modes=[],irrep=None))
    c['id']=text(c['id'],pattern=r'[a-zA-Z0-9:_-]{1,120}')
    t=c['transformation_matrix']
    if not isinstance(t,list) or len(t)!=3:raise ValueError('A candidate has three basis rows')
    t=c['transformation_matrix']=[vector(row) for row in t];c['origin_shift']=vector(c['origin_shift'])
    det=(t[0][0]*(t[1][1]*t[2][2]-t[1][2]*t[2][1])-t[0][1]*(t[1][0]*t[2][2]-t[1][2]*t[2][0])+t[0][2]*(t[1][0]*t[2][1]-t[1][1]*t[2][0]))
    if abs(det)<1e-10:raise ValueError('A candidate basis cannot be singular')
    if c['magnetic_space_group'] is not None:c['magnetic_space_group']=text(c['magnetic_space_group'],pattern=r"[A-Za-z0-9_/'\- ]+")
    if c['bns_lattice']:text(c['bns_lattice'],pattern=r'[A-Za-z]+')
    if c['bns_number'] is not None:c['bns_number']=text(c['bns_number'],pattern=r'[1-9][0-9]{0,2}\.[1-9][0-9]{0,3}')
    if c['child'] is not None:c['child']=asset(c['child'])
    if not isinstance(c['modes'],list) or any(not isinstance(x,str) for x in c['modes']) or len(c['modes'])!=len(set(c['modes'])):raise ValueError('Native mode IDs must be unique')
    c['modes']=[text(x,maximum=300) for x in c['modes']]
    if c['irrep'] is not None:c['irrep']=text(c['irrep'])
    return c


def seed(value):
    defaults=dict(axis='x',magnitude=1.,parent_direction=None,mode_values={})
    if isinstance(value,dict) and 'candidate_ids' in value:defaults['candidate_ids']=None
    if isinstance(value,dict) and 'site_signs' in value:defaults['site_signs']=None
    if isinstance(value,dict) and 'independent_mode_seed' in value:defaults['independent_mode_seed']=None
    s=fields(value,['id'],defaults)
    if 'independent_mode_seed' in s:s['independent_mode_seed']=number(s['independent_mode_seed'],1,2000,integer=True)
    if 'site_signs' in s:
        if not isinstance(s['site_signs'],dict) or not s['site_signs']:raise ValueError('Parent-site signs need an explicit nonempty mapping')
        s['site_signs']={text(k,maximum=100):number(v,-1,1,integer=True) for k,v in s['site_signs'].items()}
        if any(v not in (-1,1) for v in s['site_signs'].values()):raise ValueError('Parent-site signs must be +1 or -1')
    if 'candidate_ids' in s:
        ids=s['candidate_ids']
        if not isinstance(ids,list) or not ids or len(ids)!=len(set(ids)):raise ValueError('A scoped start needs unique candidate IDs')
        s['candidate_ids']=[text(v,pattern=r'[a-zA-Z0-9:_-]{1,120}') for v in ids]
    s['id']=text(s['id'],pattern=r'[a-zA-Z0-9_-]{1,80}');s['axis']=choices(s['axis'],['x','y','z']);s['magnitude']=number(s['magnitude'],0,20,positive=True)
    if s['parent_direction'] is not None:
        s['parent_direction']=vector(s['parent_direction'])
        if sum(v*v for v in s['parent_direction'])<1e-20:raise ValueError('A parent direction must be nonzero')
    if not isinstance(s['mode_values'],dict):raise ValueError('Native mode starts need a keyed object')
    s['mode_values']={text(k,maximum=300):number(v,-2,2) for k,v in s['mode_values'].items()}
    return s


def policy(value):
    defaults=dict(site_policy='all',refine_cell=False,refine_background=False,refine_histogram_scale=False,maximum_cell_relative_change=.02,maximum_angle_change_degrees=3.)
    if isinstance(value,dict) and 'moment_model' in value:defaults['moment_model']='collinear'
    if isinstance(value,dict) and 'magnetic_d_min' in value:defaults['magnetic_d_min']=None
    if isinstance(value,dict) and 'magnetic_optimizer' in value:defaults['magnetic_optimizer']=None
    if isinstance(value,dict) and 'optimizer_iterations' in value:defaults['optimizer_iterations']=None
    if isinstance(value,dict) and 'grouped_surrogate' in value:defaults['grouped_surrogate']=False
    if isinstance(value,dict) and 'structural_optimizer' in value:
        defaults.update(structural_optimizer=None,structural_starts=4,structural_seconds=DEFAULT_FIT_SECONDS,
                        structural_mode_radius=.05,structural_cell_radius=DEFAULT_CELL_RADIUS,structural_recovery_seconds=0.)
    p=fields(value,['cycles','timeout_seconds','maximum_trials','maximum_cell_multiplier','maximum_moment','fit_band_percent','maximum_mode','adequate_rwp_percent'],defaults)
    if 'moment_model' in p:p['moment_model']=choices(p['moment_model'],['collinear','symmetry_allowed'])
    if 'magnetic_d_min' in p:p['magnetic_d_min']=number(p['magnetic_d_min'],0,10)
    validate_optimizer(p)
    if 'structural_optimizer' in p:
        p['structural_optimizer']=choices(p['structural_optimizer'],['prepared_nonlinear'])
        for key,maximum in [('structural_mode_radius',.5),('structural_cell_radius',.02),('structural_seconds',300.)]:
            p[key]=number(p[key],0,maximum,positive=True)
        p['structural_starts']=number(p['structural_starts'],2,16,integer=True)
        p['structural_recovery_seconds']=number(p['structural_recovery_seconds'],0,120)
        if not p['refine_cell'] or not p['refine_background'] or not p['refine_histogram_scale']:
            raise ValueError('Prepared structural search declares cell, common scale and constant background freedom')
    if 'grouped_surrogate' in p:
        p['grouped_surrogate']=boolean(p['grouped_surrogate'])
        if p['grouped_surrogate'] and p.get('magnetic_optimizer')!='profiled_quadratic':
            raise ValueError('Grouped surrogate execution requires the full-basis profiled optimizer')
    for k,lo,hi in [('cycles',1,100),('timeout_seconds',1,3600),('maximum_trials',1,2000),('maximum_cell_multiplier',1,64)]:p[k]=number(p[k],lo,hi,integer=True)
    for k,hi in [('maximum_moment',20),('maximum_mode',2),('adequate_rwp_percent',100),('maximum_cell_relative_change',.1),('maximum_angle_change_degrees',10)]:p[k]=number(p[k],0,hi,positive=True)
    p['fit_band_percent']=number(p['fit_band_percent'],0,10);p['site_policy']=choices(p['site_policy'],['all','any'])
    for k in ['refine_cell','refine_background','refine_histogram_scale']:p[k]=boolean(p[k])
    return p


def validate_optimizer(settings):
    """Validate optional solver fields without inserting legacy defaults."""
    optimizer=settings.get('magnetic_optimizer','gsas_hessian')
    choices(optimizer,['gsas_hessian','profiled_quadratic'])
    if optimizer=='profiled_quadratic':
        if 'optimizer_iterations' not in settings:raise ValueError('Profiled optimizer requires an explicit iteration budget')
        settings['optimizer_iterations']=number(settings['optimizer_iterations'],1,200,integer=True)
        if settings.get('moment_model')!='symmetry_allowed':raise ValueError('Profiled optimizer requires symmetry_allowed moments')
    elif 'optimizer_iterations' in settings:
        raise ValueError('Optimizer iterations apply only to the profiled optimizer; GSAS uses cycles')
    return settings


def validate_protocol(value):
    defaults=dict(schema='radar-symmetry-protocol/v1',sites=[])
    if isinstance(value,dict) and 'acquisition_id' in value:defaults['acquisition_id']=None
    if isinstance(value,dict) and 'template_sha256' in value:defaults['template_sha256']=None
    if isinstance(value,dict) and 'structural_reference' in value:defaults['structural_reference']=None
    p=fields(value,['kind','source','parent_phase','histogram','parent_setting_sha256','magnetic_function_sha256','implementation_sha256','catalog','k','candidates','seeds','policy'],defaults)
    if 'acquisition_id' in p:p['acquisition_id']=text(p['acquisition_id'],maximum=300)
    if 'template_sha256' in p:p['template_sha256']=text(p['template_sha256'],pattern=r'[a-f0-9]{64}')
    choices(p['schema'],['radar-symmetry-protocol/v1']);choices(p['kind'],['magnetic','structural'])
    for name in ['source','catalog']:p[name]=asset(p[name])
    for name in ['parent_phase','histogram']:p[name]=text(p[name])
    for name in ['parent_setting_sha256','magnetic_function_sha256','implementation_sha256']:p[name]=text(p[name],pattern=r'[a-f0-9]{64}')
    if not isinstance(p['k'],list) or len(p['k'])!=3 or any(not isinstance(x,str) for x in p['k']):raise ValueError('A single k-vector needs three exact rational strings')
    if any(Fraction(v).denominator>96 for v in p['k']):raise ValueError('Commensurate denominator budget exceeded')
    p['k']=[str(Fraction(v)) for v in p['k']]
    if not isinstance(p['candidates'],list) or not 1<=len(p['candidates'])<=500:raise ValueError('Invalid finite candidate set')
    # Structural seeds are candidate-specific: 50 children with two signs
    # require 100 seed records, rather than a shared magnetic start grid.
    normalized_policy=policy(p['policy'])
    seed_limit=2000 if p['kind']=='structural' or normalized_policy.get('moment_model')=='symmetry_allowed' else 64
    if not isinstance(p['seeds'],list) or not 1<=len(p['seeds'])<=seed_limit:raise ValueError('Invalid finite start set')
    p['candidates']=[validate_candidate(c) for c in p['candidates']];p['seeds']=[seed(s) for s in p['seeds']];p['policy']=normalized_policy
    if p['kind']!='magnetic' and any(key in p['policy'] for key in ('magnetic_optimizer','optimizer_iterations')):
        raise ValueError('Magnetic optimizer fields cannot apply to structural protocols')
    if p['kind']!='structural' and 'structural_optimizer' in p['policy']:
        raise ValueError('Structural optimizer fields cannot apply to magnetic protocols')
    if 'structural_reference' in p:
        p['structural_reference']=asset(p['structural_reference'])
        if p['kind']!='structural' or p['policy'].get('structural_optimizer')!='prepared_nonlinear':
            raise ValueError('Separate parent reference requires the prepared structural backend')
        if p['structural_reference']['path'] in {p['source']['path'],p['catalog']['path']}:
            raise ValueError('Parent reference and target observation assets must be distinct')
    if p['policy'].get('magnetic_optimizer')=='profiled_quadratic':
        if p['kind']!='magnetic':
            raise ValueError('Profiled optimizer supports magnetic protocols only')
    if len({c['id'] for c in p['candidates']})!=len(p['candidates']) or len({s['id'] for s in p['seeds']})!=len(p['seeds']):raise ValueError('Candidate and seed IDs must be unique')
    candidate_ids={c['id'] for c in p['candidates']}
    if any(set(s.get('candidate_ids',candidate_ids))-candidate_ids for s in p['seeds']):raise ValueError('A start references an undiscovered candidate')
    if any(not any(c['id'] in s.get('candidate_ids',candidate_ids) for s in p['seeds']) for c in p['candidates']):raise ValueError('Every declared candidate needs a finite start')
    trial_count = sum(1 for _ in iter_trials(p))
    if trial_count > p['policy']['maximum_trials']:
        raise ValueError(
            f"Finite trial budget exceeded: {trial_count} candidate/start combinations per scan "
            f"requested; the limit is {p['policy']['maximum_trials']}. "
            "Select fewer models or starting directions; this reduces search coverage. "
            "Changing the worker count does not change this limit."
        )
    if p['source']['path']==p['catalog']['path']:raise ValueError('Source and catalog are distinct assets')
    if not isinstance(p['sites'],list):raise ValueError('Magnetic sites must be a list')
    sites=[]
    for s in p['sites']:
        s=fields(s,['label','form_factor','lande_g']);s['label']=text(s['label'],maximum=100);s['form_factor']=text(s['form_factor'],pattern=r'[A-Z][a-z]?(?:[+-][1-9])?');s['lande_g']=number(s['lande_g'],0,10,positive=True);sites.append(s)
    p['sites']=sites
    if any('independent_mode_seed' in s for s in p['seeds']) and (p['kind']!='magnetic' or p['policy'].get('moment_model')!='symmetry_allowed'):
        raise ValueError('Independent child-orbit starts require the symmetry-allowed magnetic model')
    if p['kind']=='magnetic':
        if not sites or len({s['label'] for s in sites})!=len(sites):raise ValueError('Select unique magnetic sites and form factors')
        if any(not c['magnetic_space_group'] or c['child'] or c['modes'] for c in p['candidates']):raise ValueError('Magnetic candidates require native MSG records')
        if p['policy']['refine_cell']:raise ValueError('Magnetic screening holds nuclear geometry fixed; only an explicitly declared common histogram scale and existing background coefficients may vary')
        if any(s['mode_values'] or s['magnitude']>p['policy']['maximum_moment'] for s in p['seeds']):raise ValueError('Invalid magnetic start or moment ceiling')
        if any(set(s.get('site_signs',{}))-{site['label'] for site in sites} for s in p['seeds']):raise ValueError('A start gives a sign to an unselected magnetic site')
        for form in {s['form_factor'] for s in sites}:
            if len({s['lande_g'] for s in sites if s['form_factor']==form})!=1:raise ValueError('Native Lande g is shared by each form-factor species')
    else:
        for candidate in p['candidates']:structural_cell_budget(candidate,p['policy'])
        if any(s.get('site_signs') for s in p['seeds']):raise ValueError('Parent-site moment signs are magnetic-only')
        prepared=p['policy'].get('structural_optimizer')=='prepared_nonlinear'
        if sites or any(c['magnetic_space_group'] or not c['child'] or (not c['modes'] and not prepared) for c in p['candidates']):raise ValueError('Structural candidates need authoritative displacement-mode CIFs')
        if any(abs(v)>p['policy']['maximum_mode'] for s in p['seeds'] for v in s['mode_values'].values()):raise ValueError('A displacement-mode start exceeds its bound')
    return p


def trial_id(protocol,candidate,seed):return digest(dict(protocol=digest(protocol),candidate=candidate,seed=seed))[:24]


def iter_trials(protocol):
    """Different OPDs can have different native mode sets and finite starts."""
    for candidate in protocol['candidates']:
        for start in protocol['seeds']:
            if 'candidate_ids' not in start or candidate['id'] in start['candidate_ids']:yield candidate,start
