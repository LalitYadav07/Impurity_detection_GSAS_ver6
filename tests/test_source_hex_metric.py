from fractions import Fraction as F
import hashlib,json,math
import numpy as np
import pytest
from benchmarks.structural_campaign import source_metric_geometry as a
from benchmarks.structural_campaign import source_hex_metric as H

def ref(raw,name):return dict(path=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def blob(v):return json.dumps(v,sort_keys=True,allow_nan=False).encode()
def fixture(length='2.963627(4)',b=None,c='15.77538(3)',angles=('90','90','120')):
    b=length if b is None else b
    raw=f'''data_synthetic
_cell_length_a {length}
_cell_length_b {b}
_cell_length_c {c}
_cell_angle_alpha {angles[0]}
_cell_angle_beta {angles[1]}
_cell_angle_gamma {angles[2]}
loop_
_symmetry_equiv_pos_as_xyz
'x,y,z'
'-y,x-y,z'
'-x+y,-x,z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_symmetry_multiplicity
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Si1 Si 1 0 0 0 1 .01
'''.encode()
    sr=ref(raw,'synthetic.cif');parent=a.parent(raw,sr['sha256'])
    frame=dict(source_sha256=sr['sha256'],lattice=a.lattice(parent['cell']).tolist(),positions=[['0','0','0']],rotations=[x['rotation']for x in parent['operations']],translations=[x['translation']for x in parent['operations']],preserved_metadata='unchanged')
    fr=blob(frame);fref=ref(fr,'frame.json');mapping=dict(schema=H.MAP_SCHEMA,source=sr,frame=fref,basis_columns=[['1','0','0'],['0','1','0'],['0','0','1']],origin=['0']*3,lattice_producer=dict(name=H.PRODUCER,function_sha256=H.PRODUCER_SHA256));mr=blob(mapping)
    return raw,sr,fr,fref,mr,ref(mr,'map.json')
def replace_json(values,index,change):
    args=list(values);v=json.loads(args[index]);change(v);args[index]=blob(v);args[index+1]=ref(args[index],args[index+1]['path']);return tuple(args)

def test_exact_metric_and_certified_rounding_preserve_source_frame():
    args=fixture();before=tuple(args);w=H.create(*args);g=w.validate(*args);d=w.to_dict();aa=F(2963627,1000000);cc=F(788769,50000)
    assert g==((aa*aa,-aa*aa/2,0),(-aa*aa/2,aa*aa,0),(0,0,cc*cc))
    assert tuple(args)==before and d['original_frame_bytes_unchanged']and d['complete_Seitz_isometry_exact']
    stored=np.array(json.loads(args[2])['lattice']);sg=tuple(tuple(F.from_float(float(v))for v in row)for row in stored);sg=a.multiply(sg,a.transpose(sg));ops=a.inv._operations(a.parent(args[0],args[1]['sha256'])['operations'])
    assert any(a.multiply(a.transpose(r),a.multiply(sg,r))!=sg for r,_ in ops)
    rc=d['reconstruction']
    for row in rc['cartesian_entries']:
        for q in row:
            lo,hi=F(q['low']),F(q['high']);center=F.from_float(q['value']);assert max(abs(center-lo),abs(center-hi))<=F(q['absolute_error_bound'])
            if 'radicand'in q:assert lo*lo<=F(q['radicand'])<=hi*hi
    literal=tuple(tuple(F.from_float(v)for v in row)for row in rc['rounded_cartesian']);gg=a.multiply(literal,a.transpose(literal))
    for i in range(3):
        for j in range(3):assert abs(gg[i][j]-g[i][j])<=F(rc['gram_error_bounds'][i][j])
    assert not d['feature_encoding_qualified']and not d['native_qualified']and not d['training_admitted']

@pytest.mark.parametrize('change',[lambda x:x['lattice'][1].__setitem__(0,x['lattice'][1][0]+1e-8),lambda x:x['lattice'][0].__setitem__(0,x['lattice'][0][0]*1.00001)])
def test_real_shear_or_strain_is_not_repaired(change):
    args=replace_json(fixture(),2,change);args=replace_json(args,4,lambda m:m.__setitem__('frame',args[3]))
    with pytest.raises(ValueError,match='producer replay'):H.create(*args)

@pytest.mark.parametrize('angles',[('90','90','119.999999'),('89.99999','90','120'),('90','91','120'),('90','90','90')])
def test_nonhex_source_rejected(angles):
    with pytest.raises(ValueError,match='hexagonal'):H.create(*fixture(angles=angles))

def test_unequal_lengths_rejected_even_when_close():
    with pytest.raises(ValueError,match='hexagonal'):H.create(*fixture(b='2.96362700000001'))

@pytest.mark.parametrize('which',[0,2,4])
def test_wrong_byte_hash_rejected(which):
    args=list(fixture());args[which]+=b' '
    with pytest.raises(ValueError,match='reference'):H.create(*args)

@pytest.mark.parametrize('mutation',[lambda m:m['basis_columns'][0].__setitem__(1,'1'),lambda m:m['origin'].__setitem__(2,'1'),lambda m:m['lattice_producer'].__setitem__('function_sha256','0'*64)])
def test_wrong_basis_origin_or_producer_rejected(mutation):
    with pytest.raises(ValueError):H.create(*replace_json(fixture(),4,mutation))

def test_incomplete_seitz_rejected_after_rebinding():
    args=replace_json(fixture(),2,lambda f:(f['rotations'].pop(),f['translations'].pop()));args=replace_json(args,4,lambda m:m.__setitem__('frame',args[3]))
    with pytest.raises(ValueError):H.create(*args)

def test_operation_order_preserves_metric_but_not_bound_identity():
    one=fixture();two=replace_json(one,2,lambda f:(f['rotations'].reverse(),f['translations'].reverse()));two=replace_json(two,4,lambda m:m.__setitem__('frame',two[3]));w1,w2=H.create(*one),H.create(*two)
    assert w1.validate(*one)==w2.validate(*two)and w1.sha256!=w2.sha256
    with pytest.raises(ValueError):w1.validate(*two)

def test_forged_witness_rejected():
    args=fixture();w=H.create(*args);d=w.to_dict();d['direct_metric'][0][0]='1';forged=H.SourceHexMetric(*[args[i]for i in(0,2,4)],blob(d))
    with pytest.raises(ValueError):forged.validate(*args)

def test_sqrt_enclosure_exact_irrational_and_ties_even():
    for v in(F(0),F(9,4),F(3),F(2,10**40),F(10**12)):
        q=H._sqrt_round(v);lo,hi=F(q['low']),F(q['high']);assert lo*lo<=v<=hi*hi and float(lo)==q['value']==float(hi)
    mid=(F(1)+F.from_float(math.nextafter(1.,math.inf)))/2
    assert H._rational_round(mid)['value']==1. and H._sqrt_round(mid*mid)['value']==1.

def test_duplicate_json_and_boolean_lattice_rejected():
    args=list(fixture());args[2]=args[2][:-1]+b',"source_sha256":"x"}';args[3]=ref(args[2],'frame.json')
    with pytest.raises(ValueError,match='Duplicate'):H.create(*args)
    args=replace_json(fixture(),2,lambda f:f['lattice'][0].__setitem__(0,True));args=replace_json(args,4,lambda m:m.__setitem__('frame',args[3]))
    with pytest.raises(ValueError,match='Finite original'):H.create(*args)


@pytest.mark.parametrize('mutation',[lambda m:m['basis_columns'][0].__setitem__(1,1e-14),lambda m:m['origin'].__setitem__(2,1e-14)])
def test_floating_map_near_zero_is_never_snapped(mutation):
    with pytest.raises(ValueError):H.create(*replace_json(fixture(),4,mutation))


@pytest.mark.parametrize('origin',['000',{'0':0,'00':0,'000':0},[0,0],[0,0,0,0]])
def test_origin_requires_explicit_three_entry_list(origin):
    with pytest.raises(ValueError,match='three-entry'):
        H.create(*replace_json(fixture(),4,lambda m:m.__setitem__('origin',origin)))
