import copy
from dataclasses import replace
import math
import numpy as np
import pytest
from gpx_recipe.preparation import p1_neutron_structure_factors as m


def seal(data):
    c=data['contract']
    c['scattering_inputs_sha256']=m.scattering_identity(histogram_type=c['histogram_type'],
        isotope_table_sha256=c['isotope_table_sha256'],wavelengths=data['wavelengths'],
        coherent_lengths=data['coherent_lengths'],real_corrections=data['real_corrections'],
        imaginary_lengths=data['imaginary_lengths'])
    return data


def fixture(kind='PNT'):
    h=np.array([[1,0,0],[0,1,1],[1,1,0],[2,-1,1],[-1,2,1]],np.float64)
    g=np.array([[.04,.002,0],[.002,.09,.003],[0,.003,.16]],np.float64)
    d=1/np.sqrt(np.einsum('hi,ij,hj->h',h,g,h))
    wave=np.array([.8,1.1,1.5,2.3,3.4] if kind=='PNT' else [1.54],np.float64)
    fp=np.array([[.2*w,-.1*w]for w in wave],np.float64)
    fpp=np.array([[.3+.1*w,-.2+.03*w]for w in wave],np.float64)
    if kind=='PNC':fp,fpp=fp[0],fpp[0]
    data=dict(hkl=h,dspacing=d,reciprocal_metric=g,
        site_elements=np.array([0,1,0],np.int64),multiplicities=np.ones(3),
        occupancies=np.array([.8,1.,.6]),uiso=np.array([.005,.01,.003]),
        uij=np.array([[.01,.02,.03,.002,.001,.0005],[.003,.006,.008,-.0002,0,.0003],[0,0,0,0,0,0]]),
        wavelengths=wave,coherent_lengths=np.array([-.3742,.5803]),
        real_corrections=fp,imaginary_lengths=fpp,bab_a=.015,bab_u=.2,
        contract=dict(histogram_type=kind,space_group='P 1',operations=copy.deepcopy(m.OPERATIONS),
            inversion=False,spherical_harmonics_empty=True,magnetic=False,
            native_function_sha256=m.NATIVE_FUNCTION_SHA256,get_blvalues_sha256=m.GET_BLVALUES_SHA256,
            resonance_function_sha256=m.RESONANCE_SHA256[kind],source_binding_sha256='a'*64,
            isotope_table_sha256='b'*64,scattering_capture_sha256='c'*64,
            scattering_inputs_sha256='d'*64,units=copy.deepcopy(m.UNITS),thermal_model='GSAS-II-Uiso-plus-Uij'))
    xyz=np.array([[[.12,.21,.35],[.47,.62,.81],[.21,.54,.01]],
                  [[.13,.20,.36],[.46,.63,.80],[.26,.50,.11]]],np.float64)
    return seal(data),xyz


def scalar_reference(data,xyz):
    """Direct scalar native four-square formula; no batched implementation call."""
    f2=np.zeros((len(xyz),len(data['hkl'])));phase=np.zeros_like(f2)
    ast=[math.sqrt(float(data['reciprocal_metric'][i,i]))for i in range(3)]
    kind=data['contract']['histogram_type']
    for s,positions in enumerate(xyz):
        for j,(h,d) in enumerate(zip(data['hkl'],data['dspacing'])):
            sums=[[],[],[],[]]
            q=2*math.pi**2/float(d)**2
            for i,pos in enumerate(positions):
                e=data['site_elements'][i]
                fp=data['real_corrections'][e]if kind=='PNC'else data['real_corrections'][j,e]
                im=data['imaginary_lengths'][e]if kind=='PNC'else data['imaginary_lengths'][j,e]
                u=data['uij'][i];ut=[[u[0],u[3],u[4]],[u[3],u[1],u[5]],[u[4],u[5],u[2]]]
                ai=-2*math.pi**2*math.fsum(float(h[k])*ast[k]*float(ut[k][l])*ast[l]*float(h[l])for k in range(3)for l in range(3))
                iso=-q*float(data['uiso'][i])
                thermal=(math.exp(iso)if iso<1 else 1)*(math.exp(ai)if ai<1 else 1)
                thermal*=float(data['multiplicities'][i])*(float(data['occupancies'][i])or 1e-8)
                real=(float(data['coherent_lengths'][e])+float(fp)-float(data['bab_a'])*math.exp(-float(data['bab_u'])*q))*thermal
                imag=float(im)*thermal
                arg=2*math.pi*math.fsum(float(h[k])*float(pos[k])for k in range(3))
                co,si=math.cos(arg),math.sin(arg)
                for a,v in zip(sums,[real*co,-imag*si,real*si,imag*co]):a.append(v)
            a,b,c,d=map(math.fsum,sums)
            f2[s,j]=(a*a+b*b)+(c*c+d*d);phase[s,j]=math.degrees(math.atan2(c,a))
    return f2,phase


@pytest.mark.parametrize('kind',['PNC','PNT'])
def test_all_captured_terms_match_direct_four_square_formula(kind):
    d,x=fixture(kind);r=m.evaluate(m.prepare(**d),x,chunk_size=2);f,p=scalar_reference(d,x)
    np.testing.assert_allclose(r['f2'],f,rtol=5e-13,atol=1e-13)
    np.testing.assert_allclose(r['phase_degrees'],p,rtol=5e-13,atol=1e-11)
    assert not r['native_equivalence_qualified'] and r['native_calls']==0


def test_complex_coherent_terms_are_not_generic_complex_modulus_squared():
    d,_=fixture('PNC');d.update(hkl=np.array([[1.,0,0]]),dspacing=np.array([1.]),
        reciprocal_metric=np.eye(3),site_elements=np.array([0,1],np.int64),
        multiplicities=np.ones(2),occupancies=np.ones(2),uiso=np.zeros(2),uij=np.zeros((2,6)),
        coherent_lengths=np.ones(2),real_corrections=np.zeros(2),imaginary_lengths=np.array([1.,-1.]),bab_a=0.)
    x=np.array([[[0.,0,0],[.25,0,0]]]);seal(d)
    r=m.evaluate(m.prepare(**d),x)['f2'][0,0]
    assert r==pytest.approx(4.)
    assert abs((1+1j)+(1-1j)*1j)**2==pytest.approx(8.)


def resonance_at(w):
    # Scalar toy BW-LS values, independent of the vectorized SF implementation.
    e=81.80703/w**2;re,im,e0,g,a,e1,b,e2=.06,.09,50.,3.,.2,30.,.1,20.
    t0,t1,t2=e-e0,e-e1,e-e2
    q0,q1,q2=t0*t0+g*g/4,t1*t1+g*g/4,t2*t2+g*g/4
    return -.12+re*(t0/q0+a*t1/q1+b*t2/q2),im*(1/q0+a/q1+b/q2)


@pytest.mark.parametrize('kind',['PNC','PNT'])
def test_wavelength_dependent_resonance_is_retained(kind):
    d,x=fixture(kind)
    rows=[resonance_at(float(w))for w in d['wavelengths']]
    fp=np.array([[r[0],0]for r in rows]);im=np.array([[r[1],.02]for r in rows])
    d['real_corrections']=fp if kind=='PNT'else fp[0]
    d['imaginary_lengths']=im if kind=='PNT'else im[0];seal(d)
    r=m.evaluate(m.prepare(**d),x);expected,_=scalar_reference(d,x)
    np.testing.assert_allclose(r['f2'],expected,rtol=5e-13,atol=1e-13)
    zero=copy.deepcopy(d);zero['real_corrections']*=0;zero['imaginary_lengths']*=0;seal(zero)
    assert not np.allclose(r['f2'],m.evaluate(m.prepare(**zero),x)['f2'])


@pytest.mark.parametrize('kind',['PNC','PNT'])
def test_batch_chunks_and_rigid_origin_shift(kind):
    d,x=fixture(kind);c=m.prepare(**d);a=m.evaluate(c,x,chunk_size=1)
    b=m.evaluate(c,x,chunk_size=100);shift=m.evaluate(c,x+np.array([.123,.234,.345]))
    np.testing.assert_allclose(a['f2'],b['f2'],rtol=1e-14,atol=1e-14)
    np.testing.assert_allclose(a['f2'],shift['f2'],rtol=5e-13,atol=1e-13)
    for i in range(2):np.testing.assert_allclose(m.evaluate(c,x[i:i+1])['f2'][0],a['f2'][i],rtol=1e-14,atol=1e-14)


def test_native_zero_occupancy_and_thermal_clamp():
    d,x=fixture();d['occupancies'][0]=0.;d['uiso'][1]=-100.;d['uij'][1,:3]=-100.
    r=m.evaluate(m.prepare(**d),x);expected,_=scalar_reference(d,x)
    np.testing.assert_allclose(r['f2'],expected,rtol=5e-13,atol=1e-13)


@pytest.mark.parametrize('field',['wavelengths','coherent_lengths','real_corrections','imaginary_lengths'])
def test_changed_captured_scattering_input_rejected(field):
    d,_=fixture();d[field].flat[0]+=.001
    with pytest.raises(ValueError,match='packet changed'):m.prepare(**d)


@pytest.mark.parametrize('kind',['PNC','PNT'])
def test_probe_specific_layout_is_required(kind):
    d,_=fixture(kind);d['real_corrections']=d['real_corrections'].T if kind=='PNT'else d['real_corrections'][None,:]
    with pytest.raises(ValueError):m.prepare(**d)


@pytest.mark.parametrize('change',['type','native','base_source','resonance_source','capture','units','magnetic','symmetry','extra'])
def test_explicit_contract_guards(change):
    d,_=fixture();c=d['contract']
    if change=='type':c['histogram_type']='PXC'
    elif change=='native':c['native_function_sha256']='0'*64
    elif change=='base_source':c['get_blvalues_sha256']='0'*64
    elif change=='resonance_source':c['resonance_function_sha256']=m.RESONANCE_SHA256['PNC']
    elif change=='capture':c['scattering_capture_sha256']='unknown'
    elif change=='units':c['units']['scattering_length']='fm'
    elif change=='magnetic':c['magnetic']=True
    elif change=='symmetry':c['inversion']=True
    else:c['default_resonance']='zero'
    with pytest.raises(ValueError):m.prepare(**d)


@pytest.mark.parametrize('change',['metric','fractional_hkl','occupancy','multiplicity','ADP_dtype','ADP_mask','nonfinite','lambda'])
def test_layout_cell_and_thermal_input_guards(change):
    d,_=fixture()
    if change=='metric':d['reciprocal_metric'][0,0]*=2
    elif change=='fractional_hkl':d['hkl'][0,0]=.5
    elif change=='occupancy':d['occupancies'][0]=1.1
    elif change=='multiplicity':d['multiplicities'][0]=2.
    elif change=='ADP_dtype':d['uij']=d['uij'].astype(np.float32)
    elif change=='ADP_mask':d['uiso']=np.ma.array(d['uiso'],mask=[False,False,False])
    elif change=='nonfinite':d['uij'][0,0]=np.inf
    else:d['wavelengths'][0]=0
    with pytest.raises(ValueError):m.prepare(**d)


def test_context_arrays_are_immutable_and_inputs_unchanged():
    d,x=fixture();old=copy.deepcopy(d);oldx=x.copy();c=m.prepare(**d);m.evaluate(c,x)
    for k,v in d.items():
        if isinstance(v,np.ndarray):np.testing.assert_array_equal(v,old[k])
    np.testing.assert_array_equal(x,oldx)
    with pytest.raises(ValueError):c.bij.flags.writeable=True
    d['real_corrections']*=0
    np.testing.assert_array_equal(c.real_corrections,old['real_corrections'])


@pytest.mark.parametrize('field',['metric','ADP','resonance','metadata'])
def test_changed_context_cannot_keep_identity(field):
    d,x=fixture();c=m.prepare(**d)
    if field=='metric':c=replace(c,metric=np.frombuffer((c.metric*2).tobytes(),np.float64).reshape(3,3))
    elif field=='ADP':c=replace(c,uiso=np.frombuffer((c.uiso*2).tobytes(),np.float64))
    elif field=='resonance':c=replace(c,real_corrections=np.frombuffer((c.real_corrections*0).tobytes(),np.float64).reshape(c.real_corrections.shape))
    else:c=replace(c,metadata_json=c.metadata_json.replace(b'angstrom',b'nanometre'))
    with pytest.raises(ValueError):m.evaluate(c,x)


def test_resource_and_position_guards():
    d,x=fixture();c=m.prepare(**d)
    with pytest.raises(ValueError,match='Workspace'):m.evaluate(c,x,workspace_bytes=1)
    with pytest.raises(ValueError):m.evaluate(c,x.astype(np.float32))
    x[0,0,0]=np.nan
    with pytest.raises(ValueError):m.evaluate(c,x)
