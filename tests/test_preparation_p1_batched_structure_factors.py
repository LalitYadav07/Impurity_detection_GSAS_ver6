import copy
from dataclasses import replace
import math
import numpy as np
import pytest
from gpx_recipe.preparation import p1_batched_structure_factors as m


def fixture():
    h=np.array([[1,0,0],[0,1,1],[1,1,0],[2,-1,1],[-1,2,1]],dtype=np.float64)
    g=np.array([[.04,.002,0],[.002,.09,.003],[0,.003,.16]],dtype=np.float64)
    d=1/np.sqrt(np.einsum('hi,ij,hj->h',h,g,h))
    data=dict(hkl=h,dspacing=d,reciprocal_metric=g,
        form_factors=np.column_stack((5*np.exp(-.1/d**2),8*np.exp(-.2/d**2))),
        site_elements=np.array([0,1],np.int64),multiplicities=np.ones(2),
        occupancies=np.array([.8,1.]),uiso=np.array([.005,.01]),
        uij=np.array([[.01,.02,.03,.002,.001,.0005],[.003,.006,.008,-.0002,0,.0003]]),
        fp=np.array([.2,-.1]),fpp=np.array([.3,.7]),bab_a=.15,bab_u=.2,
        contract=dict(histogram_type='PXC',space_group='P 1',inversion=False,
            spherical_harmonics_empty=True,native_function_sha256=m.NATIVE_FUNCTION_SHA256,
            source_binding_sha256='a'*64,
            operations=[dict(rotation=np.eye(3,dtype=int).tolist(),translation=[0,0,0])]))
    xyz=np.array([[[.12,.21,.35],[.47,.62,.81]],[[.13,.20,.36],[.46,.63,.80]]])
    return data,xyz


def scalar_reference(data,xyz):
    """Independent scalar sums, retaining native four-component semantics."""
    answer=np.zeros((len(xyz),len(data['hkl'])))
    phases=np.zeros_like(answer)
    ast=[math.sqrt(float(data['reciprocal_metric'][i,i]))for i in range(3)]
    for s,state in enumerate(xyz):
        for j,(h,d) in enumerate(zip(data['hkl'],data['dspacing'])):
            qfactor=8*math.pi**2/(2*float(d))**2
            values=[[],[],[],[]]
            for atom,pos in enumerate(state):
                phase=2*math.pi*math.fsum(float(h[k])*float(pos[k])for k in range(3))
                u=data['uij'][atom]
                matrix=[[u[0],u[3],u[4]],[u[3],u[1],u[5]],[u[4],u[5],u[2]]]
                exponent=-2*math.pi**2*math.fsum(float(h[k])*ast[k]*float(matrix[k][l])*ast[l]*float(h[l])for k in range(3)for l in range(3))
                iso=-qfactor*float(data['uiso'][atom])
                thermal=(math.exp(iso)if iso<1 else 1)*(math.exp(exponent)if exponent<1 else 1)
                occ=float(data['occupancies'][atom])or 1e-8
                thermal*=float(data['multiplicities'][atom])*occ
                bab=float(data['bab_a'])*math.exp(-float(data['bab_u'])*qfactor)
                real=(float(data['form_factors'][j,data['site_elements'][atom]])+float(data['fp'][atom])-bab)*thermal
                imag=float(data['fpp'][atom])*thermal
                co,si=math.cos(phase),math.sin(phase)
                for target,v in zip(values,[real*co,-imag*si,real*si,imag*co]):target.append(v)
            a,b,c,d=map(math.fsum,values)
            answer[s,j]=(a*a+b*b)+(c*c+d*d)
            phases[s,j]=math.degrees(math.atan2(c,a))
    return answer,phases


def test_all_native_terms_match_independent_scalar_reference():
    data,x=fixture();result=m.evaluate(m.prepare(**data),x,chunk_size=2)
    f2,phase=scalar_reference(data,x)
    np.testing.assert_allclose(result['f2'],f2,rtol=3e-13,atol=1e-13)
    np.testing.assert_allclose(result['phase_degrees'],phase,rtol=1e-13,atol=1e-11)
    assert not result['native_equivalence_qualified'] and result['native_calls']==0


def test_chunk_and_state_batching_are_consistent():
    data,x=fixture();c=m.prepare(**data);one=m.evaluate(c,x,chunk_size=1)
    large=m.evaluate(c,x,chunk_size=100)
    np.testing.assert_allclose(one['f2'],large['f2'],rtol=1e-14,atol=1e-14)
    for i in range(len(x)):
        single=m.evaluate(c,x[i:i+1],chunk_size=3)
        np.testing.assert_allclose(single['f2'][0],one['f2'][i],rtol=1e-14,atol=1e-14)


def test_rigid_translation_preserves_powder_intensity():
    data,x=fixture();c=m.prepare(**data);a=m.evaluate(c,x)
    b=m.evaluate(c,x+np.array([.123,.271,.419]))
    np.testing.assert_allclose(a['f2'],b['f2'],rtol=3e-13,atol=1e-13)


def test_zero_occupancy_and_native_exponent_clamp():
    data,x=fixture();data['occupancies'][0]=0;data['uiso'][1]=-100
    data['uij'][1,:3]=-100
    answer=m.evaluate(m.prepare(**data),x)
    expected,_=scalar_reference(data,x)
    np.testing.assert_allclose(answer['f2'],expected,rtol=3e-13,atol=1e-13)


def test_inputs_are_unchanged_and_frozen_context_cannot_be_mutated():
    data,x=fixture();old=copy.deepcopy(data);oldx=x.copy();c=m.prepare(**data);m.evaluate(c,x)
    for key,value in data.items():
        if isinstance(value,np.ndarray):np.testing.assert_array_equal(value,old[key])
    np.testing.assert_array_equal(x,oldx)
    with pytest.raises(ValueError):c.hkl.flags.writeable=True


@pytest.mark.parametrize('change',['symmetry','inversion','harmonics','source','dtype','metric','index','multiplicity','empty_hkl'])
def test_unqualified_scope_or_invalid_arrays_are_rejected(change):
    data,_=fixture()
    if change=='symmetry':data['contract']['space_group']='P -1'
    elif change=='inversion':data['contract']['inversion']=True
    elif change=='harmonics':data['contract']['spherical_harmonics_empty']=False
    elif change=='source':data['contract']['native_function_sha256']='0'*64
    elif change=='dtype':data['hkl']=data['hkl'].astype(np.float32)
    elif change=='metric':data['reciprocal_metric'][0,0]=-1
    elif change=='index':data['site_elements'][0]=8
    elif change=='multiplicity':data['multiplicities'][0]=2
    else:data['hkl'][0]=0
    with pytest.raises(ValueError):m.prepare(**data)


def test_workspace_and_nonfinite_positions_are_rejected():
    data,x=fixture();c=m.prepare(**data)
    with pytest.raises(ValueError,match='Workspace'):m.evaluate(c,x,workspace_bytes=1)
    x[0,0,0]=np.nan
    with pytest.raises(ValueError):m.evaluate(c,x)


@pytest.mark.parametrize('field',['weights','binding','metadata'])
def test_replaced_context_cannot_reuse_old_identity(field):
    data,x=fixture();c=m.prepare(**data)
    if field=='weights':
        changed=np.frombuffer((c.weights*0).tobytes(),dtype=np.float64)
        c=replace(c,weights=changed)
    elif field=='binding':c=replace(c,source_binding_sha256='b'*64)
    else:c=replace(c,metadata_json=c.metadata_json.replace(b'P 1',b'P-1'))
    with pytest.raises(ValueError):m.evaluate(c,x)
