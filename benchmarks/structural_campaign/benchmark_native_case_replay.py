"""One-shot synthetic public-package smoke/benchmark; no native engine or data."""
from pathlib import Path
import argparse,json,math
import numpy as np
from gpx_recipe.preparation import completed_native_case as C,native_case_replay as R,native_window_store as W


def synthetic_values(root):
    hkl=np.array([[1.,0.,0.],[2.,0.,0.]])
    fields=dict(hkl=hkl,dspacing=np.array([1.,.5]),reciprocal_metric=np.eye(3),form_factors=np.ones((2,1)),site_elements=np.zeros(2,np.int64),multiplicities=np.ones(2),occupancies=np.ones(2),uiso=np.zeros(2),uij=np.zeros((2,6)),fp=np.zeros(2),fpp=np.zeros(2),bab_a=0.,bab_u=0.,species=['X','X'],contract=dict(histogram_type='PXC',space_group='P 1',inversion=False,spherical_harmonics_empty=True,native_function_sha256=R.sf.NATIVE_FUNCTION_SHA256,source_binding_sha256='a'*64,operations=[dict(rotation=np.eye(3,dtype=int).tolist(),translation=[0,0,0])]))
    positions=np.array([[[0.,0.,0.],[.25,0.,0.]],[[0.,0.,0.],[.3,0.,0.]]])
    f2=np.array([[2+2*math.cos(2*math.pi*h*x) for h in [1,2]]for x in [.25,.3]])
    layout=np.array([[0,0,3],[1,2,5]],np.int64);kernels=[np.array([.2,.6,.2],np.float32),np.array([.3,.5,.2],np.float32)];factors=[np.float64(.7),np.float64(.4)]
    binding={'kind':'synthetic-only'};bank=Path(root)/'bank'
    with W.NativeWindowWriter(bank,layout=layout,hkl=hkl,nx=5,binding=binding,owner_check=lambda:None,maximum_bytes=8192)as writer:
        for row,factor,kernel in zip(layout,factors,kernels):writer.append(*map(int,row),factor,kernel)
        complete=writer.finish()
    profiles=np.zeros((2,5),np.float64)
    for i,state in enumerate(f2):
        for (j,b,e),factor,kernel in zip(layout,factors,kernels):
            # Python scalar arithmetic supplies an independent double-precision
            # oracle, unaffected by NumPy's version-dependent scalar promotion.
            coefficient=float(factor)*float(state[j])
            profiles[i,b:e]+=np.array([coefficient*float(v)for v in kernel],np.float64)
    return dict(fields=fields,positions=positions,native_a=np.array([1.,1.,1.,0.,0.,0.]),native_f2=f2,native_profiles=profiles,x=np.arange(5,dtype=np.float64),q=np.arange(5,dtype=np.float64),valid=np.ones(5,bool),background=np.zeros(5),metric_arrays={k:np.eye(3)for k in ('canonical_metric','native_metric','expected_native_metric')},metric_proof=dict(exact_native_conversion=True,tolerance_used=False,conversion='pinned GSAS A2cell -> cell2A -> A2Gmat'),window=dict(indices=[0,5],raw_bins=5,calculation_bins=5,range_widened=False,full_axis_retained=True),bank=dict(directory=str(bank),complete_sha256=complete['complete']['sha256'],binding=binding),owner_check=lambda:None)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);a=parser.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    case=C.validate_case(**synthetic_values(a.output));result=R.replay(case,a.output/'replay')
    print(json.dumps(dict(synthetic=True,native_calls=0,real_inputs=0,result=result)))
    return 0 if result['passed']else 1

if __name__=='__main__':raise SystemExit(main())
