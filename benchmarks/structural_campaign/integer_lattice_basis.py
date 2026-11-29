"""Small exact full-rank Z^3 lattice basis with two-sided span witnesses."""
from dataclasses import dataclass
from . import parent_candidate_contract as C


@dataclass(frozen=True)
class LatticeBasis:
    columns: tuple
    combinations: tuple
    coordinates: tuple


def _bezout(a,b):
    old_r,r=abs(a),abs(b);old_s,s=1,0;old_t,t=0,1
    while r:
        q=old_r//r
        old_r,r=r,old_r-q*r;old_s,s=s,old_s-q*s;old_t,t=t,old_t-q*t
    return old_r,old_s*(1 if a>=0 else -1),old_t*(1 if b>=0 else -1)


def basis(vectors):
    if (not isinstance(vectors,(list,tuple)) or not 3<=len(vectors)<=4096
            or any(not isinstance(v,(list,tuple))or len(v)!=3
                   or any(type(x)is not int or abs(x).bit_length()>128 for x in v)for v in vectors)):
        raise ValueError('Bounded exact integer three-vectors required')
    columns=[list(v)for v in vectors]
    coefficients=[{i:1}for i in range(len(columns))]

    def linear(a,b,u,v):
        x=[u*i+v*j for i,j in zip(columns[a],columns[b])]
        c={k:u*coefficients[a].get(k,0)+v*coefficients[b].get(k,0)
           for k in coefficients[a].keys()|coefficients[b].keys()}
        c={k:z for k,z in c.items()if z}
        if any(abs(z).bit_length()>512 for z in x+list(c.values())):
            raise ValueError('Lattice elimination exceeded the exact coefficient bound')
        return x,c

    k=len(columns)
    for row in range(2,-1,-1):
        k-=1
        for j in range(k):
            b=columns[j][row]
            if not b:continue
            a=columns[k][row];g,u,v=_bezout(a,b)
            pivot=linear(k,j,u,v);zero=linear(k,j,-b//g,a//g)
            columns[k],coefficients[k]=pivot;columns[j],coefficients[j]=zero
        pivot=columns[k][row]
        if not pivot:raise ValueError('Three-dimensional full-rank lattice required')
        if pivot<0:
            columns[k]=[-x for x in columns[k]];coefficients[k]={i:-x for i,x in coefficients[k].items()}
            pivot=-pivot
        for j in range(k+1,len(columns)):
            q=columns[j][row]//pivot
            columns[j],coefficients[j]=linear(j,k,1,-q)
    if any(any(column)for column in columns[:k]):
        raise AssertionError('Elimination left a nonzero discarded column')
    result=tuple(tuple(v)for v in columns[k:])
    witnesses=tuple(tuple(sorted(v.items()))for v in coefficients[k:])
    matrix=C.mat(C.transpose(result));inverse=C.inv(matrix)
    coords=tuple(C.mv(inverse,v)for v in vectors)
    if not all(x.denominator==1 for v in coords for x in v):
        raise AssertionError('Returned lattice does not contain an input generator')
    for column,witness in zip(result,witnesses):
        reconstructed=tuple(sum(weight*vectors[i][row]for i,weight in witness)for row in range(3))
        if reconstructed!=column:raise AssertionError('Lattice basis is not an integer combination of input generators')
    return LatticeBasis(result,witnesses,tuple(tuple(int(x)for x in v)for v in coords))
