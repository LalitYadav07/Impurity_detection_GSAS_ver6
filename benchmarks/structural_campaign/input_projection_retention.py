"""Pure saved-curve diagnostics; bounds concern encoded-input arithmetic only."""
from dataclasses import dataclass
import math
import numpy as np
U=2.**-53
ETA=float(np.nextafter(0.,1.))

def gamma(n):
    if type(n)is not int or n<0 or 64*(n+1)*U>=.01:raise ValueError('Bounded operation count required')
    t=64*(n+1)*U
    return t/(1-t)

def freeze(x,dtype=float):
    a=np.asarray(x,dtype=dtype)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)

def vector(x,n=None,positive=False):
    a=np.asarray(x,dtype=float)
    if a.ndim!=1 or (n is not None and len(a)!=n) or not np.isfinite(a).all() or (positive and np.any(a<0)):raise ValueError('Finite vector required')
    return a

def contrast(current,background,reference,reference_background,scale):
    if isinstance(scale,(bool,np.bool_)) or not math.isfinite(scale) or scale<=0:raise ValueError('Positive fixed source scale required')
    a=vector(current);b=vector(background,len(a));c=vector(reference,len(a));d=vector(reference_background,len(a))
    with np.errstate(over='ignore',invalid='ignore',under='ignore'):
        value=((a-b)-(c-d))/scale
        error=gamma(8)*((abs(a)+abs(b)+abs(c)+abs(d))/scale)+64*9*ETA/scale
    if not np.isfinite(value).all() or not np.isfinite(error).all():raise ValueError('Unresolved contrast overflow')
    return freeze(value),freeze(np.nextafter(error,np.inf))

@dataclass(frozen=True)
class Projection:
    edges:np.ndarray
    nodes:np.ndarray
    values:np.ndarray
    errors:np.ndarray
    active:np.ndarray
    bins:np.ndarray
    means:np.ndarray
    mean_errors:np.ndarray
    valid_length:np.ndarray
    coverage:np.ndarray

def project(q,values,edges,valid,*,errors=None,support=None):
    """Linear area means on explicit support; masked intervals never bridged."""
    q=vector(q);y=np.asarray(values,dtype=float);e=vector(edges);v=np.asarray(valid)
    if len(q)<2 or np.any(np.diff(q)<=0) or len(e)<2 or np.any(np.diff(e)<=0) or y.shape!=q.shape or v.shape!=q.shape or v.dtype!=bool:raise ValueError('Increasing grids and Boolean point mask required')
    if not np.isfinite(y[v]).all():raise ValueError('Nonfinite supported intensity')
    er=np.zeros(len(q)) if errors is None else vector(errors,len(q),True)
    s=np.asarray([[e[0],e[-1]]]if support is None else support,dtype=float)
    if s.ndim!=2 or s.shape[1]!=2 or not len(s) or not np.isfinite(s).all() or np.any(s[:,0]>=s[:,1]) or np.any(s[1:,0]<s[:-1,1]):raise ValueError('Disjoint ordered support required')
    nodes=np.unique(np.r_[q,e,s.ravel()]);nodes=nodes[(nodes>=e[0])&(nodes<=e[-1])]
    idx=np.clip(np.searchsorted(q,nodes,side='right')-1,0,len(q)-2)
    t=(nodes-q[idx])/(q[idx+1]-q[idx]);inside=(nodes>=q[0])&(nodes<=q[-1]);safe=np.where(v,y,0.)
    z=(1-t)*safe[idx]+t*safe[idx+1]
    ze=(1-t)*er[idx]+t*er[idx+1]+gamma(16)*(abs(safe[idx])+abs(safe[idx+1]))+64*17*ETA
    z=np.where(inside,z,0.);ze=np.where(inside,ze,0.)
    h=np.diff(nodes);mid=nodes[:-1]+h/2;ni=np.clip(np.searchsorted(q,mid,side='right')-1,0,len(q)-2)
    si=np.searchsorted(s[:,0],mid,side='right')-1
    active=(nodes[:-1]>=q[0])&(nodes[1:]<=q[-1])&v[ni]&v[ni+1]&(si>=0)&(mid<=s[np.maximum(si,0),1])
    bins=np.clip(np.searchsorted(e,mid,side='right')-1,0,len(e)-2)
    means=np.zeros(len(e)-1);me=np.zeros_like(means);length=np.zeros_like(means)
    active_indices=np.flatnonzero(active)
    groups,starts=np.unique(bins[active_indices],return_index=True)
    stops=np.r_[starts[1:],len(active_indices)]
    for j,start,stop in zip(groups,starts,stops):
        k=active_indices[start:stop]
        length[j]=math.fsum(float(h[i])for i in k)
        terms=[float(h[i]*(z[i]+z[i+1])/2)for i in k]
        means[j]=math.fsum(terms)/length[j]
        err=math.fsum(float(h[i]*(ze[i]+ze[i+1])/2)for i in k)
        me[j]=(err+gamma(len(k))*math.fsum(abs(t)for t in terms)+64*(len(k)+1)*ETA)/length[j]+gamma(len(k))*abs(means[j])
    coverage=length/np.diff(e)
    if not all(np.isfinite(a).all()for a in [z,ze,means,me,length,coverage]):raise ValueError('Unresolved projection overflow')
    return Projection(*[freeze(a,bool if n=='active'else np.int64 if n=='bins'else float)for n,a in [('edges',e),('nodes',nodes),('values',z),('errors',np.nextafter(ze,np.inf)),('active',active),('bins',bins),('means',means),('mean_errors',np.nextafter(me,np.inf)),('valid_length',length),('coverage',coverage)]])

def interval(value,error):
    if not math.isfinite(value) or not math.isfinite(error) or error<0:raise ValueError('Finite conditional interval required')
    return dict(value=value,error=error,lower=float(np.nextafter(value-error,-np.inf)),upper=float(np.nextafter(value+error,np.inf)))

def energy(p,kind='native',window=None):
    """Norm/reconstruction error, retaining original values without clamping."""
    if kind not in ('native','projected','residual'):raise ValueError('Unknown energy kind')
    lo,hi=(p.edges[0],p.edges[-1])if window is None else window
    if not math.isfinite(lo)or not math.isfinite(hi)or lo>=hi:raise ValueError('Finite positive window required')
    terms=[];bounds=[]
    for i in np.flatnonzero(p.active):
        left=max(float(p.nodes[i]),lo);right=min(float(p.nodes[i+1]),hi)
        if right<=left:continue
        h=right-left;span=p.nodes[i+1]-p.nodes[i];t0=(left-p.nodes[i])/span;t1=(right-p.nodes[i])/span
        a=(1-t0)*p.values[i]+t0*p.values[i+1];b=(1-t1)*p.values[i]+t1*p.values[i+1]
        re=gamma(8)*(abs(p.values[i])+abs(p.values[i+1]))+64*9*ETA
        ae=(1-t0)*p.errors[i]+t0*p.errors[i+1]+re;be=(1-t1)*p.errors[i]+t1*p.errors[i+1]+re
        m=p.means[p.bins[i]];me=p.mean_errors[p.bins[i]]
        if kind=='projected':a=b=m;ae=be=me
        elif kind=='residual':
            ae+=me+gamma(4)*(abs(a)+abs(m));be+=me+gamma(4)*(abs(b)+abs(m));a-=m;b-=m
        terms.append(float(h*(a*a+a*b+b*b)/3))
        bounds.append(float(h*(2*max(abs(a),abs(b))*max(ae,be)+max(ae,be)**2)+gamma(16)*h*(a*a+abs(a*b)+b*b)/3+64*17*ETA*max(1.,h)))
    value=math.fsum(terms);error=math.fsum(bounds)+gamma(len(terms))*math.fsum(abs(x)for x in terms)+64*(len(terms)+1)*ETA
    return interval(value,float(np.nextafter(error,np.inf)))

def ratio(numerator,denominator):
    if denominator['lower']<=0:return dict(status='unresolved_denominator',value=None,lower=None,upper=None)
    lo=max(0.,numerator['lower'])/denominator['upper'];hi=max(0.,numerator['upper'])/denominator['lower']
    return dict(status='resolved_conditional',value=numerator['value']/denominator['value'],lower=float(np.nextafter(lo,-np.inf)),upper=float(np.nextafter(hi,np.inf)))

def fixed_grids(original):
    """The three predeclared grids only; exact endpoints and no fitted warp."""
    e=vector(original)
    if not np.array_equal(e,np.linspace(.5,12.,4097)):
        raise ValueError('Exact original linear4096 Q grid required')
    fine=np.empty(8193);fine[::2]=e;fine[1::2]=e[:-1]+(e[1:]-e[:-1])/2
    logarithmic=np.exp(math.log(.5)+np.arange(4097)*math.log(24.)/4096)
    logarithmic[0]=.5;logarithmic[-1]=12.
    return dict(linear4096=freeze(e),linear8192=freeze(fine),log4096=freeze(logarithmic))

def window_energies(p, windows, kind='native', *, maximum_work_factor=4):
    """Integrate bounded overlapping windows in O(N + total window support).

    Full segment polynomials are prepared once. Only two boundary fragments
    need interpolation for each window. No prefix subtraction of large totals
    is used, so a small local signal does not subtract two whole-pattern norms.
    """
    if kind not in ('native','projected','residual'):raise ValueError('Unknown energy kind')
    w=np.asarray(windows,dtype=float)
    if w.ndim!=2 or w.shape[1]!=2 or len(w)>4096 or not np.isfinite(w).all() or np.any(w[:,0]>=w[:,1]):raise ValueError('Bounded positive windows required')
    if type(maximum_work_factor)is not int or not 1<=maximum_work_factor<=16:raise ValueError('Bounded overlap required')
    n=len(p.nodes)-1
    left=np.clip(np.searchsorted(p.nodes,w[:,0],side='right')-1,0,n)
    right=np.clip(np.searchsorted(p.nodes,w[:,1],side='left'),0,n)
    if int(np.maximum(0,right-left).sum())>maximum_work_factor*(n+len(w)):
        raise ValueError('Window overlap exceeds declared linear-work bound')
    a=p.values[:-1];b=p.values[1:];h=np.diff(p.nodes)
    re=gamma(8)*(abs(a)+abs(b))+64*9*ETA
    ae=p.errors[:-1]+re;be=p.errors[1:]+re
    if kind=='projected':a=p.means[p.bins];b=a;ae=p.mean_errors[p.bins];be=ae
    elif kind=='residual':
        m=p.means[p.bins];me=p.mean_errors[p.bins]
        ae=ae+me+gamma(4)*(abs(a)+abs(m));be=be+me+gamma(4)*(abs(b)+abs(m));a=a-m;b=b-m
    with np.errstate(over='ignore',invalid='ignore',under='ignore'):
        terms=np.where(p.active,h*(a*a+a*b+b*b)/3,0.)
        errs=np.where(p.active,h*(2*np.maximum(abs(a),abs(b))*np.maximum(ae,be)+np.maximum(ae,be)**2)+gamma(16)*h*(a*a+abs(a*b)+b*b)/3+64*17*ETA*np.maximum(1.,h),0.)
    if not np.isfinite(terms).all()or not np.isfinite(errs).all():raise ValueError('Unresolved window arithmetic')
    result=[]
    for bounds,i,j in zip(w,left,right):
        lo=max(float(bounds[0]),float(p.nodes[0]));hi=min(float(bounds[1]),float(p.nodes[-1]))
        if hi<=lo or j<=i:
            result.append(interval(0.,64*ETA));continue
        parts=[];errors=[]
        # Excluding endpoints leaves a direct sum of positive local segments.
        if j-i>2:
            parts.extend(terms[i+1:j-1]);errors.extend(errs[i+1:j-1])
        for k in sorted({int(i),int(j-1)}):
            if not p.active[k]:continue
            l=max(lo,float(p.nodes[k]));r=min(hi,float(p.nodes[k+1]))
            if r<=l:continue
            if l==p.nodes[k]and r==p.nodes[k+1]:
                parts.append(float(terms[k]));errors.append(float(errs[k]));continue
            t0=(l-p.nodes[k])/h[k];t1=(r-p.nodes[k])/h[k]
            x=(1-t0)*a[k]+t0*b[k];y=(1-t1)*a[k]+t1*b[k]
            ex=(1-t0)*ae[k]+t0*be[k]+gamma(8)*(abs(a[k])+abs(b[k]));ey=(1-t1)*ae[k]+t1*be[k]+gamma(8)*(abs(a[k])+abs(b[k]))
            width=r-l;parts.append(float(width*(x*x+x*y+y*y)/3))
            errors.append(float(width*(2*max(abs(x),abs(y))*max(ex,ey)+max(ex,ey)**2)+gamma(16)*width*(x*x+abs(x*y)+y*y)/3+64*17*ETA*max(1.,width)))
        val=math.fsum(parts);err=math.fsum(errors)+gamma(len(parts))*math.fsum(abs(x)for x in parts)+64*(len(parts)+1)*ETA
        result.append(interval(val,float(np.nextafter(err,np.inf))))
    return dict(values=freeze([x['value']for x in result]),errors=freeze([x['error']for x in result]),lower=freeze([x['lower']for x in result]),upper=freeze([x['upper']for x in result]),contributing_segments=int(np.maximum(0,right-left).sum()))

def window_shapes(p,windows):
    """Signed/absolute area and worst reconstruction amplitude per window."""
    w=np.asarray(windows,dtype=float)
    if w.ndim!=2 or w.shape[1]!=2 or len(w)>4096 or not np.isfinite(w).all()or np.any(w[:,0]>=w[:,1]):raise ValueError('Bounded positive windows required')
    n=len(p.nodes)-1;left=np.clip(np.searchsorted(p.nodes,w[:,0],side='right')-1,0,n);right=np.clip(np.searchsorted(p.nodes,w[:,1],side='left'),0,n)
    if int(np.maximum(0,right-left).sum())>4*(n+len(w)):raise ValueError('Window overlap exceeds declared linear-work bound')
    rows=[]
    for (lo,hi),i,j in zip(w,left,right):
        k=np.arange(i,j,dtype=int);k=k[p.active[k]]
        if not len(k):rows.append([0.]*7);continue
        l=np.maximum(lo,p.nodes[k]);r=np.minimum(hi,p.nodes[k+1]);h=r-l;span=p.nodes[k+1]-p.nodes[k]
        t0=(l-p.nodes[k])/span;t1=(r-p.nodes[k])/span
        a=(1-t0)*p.values[k]+t0*p.values[k+1];b=(1-t1)*p.values[k]+t1*p.values[k+1]
        e=np.maximum(p.errors[k],p.errors[k+1])+gamma(8)*(abs(p.values[k])+abs(p.values[k+1]))
        signed=h*(a+b)/2
        scale=np.maximum(abs(a),abs(b));u=np.divide(a,scale,out=np.zeros_like(a),where=scale>0);v=np.divide(b,scale,out=np.zeros_like(b),where=scale>0)
        crossed=(a<0)&(b>0)|(a>0)&(b<0)
        den=2*(abs(u)+abs(v));triangle=np.divide(u*u+v*v,den,out=np.zeros_like(a),where=den>0)
        absolute=np.where(crossed,h*scale*triangle,h*(abs(a)+abs(b))/2)
        m=p.means[p.bins[k]];me=p.mean_errors[p.bins[k]]
        s=math.fsum(signed);aa=math.fsum(absolute)
        ae=math.fsum(h*e)+gamma(len(k))*math.fsum(abs(signed))+64*(len(k)+1)*ETA*max(1.,float(h.sum()))
        # Both absolute-value integration and maximum are 1-Lipschitz in
        # their input amplitudes; these are conditional amplitude bounds.
        aae=math.fsum(h*e)+gamma(len(k))*aa+64*(len(k)+1)*ETA*max(1.,float(h.sum()))
        residual_peak=float(np.maximum(abs(a-m),abs(b-m)).max())
        peak_error=float((e+me+gamma(8)*(np.maximum(abs(a),abs(b))+abs(m))).max())
        rows.append([s,ae,aa,aae,residual_peak,peak_error,float(h.sum())])
    x=np.asarray(rows,float).reshape((-1,7))
    if not np.isfinite(x).all():raise ValueError('Unresolved shape arithmetic')
    return {key:freeze(x[:,i])for i,key in enumerate(['signed_area','signed_error','absolute_area','absolute_error','residual_peak','residual_peak_error','valid_length'])}

def linear_combination(a,b,alpha=1.,beta=-1.):
    """Reuse one fixed geometry without reprojecting a coupled difference."""
    if not math.isfinite(alpha)or not math.isfinite(beta):raise ValueError('Finite coefficients required')
    for key in ['edges','nodes','active','bins','valid_length','coverage']:
        if not np.array_equal(getattr(a,key),getattr(b,key)):raise ValueError('Identical fixed support/geometry required')
    values=alpha*a.values+beta*b.values;means=alpha*a.means+beta*b.means
    errors=abs(alpha)*a.errors+abs(beta)*b.errors+gamma(4)*(abs(alpha*a.values)+abs(beta*b.values))+64*5*ETA
    me=abs(alpha)*a.mean_errors+abs(beta)*b.mean_errors+gamma(4)*(abs(alpha*a.means)+abs(beta*b.means))+64*5*ETA
    if not all(np.isfinite(v).all()for v in [values,means,errors,me]):raise ValueError('Unresolved combination overflow')
    return Projection(a.edges,a.nodes,freeze(values),freeze(errors),a.active,a.bins,freeze(means),freeze(me),a.valid_length,a.coverage)
