"""Native adaptive pooling with an exact MPS window implementation.

Some MPS versions require divisible lengths. Floor/ceiling windows preserve
the same average or first-maximum values and gradients for other lengths.
CPU operations retain the existing PyTorch implementation unchanged.
"""
from functools import lru_cache


@lru_cache(maxsize=32)
def _windows(length,tokens):
    import torch
    starts=torch.arange(tokens,dtype=torch.int64)*length//tokens
    ends=((torch.arange(tokens,dtype=torch.int64)+1)*length+tokens-1)//tokens
    counts=ends-starts
    offsets=torch.arange(int(counts.max()),dtype=torch.int64)
    positions=starts[:,None]+offsets[None,:]
    valid=positions<ends[:,None]
    return positions.clamp_max(length-1),valid,counts


def adaptive(values,tokens,*,maximum=False):
    import torch
    from torch.nn import functional as F
    if (values.ndim!=3 or type(tokens)is not int or tokens<1
            or type(maximum)is not bool or values.shape[-1]<1):
        raise ValueError('Adaptive attention pooling needs complete bounded curve tensors')
    native=F.adaptive_max_pool1d if maximum else F.adaptive_avg_pool1d
    if values.device.type=='cuda':
        from .structural_cuda_pool import adaptive as deterministic
        return deterministic(values,tokens,maximum=maximum)
    if values.device.type!='mps' or values.shape[-1]%tokens==0:
        return native(values,tokens)
    positions,valid,counts=_windows(values.shape[-1],tokens)
    positions=positions.to(values.device);valid=valid.to(values.device)
    selected=values[:,:,positions]
    if maximum:
        # max(dim) sends a tie's derivative to its first maximum, as native
        # adaptive_max_pool1d does; amax would distribute that derivative.
        return selected.masked_fill(~valid,float('-inf')).max(-1).values
    return selected.masked_fill(~valid,0.).sum(-1)/counts.to(values.device,values.dtype)


def masked_adaptive(values,tokens,valid,*,maximum=False):
    """Pool only supported positions, retaining the original adaptive windows.

    Returns ``(pooled, output_valid)``. Empty windows contain zero and False;
    negative supported maxima stay negative. No positions are compacted. This
    is an explicit masked component, not a replacement for legacy pooling.
    """
    import torch
    if (not isinstance(values,torch.Tensor) or values.ndim!=3 or not values.is_floating_point() or type(tokens)is not int
            or tokens<1 or type(maximum)is not bool or values.shape[-1]<1
            or not isinstance(valid,torch.Tensor) or valid.dtype!=torch.bool
            or valid.shape!=(values.shape[0],values.shape[-1]) or valid.device!=values.device):
        raise ValueError('Masked pooling requires floating curves and matching boolean validity')
    if not torch.isfinite(values.masked_select(valid[:,None,:])).all():
        raise ValueError('Supported pooling values must be finite')
    if valid.all():
        # Keep the exact native algorithm and gradient on the all-valid path.
        return adaptive(values,tokens,maximum=maximum),torch.ones(
            (values.shape[0],tokens),device=values.device,dtype=torch.bool)
    positions,window,_=_windows(values.shape[-1],tokens)
    positions=positions.to(values.device);window=window.to(values.device)
    support=valid[:,positions]&window[None,:,:]
    output_valid=support.any(-1)
    safe=values.masked_fill(~valid[:,None,:],0.)
    selected=safe[:,:,positions]
    if maximum:
        pooled=selected.masked_fill(~support[:,None,:,:],float('-inf')).max(-1).values
        pooled=pooled.masked_fill(~output_valid[:,None,:],0.)
    else:
        count=support.sum(-1).clamp_min(1).to(values.dtype)
        pooled=selected.masked_fill(~support[:,None,:,:],0.).sum(-1)/count[:,None,:]
    return pooled,output_valid
