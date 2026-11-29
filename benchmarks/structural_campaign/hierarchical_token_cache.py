"""Research numerical seam for the unchanged hierarchical encoder.

The frozen prefix ends after local attention and masked average/max pooling.
Its channel-first float32 output preserves the original transpose layout at
the first global block. Cache ownership, source hashes, and row admission are
the caller's responsibility; this module does not authenticate datasets.
"""
from dataclasses import dataclass
import math

from . import hierarchical_pair_encoder as H

SCHEMA = 'hierarchical-pre-global-tokens/v1'
_PREFIX = ('local.', 'residual.', 'local_attention.')


def parameter_partition(encoder):
    """Return the exact parameter names on each side of this fixed seam."""
    names = tuple(name for name, _ in encoder.named_parameters())
    prefix = tuple(name for name in names if name == 'position_scale' or name.startswith(_PREFIX))
    tail = tuple(name for name in names if name not in prefix)
    if (len(prefix) != 31 or len(tail) != 37 or len(names) != 68
            or any(not name.startswith(('global_attention.', 'query', 'readout.', 'amplitude.'))
                   for name in tail)):
        raise ValueError('Exact hierarchical encoder parameter partition required')
    return prefix, tail


def configure_tail(encoder):
    """Freeze the 31 prefix tensors and enable the 37 deterministic tail tensors.

    All modules remain in eval mode: gradients are enabled by requires_grad,
    while dropout is disabled. Calling train() later requires reconfiguration.
    No parameter values, names, or registered modules are changed.
    """
    prefix, tail = parameter_partition(encoder)
    encoder.eval()
    for name, parameter in encoder.named_parameters():
        parameter.requires_grad_(name in tail)
        if name in prefix:
            parameter.grad = None
    return prefix, tail


def _check_encoder(encoder):
    prefix, _ = parameter_partition(encoder)
    if any(module.training for module in encoder.modules()):
        raise ValueError('Cached-prefix and tail dropout must remain disabled')
    if any(parameter.requires_grad for name, parameter in encoder.named_parameters() if name in prefix):
        raise ValueError('Cached local prefix must be frozen')


@dataclass(frozen=True)
class PreGlobalTokens:
    pooled: object
    support: object
    amplitude: object
    full_length: int
    schema: str = SCHEMA

    def check(self):
        import torch
        if self.schema != SCHEMA or type(self.full_length) is not int or not 64 <= self.full_length <= 8192:
            raise ValueError('Declared hierarchical token schema and original length required')
        count = min(H.GLOBAL_TOKENS, (self.full_length + 3) // 4)
        if (not isinstance(self.pooled, torch.Tensor) or self.pooled.dtype != torch.float32
                or self.pooled.ndim != 3 or not 1 <= len(self.pooled) <= 256
                or self.pooled.shape[1:] != (H.WIDTH, count) or not self.pooled.is_contiguous()
                or self.pooled.requires_grad):
            raise ValueError('Detached contiguous float32 channel-first pooled tokens required')
        batch = len(self.pooled)
        if (not isinstance(self.support, torch.Tensor) or self.support.dtype != torch.bool
                or self.support.shape != (batch, count) or self.support.device != self.pooled.device
                or not self.support.any(1).all()):
            raise ValueError('Exact nonempty pooled support required')
        if (not isinstance(self.amplitude, torch.Tensor) or self.amplitude.dtype != torch.float32
                or self.amplitude.shape != (batch, 3) or self.amplitude.device != self.pooled.device
                or self.amplitude.requires_grad or not torch.isfinite(self.amplitude).all()):
            raise ValueError('Detached finite three-channel amplitude bypass required')
        if (not torch.isfinite(self.pooled).all()
                or torch.count_nonzero(self.pooled.masked_select(~self.support[:, None, :]))):
            raise ValueError('Finite pooled values with zero unsupported tokens required')


def pre_global(encoder, values, valid):
    """Run only the frozen prefix, retaining exact pooled support and amplitude."""
    import torch
    from torch.nn import functional as F
    from gpx_recipe.preparation.structural_attention_pool import masked_adaptive
    _check_encoder(encoder)
    if (not isinstance(values, torch.Tensor) or values.dtype != torch.float32
            or values.ndim != 3 or values.shape[1] != 3 or not 1 <= values.shape[0] <= 256
            or not 64 <= values.shape[2] <= 8192 or not isinstance(valid, torch.Tensor)
            or valid.dtype != torch.bool or valid.device != values.device
            or valid.shape != (values.shape[0], values.shape[2]) or not valid.any(1).all()
            or not torch.isfinite(values.masked_select(valid[:, None, :])).all()):
        raise ValueError('Finite supported float32 three-curve input and Boolean validity required')

    def erode(support, layer):
        invalid = F.max_pool1d((~support).float()[:, None, :], layer.kernel_size,
                              stride=layer.stride, padding=layer.padding)
        return invalid[:, 0, :] == 0

    # This is the original H1826f09c prefix, in the original arithmetic order.
    with torch.no_grad():
        full_length = values.shape[2]
        safe = values.masked_fill(~valid[:, None, :], 0.)
        peak = safe.abs().amax(-1, keepdim=True).clamp_min(torch.finfo(values.dtype).tiny)
        squared = (safe / peak).square().sum(-1) / valid.sum(-1, keepdim=True)
        positive = squared > 0
        rms = peak[:, :, 0] * torch.where(positive, torch.sqrt(torch.where(
            positive, squared, torch.ones_like(squared))), torch.zeros_like(squared))
        shared = rms[:, :2].amax(1, keepdim=True).clamp_min(1e-4)
        values = safe / shared[:, :, None]
        amplitude = torch.log1p(rms / shared)
        for conv in encoder.local:
            values = F.gelu(conv(values)); valid = erode(valid, conv)
            values = values.masked_fill(~valid[:, None, :], 0.)
        for block in encoder.residual:
            values, valid = block(values, valid)
        if not valid.any(1).all():
            raise ValueError('No complete local receptive field remains')
        length = values.shape[-1]
        position = (torch.arange(length, device=values.device, dtype=values.dtype) * 4 + .5) / full_length * 1024
        frequencies = torch.exp(torch.arange(0, H.WIDTH, 2, device=values.device,
                                             dtype=values.dtype) * (-math.log(10000.) / H.WIDTH))
        phase = position[:, None] * frequencies
        encoding = torch.stack((phase.sin(), phase.cos()), -1).reshape(length, H.WIDTH)
        tokens = (values.transpose(1, 2) + encoder.position_scale * encoding).masked_fill(~valid[:, :, None], 0.)
        tokens = encoder.local_attention(tokens, valid).transpose(1, 2)
        count = min(H.GLOBAL_TOKENS, length)
        average, support = masked_adaptive(tokens, count, valid)
        maximum, max_support = masked_adaptive(tokens, count, valid, maximum=True)
        support = support & max_support
        if not support.any(1).all():
            raise ValueError('No complete global token remains')
        # Store before transpose, so roundtrip storage preserves old tail strides.
        result = PreGlobalTokens((.5 * (average + maximum)).contiguous().detach(),
                                 support.detach(), amplitude.detach(), full_length)
    result.check()
    return result


def embedding_from_tokens(encoder, cache):
    """Run the existing global/query/readout tail, with parameter gradients."""
    import torch
    _check_encoder(encoder)
    if not isinstance(cache, PreGlobalTokens):
        raise ValueError('Explicit pre-global token record required')
    cache.check()
    if next(encoder.parameters()).device != cache.pooled.device:
        raise ValueError('Encoder and cache devices differ')
    tokens = cache.pooled.transpose(1, 2)
    support = cache.support
    for layer in encoder.global_attention:
        tokens = layer(tokens, src_key_padding_mask=~support).masked_fill(~support[:, :, None], 0.)
    query = encoder.query.expand(len(cache.pooled), -1, -1)
    tokens = encoder.query_norm(tokens).masked_fill(~support[:, :, None], 0.)
    pooled, _ = encoder.query_attention(query, tokens, tokens, key_padding_mask=~support, need_weights=False)
    embedding = encoder.readout(pooled) + encoder.amplitude(cache.amplitude)
    if not torch.isfinite(embedding).all():
        raise ValueError('Nonfinite hierarchical embedding')
    return embedding
