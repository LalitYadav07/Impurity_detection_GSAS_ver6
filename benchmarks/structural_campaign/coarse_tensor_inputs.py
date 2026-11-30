"""Bounded device-explicit cache of raw static catalogue tensors.

Only numeric inputs are cached. Parent/action/operation encoders are executed
on every forward, so their learned weights and gradients remain live. This is
preparation for a future CUDA trainer, not CUDA qualification or a device grant.
"""
from collections import OrderedDict
from dataclasses import dataclass
import numpy as np
from . import coarse_action_features as F

MAX_BYTES = 128 * 1024**2


def _request(catalogue, device, dtype, chunk_size):
    import torch
    from .typed_gamma_features import TypedGammaCatalogue
    from .typed_intermediate_features import TypedIntermediateCatalogue
    if type(catalogue) not in (F.FeatureCatalogue, TypedGammaCatalogue, TypedIntermediateCatalogue) or not catalogue.actions:
        raise ValueError('Nonempty qualified numeric catalogue required')
    device = torch.device(device)
    if device.type == 'cpu':
        device = torch.device('cpu')
    if (device.type not in ('cpu', 'cuda') or device.type == 'cuda' and device.index is None
            or dtype != torch.float32 or type(chunk_size) is not int or not 1 <= chunk_size <= F.MAX_ACTIONS):
        raise ValueError('Explicit bounded CPU or indexed CUDA float32 request required')
    return device


@dataclass(frozen=True)
class TensorChunk:
    start: int
    stop: int
    actions: object
    operations: object
    support: object


@dataclass(frozen=True)
class PreparedStatic:
    catalogue: object
    identity: str
    context_key: tuple
    device: object
    dtype: object
    chunk_size: int
    parent: object
    chunks: tuple
    nbytes: int
    versions: tuple

    def check(self, catalogue, observed, chunk_size):
        import torch
        if (catalogue is not self.catalogue or catalogue.identity != self.identity
                or catalogue.context_key != self.context_key or chunk_size != self.chunk_size
                or not isinstance(observed, torch.Tensor) or observed.device != self.device
                or observed.dtype != self.dtype):
            raise ValueError('Prepared static identity/device/dtype/chunks differ')
        expected_chunks = (len(catalogue.actions) + chunk_size - 1) // chunk_size
        if (len(self.chunks) != expected_chunks or not isinstance(self.parent, torch.Tensor)
                or self.parent.shape != (F.PARENT_WIDTH,) or self.parent.dtype != self.dtype):
            raise ValueError('Prepared static parent/chunk shape or dtype changed')
        tensors = [self.parent]
        for index, c in enumerate(self.chunks):
            start = index * chunk_size
            actions = catalogue.actions[start:start + chunk_size]
            shape = (len(actions), max(len(a.operations) for a in actions))
            if (type(c) is not TensorChunk or (c.start, c.stop) != (start, start + len(actions))
                    or any(not isinstance(t, torch.Tensor) for t in (c.actions, c.operations, c.support))
                    or c.actions.shape != (shape[0], F.ACTION_WIDTH) or c.actions.dtype != self.dtype
                    or c.operations.shape != (*shape, F.OPERATION_WIDTH) or c.operations.dtype != self.dtype
                    or c.support.shape != shape or c.support.dtype != torch.bool):
                raise ValueError('Prepared static chunk shape or dtype changed')
            tensors.extend((c.actions, c.operations, c.support))
        if (len(tensors) != len(self.versions) or any(t.device != self.device for t in tensors)
                or sum(t.numel() * t.element_size() for t in tensors) != self.nbytes):
            raise ValueError('Prepared static tensor inventory/device/bytes changed')
        try:
            changed = any(t.requires_grad or t._version != version for t, version in zip(tensors, self.versions))
        except RuntimeError as error:
            raise ValueError('Prepared static tensors require version tracking') from error
        if changed:
            raise ValueError('Raw static tensors must not be mutated or trained')


def _layout(catalogue, chunk_size):
    chunks = []
    total = F.PARENT_WIDTH * 4
    for start in range(0, len(catalogue.actions), chunk_size):
        actions = catalogue.actions[start:start + chunk_size]
        lengths = [len(a.operations) for a in actions]
        total += len(actions) * F.ACTION_WIDTH * 4
        total += len(actions) * max(lengths) * (F.OPERATION_WIDTH * 4 + 1)
        chunks.append((start, actions, lengths))
    return chunks, total


def prepare(catalogue, *, device, dtype, chunk_size=32, maximum_bytes=MAX_BYTES):
    """Allocate only on the explicitly requested CPU or indexed CUDA device."""
    import torch
    device = _request(catalogue, device, dtype, chunk_size)
    if type(maximum_bytes) is not int or not 0 < maximum_bytes <= MAX_BYTES:
        raise ValueError('Bounded static tensor allocation required')
    catalogue.check()
    layout, total = _layout(catalogue, chunk_size)
    if total > maximum_bytes:
        raise ValueError('Static tensor byte budget exceeded before allocation')
    def tensor(a, kind=dtype):
        # Inference-created tensors lack a version counter. Keep the cache
        # reusable for later training and its ordinary mutation checks live.
        with torch.inference_mode(False):
            return torch.tensor(np.array(a, copy=True), dtype=kind, device=device)
    parent = tensor(catalogue.parent_features)
    packed = []
    for start, actions, lengths in layout:
        padded = np.zeros((len(actions), max(lengths), F.OPERATION_WIDTH), dtype=np.float64)
        support = np.zeros((len(actions), max(lengths)), dtype=np.bool_)
        for row, action in enumerate(actions):
            padded[row, :lengths[row]] = action.operations
            support[row, :lengths[row]] = True
        packed.append(TensorChunk(start, start + len(actions), tensor(np.stack([a.values for a in actions])),
                                  tensor(padded), tensor(support, torch.bool)))
    tensors = [parent] + [v for c in packed for v in (c.actions, c.operations, c.support)]
    actual = sum(t.numel() * t.element_size() for t in tensors)
    if actual != total:
        raise ValueError('Prepared static allocation differs from budget')
    return PreparedStatic(catalogue, catalogue.identity, catalogue.context_key, device, dtype, chunk_size,
                          parent, tuple(packed), actual, tuple(t._version for t in tensors))


class StaticTensorCache:
    """Caller-owned LRU; never encodes weights, enables CUDA, or changes a model.

    The byte budget bounds tensors retained by this cache. A caller retaining an
    evicted PreparedStatic instance also retains its tensors; it must release
    those references before treating the cache budget as its total allocation.
    """
    def __init__(self, maximum_bytes=MAX_BYTES, maximum_entries=8):
        if (type(maximum_bytes) is not int or not 0 < maximum_bytes <= MAX_BYTES
                or type(maximum_entries) is not int or not 1 <= maximum_entries <= 32):
            raise ValueError('Bounded cache capacity required')
        self.maximum_bytes = maximum_bytes
        self.maximum_entries = maximum_entries
        self.entries = OrderedDict()
        self.nbytes = 0

    def get(self, catalogue, *, device, dtype, chunk_size=32):
        device = _request(catalogue, device, dtype, chunk_size)
        key = (id(catalogue), catalogue.identity, catalogue.context_key, str(device), dtype, chunk_size)
        if key in self.entries:
            value = self.entries.pop(key)
            self.entries[key] = value
            return value
        catalogue.check()
        _, planned_bytes = _layout(catalogue, chunk_size)
        if planned_bytes > self.maximum_bytes:
            raise ValueError('Static tensor byte budget exceeded before allocation')
        while self.entries and (len(self.entries) >= self.maximum_entries or self.nbytes + planned_bytes > self.maximum_bytes):
            _, old = self.entries.popitem(last=False)
            self.nbytes -= old.nbytes
        value = prepare(catalogue, device=device, dtype=dtype, chunk_size=chunk_size,
                        maximum_bytes=self.maximum_bytes)
        self.entries[key] = value
        self.nbytes += value.nbytes
        return value

    def clear(self):
        self.entries.clear()
        self.nbytes = 0
