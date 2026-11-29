"""Immutable, versioned bilinear readout artifacts for precomputed embeddings.

Preparation validates a frozen CPU float32 model and catalogue before and after
copying their readout into immutable bytes. Scoring accepts no live model or
catalogue: it checks the caller's expected identities, then uses only the
artifact. Updating a model requires preparing a new artifact and updating the
expected identities. Old artifacts continue to describe their original model.

The original coarse_action_ranker scorer is unchanged and remains the oracle.
No raw curve encoder, training, checkpoint I/O, or global cache is involved.
"""
from dataclasses import dataclass, field
import hashlib
import math

import numpy as np

from . import coarse_action_features as F
from . import coarse_action_ranker as S
from . import hierarchical_pair_encoder as H
from . import parent_candidate_contract as C
from . import ragged_candidate_ranker as R


SCHEMA = 'frozen-bilinear-coarse-readout/v2'
MODEL_SCHEMA = 'frozen-coarse-model-content/v1'
EMBEDDING_WIDTH = 128
CHUNK_ACTIONS = 32
MAX_ROWS = 32
MAX_ACTIONS = F.MAX_ACTIONS
OBSERVATION_BYTES = EMBEDDING_WIDTH * EMBEDDING_WIDTH * 4
# Retained numeric payload: observation matrix + 128 values and bias/action.
MAX_CACHE_BYTES = OBSERVATION_BYTES + MAX_ACTIONS * (EMBEDDING_WIDTH + 1) * 4


def _sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _catalogue_check(catalogue):
    from .typed_gamma_features import TypedGammaCatalogue
    from .typed_intermediate_features import TypedIntermediateCatalogue
    if type(catalogue) not in (F.FeatureCatalogue, TypedGammaCatalogue, TypedIntermediateCatalogue):
        raise ValueError('Source-bound supported feature catalogue required')
    catalogue.check()


def _type_name(value):
    return type(value).__module__ + '.' + type(value).__qualname__


def _model_snapshot(model):
    """Return content identity and a stricter preparation-only object guard.

    Content hashes detect .data and NumPy writes, which Tensor._version misses.
    The separate object guard also detects equal-valued replacement during a
    preparation. Neither the guard nor source object references enter the
    resulting artifact or its scoring path.
    """
    import torch
    if (not isinstance(model, torch.nn.Module) or getattr(model, 'head_kind', None) != 'bilinear'
            or getattr(model, '_portable_architecture', None) != S.ARCHITECTURE
            or not isinstance(getattr(model, 'input_contract', None), R.InputContract)):
        raise ValueError('Frozen coarse-action bilinear model required')
    model.input_contract.check()
    if model.input_contract.identity != model._input_identity:
        raise ValueError('Model input contract changed')
    if torch.is_autocast_enabled('cpu'):
        raise ValueError('CPU float32 readout requires autocast disabled')
    if (S.CHUNK_ACTIONS != CHUNK_ACTIONS or H.FEATURES != EMBEDDING_WIDTH
            or S.MAX_ROWS != MAX_ROWS or F.MAX_ACTIONS != MAX_ACTIONS):
        raise ValueError('Original bounded chunk32 and 128D model semantics required')
    semantics = model.get_extra_state()
    if (semantics.get('head_kind') != 'bilinear' or semantics.get('architecture') != S.ARCHITECTURE
            or semantics.get('retrieval_width') != EMBEDDING_WIDTH
            or semantics.get('input_contract_identity') != model._input_identity):
        raise ValueError('Bilinear model semantics differ')
    # F.linear on the snapshotted matrix must mean exactly the source's
    # observation projection. Static towers likewise must use deterministic
    # standard modules, rather than custom forwards with unrecorded state.
    projection = model.observation_projection
    if (type(projection) is not torch.nn.Linear or projection.in_features != EMBEDDING_WIDTH
            or projection.out_features != EMBEDDING_WIDTH or projection.bias is not None):
        raise ValueError('Canonical bias-free 128D observation projection required')
    static_names = ('parent_encoder', 'action_encoder', 'operation_encoder', 'condition',
                    'candidate_projection', 'candidate_bias', 'observation_projection')
    allowed = (torch.nn.Sequential, torch.nn.Linear, torch.nn.GELU, torch.nn.LayerNorm)
    for name in static_names:
        for module in getattr(model, name).modules():
            if type(module) not in allowed or 'forward' in module.__dict__:
                raise ValueError('Canonical deterministic static readout modules required')
    modules, module_guards = [], []
    for name, module in model.named_modules():
        if module.training:
            raise ValueError('Frozen eval model required')
        if module._forward_hooks or module._forward_pre_hooks:
            raise ValueError('Unhooked frozen model required')
        modules.append((name, _type_name(module), module.extra_repr()))
        module_guards.append((id(module), type(module).forward,
            getattr(type(module), 'embedding', None),
            tuple((key, value) for key, value in module.__dict__.items() if callable(value))))
    tensors, tensor_guards = [], []
    for kind, entries in (('parameter', model.named_parameters()), ('buffer', model.named_buffers())):
        for name, tensor in entries:
            if (tensor.device.type != 'cpu' or tensor.dtype != torch.float32
                    or tensor.requires_grad or tensor.layout != torch.strided):
                raise ValueError('Frozen CPU float32 parameters and buffers required')
            data = tensor.detach().contiguous().numpy()
            if not np.isfinite(data).all():
                raise ValueError('Finite frozen parameters and buffers required')
            tensors.append((kind, name, tuple(tensor.shape), tuple(tensor.stride()), _sha_bytes(data.tobytes())))
            tensor_guards.append(id(tensor))
    record = dict(schema=MODEL_SCHEMA, semantics=semantics, modules=modules, tensors=tensors,
        torch_version=torch.__version__, input_contract_identity=model._input_identity,
        candidate_chunk=CHUNK_ACTIONS, embedding_width=EMBEDDING_WIDTH, max_rows=MAX_ROWS,
        features_schema=F.SCHEMA, parent_schema=F.PARENT_SCHEMA, probe_schema=F.PROBE_SCHEMA,
        parent_width=F.PARENT_WIDTH, action_width=F.ACTION_WIDTH, operation_width=F.OPERATION_WIDTH,
        max_actions=MAX_ACTIONS)
    identity = C.digest(record)
    guard = (identity, id(model), id(model.input_contract), tuple(module_guards), tuple(tensor_guards),
             type(model).get_extra_state, model.__dict__.get('get_extra_state'))
    return identity, guard


@dataclass(frozen=True)
class ProjectedChunk:
    """One original chunk32 result, with no mutable tensor aliases."""
    rows: int
    candidates: bytes = field(repr=False)
    bias: bytes = field(repr=False)

    def __post_init__(self):
        if (type(self.rows) is not int or not 1 <= self.rows <= CHUNK_ACTIONS
                or type(self.candidates) is not bytes or len(self.candidates) != self.rows * EMBEDDING_WIDTH * 4
                or type(self.bias) is not bytes or len(self.bias) != self.rows * 4):
            raise ValueError('Bounded immutable chunk32 float32 payload required')
        if any(not np.isfinite(np.frombuffer(value, dtype=np.float32)).all()
               for value in (self.candidates, self.bias)):
            raise ValueError('Finite projected chunk payload required')


@dataclass(frozen=True, eq=False)
class FrozenBilinearReadout:
    """Self-contained artifact; scoring performs no live-source validation.

    All four expected bindings are required from the caller's current model
    selection. They are checked with constant-size comparisons before scoring.
    Do not obtain them from an arbitrary artifact at the point of use: doing so
    would assert its own provenance instead of the caller's intended version.
    Construction hashes and seals payload/metadata once. Even dataclass replace
    creates a distinct content identity; it cannot reuse the original seal.
    """
    model_identity: str
    catalogue_identity: str
    context_key: tuple
    input_contract_identity: str
    action_keys: tuple
    declared_groups: tuple
    unscored: tuple
    observation_weight: bytes = field(repr=False)
    chunks: tuple
    schema: str = field(init=False, default=SCHEMA)
    artifact_identity: str = field(init=False)
    byte_count: int = field(init=False)

    def __post_init__(self):
        for identity in (self.model_identity, self.catalogue_identity, self.input_contract_identity):
            C._sha(identity)
        if type(self.context_key) is not tuple or len(self.context_key) != 3:
            raise ValueError('Exact context tuple required')
        for value in self.context_key:
            C._sha(value)
        if (type(self.action_keys) is not tuple or type(self.declared_groups) is not tuple
                or len(self.action_keys) != len(self.declared_groups)
                or len(self.action_keys) > MAX_ACTIONS or type(self.chunks) is not tuple
                or type(self.unscored) is not tuple or len(self.unscored) > MAX_ACTIONS):
            raise ValueError('Bounded immutable action metadata required')
        for key in self.action_keys:
            if type(key) is not tuple or len(key) != 2 or key[0] != self.context_key[0]:
                raise ValueError('Exact parent-local action keys required')
            C._sha(key[0]); C._sha(key[1])
        if self.action_keys != tuple(sorted(set(self.action_keys))):
            raise ValueError('Canonical unique action keys required')
        if any(type(group) is not tuple or C.group_key(group) != group for group in self.declared_groups):
            raise ValueError('Exact immutable declared groups required')
        expected_rows = tuple(min(CHUNK_ACTIONS, len(self.action_keys) - start)
                              for start in range(0, len(self.action_keys), CHUNK_ACTIONS))
        if (any(type(chunk) is not ProjectedChunk for chunk in self.chunks)
                or tuple(chunk.rows for chunk in self.chunks) != expected_rows):
            raise ValueError('Complete original chunk32 boundaries required')
        if (type(self.observation_weight) is not bytes or len(self.observation_weight) != OBSERVATION_BYTES
                or not np.isfinite(np.frombuffer(self.observation_weight, dtype=np.float32)).all()):
            raise ValueError('Immutable finite float32 observation matrix required')
        # Deep copy/freeze metadata so no mutable aliases survive preparation.
        object.__setattr__(self, 'unscored', C.freeze(C.plain(self.unscored)))
        byte_count = len(self.observation_weight) + sum(len(c.candidates) + len(c.bias) for c in self.chunks)
        if byte_count > MAX_CACHE_BYTES:
            raise ValueError('Readout payload byte cap exceeded')
        object.__setattr__(self, 'byte_count', byte_count)
        record = dict(schema=self.schema, model_identity=self.model_identity, catalogue_identity=self.catalogue_identity,
            context_key=self.context_key, input_contract_identity=self.input_contract_identity,
            action_keys=self.action_keys, declared_groups=self.declared_groups, unscored=self.unscored,
            observation_weight=_sha_bytes(self.observation_weight), byte_count=byte_count,
            chunks=[dict(rows=c.rows, candidates=_sha_bytes(c.candidates), bias=_sha_bytes(c.bias)) for c in self.chunks])
        object.__setattr__(self, 'artifact_identity', C.digest(record))

    def score(self, observed, *, expected_model_identity, expected_artifact_identity,
              expected_context_key, expected_input_contract_identity):
        import torch
        if (type(expected_model_identity) is not str or expected_model_identity != self.model_identity
                or type(expected_artifact_identity) is not str or expected_artifact_identity != self.artifact_identity
                or type(expected_context_key) is not tuple or expected_context_key != self.context_key
                or type(expected_input_contract_identity) is not str
                or expected_input_contract_identity != self.input_contract_identity):
            raise ValueError('Readout differs from expected model/artifact/context/input contract')
        if torch.is_autocast_enabled('cpu'):
            raise ValueError('CPU float32 readout requires autocast disabled')
        if (not isinstance(observed, torch.Tensor) or observed.device.type != 'cpu'
                or observed.dtype != torch.float32 or observed.layout != torch.strided
                or observed.ndim != 2 or observed.shape[1] != EMBEDDING_WIDTH
                or not 1 <= len(observed) <= MAX_ROWS or observed.requires_grad
                or not bool(torch.isfinite(observed).all())):
            raise ValueError('Bounded finite frozen CPU float32 128D embeddings required')
        with torch.no_grad():
            if not self.chunks:
                return observed.new_empty((len(observed), 0))
            # nn.Linear.forward is F.linear(input, weight, None). Copy immutable
            # bytes into ephemeral CPU tensors, preserving its arithmetic and
            # every original candidate chunk's GEMM dimensions and ordering.
            weight = torch.tensor(np.frombuffer(self.observation_weight, dtype=np.float32)
                                  .reshape(EMBEDDING_WIDTH, EMBEDDING_WIDTH), dtype=torch.float32, device='cpu')
            projected = torch.nn.functional.linear(observed, weight, None)
            scores = []
            for chunk in self.chunks:
                candidates = torch.tensor(np.frombuffer(chunk.candidates, dtype=np.float32)
                                          .reshape(chunk.rows, EMBEDDING_WIDTH), dtype=torch.float32, device='cpu')
                bias = torch.tensor(np.frombuffer(chunk.bias, dtype=np.float32), dtype=torch.float32, device='cpu')
                scores.append(projected @ candidates.transpose(0, 1) / math.sqrt(EMBEDDING_WIDTH) + bias[None, :])
            result = torch.cat(scores, dim=1)
            if not bool(torch.isfinite(result).all()):
                raise ValueError('Nonfinite action score')
            return result

    def score_context(self, observed, *, row_indices=None, **expected):
        """Wrap logits with the unchanged global weak-group loss metadata."""
        scores = self.score(observed, **expected)
        rows = tuple(range(len(observed))) if row_indices is None else tuple(row_indices)
        if (len(rows) != len(observed)
                or any(type(row) is not int or not 0 <= row < MAX_ROWS for row in rows)
                or len(set(rows)) != len(rows)):
            raise ValueError('Distinct bounded row indices required')
        return S.ContextScores(self.context_key, rows, self.action_keys, self.declared_groups, scores, self.unscored)


def _project_chunks(model, catalogue):
    """The baseline static arithmetic, unchanged and fixed to chunk32."""
    import torch
    chunks = []
    if catalogue.actions:
        tensor = lambda a: torch.tensor(np.array(a, copy=True), dtype=torch.float32, device='cpu')
        parent = model.parent_encoder(tensor(catalogue.parent_features)[None, :])
        for start in range(0, len(catalogue.actions), CHUNK_ACTIONS):
            actions = catalogue.actions[start:start + CHUNK_ACTIONS]
            static = model.action_encoder(tensor(np.stack([a.values for a in actions])))
            lengths = [len(a.operations) for a in actions]
            padded = np.zeros((len(actions), max(lengths), F.OPERATION_WIDTH), dtype=np.float64)
            support = np.zeros((len(actions), max(lengths)), dtype=np.bool_)
            for row, action in enumerate(actions):
                padded[row, :lengths[row]] = action.operations
                support[row, :lengths[row]] = True
            valid_ops = torch.tensor(support, dtype=torch.bool, device='cpu')
            encoded_ops = model.operation_encoder(tensor(padded))
            encoded_ops = encoded_ops.masked_fill(~valid_ops[:, :, None], 0.)
            operators = encoded_ops.sum(dim=1) / valid_ops.sum(dim=1, keepdim=True).to(torch.float32)
            conditioned = model.condition(torch.cat((parent.expand(len(actions), -1), static, operators), dim=1))
            candidates = model.candidate_projection(conditioned)
            bias = model.candidate_bias(conditioned).squeeze(-1)
            chunks.append(ProjectedChunk(len(actions), candidates.numpy().tobytes(), bias.numpy().tobytes()))
    return tuple(chunks)


def prepare(model, catalogue, *, max_cache_bytes=MAX_CACHE_BYTES):
    """Validate live inputs once and produce a standalone versioned artifact.

    The full model (including the unused raw encoder) is content-bound for
    provenance. Only canonical static towers execute. Callers must keep their
    selected model/artifact/context/input identities and supply them to score.
    No source references or mutable tensor aliases survive this call.
    """
    import torch
    model_identity, guard = _model_snapshot(model)
    _catalogue_check(catalogue)
    catalogue_identity = catalogue.identity
    if type(max_cache_bytes) is not int or not OBSERVATION_BYTES <= max_cache_bytes <= MAX_CACHE_BYTES:
        raise ValueError('Bounded integer readout byte budget including observation matrix required')
    byte_count = OBSERVATION_BYTES + len(catalogue.actions) * (EMBEDDING_WIDTH + 1) * 4
    if byte_count > max_cache_bytes:
        raise ValueError('Projected readout byte budget exceeded')
    with torch.no_grad():
        observation_weight = model.observation_projection.weight.detach().contiguous().numpy().tobytes()
        chunks = _project_chunks(model, catalogue)
    if _model_snapshot(model)[1] != guard:
        raise ValueError('Frozen model changed during preparation')
    _catalogue_check(catalogue)
    if catalogue.identity != catalogue_identity:
        raise ValueError('Frozen catalogue changed during preparation')
    return FrozenBilinearReadout(model_identity, catalogue_identity, catalogue.context_key, model._input_identity,
        tuple(a.key for a in catalogue.actions), tuple(a.group for a in catalogue.actions),
        C.freeze(C.plain(catalogue.unscored)), observation_weight, chunks)
