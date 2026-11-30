"""Shared three-curve scorer over a complete, source-bound action catalogue.

Static networks have no dropout. Candidate chunking only bounds temporary
activations; all logits enter one global weak-set normalization per context.
This is an untrained CPU prototype, not a maximal-symmetry or absence oracle.
"""
import math
import numpy as np
from . import coarse_action_ranker as BASE
from . import parent_candidate_contract as C
from . import hierarchical_pair_encoder_direction as DIRECTION
from . import coarse_action_features as F
from . import hierarchical_pair_encoder as H
from . import ragged_candidate_ranker as R

ARCHITECTURE = 'three-curve-chunked-coarse-action/D-direction-research-v1'
HEAD_SCHEMA = 'coarse-compatibility-head/v1'
HEAD_KINDS = ('concat', 'bilinear')
CHUNK_ACTIONS = 32
MAX_ROWS = R.MAX_ROWS


ContextScores = BASE.ContextScores
ScoredBatch = BASE.ScoredBatch


def network(contract, *, head_kind='concat', d_direction=False):
    if type(d_direction) is not bool:
        raise ValueError('Explicit Boolean D-direction option required')
    if d_direction and head_kind != 'bilinear':
        raise ValueError('The D-direction prototype requires the unchanged bilinear head')
    if DIRECTION.FEATURES != H.FEATURES:
        raise ValueError('Encoder width differs from the unchanged head')
    import torch
    from torch import nn
    if not isinstance(contract, R.InputContract):
        raise ValueError('Explicit physical input contract required')
    if type(head_kind) is not str or head_kind not in HEAD_KINDS:
        raise ValueError('Explicit concat or bilinear head required')
    contract.check()

    class Ranker(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = DIRECTION.network(1,d_direction=d_direction).encoder
            self.parent_encoder = nn.Sequential(nn.Linear(F.PARENT_WIDTH, 64), nn.GELU(), nn.LayerNorm(64))
            self.action_encoder = nn.Sequential(nn.Linear(F.ACTION_WIDTH, 64), nn.GELU(), nn.LayerNorm(64))
            self.operation_encoder = nn.Sequential(nn.Linear(F.OPERATION_WIDTH, 32), nn.GELU(), nn.Linear(32, 32))
            self.condition = nn.Sequential(nn.Linear(160, H.FEATURES), nn.GELU(), nn.LayerNorm(H.FEATURES))
            self.head_kind = head_kind
            if head_kind == 'concat':
                self.compatibility = nn.Sequential(nn.Linear(3 * H.FEATURES, 64), nn.GELU(), nn.Linear(64, 1))
            else:
                self.observation_projection = nn.Linear(H.FEATURES, H.FEATURES, bias=False)
                self.candidate_projection = nn.Linear(H.FEATURES, H.FEATURES, bias=False)
                self.candidate_bias = nn.Linear(H.FEATURES, 1)
            self.input_contract = contract
            self._input_identity = contract.identity
            self._portable_architecture = ARCHITECTURE if d_direction else BASE.ARCHITECTURE

        def get_extra_state(self):
            state=dict(architecture=BASE.ARCHITECTURE, input_contract_identity=self._input_identity,
                head_schema=HEAD_SCHEMA, head_kind=head_kind, retrieval_width=H.FEATURES,
                features_schema=F.SCHEMA, parent_schema=F.PARENT_SCHEMA, probe_schema=F.PROBE_SCHEMA,
                action_schema=F.A.SCHEMA, max_actions=F.MAX_ACTIONS,
                parent_feature_schema=F.PARENT_FEATURE_SCHEMA, max_parent_sites=F.MAX_PARENT_SITES,
                site_count_scale=F.SITE_COUNT_SCALE,
                semantics='observed_weak_group_compatibility_not_physical_absence')
            if d_direction:
                self.encoder._check_direction_contract()
                normalization=DIRECTION.input_contract()
                state.update(architecture=ARCHITECTURE,encoder_architecture=DIRECTION.DIRECTION_ARCHITECTURE,
                    encoder_normalization=normalization,
                    joint_input_identity=C.digest(dict(physical_input_identity=self._input_identity,normalization=normalization)))
            return state

        def set_extra_state(self, state):
            if state != self.get_extra_state():
                raise ValueError('Checkpoint feature/probe/input semantics differ')

        def _score_context(self, observed, catalogue, chunk_size, *, static_inputs=None):
            """Private all-at-once comparison seam; public forward fixes chunk32."""
            if self.head_kind != head_kind:
                raise ValueError('Model head kind changed')
            if type(chunk_size) is not int or not 1 <= chunk_size <= F.MAX_ACTIONS:
                raise ValueError('Bounded integer candidate chunk required')
            if not catalogue.actions:
                return observed.new_empty((len(observed), 0))
            if static_inputs is not None:
                from .coarse_tensor_inputs import PreparedStatic
                if type(static_inputs) is not PreparedStatic:
                    raise ValueError('Explicit prepared static tensor inputs required')
                static_inputs.check(catalogue, observed, chunk_size)
            tensor = lambda a: torch.tensor(np.array(a, copy=True), dtype=observed.dtype, device=observed.device)
            parent_raw = tensor(catalogue.parent_features) if static_inputs is None else static_inputs.parent
            parent = self.parent_encoder(parent_raw[None, :])
            # One observation projection per context, never per candidate chunk.
            projected = self.observation_projection(observed) if head_kind == 'bilinear' else None
            chunks = []
            for start in range(0, len(catalogue.actions), chunk_size):
                actions = catalogue.actions[start:start + chunk_size]
                if static_inputs is None:
                    static = self.action_encoder(tensor(np.stack([a.values for a in actions])))
                    lengths = [len(a.operations) for a in actions]
                    padded = np.zeros((len(actions), max(lengths), F.OPERATION_WIDTH), dtype=np.float64)
                    support = np.zeros((len(actions), max(lengths)), dtype=np.bool_)
                    for row, action in enumerate(actions):
                        padded[row, :lengths[row]] = action.operations
                        support[row, :lengths[row]] = True
                    valid_ops = torch.tensor(support, dtype=torch.bool, device=observed.device)
                    operation_raw = tensor(padded)
                else:
                    block = static_inputs.chunks[start // chunk_size]
                    if (block.start, block.stop) != (start, start + len(actions)):
                        raise ValueError('Static chunk layout changed')
                    operation_raw, valid_ops = block.operations, block.support
                    static = self.action_encoder(block.actions)
                encoded_ops = self.operation_encoder(operation_raw)
                # Mask after the final biased layer: padded zeros must not
                # contribute the encoder's bias or dilute the true mean.
                encoded_ops = encoded_ops.masked_fill(~valid_ops[:, :, None], 0.)
                operators = encoded_ops.sum(dim=1) / valid_ops.sum(dim=1, keepdim=True).to(observed.dtype)
                conditioned = self.condition(torch.cat((parent.expand(len(actions), -1), static, operators), dim=1))
                if head_kind == 'concat':
                    # Keep the previous default concat calculation unchanged.
                    h = observed[:, None, :].expand(-1, len(actions), -1)
                    a = conditioned[None, :, :].expand(len(observed), -1, -1)
                    chunks.append(self.compatibility(torch.cat((h, a, h * a), dim=2)).squeeze(-1))
                else:
                    candidates = self.candidate_projection(conditioned)
                    bias = self.candidate_bias(conditioned).squeeze(-1)
                    chunks.append(projected @ candidates.transpose(0, 1) / math.sqrt(H.FEATURES) + bias[None, :])
            result = torch.cat(chunks, dim=1)
            if not bool(torch.isfinite(result).all()):
                raise ValueError('Nonfinite action score')
            return result

        def forward(self, values, valid, *, row_contexts, catalogues):
            self.input_contract.check()
            if self.input_contract.identity != self._input_identity:
                raise ValueError('Model input contract changed')
            if (not isinstance(values, torch.Tensor) or values.device.type != 'cpu' or values.dtype != torch.float32
                    or values.ndim != 3 or not 1 <= len(values) <= MAX_ROWS
                    or values.shape[1:] != (3, len(self.input_contract.q_edges) - 1)):
                raise ValueError('Bounded CPU float32 exactly-three-curve input required')
            if (not isinstance(valid, torch.Tensor) or valid.dtype != torch.bool or valid.device != values.device
                    or valid.shape != (len(values), values.shape[-1])):
                raise ValueError('Matching support mask required')
            if not isinstance(row_contexts, (list, tuple)) or len(row_contexts) != len(values):
                raise ValueError('Each row requires an explicit parent/field/probe context')
            contexts = []
            for key in row_contexts:
                if not isinstance(key, tuple) or len(key) != 3:
                    raise ValueError('Exact typed context key required')
                contexts.append(tuple(C._sha(x) for x in key))
            if not isinstance(catalogues, dict) or set(catalogues) != set(contexts):
                raise ValueError('Exactly the supplied row contexts must be available')
            from .typed_gamma_features import TypedGammaCatalogue
            from .typed_intermediate_features import TypedIntermediateCatalogue
            for key, catalogue in catalogues.items():
                if type(catalogue) not in (F.FeatureCatalogue, TypedGammaCatalogue, TypedIntermediateCatalogue) or key != catalogue.context_key:
                    raise ValueError('Probe/source catalogue context differs')
                catalogue.check()
            observed = self.encoder.embedding(values, valid)
            if not bool(torch.isfinite(observed).all()):
                raise ValueError('Nonfinite observed embedding')
            results = []
            for key in sorted(catalogues):
                catalogue = catalogues[key]
                rows = tuple(i for i, context in enumerate(contexts) if context == key)
                scores = self._score_context(observed[list(rows)], catalogue, CHUNK_ACTIONS)
                results.append(ContextScores(key, rows, tuple(a.key for a in catalogue.actions),
                    tuple(a.group for a in catalogue.actions), scores, catalogue.unscored))
            return ScoredBatch(tuple(results), len(values), self._input_identity)

    return Ranker()


weak_loss = BASE.weak_loss


def description(*, head_kind='concat', d_direction=False):
    if type(d_direction) is not bool:
        raise ValueError('Explicit Boolean D-direction option required')
    if not d_direction:
        return BASE.description(head_kind=head_kind)
    if head_kind != 'bilinear':
        raise ValueError('The D-direction prototype requires the unchanged bilinear head')
    if type(head_kind) is not str or head_kind not in HEAD_KINDS:
        raise ValueError('Explicit concat or bilinear head required')
    return dict(architecture=ARCHITECTURE, channels=3, encoder_features=H.FEATURES,
        encoder_normalization=DIRECTION.input_contract(), supported_device_types=['cpu'],
        normalization_float64_intermediates=True,
        head_kind=head_kind, head_schema=HEAD_SCHEMA,
        candidate_chunk=CHUNK_ACTIONS, max_actions=F.MAX_ACTIONS, static_dropout=False,
        max_parent_sites=F.MAX_PARENT_SITES, parent_features=F.PARENT_WIDTH,
        normalization='complete per-context coarse groups, after all chunks',
        probe_context='source-bound explicit PXC/PNT/PNC; not inferred from parent identity',
        training_admitted=False, accuracy_qualified=False, cross_probe_generalization=False)
