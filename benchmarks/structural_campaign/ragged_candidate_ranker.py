"""Three-curve, parent-conditioned candidate compatibility prototype.

No fixed observed SG/index head, real-data loader, optimizer or training loop.
The shared encoder is the existing 128-feature hierarchical pair encoder.
Candidates are scored in canonical static-key order, after duplicate collapse.
Every row retains unscored candidates; weak supervision refuses missing ANY of
its requested coarse groups. Fine-chart truth is never inferred from a label.
"""
from dataclasses import dataclass
import numpy as np

from . import parent_candidate_contract as C
from . import static_candidate_descriptors as D
from . import hierarchical_pair_encoder as H
from .candidate_weak_set_loss import group_balanced_nll


ARCHITECTURE = 'three-curve-ragged-static-compatibility/research-v2-ionic-species'
MAX_ROWS = 32


@dataclass(frozen=True)
class InputContract:
    q_edges: np.ndarray
    transform_identity: str
    identity: str

    def check(self):
        if (not isinstance(self.q_edges, np.ndarray) or self.q_edges.dtype != np.float64
                or self.q_edges.flags.writeable or self.q_edges.ndim != 1
                or not 65 <= len(self.q_edges) <= 8193 or not np.isfinite(self.q_edges).all()
                or not np.all(np.diff(self.q_edges) > 0)):
            raise ValueError('Immutable increasing physical Q edges required')
        spacing = np.diff(self.q_edges)
        if not np.allclose(spacing, spacing[0], rtol=1e-11, atol=0):
            raise ValueError('Existing encoder requires uniform physical Q bins')
        C._sha(self.transform_identity)
        if self.identity != C.digest(dict(q_edges=self.q_edges.tolist(), transform_identity=self.transform_identity,
                                           channels=['before', 'current', 'signed_difference_before_transform'])):
            raise ValueError('Input feature contract changed')


def input_contract(q_edges, *, transform_identity):
    """Bind preprocessing and physical grid, not observed data or learned IDs.

    The existing encoder positions assume uniform physical Q bins. They do not
    support arbitrary nonuniform edges. Values must already use the bound
    transform, with signed difference formed before that nonlinear transform.
    """
    C._sha(transform_identity)
    q = np.asarray(q_edges)
    if q.dtype != np.float64 or q.ndim != 1 or not 65 <= len(q) <= 8193 or not np.isfinite(q).all():
        raise ValueError('Finite float64 physical Q edges required')
    spacing = np.diff(q)
    if not np.all(spacing > 0) or not np.allclose(spacing, spacing[0], rtol=1e-11, atol=0):
        raise ValueError('Existing encoder requires uniform physical Q bins')
    edges = np.frombuffer(q.tobytes(), dtype=np.float64)
    identity = C.digest(dict(q_edges=edges.tolist(), transform_identity=transform_identity,
                            channels=['before', 'current', 'signed_difference_before_transform']))
    result = InputContract(edges, transform_identity, identity)
    result.check()
    return result


@dataclass(frozen=True)
class ParentScores:
    parent_id: str
    row_indices: tuple
    candidate_keys: tuple
    candidate_groups: tuple
    scores: object
    unscored: tuple


@dataclass(frozen=True)
class ScoredBatch:
    parents: tuple
    row_count: int
    input_contract_identity: str
    fine_chart_truth: str = 'unknown'


def network(contract):
    """Create an untrained CPU prototype without an observed-class vocabulary."""
    import torch
    from torch import nn
    if not isinstance(contract, InputContract):
        raise ValueError('Explicit feature contract required')
    contract.check()

    class Ranker(nn.Module):
        def __init__(self):
            super().__init__()
            # Reuse the identical encoder; the temporary one-output legacy head
            # is discarded and is not registered or used by this architecture.
            self.encoder = H.network(1).encoder
            self.parent_encoder = nn.Sequential(nn.Linear(D.PARENT_WIDTH, 64), nn.GELU(), nn.LayerNorm(64))
            self.static_encoder = nn.Sequential(nn.Linear(D.CANDIDATE_WIDTH, 64), nn.GELU(), nn.LayerNorm(64))
            self.operation_encoder = nn.Sequential(nn.Linear(D.OPERATION_WIDTH, 32), nn.GELU(), nn.Linear(32, 32))
            self.condition = nn.Sequential(nn.Linear(160, H.FEATURES), nn.GELU(), nn.LayerNorm(H.FEATURES))
            self.compatibility = nn.Sequential(nn.Linear(3 * H.FEATURES, 64), nn.GELU(), nn.Linear(64, 1))
            self.input_contract = contract
            self._input_contract_identity = contract.identity
            self._portable_architecture = ARCHITECTURE

        def get_extra_state(self):
            return dict(architecture=ARCHITECTURE, input_contract_identity=self._input_contract_identity,
                        descriptor_schema=D.SCHEMA, semantics='weak_coarse_compatibility_not_maximal_symmetry')

        def set_extra_state(self, state):
            if state != self.get_extra_state():
                raise ValueError('Checkpoint input/descriptor/semantic contract differs')

        def forward(self, values, valid, *, row_parent_ids, catalogues):
            self.input_contract.check()
            if self.input_contract.identity != self._input_contract_identity:
                raise ValueError('Model input contract changed')
            if (not isinstance(values, torch.Tensor) or values.device.type != 'cpu' or values.dtype != torch.float32
                    or values.ndim != 3 or not 1 <= len(values) <= MAX_ROWS
                    or values.shape[1:] != (3, len(self.input_contract.q_edges) - 1)):
                raise ValueError('Bounded CPU float32 exactly-three-curve batch on bound grid required')
            if (not isinstance(valid, torch.Tensor) or valid.device != values.device or valid.dtype != torch.bool
                    or valid.shape != (len(values), values.shape[-1])):
                raise ValueError('Matching explicit support mask required')
            if not isinstance(row_parent_ids, (tuple, list)) or len(row_parent_ids) != len(values):
                raise ValueError('Every row requires its exact parent namespace')
            if not isinstance(catalogues, dict) or set(catalogues) != set(row_parent_ids):
                raise ValueError('Exactly the row-parent catalogues required')
            for pid, catalogue in catalogues.items():
                C._sha(pid)
                if not isinstance(catalogue, D.Catalogue) or catalogue.parent_id != pid:
                    raise ValueError('Catalogue parent namespace differs')
                catalogue.check()
            # All row/catalogue admission precedes encoder work.
            embedded = self.encoder.embedding(values, valid)
            if not bool(torch.isfinite(embedded).all()):
                raise ValueError('Nonfinite observation embedding')
            results = []
            for pid in sorted(catalogues):
                catalogue = catalogues[pid]
                indices = tuple(i for i, p in enumerate(row_parent_ids) if p == pid)
                observation = embedded[list(indices)]
                if not catalogue.descriptors:
                    scores = observation.new_empty((len(indices), 0))
                else:
                    tensor = lambda a: torch.tensor(np.array(a, copy=True), dtype=values.dtype, device=values.device)
                    parent = self.parent_encoder(tensor(catalogue.parent_features)[None, :])
                    statics = self.static_encoder(tensor(np.stack([d.features for d in catalogue.descriptors])))
                    # No zero-padding dilution: each exact operation set is
                    # independently encoded and averaged over its actual size.
                    operations = torch.stack([self.operation_encoder(tensor(d.operations)).mean(dim=0)
                                              for d in catalogue.descriptors])
                    conditioned = self.condition(torch.cat((parent.expand(len(statics), -1), statics, operations), dim=1))
                    h = observation[:, None, :].expand(-1, len(statics), -1)
                    c = conditioned[None, :, :].expand(len(indices), -1, -1)
                    scores = self.compatibility(torch.cat((h, c, h * c), dim=2)).squeeze(-1)
                    if not bool(torch.isfinite(scores).all()):
                        raise ValueError('Nonfinite compatibility score')
                results.append(ParentScores(pid, indices, tuple(d.key for d in catalogue.descriptors),
                    tuple(d.group for d in catalogue.descriptors), scores, catalogue.unscored))
            return ScoredBatch(tuple(results), len(values), self.input_contract.identity)

    return Ranker()


def weak_loss(batch, targets, *, sample_weight=None):
    """Route weak groups per parent; any missing group is an explicit failure.

    Catalogue completeness is not inferred from targets. Unscored candidates
    remain visible in the score result, even when other candidates cover all
    known weak groups. No within-group chart supervision is manufactured.
    """
    import torch
    if not isinstance(batch, ScoredBatch) or len(targets) != batch.row_count or batch.fine_chart_truth != 'unknown':
        raise ValueError('Matching ragged score/weak-target batch required')
    if sorted(i for p in batch.parents for i in p.row_indices) != list(range(batch.row_count)):
        raise ValueError('Every row must appear exactly once')
    losses = [None] * batch.row_count
    for parent in batch.parents:
        requested = [tuple(sorted(set(C.group_key(g) for g in targets[i]))) for i in parent.row_indices]
        covered = set(parent.candidate_groups)
        if any(not groups or not set(groups) <= covered for groups in requested):
            raise ValueError('Unscored/missing requested compatibility group; no ANY/ALL dropout')
        output = group_balanced_nll(parent.scores, parent.candidate_keys, parent.candidate_groups, requested,
            row_parent_ids=[parent.parent_id] * len(parent.row_indices), coverage_all=[True] * len(parent.row_indices))
        for i, loss in zip(parent.row_indices, output['loss_per_row']):
            losses[i] = loss
    values = torch.stack(losses)
    if sample_weight is None:
        weight = torch.ones(batch.row_count, dtype=torch.float64, device=values.device)
    else:
        if (not isinstance(sample_weight, torch.Tensor) or sample_weight.shape != (batch.row_count,)
                or sample_weight.device != values.device or sample_weight.dtype not in (torch.float32, torch.float64)):
            raise ValueError('Matching finite row weights required')
        weight = sample_weight.to(dtype=torch.float64)
        if not bool(torch.isfinite(weight).all()) or bool((weight < 0).any()) or not bool(weight.max() > 0):
            raise ValueError('Finite nonnegative row weights with positive total required')
    normalized = weight / weight.max()
    normalized = normalized / normalized.sum()
    mean = (values * normalized).sum()
    if not bool(torch.isfinite(mean)):
        raise ValueError('Nonfinite global weighted weak loss')
    return dict(loss_per_row=values, weighted_mean=mean, fine_chart_supervised=False,
                parent_count=len(batch.parents), input_contract_identity=batch.input_contract_identity)


def description():
    return dict(architecture=ARCHITECTURE, encoder=H.description(), embedding_features=H.FEATURES,
        candidate_descriptor=D.description(), output='ragged parent-local compatibility, not calibrated probability',
        fixed_observed_class_head=False, unknown_fine_chart_truth=True, unscored_candidates_retained=True,
        semantics='Weak observed SG/index compatibility; representability is not maximal-symmetry truth',
        arbitrary_catalogue_completeness=False, trained=False, native_calls=0)
