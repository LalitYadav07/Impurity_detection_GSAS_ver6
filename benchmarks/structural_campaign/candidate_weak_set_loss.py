"""Stable weak coarse-group loss; no encoder, feature builder or trainer.

Rows supervise compatible SG/primitive-index sets.  They do not supervise
which chart within a coarse group is correct.  Missing coverage raises rather
than dropping a label or silently removing a row.
"""
import math
from .parent_candidate_contract import group_key, _sha, MAX_SOURCES

MAX_CANDIDATES = MAX_SOURCES + 3


def _loop_group_scores(working, rows):
    """Original reducer, also retained for devices not yet qualified below."""
    import torch
    return torch.stack([torch.logsumexp(working[:, ids], dim=1)-math.log(len(ids))
                        for ids in rows], dim=1)


def _group_scores(working, rows):
    """Bounded CPU segmented log-mean-exp; duplicate handling stays upstream."""
    import torch
    if working.device.type != 'cpu':
        return _loop_group_scores(working, rows)
    columns = [j for group in rows for j in group]
    segments = [i for i, group in enumerate(rows) for _ in group]
    index = torch.tensor(segments, dtype=torch.long, device=working.device)[None, :].expand(len(working), -1)
    values = working.index_select(1, torch.tensor(columns, dtype=torch.long, device=working.device))
    # The shift is a numerical stabilizer, not a learned operation. Detaching
    # it preserves the logsumexp derivative, including exact maximum ties.
    maximum = working.new_full((len(working), len(rows)), -torch.inf)
    maximum.scatter_reduce_(1, index, values.detach(), reduce='amax', include_self=True)
    total = working.new_zeros(maximum.shape).scatter_add(1, index, torch.exp(values-maximum.gather(1, index)))
    count = working.new_tensor([len(group) for group in rows])
    return maximum + torch.log(total) - torch.log(count)[None, :]


def _loop_target_losses(grouped, denominator, targets):
    import torch
    return torch.stack([denominator[i]-torch.logsumexp(grouped[i, ids], dim=0)
                        for i, ids in enumerate(targets)])


def _target_losses(grouped, denominator, targets):
    import torch
    if grouped.device.type != 'cpu':
        return _loop_target_losses(grouped, denominator, targets)
    selected = torch.zeros(grouped.shape, dtype=torch.bool, device=grouped.device)
    for i, ids in enumerate(targets):
        selected[i, ids] = True
    return denominator-torch.logsumexp(grouped.masked_fill(~selected, -torch.inf), dim=1)


def group_balanced_nll(scores,candidate_ids,candidate_groups,targets,*,row_parent_ids,coverage_all,sample_weight=None):
    """Return per-row loss and canonical group scores.

    Each distinct exact candidate has equal mass within its coarse group;
    each coarse group has equal base mass. Duplicate IDs require identical
    scores and group assignments, and are collapsed before aggregation.
    One call contains one parent inventory/subbatch. Candidate IDs are exact
    (parent_sha256,static_descriptor_sha256) keys from Inventory.loss_layout.
    Artifact/source IDs must not be substituted, since that would weight a
    descriptor by data-sampler multiplicity. Route mixed-parent batches into
    separate calls; coarse SG/index keys alone are not a cross-parent namespace.
    Group scores are returned after a common row shift, not as absolute logits.
    """
    import torch
    if not isinstance(scores,torch.Tensor)or scores.ndim!=2 or scores.dtype not in (torch.float32,torch.float64):raise ValueError('Finite float32/64 score matrix required')
    if not bool(torch.isfinite(scores).all()):raise ValueError('Nonfinite score')
    b,c=scores.shape
    if not 1<=b<=256 or not 1<=c<=MAX_CANDIDATES or len(candidate_ids)!=c or len(candidate_groups)!=c or len(targets)!=b or len(coverage_all)!=b or len(row_parent_ids)!=b:raise ValueError('Complete bounded ragged batch metadata required')
    if any(type(v)is not bool or not v for v in coverage_all):raise ValueError('Every requested compatibility group must be covered; no silent dropout')
    keys=[]
    for identity in candidate_ids:
        if not isinstance(identity,(tuple,list))or len(identity)!=2:raise ValueError('Namespaced candidate key required')
        keys.append((_sha(identity[0]),_sha(identity[1])))
    parents={x[0]for x in keys}
    if len(parents)!=1 or any(_sha(pid)not in parents for pid in row_parent_ids):raise ValueError('One exact parent inventory per loss call required')
    # A common shift must precede every log-mean-exp. Subtracting two large
    # unshifted logsumexp values would lose even a log(2) loss at 1e20 float32.
    working=scores.to(dtype=torch.float64)
    shift=working.amax(dim=1,keepdim=True).detach()
    working=working-shift
    if not bool(torch.isfinite(working).all()):raise ValueError('Centered score range exceeds finite arithmetic')
    representatives={};assignments={}
    for j,(identity,group)in enumerate(zip(keys,candidate_groups)):
        group=group_key(group)
        if identity in representatives:
            k=representatives[identity]
            if assignments[identity]!=group or not torch.equal(scores[:,k],scores[:,j]):raise ValueError('Conflicting exact duplicate')
        else:representatives[identity]=j;assignments[identity]=group
    groups={}
    for identity in sorted(representatives):groups.setdefault(assignments[identity],[]).append(representatives[identity])
    keys=tuple(sorted(groups))
    grouped=_group_scores(working,[groups[key]for key in keys]);denominator=torch.logsumexp(grouped,dim=1)
    lookup={k:j for j,k in enumerate(keys)}
    target_columns=[]
    for i,target in enumerate(targets):
        wanted=tuple(sorted(set(group_key(k)for k in target)))
        if not wanted or any(k not in lookup for k in wanted):raise ValueError('Known compatibility set is absent from catalogue')
        target_columns.append([lookup[k]for k in wanted])
    loss=_target_losses(grouped,denominator,target_columns)
    if not bool(torch.isfinite(loss).all()):raise ValueError('Loss exceeds finite arithmetic range')
    if sample_weight is None:weight=torch.ones(b,dtype=torch.float64,device=scores.device)
    else:
        if not isinstance(sample_weight,torch.Tensor)or sample_weight.shape!=(b,)or sample_weight.dtype!=scores.dtype or sample_weight.device!=scores.device:raise ValueError('Matching per-row weights required')
        weight=sample_weight.to(dtype=torch.float64)
        if not bool(torch.isfinite(weight).all())or bool((weight<0).any())or not bool(weight.max()>0):raise ValueError('Finite nonnegative weights with positive total required')
    scaled=weight/weight.max()
    normalized=scaled/scaled.sum()
    mean=(loss*normalized).sum()
    if not bool(torch.isfinite(mean)):raise ValueError('Weighted loss exceeds finite arithmetic range')
    return dict(loss_per_row=loss,weighted_mean=mean,group_scores=grouped,group_scores_are_row_shifted=True,row_score_shift=shift[:,0],groups=keys,parent_id=next(iter(parents)),fine_chart_supervised=False)
