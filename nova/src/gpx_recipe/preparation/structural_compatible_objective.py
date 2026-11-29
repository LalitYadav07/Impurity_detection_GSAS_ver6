"""Supervise every distinct compatible symmetry, without alias multiplicity.

Equal mass within an ambiguous target set is a training convention, not a
physical prior or a probability that each space group is present. Calibration
and native refinement still determine the useful work set and interpretation.
"""
import math

OBJECTIVE='uniform-distinct-compatible-space-group-cross-entropy/v1'
SELECTION='all-training-rows-seen/validation-macro-compatible-nll-then-loss/v1'


def partial_set_terms(logits, compatible):
    """Legacy any-compatible NLL, evaluated without large-logit cancellation.

    This preserves the any-compatible objective used by the older eight-curve
    ranker. It is distinct from the all-compatible objective in ``terms``.
    Centering precedes both reductions; CPU/CUDA use float64 accumulation while
    retaining autograd to the original logits. MPS uses supported float32 and
    rejects a centered range that cannot be represented on that device.
    """
    import torch
    if (not isinstance(logits,torch.Tensor) or not logits.is_floating_point()
            or logits.ndim!=2 or not logits.shape[0] or not logits.shape[1]
            or not isinstance(compatible,torch.Tensor) or compatible.dtype!=torch.bool
            or compatible.shape!=logits.shape or compatible.device!=logits.device
            or not bool(compatible.any(1).all()) or not bool(torch.isfinite(logits).all())):
        raise ValueError('Finite logits and complete nonempty compatible class sets required')
    dtype=torch.float32 if logits.device.type=='mps' else torch.float64
    values=logits.to(dtype=dtype)
    values=values-values.amax(dim=1,keepdim=True).detach()
    if not bool(torch.isfinite(values).all()):
        raise ValueError('Centered structural score range exceeds finite arithmetic')
    losses=(torch.logsumexp(values,dim=1)
            -torch.logsumexp(values.masked_fill(~compatible,-torch.inf),dim=1))
    if not bool(torch.isfinite(losses).all()):
        raise ValueError('Nonfinite compatible-set likelihood')
    return losses


def terms(logits,compatible):
    """Return row losses and individual negative log scores, with gradients."""
    import torch
    if (logits.ndim!=2 or compatible.shape!=logits.shape or compatible.dtype!=torch.bool
            or not len(logits) or not compatible.any(1).all()):
        raise ValueError('Every training row needs its complete nonempty compatible class set')
    negative=-torch.nn.functional.log_softmax(logits,dim=1)
    losses=negative.masked_fill(~compatible,0.).sum(1)/compatible.sum(1)
    if not torch.isfinite(negative).all() or not torch.isfinite(losses).all():
        raise ValueError('Nonfinite all-compatible training scores')
    return losses,negative


def checkpoint_key(metrics):
    """New runs retain rare aliases; old numerical checkpoints stay readable."""
    if not isinstance(metrics,dict):raise ValueError('A checked validation metric is required')
    from .structural_label_retention import validate_metrics
    validate_metrics(metrics)
    if metrics.get('loss_method')==OBJECTIVE:
        values=(metrics.get('macro_compatible_nll'),metrics.get('loss'))
    elif 'loss_method' not in metrics:
        # Legacy recovery is still bound to its exact code/data identity.
        values=tuple(metrics.get(k) for k in ('macro_top5','top5','loss'))
        if all(type(v) in (int,float) for v in values):values=(-values[0],-values[1],values[2])
    else:raise ValueError('Unknown structural validation objective')
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in values):
        raise ValueError('Finite validation selection scores are required')
    if 'mode_validation' in metrics:
        from .structural_joint_modes import validate_metrics
        mode=validate_metrics(metrics['mode_validation'])
        if metrics.get('loss_method')!=OBJECTIVE or len(mode['classes'])<2:
            raise ValueError('Joint validation needs the same all-compatible class objective')
        mode_loss=mode['loss'] if mode['available'] else 0.
        return (values[0]/math.log(len(mode['classes']))+mode_loss,*values)
    return tuple(values)


def validate_policy(metadata):
    """Check a newly declared policy without reinterpreting legacy models."""
    from .structural_joint_modes import OBJECTIVE as JOINT_OBJECTIVE,SELECTION as JOINT_SELECTION
    joint=(metadata.get('training_objective')==JOINT_OBJECTIVE or metadata.get('checkpoint_selection')==JOINT_SELECTION)
    if 'training_objective' not in metadata and metadata.get('checkpoint_selection') not in {SELECTION,JOINT_SELECTION}:return
    history=metadata.get('history');epochs=metadata.get('epochs')
    if (metadata.get('training_objective')!=(JOINT_OBJECTIVE if joint else OBJECTIVE)
            or metadata.get('checkpoint_selection')!=(JOINT_SELECTION if joint else SELECTION)
            or type(epochs)is not int or not 1<=epochs<=1000
            or not isinstance(history,list) or len(history)!=epochs):
        raise ValueError('All-compatible training needs its exact objective and validation history')
    eligible=[]
    from .structural_label_retention import validate_metrics
    def retention(metric,role):
        dataset=metadata.get('dataset');parts=dataset.get('partitions') if isinstance(dataset,dict) else None
        partition=parts.get(role) if isinstance(parts,dict) else None
        counts=metadata.get('counts')
        validate_metrics(metric,classes=metadata.get('classes'),rows=partition.get('rows') if isinstance(partition,dict) else None,
            class_rows=counts.get(role) if isinstance(counts,dict) else None)
    for i,row in enumerate(history):
        if (not isinstance(row,dict) or row.get('epoch')!=i+1
                or type(row.get('checkpoint_eligible'))is not bool
                or not isinstance(row.get('validation'),dict)
                or row['validation'].get('loss_method')!=OBJECTIVE
                or ('mode_validation' in row['validation'])!=joint):
            raise ValueError('All-compatible training history changed its selection policy')
        checkpoint_key(row['validation'])
        retention(row['validation'],'validation')
        if row['checkpoint_eligible']:eligible.append(row)
    if not eligible or metadata.get('selected_epoch')!=min(eligible,key=lambda row:checkpoint_key(row['validation']))['epoch']:
        raise ValueError('The structural model lost its all-compatible validation-selected checkpoint')
    if (not isinstance(metadata.get('test'),dict) or metadata['test'].get('loss_method')!=OBJECTIVE
            or ('mode_validation' in metadata['test'])!=joint):
        raise ValueError('The structural test uses a different objective from training')
    checkpoint_key(metadata['test'])
    retention(metadata['test'],'test')
