"""Post-hoc within-parent class-support strata; no fitting, models or file I/O.

The caller authenticates row identity and catalogue provenance. Only eligible
TRAIN labels build the seen sets. Source identifiers count retained records,
not independently certified physical families.
"""
from collections import defaultdict
import math
import numpy as np
from . import coarse_ranking_metrics as M
from . import adaptive_candidate_sets as A

PREFIX = 'class_support/'
MASK_NAMES = ('all_targets_seen', 'any_target_seen', 'no_target_seen',
              'any_target_unseen', 'mixed_seen_and_unseen')


def _record(row):
    if not isinstance(row, dict):raise ValueError('Explicit row metadata required')
    for key in ('parent_id','source_id'):
        if not isinstance(row.get(key),str)or not 1<=len(row[key])<=256:
            raise ValueError('Bounded parent/source identifiers required')
    fold,effective,weight=row['original_fold'],row['effective_fold'],row['original_weight']
    if (type(fold)is not int or fold not in(0,1)or type(effective)is not int or effective not in(-1,fold)
        or type(weight)not in(int,float)or not math.isfinite(weight)or weight<0):
        raise ValueError('Original TRAIN/VAL disposition and nonnegative weight required')
    return effective==fold and weight>0


def build_seen_classes(records,catalogue_groups):
    """Build each parent's seen labels from TRAIN only; do not inspect VAL labels."""
    if not isinstance(records,(list,tuple))or not 1<=len(records)<=M.MAX_ROWS:
        raise ValueError('Bounded full TRAIN/VAL metadata required')
    if not isinstance(catalogue_groups,dict)or not catalogue_groups:raise ValueError('Explicit per-parent catalogues required')
    catalogues={parent:M._groups(groups)for parent,groups in catalogue_groups.items()}
    seen={parent:set()for parent in catalogues};sources=defaultdict(set);present=set()
    for row in records:
        eligible=_record(row);parent=row['parent_id'];present.add(parent)
        if parent not in catalogues:raise ValueError('Parent lacks a catalogue')
        if eligible and row['original_fold']==0:
            target=M._targets(row['alias_union'],set(catalogues[parent]))
            seen[parent].update(target);sources[parent].add(row['source_id'])
    if present!=set(catalogues)or any(not seen[p]for p in catalogues):
        raise ValueError('Every evaluated parent must have eligible TRAIN labels; unseen parents are a separate experiment')
    return {parent:dict(parent_id=parent,groups=catalogues[parent],joint=frozenset(seen[parent]),
        space_group=frozenset(g[0]for g in seen[parent]),TRAIN_source_records=len(sources[parent]))for parent in catalogues}


def partition(records,groups,seen):
    """Return exact masks and denominators for one eligible parent/fold partition."""
    keys=M._groups(groups)
    if tuple(seen['groups'])!=keys:raise ValueError('Seen set catalogue column contract differs')
    if not isinstance(records,(list,tuple))or not 1<=len(records)<=M.MAX_ROWS:
        raise ValueError('Nonempty bounded partition required')
    parent=records[0]['parent_id'];fold=records[0]['original_fold'];targets=[]
    if seen['parent_id']!=parent or not seen['joint']<=set(keys)or seen['space_group']!=frozenset(g[0]for g in seen['joint']):
        raise ValueError('Parent-bound TRAIN seen-set differs')
    for row in records:
        if not _record(row)or row['parent_id']!=parent or row['original_fold']!=fold:
            raise ValueError('One eligible original parent/fold partition required')
        targets.append(M._targets(row['alias_union'],set(keys)))
    masks={};metadata={}
    for level,values in [('joint',targets),('space_group',[frozenset(g[0]for g in x)for x in targets])]:
        trained=seen[level];seen_flags=[bool(x&trained)for x in values];unseen_flags=[bool(x-trained)for x in values]
        flags={'all_targets_seen':[not x for x in unseen_flags],'any_target_seen':seen_flags,
            'no_target_seen':[not x for x in seen_flags],'any_target_unseen':unseen_flags,
            'mixed_seen_and_unseen':[a and b for a,b in zip(seen_flags,unseen_flags)]}
        appeared=set().union(*values);per_subset={}
        for name in MASK_NAMES:
            mask=np.array(flags[name],dtype=np.bool_);masks[PREFIX+level+'/'+name]=mask
            per_subset[name]=dict(rows=int(mask.sum()),unique_source_records=len({r['source_id']for r,on in zip(records,mask)if on}))
        metadata[level]=dict(TRAIN_seen_classes=len(trained),partition_target_classes=len(appeared),
            partition_classes_unseen_in_TRAIN=sorted(appeared-trained),partition_unseen_class_count=len(appeared-trained),
            subsets=per_subset)
    return dict(parent_id=parent,fold=fold,rows=len(records),unique_source_records=len({r['source_id']for r in records}),
        TRAIN_source_records=seen['TRAIN_source_records'],seen_parent=True,
        scope='Class novelty within an already TRAIN-observed parent; completely unseen parents are not tested',
        source_count_units='distinct retained source_id records, not independently certified physical families',
        masks=masks,metadata=metadata)


def summarize(probabilities,groups,records,seen,*,other_strata=None,mass_levels=(.9,.95)):
    """Share one top-k and one mass ranking over existing and support masks."""
    prepared=partition(records,groups,seen)
    others={}if other_strata is None else dict(other_strata)
    if any(name.startswith(PREFIX)for name in others):raise ValueError('Reserved class-support mask prefix')
    masks=dict(others,**prepared['masks'])
    ranking=M.summarize_strata(probabilities,groups,[r['alias_union']for r in records],masks,top_k=(1,5))
    adaptive=A.summarize_mass_strata(probabilities,groups,[r['alias_union']for r in records],masks,mass_levels=mass_levels)
    out={k:v for k,v in prepared.items()if k!='masks'};out.update(schema='radar-seen-class-evaluation/v1',levels={})
    for level in ('joint','space_group'):
        out['levels'][level]={}
        for name in MASK_NAMES:
            key=PREFIX+level+'/'+name;counts=prepared['metadata'][level]['subsets'][name]
            out['levels'][level][name]=dict(**counts,ranking={k:v for k,v in ranking[key][level].items()if k!='classes'},adaptive=adaptive[key][level])
    out.update(calibrated=False,absence_proof=False,labels_changed_for_fitting=False)
    return dict(seen_unseen=out,other_adaptive={name:adaptive[name]for name in others},
        other_ranking={name:ranking[name]for name in others})


def support_census(records,catalogue_groups,seen=None):
    """Exact metadata counts used as a pre-score admission comparison."""
    seen=build_seen_classes(records,catalogue_groups)if seen is None else seen
    output={}
    for parent,groups in catalogue_groups.items():
        parts={fold:partition([r for r in records if r['parent_id']==parent and r['original_fold']==fold
            and r['effective_fold']==fold and r['original_weight']>0],groups,seen[parent])for fold in(0,1)}
        item=dict(TRAIN_rows=parts[0]['rows'],VAL_rows=parts[1]['rows'],
            TRAIN_source_records=parts[0]['unique_source_records'],VAL_source_records=parts[1]['unique_source_records'])
        for level in ('joint','space_group'):
            train,val=parts[0]['metadata'][level],parts[1]['metadata'][level]
            item[level]=dict(classes_with_any_TRAIN_target=train['partition_target_classes'],
                classes_with_any_VAL_target=val['partition_target_classes'],
                VAL_classes_unseen_in_TRAIN=val['partition_classes_unseen_in_TRAIN'],
                VAL_classes_unseen_in_TRAIN_count=val['partition_unseen_class_count'],
                VAL_rows_no_TRAIN_seen_class=val['subsets']['no_target_seen']['rows'],
                VAL_rows_any_TRAIN_unseen_class=val['subsets']['any_target_unseen']['rows'],
                VAL_rows_mixed_seen_and_unseen=val['subsets']['mixed_seen_and_unseen']['rows'],
                VAL_no_seen_source_records=val['subsets']['no_target_seen']['unique_source_records'],
                VAL_any_unseen_source_records=val['subsets']['any_target_unseen']['unique_source_records'])
        output[parent]=item
    return output
