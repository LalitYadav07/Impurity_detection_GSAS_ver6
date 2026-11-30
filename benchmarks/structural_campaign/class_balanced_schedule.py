"""Pure TRAIN-only scheduling; no feature, label, split or loss transformation.

Balance the anchor class within each unchanged parent step, then cycle sources
within that class and draw an existing row by its original weight. A weak row
keeps its full target set even when one member selected it. These are source
records, not independently certified physical families.
"""
from collections import Counter, defaultdict
import math
import random

SCHEMA = 'parent-local-class-source-schedule/v1'


def inventory(rows):
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError('Complete nonempty row metadata required')
    seen = set(); source_folds = {}; train = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for i, row in enumerate(rows):
        if not isinstance(row, dict): raise ValueError('Row metadata required')
        parent, source = row.get('parent_id'), row.get('source_id')
        raw, fold, effective, weight = (row.get(k) for k in ('raw_row_index','original_fold','effective_fold','original_weight'))
        if (not isinstance(parent,str) or not parent or not isinstance(source,str) or not source
                or type(raw)is not int or raw<0 or type(fold)is not int or fold not in (0,1)
                or type(effective)is not int or effective not in (-1,fold)
                or type(weight)not in (int,float) or not math.isfinite(weight) or weight<0):
            raise ValueError('Explicit original source, folds and finite weight required')
        key=(parent,raw)
        if key in seen: raise ValueError('Duplicate original row')
        seen.add(key)
        if source_folds.setdefault((parent,source),fold)!=fold:
            raise ValueError('One original fold per source required')
        targets=row.get('alias_union')
        if not isinstance(targets,(list,tuple)) or not targets: raise ValueError('Complete weak targets required')
        groups=[]
        for g in targets:
            if (not isinstance(g,(list,tuple)) or len(g)!=3
                    or any(type(v)is not int for v in g) or not 1<=g[0]<=230 or min(g[1:])<1):
                raise ValueError('Exact joint SG/index target required')
            groups.append(tuple(g))
        if len(set(groups))!=len(groups): raise ValueError('Duplicate weak target')
        if fold==0 and effective==0 and weight>0:
            for g in sorted(groups): train[parent][g][source].append(i)
    if not train: raise ValueError('No eligible TRAIN rows')
    if set(train)!={r['parent_id']for r in rows}: raise ValueError('Every parent must have eligible TRAIN rows')
    return {p:{g:dict(s)for g,s in groups.items()}for p,groups in train.items()}


def build(rows, *, updates, batch_size, seed):
    """Return immutable row-index batches and equally long anchor-class rows."""
    if (type(updates)is not int or not 1<=updates<=100000 or type(batch_size)is not int
            or not 1<=batch_size<=32 or type(seed)is not int):
        raise ValueError('Bounded explicit schedule settings required')
    pools=inventory(rows);parents=sorted(pools)
    if updates%len(parents): raise ValueError('Equal original parent update counts required')
    rng=random.Random(seed);class_queues={p:[]for p in parents};source_queues={};batches=[];anchors=[]
    for step in range(updates):
        p=parents[step%len(parents)];batch=[];anchor=[]
        for _ in range(batch_size):
            if not class_queues[p]:
                class_queues[p]=sorted(pools[p]);rng.shuffle(class_queues[p])
            g=class_queues[p].pop();key=(p,g)
            if not source_queues.get(key):
                source_queues[key]=sorted(pools[p][g]);rng.shuffle(source_queues[key])
            s=source_queues[key].pop();indices=pools[p][g][s]
            total=math.fsum(rows[i]['original_weight']for i in indices)
            point=rng.random()*total;acc=0.;chosen=indices[-1]
            for i in indices:
                acc+=rows[i]['original_weight']
                if point<acc:chosen=i;break
            batch.append(chosen);anchor.append(g)
        batches.append(tuple(batch));anchors.append(tuple(anchor))
    return tuple(batches),tuple(anchors)


def exposure(rows,batches,anchors=None):
    pools=inventory(rows);parents=sorted(pools);visits=Counter();anchor_counts=Counter();source_visits=Counter()
    if not batches or (anchors is not None and len(anchors)!=len(batches)): raise ValueError('Complete schedule required')
    for step,batch in enumerate(batches):
        p=parents[step%len(parents)]
        if not batch or (anchors is not None and len(anchors[step])!=len(batch)):raise ValueError('Complete batch required')
        for j,i in enumerate(batch):
            if type(i)is not int or not 0<=i<len(rows):raise ValueError('Exact row index required')
            r=rows[i]
            if r['parent_id']!=p or r['original_fold']!=0 or r['effective_fold']!=0 or r['original_weight']<=0:
                raise ValueError('Schedule violates original parent/TRAIN admission')
            visits[i]+=1;source_visits[(p,r['source_id'])]+=1
            if anchors is not None:
                g=tuple(anchors[step][j])
                if g not in {tuple(x)for x in r['alias_union']}:raise ValueError('Anchor must belong to full weak target')
                anchor_counts[p,g]+=1
    result={}
    for p in parents:
        valid={i for by_source in pools[p].values()for ids in by_source.values()for i in ids}
        groups=[]
        for g in sorted(pools[p]):
            ids={i for a in pools[p][g].values()for i in a}
            groups.append(dict(group=list(g),support_rows=len(ids),support_sources=len(pools[p][g]),
                raw_target_draws=sum(visits[i]for i in ids),
                fractional_target_draws=math.fsum(visits[i]/len(rows[i]['alias_union'])for i in ids),
                anchor_draws=None if anchors is None else anchor_counts[p,g]))
        null=sum(visits[i]for i in valid if rows[i].get('literal_null')is True)
        unknown=sum(visits[i]for i in valid if rows[i].get('literal_null')not in (True,False))
        draws=sum(visits[i]for i in valid)
        result[p]=dict(draws=draws,null_draws=null,null_fraction=null/draws if draws else None,
            unknown_null_draws=unknown,unique_rows=sum(visits[i]>0 for i in valid),unvisited_rows=sum(visits[i]==0 for i in valid),
            sources_visited=sum(v>0 for (q,_),v in source_visits.items()if q==p),classes=groups,
            source_draws={s:source_visits[p,s]for s in sorted({rows[i]['source_id']for i in valid})},
            row_draws={str(i):visits[i]for i in sorted(valid)})
    return result
