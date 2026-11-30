"""Explain saved ranking denominators; never infer support from a score.

Callers provide only verified metadata. Ranked outputs and represented target
classes are different counts; a small target set does not make top-5 vacuous
when the ranking catalogue is larger than five.
"""
from gpx_recipe.preparation.structural_replay_limits import MAX_ROWS


def counts(*, ranked=None, represented=None, trained=None, seen=None, unseen=None):
    for value in (ranked, represented, trained, seen, unseen):
        if value is not None and (type(value) is not int or not 0 <= value <= 100000):
            raise ValueError('Recorded class counts must be bounded integers')
    if ranked == 0 or ranked is not None and any(v is not None and v > ranked for v in (represented, trained)):
        raise ValueError('Target support exceeds the ranked catalogue')
    if (seen is None) != (unseen is None) or seen is not None and represented != seen + unseen:
        raise ValueError('Seen/unseen class counts differ from represented targets')
    if trained is not None and seen is not None and seen > trained:
        raise ValueError('Seen targets exceed recorded TRAIN support')
    parts = (['Class support was not recorded for this result'] if ranked is represented is trained is None else
             ['Ranked classes: '+('not recorded' if ranked is None else str(ranked)),
              'Represented test target classes: '+('not recorded' if represented is None else str(represented)),
              'Classes seen in training: '+('not recorded' if trained is None else str(trained))])
    if seen is not None:parts.append(f'Seen/unseen test target classes: {seen}/{unseen}')
    note = ''
    if ranked is not None and ranked <= 5:
        note = f'Top-5 includes all {ranked} ranked classes, so it cannot distinguish their ordering. Use top-1 and per-class results.'
    elif represented is not None and represented <= 5:
        note = 'The test represents at most five target classes. Top-5 alone does not establish broad coverage; inspect top-1 and per-class results.'
    if unseen:
        note += (' ' if note else '')+'Some test target classes have no recorded training examples.'
    return dict(text=' · '.join(parts), note=note, ranked=ranked, represented=represented,
                trained=trained, seen=seen, unseen=unseen,
                top5_includes_all=ranked is not None and ranked <= 5)


def metadata(metrics, *, classes=None, dataset=None, ranked_count=None):
    """Use existing contracts; an explicit checked width may describe joint classes.

    ``ranked_count`` must come from the admitted output catalogue, never from a
    target/family count. The current SG report callers supply ``classes``.
    """
    if not isinstance(metrics,dict):raise ValueError('Recorded metrics must be an object')
    rows=metrics.get('rows')
    if 'rows' in metrics and (type(rows)is not int or not 0 <= rows <= MAX_ROWS):
        raise ValueError('Recorded metric row count must be a bounded nonnegative integer')
    if ranked_count is not None and (type(ranked_count)is not int or not 1 <= ranked_count <= 100000):
        raise ValueError('Ranked width must be a bounded positive integer')
    vocabulary = None
    if classes is not None:
        if (not isinstance(classes,list) or not classes or
                any(type(c)is not int or not 1 <= c <= 230 for c in classes) or len(set(classes)) != len(classes)):
            raise ValueError('Recorded target classes are invalid')
        vocabulary = sorted(classes)
    targets = None;retained_counts=None
    retention = metrics.get('label_retention')
    if retention is not None:
        from gpx_recipe.preparation.structural_label_retention import validate
        if not isinstance(retention,dict) or 'top5' not in retention:
            raise ValueError('Complete top-five label metadata required')
        row = validate(retention['top5'],classes=vocabulary,rows=rows)
        vocabulary = row['classes'];targets = {c for c in vocabulary if row['per_class'][str(c)]['target_rows'] > 0}
        retained_counts={c:row['per_class'][str(c)]['target_rows']for c in vocabulary}
    table = metrics.get('per_class')
    if table is not None:
        if not isinstance(table,dict) or not table:raise ValueError('Recorded per-class denominators are invalid')
        try:keys=sorted(int(k) for k in table)
        except (TypeError,ValueError) as error:raise ValueError('Recorded per-class inventory is invalid') from error
        if set(table) != {str(c) for c in keys} or any(not 1 <= c <= 230 for c in keys):
            raise ValueError('Recorded per-class inventory is invalid')
        if vocabulary is not None and keys != vocabulary:raise ValueError('Ranked and per-class inventories differ')
        found=set();memberships=0
        for c in keys:
            cell=table[str(c)];n=cell.get('rows') if isinstance(cell,dict) else None
            if type(n)is not int or not 0<=n<=MAX_ROWS or rows is not None and n>rows:
                raise ValueError('Recorded per-class denominators are invalid')
            if retained_counts is not None and retained_counts[c]!=n:
                raise ValueError('Recorded per-class denominators differ')
            if n:found.add(c)
            memberships+=n
        if vocabulary is not None and rows is not None and memberships<rows:
            raise ValueError('Complete class inventory omits recorded metric rows')
        if targets is not None and targets != found:raise ValueError('Recorded target support differs')
        targets=found
    represented = metrics.get('represented_classes')
    if represented is not None and (type(represented)is not int or not 0 <= represented <= 100000):
        raise ValueError('Represented target count must be a bounded integer')
    if targets is not None:
        if represented is not None and represented != len(targets):raise ValueError('Represented target count differs')
        represented=len(targets)
    train=None
    if isinstance(dataset,dict):
        from gpx_recipe.preparation import structural_training_counts as training
        known={training.SCHEMA,training.COVERAGE_SCHEMA,training.REPLAY_SCHEMA,
               training.CALIBRATION_SCHEMA,training.CALIBRATION_REPLAY_SCHEMA}
        schema=dataset.get('schema')
        checked=training.validate(dataset) if isinstance(schema,str) and schema in known else {}
        coverage=checked.get('family_coverage')
        if coverage is not None:
            if vocabulary is not None and sorted(coverage['classes']) != vocabulary:
                raise ValueError('Dataset and ranking class inventories differ')
            train={c for c in coverage['classes'] if coverage['partitions']['train'][str(c)]['rows'] > 0}
    if vocabulary is not None:
        if ranked_count is not None and ranked_count!=len(vocabulary):raise ValueError('Ranked width conflicts with class inventory')
        ranked_count=len(vocabulary)
    return counts(ranked=ranked_count, represented=represented,
        trained=None if train is None else len(train),
        seen=None if train is None or targets is None else len(targets & train),
        unseen=None if train is None or targets is None else len(targets - train))
