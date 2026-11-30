"""Describe exact validation limitations; never authorize or disable ranking."""
import hashlib
import json
import re

SUMMARY = 'classification_summary'
SCHEMA = 'radar-validation-readiness/v1'
MAX_ROWS = 1_000_000
MAX_INPUT_BLOCKS = 5000  # structural_cohort.assemble_into's existing bound
_HASH = re.compile(r'[a-f0-9]{64}\Z')


def _classes(values):
    if (not isinstance(values,list) or not 1<=len(values)<=230
            or any(type(c)is not int or not 1<=c<=230 for c in values)
            or values!=sorted(set(values))):
        raise ValueError('Complete ordered validation classes required')
    return values


class Accumulator:
    """Consume the already-computed top1 order and complete weak target sets."""
    def __init__(self,classes,expected_rows):
        self.classes=list(_classes(classes))
        if type(expected_rows)is not int or not 0<=expected_rows<=MAX_ROWS:
            raise ValueError('Bounded expected validation rows required')
        self.expected=expected_rows;self.rows=0;self.missed=0
        self.predicted=[0]*len(classes);self.targets=[0]*len(classes)

    def add(self,indices,compatible):
        if (not isinstance(indices,list) or not isinstance(compatible,list)
                or len(indices)!=len(compatible) or self.rows+len(indices)>self.expected):
            raise ValueError('Validation batch exceeds its declared rows')
        checked=[]
        for predicted,target in zip(indices,compatible):
            if (type(predicted)is not int or not 0<=predicted<len(self.classes)
                    or not isinstance(target,list) or len(target)!=len(self.classes)
                    or any(type(v)is not bool for v in target) or not any(target)):
                raise ValueError('Exact top1 indices and nonempty weak target sets required')
            checked.append((predicted,target))
        for predicted,target in checked:
            self.rows+=1;self.predicted[predicted]+=1;self.missed+=not target[predicted]
            for i,value in enumerate(target):self.targets[i]+=value

    def finish(self):
        return validate_summary(dict(classes=self.classes,expected_rows=self.expected,rows=self.rows,
            predicted_top1_counts=self.predicted.copy(),target_memberships=self.targets.copy(),
            incompatible_top1_rows=self.missed))


def validate_summary(value):
    fields={'classes','expected_rows','rows','predicted_top1_counts','target_memberships','incompatible_top1_rows'}
    if not isinstance(value,dict) or set(value)!=fields:raise ValueError('Complete validation summary required')
    classes=_classes(value['classes']);n=value['rows'];expected=value['expected_rows'];missed=value['incompatible_top1_rows']
    if (type(expected)is not int or not 0<=expected<=MAX_ROWS or type(n)is not int or not 0<=n<=expected
            or type(missed)is not int or not 0<=missed<=n):raise ValueError('Invalid validation row counts')
    for key in ('predicted_top1_counts','target_memberships'):
        v=value[key]
        if not isinstance(v,list) or len(v)!=len(classes) or any(type(x)is not int or not 0<=x<=n for x in v):
            raise ValueError('Validation counts differ from the complete class inventory')
    predicted=value['predicted_top1_counts'];targets=value['target_memberships']
    if sum(predicted)!=n or sum(targets)<n:raise ValueError('Validation summary drops rows or weak targets')
    active=[i for i,v in enumerate(predicted)if v]
    if len(active)==1 and missed!=n-targets[active[0]]:
        raise ValueError('Constant prediction and compatible-target counts disagree')
    return value


def classify(summary):
    s=validate_summary(summary);n=s['rows'];targets=s['target_memberships'];pred=s['predicted_top1_counts']
    supported=sum(v>0 for v in targets);distinct=sum(v>0 for v in pred)
    if n!=s['expected_rows']:
        status,reason='unknown','Validation is incomplete; no discrimination conclusion is recorded.'
    elif n==0 or supported<2:
        status,reason='insufficient','Validation supports fewer than two classes; it cannot establish discrimination.'
    elif distinct==1 and s['incompatible_top1_rows']:
        status,reason='constant_top1_limitation','Validation predicted one class despite rows requiring other compatible classes.'
    elif distinct==1:
        status,reason='insufficient','Every validation row allows the constant predicted class; discrimination is not established.'
    else:
        status,reason='no_constant_top1_limitation','No constant-top1 limitation was found; this is not a quality or calibration certificate.'
    if s['incompatible_top1_rows']:
        reason+=f" {s['incompatible_top1_rows']} of {n} observed top1 predictions are outside the compatible target sets."
    return dict(status=status,reason=reason,rows=n,expected_rows=s['expected_rows'],
        supported_classes=supported,predicted_classes=distinct,incompatible_top1_rows=s['incompatible_top1_rows'],
        full_native_candidates_retained=True)


def binding(model):
    classes=_classes(model.get('classes'))
    weights=model.get('weights_sha256');inputs=model.get('input_sha256')
    if not isinstance(weights,str) or not _HASH.fullmatch(weights):
        raise ValueError('Selected weights and input identities required')
    # Cohort assembly publishes one ordered hash per source block. Preserve
    # its exact order/repetitions; legacy scalar identities remain scalar.
    if isinstance(inputs,list):
        if not 1<=len(inputs)<=MAX_INPUT_BLOCKS or any(not isinstance(v,str)or not _HASH.fullmatch(v)for v in inputs):
            raise ValueError('Selected weights and input identities required')
        inputs=inputs.copy()
    elif not isinstance(inputs,str)or not _HASH.fullmatch(inputs):
        raise ValueError('Selected weights and input identities required')
    epoch=model.get('selected_epoch')
    if type(epoch)is not int or not 1<=epoch<=1000:raise ValueError('Exact selected validation epoch required')
    catalogue={key:model.get(key)for key in ('classes','candidates','candidate_groups','class_candidate_ids')}
    if (not isinstance(catalogue['candidates'],list) or not catalogue['candidates']
            or not isinstance(catalogue['candidate_groups'],dict) or not catalogue['candidate_groups']
            or not isinstance(catalogue['class_candidate_ids'],dict) or set(catalogue['class_candidate_ids'])!={str(c)for c in classes}):
        raise ValueError('Selected model needs its complete catalogue and routes')
    raw=json.dumps(catalogue,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    if len(raw)>2*1024**2:raise ValueError('Bounded catalogue identity required')
    return dict(weights_sha256=weights,input_sha256=inputs,
        catalogue_sha256=hashlib.sha256(raw).hexdigest(),selected_epoch=epoch)


def _selected_summary(model):
    epoch=model.get('selected_epoch');history=model.get('history')
    if type(epoch)is not int or not isinstance(history,list) or not 1<=epoch<=len(history):
        raise ValueError('Selected validation history required')
    row=history[epoch-1]
    if not isinstance(row,dict) or row.get('epoch')!=epoch or not isinstance(row.get('validation'),dict):
        raise ValueError('Selected epoch differs from its validation history')
    return row['validation'].get(SUMMARY)


def record_from_model(model):
    """Legacy/recovered histories without summaries remain explicitly unknown."""
    summary=_selected_summary(model)
    if summary is None:return None
    validate_summary(summary)
    if summary['classes']!=model.get('classes'):raise ValueError('Validation catalogue differs')
    captured={k:list(v)if isinstance(v,list)else v for k,v in summary.items()}
    return dict(schema=SCHEMA,binding=binding(model),validation=captured)


def describe(model):
    record=model.get('validation_readiness')
    if record is None:
        return dict(status='unknown',reason='Validation readiness was not recorded for this model.',
                    full_native_candidates_retained=True)
    if (not isinstance(record,dict) or set(record)!={'schema','binding','validation'}
            or record['schema']!=SCHEMA or record['binding']!=binding(model)
            or record['validation']!=_selected_summary(model)):
        raise ValueError('Validation readiness differs from selected weights, input, catalogue or epoch')
    if validate_summary(record['validation'])['classes']!=model['classes']:
        raise ValueError('Validation summary differs from selected catalogue classes')
    return classify(record['validation'])
