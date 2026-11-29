"""Four fixed-fit SG comparisons using supplied frozen saved-score evaluators.

No model, optimizer, native engine, file reader or target construction is used.
The evaluators supply the existing ranking, candidate and clustered-CI math.
"""
from copy import deepcopy
from collections import Counter
import numpy as np

NAMES=('A','B','aux','periodic')
CONTRASTS=(('B','A'),('aux','A'),('periodic','aux'))
METRICS=('raw_row','source_family_macro','exact_input_weighted','space_group_membership_macro')

def honest_names(metrics):
    out=deepcopy(metrics)
    for row in out['topk'].values():
        row['space_group_membership_macro']=row.pop('space_group_macro')
    out['space_group_membership_macro_definition']='Mean over target SG membership groups of any-compatible-hit accuracy; not individual-label recall'
    return out


def _cluster_interval(value):
    """Name the supplied connected clusters rather than implying raw families."""
    value=deepcopy(value)
    value['resampling_clusters']=value.pop('lineages')
    value['equal_resampling_cluster_difference']=value.pop('equal_lineage_difference')
    value['equal_resampling_cluster_percentile_95_interval']=value.pop('equal_lineage_percentile_95_interval')
    value['resampling_unit']='Full-VAL connected source-family/exact-input cluster, fixed before selection'
    return value

def compare(metadata,predictions,evaluators,*,draws=10000,seed=20261129):
    """metadata has the same frozen rows/split/vocabulary as existing reports.

    evaluators: core(expand,candidate_summary), report(rank,summarize,paired,
    global_clusters), masks(ids,rows,kinds,comparison), and mass_sets.
    """
    if set(predictions)!=set(NAMES)or len(metadata.testing):raise ValueError('Four fits and no external TEST rows required')
    if type(draws)is not int or not 100<=draws<=100000 or type(seed)is not int or not 0<=seed<2**64:raise ValueError('Fixed bounded resampling budget required')
    core,report=evaluators['core'],evaluators['report'];rows=metadata.rows;input_ids=metadata.split['input_ids'];labels=metadata.vocabulary.space_groups
    if (len(input_ids)!=len(rows)or any(type(r['original_fold'])is not int or r['original_fold']not in(0,1)for r in rows)
            or len(set(map(int,metadata.training)))!=len(metadata.training)
            or any(rows[int(i)]['original_fold']!=0 for i in metadata.training)):
        raise ValueError('Explicit TRAIN/VAL-only metadata required')
    cohorts={'TRAIN':list(map(int,metadata.training))}
    cohorts.update({'VAL/'+p:[i for i,r in enumerate(rows)if r['original_fold']==1 and r['population']==p]for p in('original','legacy_support','crossed_support')})
    allval=[i for i,r in enumerate(rows)if r['original_fold']==1]
    if not allval or len(set(allval))!=len(allval):raise ValueError('Explicit full validation rows required')
    clusters=dict(zip(allval,report.global_clusters([rows[i]for i in allval],[input_ids[i]for i in allval])))
    reports={n:{}for n in NAMES};ranks={};differences={};counts={}
    for cohort,ids in cohorts.items():
        if not ids:raise ValueError('An original cohort is missing')
        split='TRAIN'if cohort=='TRAIN'else'VALIDATION';groups=[rows[i]['source_model_sha256']for i in ids];inputs=[input_ids[i]for i in ids]
        masks=evaluators['masks'](ids);outcomes={};counts[cohort]=dict(rows=len(ids),source_families=len(set(groups)),exact_inputs=len(set(inputs)))
        for n in NAMES:
            saved=predictions[n];p=core.expand(saved[split+'_rows'],saved[split+'_SG'],ids,input_ids)
            reports[n][cohort]={}
            for target,values in [('raw',[rows[i]['raw_compatible_type_cell_indices']for i in ids]),('alias_union',[metadata.split['compatible_type_cell_indices'][i]for i in ids])]:
                truth=[sorted({int(v[0])for v in t})for t in values];o=report.rank.outcomes(p,labels,truth,level='SG');outcomes[n,target]=o;ranks[n+'/'+cohort+'/'+target]=o.best_rank
                section={}
                for key,mask in masks.items():
                    if mask.dtype!=bool or mask.shape!=(len(ids),):raise ValueError('Fixed row masks required')
                    ix=np.flatnonzero(mask)
                    if not len(ix):section[key]=dict(rows=0,status='empty');continue
                    local=report.rank.Outcomes(o.best_rank[ix],o.compatible_mass[ix],o.target_inside_vocabulary[ix],o.all_targets_inside_vocabulary[ix],o.vocabulary_size)
                    result=honest_names(report.summarize(local,[groups[j]for j in ix],[inputs[j]for j in ix],[truth[j]for j in ix]))
                    result['candidate_coverage']=core.candidate_summary(p[ix],labels,[truth[j]for j in ix],[groups[j]for j in ix],mass_sets=evaluators['mass_sets'])
                    section[key]=result
                reports[n][cohort][target]=section
        differences[cohort]={}
        for right,left in CONTRASTS:
            pair={};name=right+'_minus_'+left
            for target in('raw','alias_union'):
                section={}
                for key,mask in masks.items():
                    ix=np.flatnonzero(mask)
                    if not len(ix):section[key]=dict(rows=0,status='empty');continue
                    a=reports[left][cohort][target][key];b=reports[right][cohort][target][key]
                    value=dict(rows=len(ix),point_difference={str(k):{m:b['topk'][str(k)][m]-a['topk'][str(k)][m]for m in METRICS}for k in(1,5,10)})
                    if split=='VALIDATION':
                        ci={}
                        for k in(1,5,10):
                            x=report.paired.compare_ranks([clusters[ids[j]]for j in ix],[inputs[j]for j in ix],outcomes[left,target].best_rank[ix],outcomes[right,target].best_rank[ix],k=k,draws=draws,seed=seed)
                            if 'source_lineage_macro_accuracy'in x:x['resampling_cluster_macro_accuracy']=x.pop('source_lineage_macro_accuracy')
                            x['provided_cluster_ids']=x.pop('source_lineages')
                            x['input_weighted_paired_comparison']=_cluster_interval(x['input_weighted_paired_comparison'])
                            x['source_families']=len({groups[j]for j in ix})
                            x['source_family_macro_point_difference']=value['point_difference'][str(k)]['source_family_macro']
                            freq=Counter(groups[j]for j in ix)
                            aa=outcomes[left,target].hits(k)[ix];bb=outcomes[right,target].hits(k)[ix]
                            family_ci=report.paired.compare([clusters[ids[j]]for j in ix],aa,bb,
                                weights=np.asarray([1/freq[groups[j]]for j in ix]),draws=draws,seed=seed)
                            family_ci=_cluster_interval(family_ci)
                            family_ci['weighting']='Equal source-family mass within this stratum; alias-connected families resampled together'
                            x['source_family_macro_paired_comparison']=family_ci
                            ci[str(k)]=x
                        value['paired_rank_comparison']=ci
                    section[key]=value
                pair[target]=section
            differences[cohort][name]=pair
    return dict(SG_reports=reports,SG_paired_differences=differences,cohort_counts=counts,
                primary_contrasts=[b+'_minus_'+a for b,a in CONTRASTS],bootstrap_draws=draws,bootstrap_seed=seed,
                cluster_scope='Clusters fixed on all original validation rows before target/stratum selection',
                score_mass_is_calibrated_confidence=False,individual_SG_label_recall_emitted=False,
                external_TEST_rows=0,model_calls=0),ranks


def compare_modes(metadata,predictions,view,raw,evaluators):
    """Reuse original metric functions; only auxiliary heads have mode outputs.

    Constants and energy cutpoints use TRAIN only. Raw signed predictions and
    original unknown slots remain untouched. No confidence interval for mode
    errors is implied by the separate SG rank resampling.
    """
    core=evaluators['core'];statistics=evaluators['statistics'];evaluate=evaluators['evaluate']
    rows=metadata.rows;input_ids=metadata.split['input_ids'];training=metadata.training
    if set(predictions)!=set(NAMES)or len(metadata.testing):raise ValueError('Same four TRAIN/VAL fits required')
    original=view['point'].copy();original[~view['original_known']]=np.nan
    weights=np.asarray([metadata.split['weights'][int(i)]for i in training],np.float64)
    oc,on,ow=core.train_constants(original,view['original_known'],training,weights)
    cc,cn,cw=core.train_constants(view['point'],view['known'],training,weights)
    cuts=core.train_energy_cutpoints(view['energy'],view['bound'],view['original_known'],training)
    cohorts={'TRAIN':list(map(int,training))}
    cohorts.update({'VAL/'+p:[i for i,r in enumerate(rows)if r['original_fold']==1 and r['population']==p]for p in('original','legacy_support','crossed_support')})
    modes={name:{}for name in('aux','periodic')}
    for cohort,ids in cohorts.items():
        split='TRAIN'if cohort=='TRAIN'else'VALIDATION';masks=evaluators['masks'](ids)
        groups=[rows[i]['source_model_sha256']for i in ids];inputs=[input_ids[i]for i in ids]
        for name in modes:
            saved=predictions[name]
            mode=core.expand(saved[split+'_rows'],saved[split+'_mode_asinh'],ids,input_ids).astype(np.float64)
            def section(ix):
                chosen=np.asarray(ids)[ix]
                return evaluate.mode_sections(statistics,mode[ix],view['point'][chosen],view['lower'][chosen],view['upper'][chosen],
                    view['original_known'][chosen],view['periodic_zero'][chosen],oc,cc,
                    [groups[j]for j in ix],[inputs[j]for j in ix],resolved_positive=view['resolved_positive'][chosen])
            strata={k:section(np.flatnonzero(mask))if mask.any()else dict(rows=0)for k,mask in masks.items()}
            per_mode={}
            for j,family in enumerate(view['dictionary']):
                per_mode[family]=evaluate.mode_sections(statistics,mode[:,j:j+1],view['point'][ids,j:j+1],view['lower'][ids,j:j+1],view['upper'][ids,j:j+1],
                    view['original_known'][ids,j:j+1],view['periodic_zero'][ids,j:j+1],oc[j:j+1],cc[j:j+1],groups,inputs,
                    resolved_positive=view['resolved_positive'][ids,j:j+1])
            resolved=view['resolved_positive'][ids];energy=view['energy'][ids]
            em={'original_consistent_with_zero':view['original_known'][ids]&~resolved,
                'positive_Q1':resolved&(energy<=cuts[0]),'positive_Q2':resolved&(energy>cuts[0])&(energy<=cuts[1]),
                'positive_Q3':resolved&(energy>cuts[1])&(energy<=cuts[2]),'positive_Q4':resolved&(energy>cuts[2])}
            energies={k:statistics.mode_summary(mode,view['point'][ids],view['lower'][ids],view['upper'][ids],view['known'][ids],oc,groups,inputs,selected=mask)for k,mask in em.items()}
            exact=view['original_known'][ids]&raw['exact_zero_certificate'][ids,1,None]
            zero=statistics.mode_summary(mode,view['point'][ids],view['lower'][ids],view['upper'][ids],view['known'][ids],oc,groups,inputs,selected=exact)
            zero['raw_negative_predictions']=evaluate.negative_summary(mode,exact)
            modes[name][cohort]=dict(row_strata=strata,per_mode=per_mode,energy_strata=energies,original_certified_zero=zero,raw_negative_outputs_preserved=True)
    return dict(mode_reports=modes,no_mode_head=['A','B'],mode_error_confidence_intervals_emitted=False,
        constants=dict(original_TRAIN=oc.tolist(),combined_TRAIN=cc.tolist(),original_counts=on.tolist(),combined_counts=cn.tolist(),
                       original_weights=ow.tolist(),combined_weights=cw.tolist(),energy_cutpoints=cuts.tolist()),
        mode_target_contrast='AP_to_CURRENT',unknown_values_imputed=False,negative_predictions_clipped=False)
