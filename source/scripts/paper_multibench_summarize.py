#!/usr/bin/env python3
"""Re-score every compared answer, paired uncertainty, complete tables and plots."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from llava.eval.m4c_evaluator import TextVQAAccuracyEvaluator
from maa.rbench_protocol import load_matcher,score_response
from maa.research_data import score_gqa
from maa.research_runtime import atomic_json
from scripts.paper_multibench_evaluate import cases,OUT,HISTORY,DESIGN,ROOT
from scripts.paper_restoration_models import METHODS

SEEDS=['ours_s42','ours_s43','ours_s44']
CONTROLS=['question_independent','pointwise_spatial','feature_only','no_anchor','token_anchor']
LABELS={'frozen':'Frozen backbone','instructir':'InstructIR','ram':'RAM','adair':'AdaIR','moce_ir_s':'MoCE-IR-S',
        'ours':'Ours','ours_s42':'Ours, seed 42','ours_s43':'Ours, seed 43','ours_s44':'Ours, seed 44',
        'question_independent':'Question-independent','pointwise_spatial':'Pointwise spatial control',
        'feature_only':'Without answer loss','no_anchor':'Without paired anchor','token_anchor':'Tokenwise anchor'}


def read(path):return json.loads(Path(path).read_text())


def path_for(model,c):
    cid=c['condition_id']+'.json';task=c['benchmark']
    if task=='GQA' or model in METHODS:return OUT/'predictions'/model/cid
    if task=='TextVQA':
        if model in ['question_independent','pointwise_spatial']:return DESIGN/'predictions'/model/cid
        if model in ['no_anchor','token_anchor']:
            return HISTORY/'v17_paper_supplement/confirmation_evaluation'/('local_no_anchor' if model=='no_anchor' else 'local_full_anchor')/cid
        name={'frozen':'maa_trained','feature_only':'feature_only_s42',**{f'ours_s{s}':f'coarse_s{s}' for s in [42,43,44]}}[model]
        return HISTORY/'v16_task_supervision_confirmation/confirmation_evaluation'/name/cid
    if model=='frozen':
        origin='v14_rbench_paper_s42' if c['role']=='noisy' else 'v15_local_anchor_controls_s42'
        return HISTORY/origin/'evaluation/maa_trained'/cid
    if model=='ours_s42':return HISTORY/'v14_rbench_paper_s42/evaluation/local_repair'/cid
    name={'feature_only':'feature_only_s42','ours_s43':'coarse_s43','ours_s44':'coarse_s44'}[model]
    return HISTORY/'v16_task_supervision_confirmation/rbench_evaluation'/name/cid


def paired(cases,a,b,permutation=False):
    by={}
    for c,x,y in zip(cases,a,b):by.setdefault(c['group_id'],[]).append(x-y)
    sums=np.array([sum(v) for v in by.values()]);counts=np.array([len(v) for v in by.values()])
    draws=np.random.default_rng(42).integers(0,len(by),(5000,len(by)))
    boots=100*sums[draws].sum(1)/counts[draws].sum(1)
    gain=float(100*np.mean(np.asarray(a)-b))
    limits=np.quantile(boots,[.025,.975]).tolist()
    result={'gain_pp':0. if abs(gain)<1e-12 else gain,
            'image_group_95_interval_pp':[0. if abs(v)<1e-12 else v for v in limits],
            'image_groups':len(by),'n':len(cases)}
    if permutation:
        signs=np.random.default_rng(42).integers(0,2,(10000,len(by)),dtype=np.int8)*2-1
        null=100*(signs@sums)/counts.sum();observed=abs(result['gain_pp'])
        result['paired_group_permutation_p']=(1+int(np.count_nonzero(abs(null)>=observed-1e-12)))/10001
    return result


def csv_write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    all_cases=cases();scorer=TextVQAAccuracyEvaluator();matcher=load_matcher()
    raw={};summary={'status':'completed','metrics':{},'ours_vs_others':{},'ablations':{},'answer_changes':{},'strata':{},'question_types':{},'shared_noise_brightness':{},'retention':{},'efficiency':{},'unresolved_RBench':{},
        'scoring':'every answer re-scored from original text','bootstrap':'5000 image-group resamples, seed42',
        'permutation':'10000 image-group sign flips, seed42; Holm correction across 12 recent-method corrupted-task comparisons'}
    index=[];main_rows=[];all_primary=[]
    for task in ['TextVQA','GQA','RBench']:
        raw[task]={}
        for role in ['noisy','clean']:
            cs=[c for c in all_cases if c['benchmark']==task and c['role']==role]
            models=['frozen']+METHODS+SEEDS+(CONTROLS if task!='RBench' else ['feature_only'])
            values={};metric={};answers={};tokens={}
            for model in models:
                vals=[];unresolved=0;answer_texts=[];token_sequences=[]
                for c in cs:
                    p=path_for(model,c);r=read(p);answer=r['result']['answer']
                    if task=='TextVQA':score=scorer._compute_answer_scores(c['answers']).get(scorer.answer_processor(answer),0.)
                    elif task=='GQA':score=score_gqa(answer,c['answer'])
                    else:
                        matched=score_response(answer,c['options'],c['gold'],matcher)
                        score=matched['correct'];unresolved+=int(matched['unresolved'])
                    assert abs(score-r.get('score',r.get('correct',-1)))<1e-12,p
                    vals.append(float(score))
                    answer_texts.append(answer);token_sequences.append(r['result']['token_ids'])
                    index.append({'benchmark':task,'role':role,'model':model,'condition_id':c['condition_id'],
                        'group_id':c['group_id'],'score':score,'answer':answer,'source_file':str(p),
                        'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
                values[model]=np.array(vals);metric[model]={'accuracy_percent':float(100*np.mean(vals)),'n':len(vals)}
                answers[model]=answer_texts;tokens[model]=token_sequences
                if task=='RBench':summary['unresolved_RBench'][role+'-'+model]={'count':unresolved,'n':len(cs),'percent':100*unresolved/len(cs)}
            values['ours']=np.mean([values[m] for m in SEEDS],axis=0)
            metric['ours']={'accuracy_percent':float(100*np.mean(values['ours'])),'n':len(cs),
                'sample_std_pp':float(100*np.std([np.mean(values[m]) for m in SEEDS],ddof=1))}
            key=task+'-'+role;summary['metrics'][key]=metric
            summary['ours_vs_others'][key]={m:paired(cs,values['ours'],values[m],permutation=role=='noisy' and m in METHODS)
                                           for m in ['frozen']+METHODS}
            for m in ['frozen']+METHODS+['ours']:
                main_rows.append({'benchmark':task,'role':role,'method':LABELS[m],**metric[m],
                    'sample_std_pp':metric[m].get('sample_std_pp','')})
            if role=='noisy':
                all_primary.extend(summary['ours_vs_others'][key][m] for m in METHODS)
            summary['ablations'][key]={m:paired(cs,values['ours_s42'],values[m]) for m in models if m not in METHODS+SEEDS}
            summary['answer_changes'][key]={model:{
                'n':len(cs),'strings_changed':sum(x!=y for x,y in zip(answers['ours_s42'],answers[model])),
                'token_sequences_changed':sum(x!=y for x,y in zip(tokens['ours_s42'],tokens[model])),
                'full_higher_score':int(np.count_nonzero(values['ours_s42']>values[model])),
                'full_lower_score':int(np.count_nonzero(values['ours_s42']<values[model])),
                'equal_score':int(np.count_nonzero(values['ours_s42']==values[model]))}
                for model in CONTROLS if model in values}
            if task=='GQA' and role=='noisy':
                for factor in ['semantic','structural']:
                    for level in sorted({c['types'][factor] for c in cs}):
                        ids=[i for i,c in enumerate(cs) if c['types'][factor]==level]
                        selected=[cs[i] for i in ids]
                        summary['question_types'][factor+'='+level]={
                            'n':len(ids),'image_groups':len({c['group_id'] for c in selected}),
                            'accuracy':{m:float(100*np.mean(values[m][ids])) for m in ['frozen']+METHODS+['ours']},
                            'full_seed42_vs_controls':{m:paired(selected,values['ours_s42'][ids],values[m][ids])
                                                      for m in ['question_independent','pointwise_spatial','feature_only']}}
            if task!='RBench' and role=='noisy':
                for factor in ['name','severity']:
                    for level in sorted({str(c['corruption'][factor]) for c in cs}):
                        ids=[i for i,c in enumerate(cs) if str(c['corruption'][factor])==level]
                        selected=[cs[i] for i in ids]
                        summary['strata'][task+'-'+factor+'='+level]={
                            'n':len(ids),'gain':paired(selected,values['ours'][ids],values['frozen'][ids]),
                            'ours_accuracy':float(100*np.mean(values['ours'][ids])),
                            'frozen_accuracy':float(100*np.mean(values['frozen'][ids])),
                            'all_comparison_accuracy':{m:float(100*np.mean(values[m][ids])) for m in ['frozen']+METHODS+['ours']},
                            'ours_vs_recent':{m:paired(selected,values['ours'][ids],values[m][ids]) for m in METHODS}}
                ids=[i for i,c in enumerate(cs) if c['corruption']['name'] in ['gaussian_noise','brightness']]
                selected=[cs[i] for i in ids]
                summary['shared_noise_brightness'][task]={
                    'n':len(ids),'accuracy':{m:float(100*np.mean(values[m][ids])) for m in ['frozen']+METHODS+['ours']},
                    'ours_vs_recent':{m:paired(selected,values['ours'][ids],values[m][ids]) for m in METHODS},
                    'role':'descriptive supplementary analysis, defined before new downstream predictions'}
            raw[task][role]={'cases':cs,'values':values}
        if task!='RBench':
            summary['retention'][task]={m:100*summary['metrics'][task+'-noisy'][m]['accuracy_percent']/summary['metrics'][task+'-clean'][m]['accuracy_percent']
                                      for m in ['frozen']+METHODS+['ours']}
    previous=0.
    for rank,d in enumerate(sorted(all_primary,key=lambda x:x['paired_group_permutation_p'])):
        previous=max(previous,min(1,(len(all_primary)-rank)*d['paired_group_permutation_p']))
        d['holm_adjusted_p']=previous
    for model in ['frozen']+METHODS+['ours_s42']:
        r=read(OUT/'efficiency'/f'{model}.json');by=defaultdict(list)
        for row in r['rows']:by[row['condition_id']].append(row['pipeline_ms'])
        dimensions={v['condition_id']:v['size'] for v in read(OUT/'input_pixel_audit.json')['checks']}
        summary['efficiency'][model]={'pipeline_ms':float(np.mean([np.median(v) for v in by.values()])),
            'peak_allocated_MiB':max(v['peak_allocated_MiB'] for v in r['rows']),
            'added_parameters':r['added_parameters'],'total_parameters':r['frozen_backbone_parameters']+r['added_parameters'],
            'timed_cases':len(by),'timed_observations':len(r['rows']),
            'per_input':[{'condition_id':cid,'image_size':dimensions[cid],
                'median_pipeline_ms':float(np.median(vals)),
                'views':next(x['views'] for x in r['rows'] if x['condition_id']==cid)} for cid,vals in by.items()]}
    summary['recent_method_advantages']={task:{m:summary['ours_vs_others'][task+'-noisy'][m]['gain_pp'] for m in METHODS}
                                         for task in ['TextVQA','GQA','RBench']}
    summary['all_comparison_answers_rescored']=len(index)
    summary['new_accuracy_records']=len(list((OUT/'predictions').glob('*/*.json')))
    summary['new_generation_calls']=sum(len(p.read_text().splitlines()) for p in (OUT/'generation_calls').glob('*.jsonl'))
    csv_write(OUT/'verified_predictions.csv',index)
    csv_write(OUT/'main_results.csv',main_rows)
    atomic_json(OUT/'summary.json',summary)
    text='# 三数据集、四种近期方法的完整比较\n\n'
    for task in ['TextVQA','GQA','RBench']:
        text+='## '+task+'\n\n| 方法 | 退化/Dis，% | 干净/Ref，% |\n| --- | ---: | ---: |\n'
        for m in ['frozen']+METHODS+['ours']:
            a=summary['metrics'][task+'-noisy'][m]['accuracy_percent'];b=summary['metrics'][task+'-clean'][m]['accuracy_percent']
            text+=f'| {LABELS[m]} | {a:.4f} | {b:.4f} |\n'
        text+='\n'
    (OUT/'RESULTS.md').write_text(text)
    draw(summary)
    print(json.dumps({'status':'completed','answers_rescored':len(index),'advantages':summary['recent_method_advantages']},indent=2))
    # Render the method-centred manuscript only after all measurements exist.
    from scripts.paper_independent_manuscript import render
    render(summary)


def draw(summary):
    import os
    import subprocess
    import sys
    try:
        import matplotlib
    except ModuleNotFoundError:
        interpreter=os.environ.get('PAPER_PLOT_PYTHON','/root/miniconda3/bin/python')
        subprocess.run([interpreter,str(ROOT/'scripts/paper_multibench_figures.py'),str(OUT/'summary.json')],
                       check=True,timeout=300)
    else:
        subprocess.run([sys.executable,str(ROOT/'scripts/paper_multibench_figures.py'),str(OUT/'summary.json')],
                       check=True,timeout=300)


if __name__=='__main__':main()
