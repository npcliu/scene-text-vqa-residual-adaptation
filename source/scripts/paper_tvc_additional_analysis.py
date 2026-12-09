#!/usr/bin/env python3
"""Independently rescore every new control/base answer and its historical context."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from llava.eval.m4c_evaluator import TextVQAAccuracyEvaluator
from maa.rbench_protocol import load_matcher, score_response
from maa.research_data import score_gqa
from maa.research_runtime import atomic_json, digest_file
from scripts.paper_multibench_evaluate import cases, HISTORY, OUT as ORIGINAL
from scripts.paper_multibench_summarize import path_for, paired

ROOT=Path('/home/MAA')
REV=ROOT/'reports/tvc_revision_20261022'


def read(p):return json.loads(p.read_text())


def base_path(c):
    cid=c['condition_id']+'.json'
    if c['benchmark']=='GQA':return REV/'unadapted_reference/predictions'/cid
    if c['benchmark']=='TextVQA':return HISTORY/'v16_task_supervision_confirmation/confirmation_evaluation/vlm_base'/cid
    if c['role']=='noisy':return HISTORY/'v14_rbench_paper_s42/evaluation/vlm_base'/cid
    return ROOT/'reports/experiments_section_20261022/predictions/vlm_base_ref'/cid


def main():
    assert read(REV/'matched_control/status.json')['stage']=='completed'
    assert read(REV/'unadapted_reference/status.json')['stage']=='completed'
    assert read(REV/'matched_control/gradient_audit.json')['passed']
    assert read(REV/'unadapted_reference/native_token_parity.json')['passed']
    assert read(REV/'matched_control/training.json')['updates']==256
    assert len(list((REV/'matched_control/predictions').glob('*.json')))==2789
    assert len(list((REV/'unadapted_reference/predictions').glob('*.json')))==600
    for name,script in [('matched_control','paper_tvc_matched_control.py'),('unadapted_reference','paper_tvc_unadapted_reference.py')]:
        protocol=read(REV/name/'protocol.json')
        assert protocol['source_sha256']==digest_file(ROOT/'scripts'/script)
        version=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
        for p in (REV/name/'predictions').glob('*.json'):
            r=read(p)
            assert r['version']==version and not r['gold_or_reference_used_for_inference']
    cs=cases()
    scorer=TextVQAAccuracyEvaluator()
    matcher=load_matcher()
    rows=[]
    metrics={}
    comparisons={}
    all_values={}
    for benchmark in ['TextVQA','GQA','RBench']:
        for role in ['noisy','clean']:
            selected=[c for c in cs if c['benchmark']==benchmark and c['role']==role]
            values={}
            for model in ['bottleneck_s42','unadapted_base','ours_s42','ours_s43','ours_s44','frozen']:
                scores=[]
                unresolved=0
                for c in selected:
                    if model=='bottleneck_s42':p=REV/'matched_control/predictions'/(c['condition_id']+'.json')
                    elif model=='unadapted_base':p=base_path(c)
                    else:p=path_for(model,c)
                    r=read(p)
                    answer=r['result']['answer']
                    if benchmark=='TextVQA':score=scorer._compute_answer_scores(c['answers']).get(scorer.answer_processor(answer),0.)
                    elif benchmark=='GQA':score=score_gqa(answer,c['answer'])
                    else:
                        matched=score_response(answer,c['options'],c['gold'],matcher)
                        score=matched['correct'];unresolved+=int(matched['unresolved'])
                    assert abs(float(score)-r.get('score',r.get('correct',-1)))<1e-12,(p,score)
                    scores.append(float(score))
                    rows.append({'benchmark':benchmark,'role':role,'model':model,'condition_id':c['condition_id'],
                        'group_id':c['group_id'],'score':score,'answer':answer,'source_file':str(p),'source_sha256':digest_file(p)})
                values[model]=np.array(scores)
                metrics.setdefault(benchmark+'-'+role,{})[model]={'accuracy_percent':100*float(np.mean(scores)),
                    'n':len(scores),'unresolved':unresolved if benchmark=='RBench' else None}
            values['ours_mean']=np.mean([values[f'ours_s{s}'] for s in [42,43,44]],axis=0)
            key=benchmark+'-'+role
            comparisons[key]={
                'ours_seed42_minus_bottleneck_seed42':paired(selected,values['ours_s42'],values['bottleneck_s42']),
                'ours_mean_minus_unadapted':paired(selected,values['ours_mean'],values['unadapted_base']),
                'frozen_minus_unadapted':paired(selected,values['frozen'],values['unadapted_base'])}
            all_values[key]=values
    with (REV/'additional_verified_predictions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    atomic_json(REV/'additional_comparisons.json',{'status':'complete','metrics':metrics,'comparisons':comparisons,
        'registered_single_control_seed':42,'new_control_conditions':2789,'new_unadapted_conditions':600,
        'records_independently_rescored':len(rows),'matched_control_parameters':466146,
        'parameter_difference_percent':100*(466752-466146)/466752,
        'nominal_intervals_only':True,'interpretation':'exploratory controls; original 12-test primary family unchanged',
        'sources_sha256':{n:digest_file(REV/n/'protocol.json') for n in ['matched_control','unadapted_reference']}})
    print(json.dumps({'metrics':metrics,'comparisons':comparisons},indent=2))


if __name__=='__main__':main()
