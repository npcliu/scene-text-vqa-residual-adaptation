#!/usr/bin/env python3
"""Portable CPU-only audit of all saved answers and reported paired statistics."""
import argparse
import ast
from collections import defaultdict
import copy
import csv
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import string
import numpy as np


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())


def paired(cases,a,b,permutation=False):
    grouped=defaultdict(list)
    for c,x,y in zip(cases,a,b):grouped[c['group_id']].append(x-y)
    sums=np.array([sum(v) for v in grouped.values()])
    counts=np.array([len(v) for v in grouped.values()])
    indices=np.random.default_rng(42).integers(0,len(grouped),(5000,len(grouped)))
    distribution=100*sums[indices].sum(1)/counts[indices].sum(1)
    gain=100*float(np.mean(np.asarray(a)-b))
    result={'gain_pp':gain,'image_group_95_interval_pp':np.quantile(distribution,[.025,.975]).tolist()}
    if permutation:
        signs=np.random.default_rng(42).integers(0,2,(10000,len(grouped)),dtype=np.int8)*2-1
        null=100*(signs@sums)/counts.sum()
        result['paired_group_permutation_p']=(1+int(np.count_nonzero(abs(null)>=abs(gain)-1e-12)))/10001
    return result


def main(root):
    root=Path(root)
    integrity=read(root/'checksums.json')
    for name,expected in integrity.items():assert digest(root/name)==expected,('file integrity',name)
    spec=importlib.util.spec_from_file_location('textvqa_scoring',root/'scoring/m4c_evaluator.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    text_scorer=module.TextVQAAccuracyEvaluator()
    matcher_path=root/'scoring/matching_util.py'
    tree=ast.parse(matcher_path.read_text())
    selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {'can_infer_option','can_infer_text','can_infer'}]
    assert len(selected)==3
    namespace={'os':os,'string':string,'cp':copy,'get_logger':logging.getLogger}
    os.environ.pop('VERBOSE',None)
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(matcher_path),'exec'),namespace)
    matcher=namespace['can_infer']
    cases=[json.loads(s) for s in (root/'manifests/evaluation.jsonl').read_text().splitlines()]
    mapping={c['condition_id']:c for c in cases}
    assert len(cases)==len(mapping)==2789
    with (root/'scores.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    seen=set();values=defaultdict(dict);answers=defaultdict(dict);tokens=defaultdict(dict);unresolved=defaultdict(dict)
    for row in rows:
        model=row['model'];cid=row['condition_id'];c=mapping[cid]
        assert (model,cid) not in seen
        seen.add((model,cid))
        source=root/row['source_file']
        assert digest(source)==row['source_sha256']
        r=read(source);answer=r['result']['answer']
        assert answer==row['answer']
        if c['benchmark']=='TextVQA':score=text_scorer._compute_answer_scores(c['answers']).get(text_scorer.answer_processor(answer),0.)
        elif c['benchmark']=='GQA':score=float(answer.strip().lower()==str(c['answer']).strip().lower())
        else:
            inferred=matcher(answer,copy.deepcopy(c['options'])) or 'Z'
            score=float(inferred==c['gold']);unresolved[model][cid]=inferred=='Z'
        assert abs(score-float(row['score']))<1e-12,(model,cid,'index score')
        assert abs(score-r.get('score',r.get('correct',-1)))<1e-12,(model,cid,'saved score')
        values[model][cid]=score
        answers[model][cid]=answer;tokens[model][cid]=r['result']['token_ids']
    assert len(rows)==37879
    original=read(root/'analysis/original_summary.json')
    additional=read(root/'analysis/additional_comparisons.json')
    method_names=['instructir','ram','adair','moce_ir_s']
    tests=[];score_checks=additional_checks=component_checks=stratum_checks=diagnostic_checks=0
    for benchmark in ['TextVQA','GQA','RBench']:
        for role in ['noisy','clean']:
            selected=[c for c in cases if c['benchmark']==benchmark and c['role']==role]
            key=benchmark+'-'+role
            arrays={m:np.array([v[c['condition_id']] for c in selected]) for m,v in values.items() if all(c['condition_id'] in v for c in selected)}
            arrays['ours']=np.mean([arrays[f'ours_s{s}'] for s in [42,43,44]],axis=0)
            seed_sd=100*np.std([arrays[f'ours_s{s}'].mean() for s in [42,43,44]],ddof=1)
            assert abs(seed_sd-original['metrics'][key]['ours']['sample_std_pp'])<1e-9
            for m,expected in original['metrics'][key].items():
                assert abs(100*arrays[m].mean()-expected['accuracy_percent'])<1e-9,(key,m)
                score_checks+=1
            for m,expected in additional['metrics'][key].items():
                assert abs(100*arrays[m].mean()-expected['accuracy_percent'])<1e-9,(key,m)
                additional_checks+=1
            for m in ['frozen']+method_names:
                actual=paired(selected,arrays['ours'],arrays[m],role=='noisy' and m in method_names)
                expected=original['ours_vs_others'][key][m]
                for field,v in actual.items():assert np.allclose(v,expected[field],rtol=0,atol=1e-9),(key,m,field)
                if role=='noisy' and m in method_names:tests.append((key,m,actual))
            for model,expected in original['ablations'][key].items():
                actual=paired(selected,arrays['ours_s42'],arrays[model])
                for field in ['gain_pp','image_group_95_interval_pp']:
                    assert np.allclose(actual[field],expected[field],rtol=0,atol=1e-9),(key,model,field)
                component_checks+=1
            for model,expected in original['answer_changes'][key].items():
                changed=sum(answers['ours_s42'][c['condition_id']]!=answers[model][c['condition_id']] for c in selected)
                changed_tokens=sum(tokens['ours_s42'][c['condition_id']]!=tokens[model][c['condition_id']] for c in selected)
                assert changed==expected['strings_changed'] and changed_tokens==expected['token_sequences_changed']
                assert int(np.count_nonzero(arrays['ours_s42']>arrays[model]))==expected['full_higher_score']
                assert int(np.count_nonzero(arrays['ours_s42']<arrays[model]))==expected['full_lower_score']
                assert int(np.count_nonzero(arrays['ours_s42']==arrays[model]))==expected['equal_score']
                diagnostic_checks+=1
            if benchmark=='RBench':
                for model in original['metrics'][key]:
                    if model=='ours':continue
                    expected=original['unresolved_RBench'][role+'-'+model]
                    assert sum(unresolved[model][c['condition_id']] for c in selected)==expected['count']
            if role=='noisy' and benchmark!='RBench':
                for factor in ['name','severity']:
                    for level in sorted({str(c['corruption'][factor]) for c in selected}):
                        indices=[i for i,c in enumerate(selected) if str(c['corruption'][factor])==level]
                        subset=[selected[i] for i in indices]
                        expected=original['strata'][benchmark+'-'+factor+'='+level]
                        assert len(indices)==expected['n']
                        for model,value in expected['all_comparison_accuracy'].items():
                            assert abs(100*arrays[model][indices].mean()-value)<1e-9
                        actual=paired(subset,arrays['ours'][indices],arrays['frozen'][indices])
                        for field in ['gain_pp','image_group_95_interval_pp']:
                            assert np.allclose(actual[field],expected['gain'][field],rtol=0,atol=1e-9)
                        stratum_checks+=1
                indices=[i for i,c in enumerate(selected) if c['corruption']['name'] in ['gaussian_noise','brightness']]
                for model,value in original['shared_noise_brightness'][benchmark]['accuracy'].items():
                    assert abs(100*arrays[model][indices].mean()-value)<1e-9
            if benchmark=='GQA' and role=='noisy':
                for factor in ['semantic','structural']:
                    for level in sorted({c['types'][factor] for c in selected}):
                        indices=[i for i,c in enumerate(selected) if c['types'][factor]==level]
                        subset=[selected[i] for i in indices]
                        expected=original['question_types'][factor+'='+level]
                        assert len(indices)==expected['n']
                        for model,value in expected['accuracy'].items():assert abs(100*arrays[model][indices].mean()-value)<1e-9
                        for model,reference in expected['full_seed42_vs_controls'].items():
                            actual=paired(subset,arrays['ours_s42'][indices],arrays[model][indices])
                            for field in ['gain_pp','image_group_95_interval_pp']:
                                assert np.allclose(actual[field],reference[field],rtol=0,atol=1e-9)
            checks={'ours_seed42_minus_bottleneck_seed42':('ours_s42','bottleneck_s42'),
                'ours_mean_minus_unadapted':('ours','unadapted_base'),'frozen_minus_unadapted':('frozen','unadapted_base')}
            for name,(a,b) in checks.items():
                actual=paired(selected,arrays[a],arrays[b]);expected=additional['comparisons'][key][name]
                for field,v in actual.items():assert np.allclose(v,expected[field],rtol=0,atol=1e-9),(key,name,field)
    previous=0.
    for rank,(key,m,actual) in enumerate(sorted(tests,key=lambda item:item[2]['paired_group_permutation_p'])):
        previous=max(previous,min(1,(len(tests)-rank)*actual['paired_group_permutation_p']))
        assert abs(previous-original['ours_vs_others'][key][m]['holm_adjusted_p'])<1e-12
    earlier=read(root/'manifests/earlier_textvqa.json')
    earlier_summary=read(root/'analysis/earlier_textvqa_summary.json')
    earlier_count=0
    for role in ['noisy','clean']:
        scores={}
        for label,arm in [('frozen','maa_trained'),('full_s42','coarse_no_cross')]:
            scores[label]=[]
            for c in earlier[role]:
                record=read(root/'earlier_predictions'/label/(c['condition_id']+'.json'))
                answer=record['result']['answer']
                score=text_scorer._compute_answer_scores(c['answers']).get(text_scorer.answer_processor(answer),0.)
                assert abs(score-record['score'])<1e-12
                scores[label].append(score);earlier_count+=1
            assert abs(np.mean(scores[label])-earlier_summary['metrics'][role][arm]['accuracy'])<1e-12
        actual=paired(earlier[role],np.array(scores['full_s42']),np.array(scores['frozen']))
        expected=earlier_summary['metrics'][role]['coarse_no_cross']
        assert abs(actual['gain_pp']-expected['gain_over_MAA_pp'])<1e-9
        assert np.allclose(actual['image_group_95_interval_pp'],expected['image_group_95_interval_pp'],rtol=0,atol=1e-9)
    assert earlier_count==1200
    for model,expected in original['efficiency'].items():
        record=read(root/'efficiency'/(model+'.json'))
        by=defaultdict(list)
        for row in record['rows']:by[row['condition_id']].append(row['pipeline_ms'])
        assert len(by)==6 and len(record['rows'])==30
        actual=float(np.mean([np.median(v) for v in by.values()]))
        assert abs(actual-expected['pipeline_ms'])<1e-7
        assert max(row['peak_allocated_MiB'] for row in record['rows'])==expected['peak_allocated_MiB']
        assert record['added_parameters']==expected['added_parameters']
        assert record['frozen_backbone_parameters']+record['added_parameters']==expected['total_parameters']
    result={'passed':True,'unique_saved_answers_rescored':len(rows),'evaluation_conditions':len(cases),
        'original_metric_cells_checked':score_checks,'additional_metric_cells_checked':additional_checks,
        'primary_paired_tests_and_holm_correction_reproduced':len(tests),'additional_paired_comparisons_reproduced':18,
        'earlier_cohort_answers_rescored':earlier_count,'total_saved_answers_rescored':len(rows)+earlier_count,
        'component_paired_comparisons_reproduced':component_checks,'corruption_strata_reproduced':stratum_checks,
        'answer_change_rows_reproduced':diagnostic_checks,'efficiency_pipelines_recomputed':len(original['efficiency']),
        'file_checksums_verified':len(integrity),'numpy_version':np.__version__,'network_calls':0,'model_calls':0,'gpu_required':False}
    (root/'AUDIT_RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    main(parser.parse_args().root)
