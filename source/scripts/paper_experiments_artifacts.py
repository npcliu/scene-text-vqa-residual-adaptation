#!/usr/bin/env python3
"""Recompute manuscript evidence from per-condition records and draw figures."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

from llava.eval.m4c_evaluator import TextVQAAccuracyEvaluator
from maa.rbench_protocol import load_matcher,score_response

ROOT=Path('/home/MAA')
HISTORY=ROOT/'reports/maa_token_repair/20261017T091504Z_prototype_s42'
OUT=ROOT/'reports/experiments_section_20261022'
FIG=ROOT/'sn-article-template/figures'
SEEDS=['coarse_s42','coarse_s43','coarse_s44']


def read(p):return json.loads(Path(p).read_text())
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gain(cases,values,baseline):
    groups={}
    for c,a,b in zip(cases,values,baseline):groups.setdefault(c['group_id'],[]).append(a-b)
    sums=np.array([sum(v) for v in groups.values()]);counts=np.array([len(v) for v in groups.values()])
    draw=np.random.default_rng(42).integers(0,len(groups),(5000,len(groups)))
    boot=100*sums[draw].sum(1)/counts[draw].sum(1)
    return {'gain_pp':100*float(np.mean(np.asarray(values)-baseline)),
            'image_group_95_interval_pp':np.quantile(boot,[.025,.975]).tolist()}


def save(fig,name):
    for ext in ['pdf','svg','png']:
        fig.savefig(FIG/(name+'.'+ext),dpi=240,bbox_inches='tight',pad_inches=.08,facecolor='white')
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    v16=HISTORY/'v16_task_supervision_confirmation';v17=HISTORY/'v17_paper_supplement'
    manifest=read(v16/'confirmation_manifest.json')
    scorer=TextVQAAccuracyEvaluator()
    summary={'source':'recomputed from fixed per-condition predictions','metrics':{},'comparisons':{},'source_files':{},'interventions':{}}
    values={};rows=[]
    arms=['vlm_base','maa_official','maa_trained']+SEEDS+['feature_only_s42','local_no_anchor','local_full_anchor']
    for role in ['noisy','clean']:
        values[role]={};summary['metrics'][role]={}
        for arm in arms:
            origin=(v17 if arm.startswith('local_') else v16)/'confirmation_evaluation'/arm
            scores=[]
            for c in manifest[role]:
                p=origin/(c['condition_id']+'.json');record=read(p)
                score=scorer._compute_answer_scores(c['answers']).get(scorer.answer_processor(record['result']['answer']),0.)
                assert abs(score-record['score'])<1e-12
                scores.append(score)
                rows.append({'role':role,'arm':arm,'condition_id':c['condition_id'],'group_id':c['group_id'],
                             'score':score,'source_file':str(p),'source_sha256':sha(p)})
            values[role][arm]=np.array(scores)
            summary['metrics'][role][arm]={'n':len(scores),'accuracy_percent':100*float(np.mean(scores))}
        mean=np.mean([values[role][a] for a in SEEDS],axis=0)
        values[role]['three_seed_mean']=mean
        summary['metrics'][role]['three_seed_mean']={'accuracy_percent':100*float(np.mean(mean)),
            'sample_std_pp':100*float(np.std([np.mean(values[role][a]) for a in SEEDS],ddof=1))}
        summary['comparisons'][role]={a:gain(manifest[role],values[role][a],values[role]['maa_trained']) for a in arms+['three_seed_mean']}
        old=read(v17/'summary.json')['three_seed_summary']['TextVQA-'+role]
        assert abs(summary['metrics'][role]['three_seed_mean']['accuracy_percent']-old['mean_accuracy']*100)<1e-10
        assert np.allclose(summary['comparisons'][role]['three_seed_mean']['image_group_95_interval_pp'],old['seed_mean_comparisons']['maa_trained']['image_group_95_interval_pp'],atol=1e-10)
    for arm in ['question_derangement','center_only_convolution']:
        paths=[OUT/'predictions'/arm/(c['condition_id']+'.json') for c in manifest['noisy']]
        summary['interventions'][arm]={'completed':sum(p.exists() for p in paths),'expected':len(paths)}
        if not all(p.exists() for p in paths):continue
        scores=[];answer_changes=0;token_changes=0
        for c,p in zip(manifest['noisy'],paths):
            record=read(p);score=scorer._compute_answer_scores(c['answers']).get(scorer.answer_processor(record['result']['answer']),0.)
            assert abs(score-record['score'])<1e-12;scores.append(score)
            full=read(v16/'confirmation_evaluation/coarse_s42'/(c['condition_id']+'.json'))
            answer_changes+=record['result']['answer']!=full['result']['answer']
            token_changes+=record['result']['token_ids']!=full['result']['token_ids']
        scores=np.array(scores)
        summary['interventions'][arm].update(accuracy_percent=100*float(scores.mean()),
            vs_full_seed42=gain(manifest['noisy'],scores,values['noisy']['coarse_s42']),
            vs_maa=gain(manifest['noisy'],scores,values['noisy']['maa_trained']),
            scores_changed_from_full=int(np.count_nonzero(abs(scores-values['noisy']['coarse_s42'])>1e-10)),
            answers_changed_from_full=int(answer_changes),token_sequences_changed_from_full=int(token_changes))
    ref=[c for c in read(HISTORY/'v14_rbench_paper_s42/manifest.json')['questions'] if c['dataset']=='R-Bench-Ref']
    paths=[OUT/'predictions/vlm_base_ref'/(c['condition_id']+'.json') for c in ref]
    summary['base_ref']={'completed':sum(p.exists() for p in paths),'expected':len(paths)}
    if all(p.exists() for p in paths):
        matcher=load_matcher();scores=[]
        for c,p in zip(ref,paths):
            record=read(p);score=score_response(record['result']['answer'],c['options'],c['gold'],matcher)
            assert score['correct']==record['correct'] and score['option']==record['option']
            scores.append(score['correct'])
        summary['base_ref']['accuracy_percent']=100*float(np.mean(scores))
        model_values=[]
        for arm in SEEDS:
            origin=(HISTORY/'v14_rbench_paper_s42/evaluation/local_repair' if arm=='coarse_s42'
                    else v16/'rbench_evaluation'/arm)
            model_values.append([read(origin/(c['condition_id']+'.json'))['correct'] for c in ref])
        summary['base_ref']['local_mean_vs_base']=gain(ref,np.mean(model_values,axis=0),np.array(scores))
    with (OUT/'verified_textvqa_scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary['records_rescored']=len(rows)
    difference=values['noisy']['coarse_s42']-values['noisy']['maa_trained']
    summary['case_counts']={'improved':int(np.count_nonzero(difference>1e-12)),
                           'regressed':int(np.count_nonzero(difference < -1e-12)),
                           'unchanged':int(np.count_nonzero(abs(difference)<=1e-12))}
    assert summary['case_counts']=={'improved':26,'regressed':17,'unchanged':757}
    for p in [v16/'confirmation_manifest.json',v16/'summary.json',v17/'summary.json',v17/'efficiency_summary.csv']:
        summary['source_files'][str(p)]=sha(p)
    summary['bootstrap']={'resamples':5000,'seed':42,'unit':'image group','scope':'conditional on fixed models; nominal descriptive for supplements'}
    write(OUT/'verified_summary.json',summary)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none',
                         'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})
    colors=['#7799B7','#7799B7','#7799B7','#26765A']
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.4))
    models=SEEDS+['three_seed_mean']
    labels=['Seed 42','Seed 43','Seed 44','Three-seed mean']
    for ax,role,title in zip(axes,['noisy','clean'],['(a) Corrupted TextVQA','(b) Paired clean TextVQA']):
        for i,arm in enumerate(models):
            d=summary['comparisons'][role][arm];v=d['gain_pp'];lo,hi=d['image_group_95_interval_pp']
            ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o' if i<3 else 'D',color=colors[i],capsize=3,ms=6)
        ax.axvline(0,color='#737E87',ls='--',lw=1)
        ax.set_yticks(range(4),labels,fontsize=9);ax.set_ylim(3.5,-.5);ax.set_title(title,fontsize=11)
        ax.set_xlabel('Gain over reproduced MAA (pp)');ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
    fig.tight_layout(w_pad=1.7);save(fig,'experiments_main_results')
    old=read(v17/'summary.json');fig,axes=plt.subplots(1,2,figsize=(8.2,3.5))
    for ax,items,title in [
        (axes[0],[('gaussian_noise','Gaussian noise'),('gaussian_blur','Gaussian blur'),('jpeg','JPEG'),('brightness','Brightness')],'(a) Corruption type'),
        (axes[1],[(str(i),f'Level {i}') for i in [1,2,3]],'(b) Corruption severity')]:
        factor='name' if ax is axes[0] else 'severity'
        labels=[]
        for i,(key,label) in enumerate(items):
            d=old['strata'][factor+'='+key];g=d['three_seed_mean_vs_own_MAA'];v=g['gain_pp'];lo,hi=g['image_group_95_interval_pp']
            ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',color='#26765A',capsize=3,ms=6)
            labels.append(f'{label} (n={d["n_conditions"]})')
        ax.axvline(0,color='#737E87',ls='--',lw=1);ax.set_yticks(range(len(items)),labels)
        ax.invert_yaxis();ax.set_title(title,fontsize=11);ax.set_xlabel('Gain over reproduced MAA (pp)');ax.grid(axis='x',alpha=.18)
    fig.tight_layout(w_pad=2);save(fig,'experiments_corruption_analysis')
    case_ids=['v16_val_34747_1','v16_val_34803_0','v16_val_35152_1','v16_val_35230_1']
    case_records={r['condition_id']:r for r in map(json.loads,(v17/'all_changed_cases.jsonl').read_text().splitlines())}
    fig=plt.figure(figsize=(8.2,6.4));gs=fig.add_gridspec(2,2,hspace=.55,wspace=.22)
    for i,cid in enumerate(case_ids):
        r=case_records[cid];im=Image.open(v17/'case_images'/(cid+'.png')).convert('RGB')
        assert hashlib.sha256(im.tobytes()).hexdigest()==r['corrupted_rgb_sha256']
        ax=fig.add_subplot(gs[i//2,i%2]);ax.imshow(im)
        ax.axis('off');direction='Score improvement' if r['delta_soft_score']>0 else 'Score regression'
        ax.set_title(f'({chr(97+i)}) {direction}',fontsize=11,color='#26765A' if i<2 else '#A0443C',pad=5)
        import textwrap
        q='\n'.join(textwrap.wrap(r['question'],48))
        desc=q+'\n'+f'MAA: {r["answers"]["maa_trained"]} ({r["scores"]["maa_trained"]:.1f})  |  Local: {r["answers"]["coarse_s42"]} ({r["scores"]["coarse_s42"]:.1f})'
        ax.text(.5,-.04,desc,transform=ax.transAxes,ha='center',va='top',fontsize=8.6,linespacing=1.35)
    save(fig,'experiments_balanced_cases')
    print(json.dumps({'records_rescored':len(rows),'interventions':summary['interventions'],'base_ref':summary['base_ref']},indent=2))


if __name__=='__main__':main()
