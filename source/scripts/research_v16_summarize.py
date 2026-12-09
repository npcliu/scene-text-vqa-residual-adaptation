#!/usr/bin/env python3
"""Summarize all seeds and controls without selecting a favorable run."""
import csv
import json
from pathlib import Path

import numpy as np

from maa.research_runtime import ROOT,ResearchRun,atomic_json,digest_file,now

SEEDS=['coarse_s42','coarse_s43','coarse_s44']
BASELINES=['vlm_base','maa_official','maa_trained']
ALL=BASELINES+SEEDS+['feature_only_s42']


def group_gain(cases,values,baseline):
    assert len(cases)==len(values)==len(baseline) and len(cases)>0
    groups={}
    for c,a,b in zip(cases,values,baseline):groups.setdefault(c['group_id'],[]).append(a-b)
    sums=np.array([sum(v) for v in groups.values()]);counts=np.array([len(v) for v in groups.values()])
    draw=np.random.default_rng(42).integers(0,len(groups),(5000,len(groups)))
    bootstrap=100*sums[draw].sum(1)/counts[draw].sum(1)
    return {'gain_pp':100*float(np.mean(np.asarray(values)-np.asarray(baseline))),
        'image_group_95_interval_pp':np.quantile(bootstrap,[.025,.975]).tolist()}


def main():
    run=ResearchRun();p=run.reports/'v16_task_supervision_confirmation'
    protocol=json.loads((p/'evaluation_protocol.json').read_text())
    for name,sha in protocol['sources'].items():assert digest_file(ROOT/name)==sha,name
    rb=run.reports/'v14_rbench_paper_s42';v15=run.reports/'v15_local_anchor_controls_s42'
    mcq=json.loads((rb/'manifest.json').read_text())['questions'];manifest=json.loads((p/'confirmation_manifest.json').read_text())
    result={'utc':now(),'status':'completed','paid_API_calls':0,'metrics':{},'comparisons':{},'seed_summaries':{},
        'three_seeds_are_new_module_training_seeds':True,'base_MAA_training_seed_variation_tested':False,
        'old_RBench_has_been_observed':True,'new_confirmation_used_for_checkpoint_selection':False}
    csvrows=[];outputs=[];raw_scores={};cases_by_task={}
    for task,cases,models in [('R-Bench-Dis',[c for c in mcq if c['dataset']=='R-Bench-Dis'],ALL),
            ('R-Bench-Ref',[c for c in mcq if c['dataset']=='R-Bench-Ref'],[a for a in ALL if a!='vlm_base']),
            ('TextVQA-noisy',manifest['noisy'],ALL),('TextVQA-clean',manifest['clean'],ALL)]:
        values={};cases_by_task[task]=cases
        for name in models:
            rows=[]
            for c in cases:
                if task.startswith('TextVQA'):
                    origin=p/'confirmation_evaluation'/name
                elif name in ['coarse_s43','coarse_s44','feature_only_s42']:
                    origin=p/'rbench_evaluation'/name
                else:
                    source=v15 if task=='R-Bench-Ref' and name=='maa_trained' else rb
                    origin=source/'evaluation'/('local_repair' if name=='coarse_s42' else name)
                row=json.loads((origin/(c['condition_id']+'.json')).read_text());rows.append(row)
                answer=row['result']['answer']
                outputs.append({'task':task,'model':name,'condition_id':c['condition_id'],'question':c['question'],
                    'image_path':c['image_path'],'answer':answer,'score':row.get('score',row.get('correct')),
                    'source_file':str(origin/(c['condition_id']+'.json'))})
            values[name]=[float(r['score'] if task.startswith('TextVQA') else r['correct']) for r in rows]
        raw_scores[task]=values
        metrics={a:{'n':len(v),'score_sum':sum(v),'accuracy':float(np.mean(v))} for a,v in values.items()}
        result['metrics'][task]=metrics
        for a,m in metrics.items():csvrows.append({'benchmark':task,'model':a,'metric':'TextVQA soft accuracy' if task.startswith('TextVQA') else 'local MCQ accuracy',**m})
        seed_accuracy=[metrics[a]['accuracy'] for a in SEEDS]
        seed_mean=np.mean([values[a] for a in SEEDS],axis=0).tolist()
        result['seed_summaries'][task]={'training_seeds':[42,43,44],
            'mean_accuracy':float(np.mean(seed_accuracy)),'sample_std_pp':100*float(np.std(seed_accuracy,ddof=1)),
            'range_accuracy':[min(seed_accuracy),max(seed_accuracy)],
            'each_seed_gain_over_own_MAA_pp':{a:100*(metrics[a]['accuracy']-metrics['maa_trained']['accuracy']) for a in SEEDS},
            'seed_mean_comparisons':{b:group_gain(cases,seed_mean,values[b]) for b in BASELINES if b in values},
            'interval_note':'Image bootstrap conditional on these three trained networks; not a confidence interval over all training seeds.'}
        result['comparisons'][task]={'matched_seed42_task_vs_feature_only':group_gain(cases,values['coarse_s42'],values['feature_only_s42']),
            'each_seed_vs_own_MAA':{a:group_gain(cases,values[a],values['maa_trained']) for a in SEEDS}}
    result['new_confirmation_strata']={}
    values=raw_scores['TextVQA-noisy'];cases=manifest['noisy']
    for name in ['gaussian_noise','gaussian_blur','jpeg','brightness']:
        indices=[i for i,c in enumerate(cases) if c['corruption']['name']==name]
        result['new_confirmation_strata'][name]={'n':len(indices),'accuracy':{a:float(np.mean([v[i] for i in indices])) for a,v in values.items()}}
    primary=result['seed_summaries']['TextVQA-noisy']['seed_mean_comparisons']['maa_trained']
    control=result['comparisons']['TextVQA-noisy']['matched_seed42_task_vs_feature_only']
    result['evidence_flags']={'mean_gain_positive_on_new_noisy_confirmation':primary['gain_pp']>0,
        'conditional_image_interval_positive':primary['image_group_95_interval_pp'][0]>0,
        'all_three_seeds_positive_vs_own_MAA_on_new_noisy':all(v>0 for v in result['seed_summaries']['TextVQA-noisy']['each_seed_gain_over_own_MAA_pp'].values()),
        'matched_task_supervision_control_interval_positive':control['image_group_95_interval_pp'][0]>0,
        'SCI_publication_ready_established':False}
    result['phase_budget']=json.loads((run.run/'v16_task_supervision_confirmation/generation_budget.json').read_text())
    atomic_json(p/'summary.json',result)
    with (p/'all_results.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(csvrows[0]));writer.writeheader();writer.writerows(csvrows)
    (p/'all_outputs_index.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in outputs))
    text='# V16：重复训练与新独立确认\n\n'
    text+='固定 seed42 MAA 起点，新增模块三训练种子均报告；新独立确认共400图像组，800退化/400干净条件。所有新增权重在预测前固定，采用免费统一评分。\n\n'
    for task,metrics in result['metrics'].items():
        text+=f'## {task}\n\n| 方法 | 分数 |\n| --- | ---: |\n'
        for a,m in metrics.items():text+=f"| {a} | {100*m['accuracy']:.3f}% |\n"
        ss=result['seed_summaries'][task];st=ss['seed_mean_comparisons']['maa_trained'];lo,hi=st['image_group_95_interval_pp']
        text+=f"\n三个候选种子均值 {100*ss['mean_accuracy']:.3f}%，训练种子间样本标准差 {ss['sample_std_pp']:.3f} pp。相对自己MAA均值差 {st['gain_pp']:+.3f} pp，条件于这三个模型的图像组95%区间 [{lo:+.3f}, {hi:+.3f}] pp。\n\n"
        st=result['comparisons'][task]['matched_seed42_task_vs_feature_only'];lo,hi=st['image_group_95_interval_pp']
        text+=f"seed42同结构加入答案监督相对纯特征监督：{st['gain_pp']:+.3f} pp，95%区间 [{lo:+.3f}, {hi:+.3f}] pp。\n\n"
    text+='## 证据边界\n\n'
    text+='训练种子变化仅覆盖新增模块；原MAA和基础模型固定。R-Bench是已观察的补充实验；新TextVQA确认图像组未用于checkpoint选择。bootstrap区间反映这些固定模型下的图像抽样，不能替代更广泛的训练稳定性。\n\n'
    text+='保留 V13 独立TextVQA和 V15 锚定消融结果。若新增结果仍不支持泛化或任务监督贡献，应调整研究问题，不能将点估计或标题变化当作发表依据。此报告不自动宣称投稿就绪或录用。\n'
    (p/'FINAL_REPORT.md').write_text(text)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for ax,task in zip(axes,['TextVQA-noisy','TextVQA-clean']):
            m=result['metrics'][task];ax.barh(ALL,[100*m[a]['accuracy'] for a in ALL])
            ax.set_yticks(range(len(ALL)),ALL);ax.set_xlabel('TextVQA soft accuracy (%)');ax.set_title(task);ax.set_xlim(0,100)
        fig.tight_layout();fig.savefig(p/'new_confirmation_results.pdf');fig.savefig(p/'new_confirmation_results.png',dpi=180);plt.close(fig)
    except ImportError:pass
    print(json.dumps({'status':'summary_created','evidence':result['evidence_flags']},ensure_ascii=False))


if __name__=='__main__':main()
