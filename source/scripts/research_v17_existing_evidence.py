#!/usr/bin/env python3
"""Export existing R-Bench stratification and explicit study lineage, no models."""
import csv
import json

import numpy as np

from maa.research_runtime import ResearchRun, atomic_json, digest_file, now


def main():
    run = ResearchRun()
    out = run.reports/'v17_paper_supplement'
    old = run.reports/'v14_rbench_paper_s42'
    v15 = run.reports/'v15_local_anchor_controls_s42'
    v16 = run.reports/'v16_task_supervision_confirmation'
    cases = json.loads((old/'manifest.json').read_text())['questions']
    models = ['vlm_base','maa_official','maa_trained','coarse_s42','coarse_s43','coarse_s44','feature_only_s42','local_no_anchor','local_full_anchor']
    rows = []
    for task in ['R-Bench-Dis','R-Bench-Ref']:
        cc = [c for c in cases if c['dataset']==task]
        values = {}
        for model in models:
            if task=='R-Bench-Ref' and model=='vlm_base':continue
            origin = v16/'rbench_evaluation'/model if model in ['coarse_s43','coarse_s44','feature_only_s42'] else (
                v15/'evaluation'/model if model in ['local_no_anchor','local_full_anchor'] or
                (model=='maa_trained' and task=='R-Bench-Ref') else old/'evaluation'/('local_repair' if model=='coarse_s42' else model))
            values[model] = [float(json.loads((origin/(c['condition_id']+'.json')).read_text())['correct']) for c in cc]
        values['three_seed_mean'] = np.mean([values[a] for a in ['coarse_s42','coarse_s43','coarse_s44']],axis=0).tolist()
        for key in ['distortion','strength']:
            for level in sorted({str(c[key]) for c in cc if c[key] is not None}):
                ix=[i for i,c in enumerate(cc) if str(c[key])==level]
                for model,value in values.items():
                    rows.append({'benchmark':task,'factor':key,'raw_code':level,'model':model,'n_conditions':len(ix),
                                 'accuracy_percent':100*float(np.mean([value[i] for i in ix]))})
    with (out/'rbench_all_strata.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    text='''# 数据、实验及选择过程来源

| 阶段 | 数据与用途 | 论文中的角色 |
| --- | --- | --- |
| 原始MAA复现 | 原配对训练集71849对、1epoch、2246次优化器更新；官方配对级随机划分 | 固定起点，不能把其内部验证称作独立外部测试 |
| V11训练 | TextVQA train1024独立图像组、2048退化条件；固定答案tokens | 新模块及全部当前局部对照共享的数据与目标 |
| V11开发比较 | 128训练图像组、256退化条件；看过多方法结果后选局部候选 | 探索，+4.18pp不可作为主泛化结论 |
| V12预设门控 | 原跨视图候选未通过开发门控，没有打开预测 | 保留未触发记录，不能伪称通过 |
| V13独立确认 | 200此前未见TextVQA val图像组，400退化+200干净 | 独立局部候选确认，+0.425pp、区间跨零；需保留 |
| V14/V15 R-Bench | 工具包Dis495/Ref494选择题，已有多次观察 | 统一免费评分的补充基准，不能与作者GPT-4.1分数直接混比 |
| V15局部训练控制 | V11同数据、目标、结构、seed42、256更新，只改锚定 | 已固定的两个损失对照 |
| V16模块重复 | seed42已有权重，新增43/44；原MAA固定42 | 新增模块多种子；不是整个两阶段系统多种子 |
| V16特征控制 | 同结构、粗尺度+恒等，仅去答案CE，seed42 | 检查任务监督的独立作用，配对区间跨零 |
| V16新确认 | 400新TextVQA val图像组，800退化+400干净；数据选择时无预测 | 候选固定后的新独立确认，三种子平均+1.512pp |
| V17本次消融 | 将V15既有两个固定权重补测到V16同一清单 | 看到V16结果后的补充分析，不是第三批新确认 |
| V17效率 | 三系统独立进程，相同固定哈希输入、固定16token | 单硬件会话的实际开销，不用于准确率或模型选择 |

V13与V16不能只取较好的一个作为唯一“测试集”；两批分开报告并解释样本波动。全部数据签名排重检查有其适用范围，不证明基础模型预训练没有见过原图。

TextVQA全部四类、三种强度及联合分组见 `all_corruption_strata.csv`；R-Bench全部原始退化/强度代码见 `rbench_all_strata.csv`。R-Bench的强度数值只按原始代码列出，不擅自映射high/low。分层样本较小且比较较多，属于描述性分析，不能挑最好类别代替总体结果。

所有已有逐题来源可从V16 `all_outputs_index.jsonl`追溯；新补充逐题来源见本目录 `textvqa_outputs_index.jsonl`，不把旧生成重复计为新增评测。新增生成的账本与原型、V15、V16分别保存，历史账本未重置。
'''
    (out/'EXPERIMENT_LINEAGE.md').write_text(text)
    atomic_json(out/'existing_evidence_status.json',{'utc':now(),'status':'completed','new_model_calls':0,
        'rbench_strata_rows':len(rows),'sources':{str(p):digest_file(p) for p in [old/'protocol.json',old/'manifest.json',
            v15/'evaluation_protocol.json',v16/'evaluation_protocol.json',v16/'summary.json']}})


if __name__=='__main__':main()
