#!/usr/bin/env python3
"""Read-only, complete experiment tables and a scoped manuscript handoff."""
import csv
import json
from pathlib import Path
import textwrap

import numpy as np

from maa.research_data import corrupt
from maa.research_runtime import ROOT, atomic_json, digest_file, now
from maa.v17_runtime import ARMS, NAME, PhaseRun, freeze
from scripts.research_v16_summarize import ALL, BASELINES, SEEDS, group_gain


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_degradation_advantage(manifest, noisy, clean, baseline_noisy, baseline_clean):
    """One value per image: average noisy gain minus its matched clean gain."""
    by_group = {}
    for c, a, b in zip(manifest['noisy'], noisy, baseline_noisy):
        by_group.setdefault(c['group_id'], []).append(a - b)
    clean_gains = {c['group_id']: a - b for c, a, b in zip(manifest['clean'], clean, baseline_clean)}
    ids = sorted(by_group)
    assert set(ids) == set(clean_gains)
    values = [float(np.mean(by_group[g])) - clean_gains[g] for g in ids]
    return group_gain([{'group_id': g} for g in ids], values, [0.] * len(ids))


def efficiency_summary(records):
    modes = ['vlm_base', 'maa_trained', 'coarse_s42']
    ids = [[r['condition_id'] for r in records[a]['rows']] for a in modes]
    assert ids[0] == ids[1] == ids[2] and len(set(ids[0])) == len(ids[0])
    result = {'models': {}, 'paired_overhead': {}, 'views': {}}
    for a in modes:
        rows = records[a]['rows']
        assert all(len(r['timed_repeats_ms']) == 5 and r['output_tokens_each_repeat'] == 16 for r in rows)
        medians = [r['median_ms'] for r in rows]
        result['models'][a] = {'input_cases': len(rows), 'timed_observations': 5 * len(rows),
            'mean_of_case_median_ms': float(np.mean(medians)), 'median_of_case_median_ms': float(np.median(medians)),
            'max_peak_allocated_MiB': max(r['peak_allocated_bytes'] for r in rows) / 1024**2,
            'max_peak_reserved_MiB': max(r['peak_reserved_bytes'] for r in rows) / 1024**2,
            'total_parameters': records[a]['total_parameters'], 'MAA_parameters': records[a]['MAA_parameters'],
            'new_module_parameters': records[a]['new_module_parameters']}
    for a, b in [('maa_trained', 'vlm_base'), ('coarse_s42', 'maa_trained')]:
        left = np.array([r['median_ms'] for r in records[a]['rows']])
        right = np.array([r['median_ms'] for r in records[b]['rows']])
        result['paired_overhead'][a + '_vs_' + b] = {'mean_paired_ms': float(np.mean(left - right)),
            'mean_paired_percent': float(np.mean(100 * (left / right - 1))),
            'ratio_of_mean_case_medians_percent': float(100 * (left.mean() / right.mean() - 1))}
    for views in sorted({r['views'] for r in records['coarse_s42']['rows']}):
        result['views'][str(views)] = {}
        for a in modes:
            rows = [r for r in records[a]['rows'] if r['views'] == views]
            item = {'n_inputs': len(rows), 'mean_case_median_ms': float(np.mean([r['median_ms'] for r in rows]))}
            if a == 'coarse_s42':
                item['median_of_case_median_residual_only_cuda_ms'] = float(np.median([
                    np.median(r['residual_module_only_cuda_ms']) for r in rows]))
            result['views'][str(views)][a] = item
    result['caveats'] = ['One GPU and one measurement session; sequential isolated variants, not a hardware-general confidence interval.',
        'Natural-answer length is not compared: every timed generation emits exactly 16 tokens.',
        'Resident CUDA allocations are measured in separate processes; driver memory reported by nvidia-smi can differ.',
        'Residual-only CUDA events exclude vision encoding, question embedding and layout restoration; total latency includes them.',
        'Input image decoding/preprocessing and ledger fsync are excluded from timed inference.']
    return result


def export_cases(p, manifest, rows):
    from PIL import Image
    import hashlib
    import matplotlib.pyplot as plt

    records = []
    for role in ['noisy', 'clean']:
        for i, c in enumerate(manifest[role]):
            a = rows[role]['coarse_s42'][i]
            b = rows[role]['maa_trained'][i]
            delta = float(a['score']) - float(b['score'])
            if abs(delta) < 1e-12:
                continue
            records.append({'condition_id': c['condition_id'], 'group_id': c['group_id'], 'role': role,
                'question': c['question'], 'human_answers': c['answers'], 'image_path': c['image_path'],
                'corruption': c['corruption'], 'corrupted_rgb_sha256': c.get('corrupted_rgb_sha256'),
                'direction': 'improvement' if delta > 0 else 'degradation', 'delta_soft_score': delta,
                'answers': {a: rows[role][a][i]['result']['answer'] for a in ALL + ARMS},
                'scores': {a: rows[role][a][i]['score'] for a in ALL + ARMS}})
    (p / 'all_changed_cases.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))
    noisy = [r for r in records if r['role'] == 'noisy']
    selected = []
    used = set()
    for direction in ['improvement', 'degradation']:
        picked = 0
        for r in sorted([r for r in noisy if r['direction'] == direction], key=lambda r: (-abs(r['delta_soft_score']), r['condition_id'])):
            if r['group_id'] in used:
                continue
            selected.append(r)
            used.add(r['group_id'])
            picked += 1
            if picked == 2:
                break
    assert selected
    images = p / 'case_images'
    images.mkdir(exist_ok=True)
    fig, axes = plt.subplots(len(selected), 2, figsize=(12, 4.5 * len(selected)), squeeze=False)
    text = '# 完整变化案例与均衡展示\n\n'
    text += '所有seed42相对自己MAA的soft score变化见 `all_changed_cases.jsonl`，包含改善和损害、退化和干净条件。其他种子和对照回答同时列出。\n\n'
    text += '下方展示按变化绝对值、条件ID固定排序的最多2个改善和2个损害，限制每图像只出现一次；用于解释，不代表总体频率。显示的退化图与实际模型输入RGB哈希核对。\n\n'
    for index, r in enumerate(selected):
        with Image.open(r['image_path']) as source:
            clean = source.convert('RGB')
        actual = corrupt(clean, r['corruption'])
        assert hashlib.sha256(actual.tobytes()).hexdigest() == r['corrupted_rgb_sha256']
        path = images / (r['condition_id'] + '.png')
        actual.save(path)
        axes[index, 0].imshow(clean)
        axes[index, 0].set_title('Clean reference (analysis only)')
        axes[index, 1].imshow(actual)
        caption = r['direction'] + ' | ' + r['condition_id'] + '\n' + '\n'.join(textwrap.wrap(r['question'], 65))
        caption += '\nMAA: ' + r['answers']['maa_trained'][:80] + f" ({r['scores']['maa_trained']:.2f})"
        caption += '\nLocal: ' + r['answers']['coarse_s42'][:80] + f" ({r['scores']['coarse_s42']:.2f})"
        axes[index, 1].set_title(caption, fontsize=9)
        for ax in axes[index]:
            ax.axis('off')
        text += f"## {r['direction']}：{r['condition_id']}\n\n问题：{r['question']}\n\n"
        text += f"十人参考答案：{json.dumps(r['human_answers'], ensure_ascii=False)}\n\n"
        text += f"MAA：`{r['answers']['maa_trained']}`（{r['scores']['maa_trained']:.2f}）；局部适配：`{r['answers']['coarse_s42']}`（{r['scores']['coarse_s42']:.2f}）。\n\n"
        text += f"![实际退化输入](case_images/{path.name})\n\n"
    fig.tight_layout()
    fig.savefig(p / 'balanced_cases.pdf', bbox_inches='tight')
    fig.savefig(p / 'balanced_cases.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    (p / 'CASE_ANALYSIS.md').write_text(text)
    return {'all_changed_conditions': len(records), 'noisy_improvements': sum(r['delta_soft_score'] > 0 for r in noisy),
            'noisy_degradations': sum(r['delta_soft_score'] < 0 for r in noisy), 'illustrations': len(selected),
            'selection_rule': 'largest absolute soft-score changes; two per direction, unique groups; not representative sampling'}


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    run = PhaseRun()
    p = run.phase_reports
    v16 = run.reports / 'v16_task_supervision_confirmation'
    manifest = read(v16 / 'confirmation_manifest.json')
    assert read(p / 'evaluation_status.json')['formal_predictions'] == 2400
    efficiency = {a: read(p / ('efficiency_' + a + '.json')) for a in ['vlm_base', 'maa_trained', 'coarse_s42']}
    assert all(r['status'] == 'completed' for r in efficiency.values())
    _, version = freeze(run, 'analysis', {'V16_summary_sha256': digest_file(v16 / 'summary.json'),
        'anchor_evaluation_sha256': digest_file(p / 'evaluation_protocol.json'),
        'efficiency_sha256': {a: digest_file(p / ('efficiency_' + a + '.json')) for a in efficiency},
        'bootstrap': '5000 image-group resamples, seed42; nominal descriptive 95% intervals',
        'posthoc_supplementary_analysis': True, 'model_selection': False},
        ['scripts/research_v17_summarize.py', 'scripts/research_v16_summarize.py', 'maa/v17_runtime.py', 'maa/research_data.py'])
    old = read(v16 / 'summary.json')
    summary = {'utc': now(), 'status': 'completed', 'analysis_version': version, 'metrics': {}, 'anchor_comparisons': {},
               'three_seed_summary': old['seed_summaries'], 'strata': {}, 'degradation_advantage': {}}
    rows = {}
    scores = {}
    csvrows = []
    outputs = []
    models = ALL + ARMS
    for role in ['noisy', 'clean']:
        rows[role] = {}
        scores[role] = {}
        for model in models:
            origin = p if model in ARMS else v16
            rr = [read(origin / 'confirmation_evaluation' / model / (c['condition_id'] + '.json')) for c in manifest[role]]
            assert len({r['condition_id'] for r in rr}) == len(manifest[role])
            for c, r in zip(manifest[role], rr):
                assert c == r['condition'] and r['model'] == model and r['role'] == role
                outputs.append({'role': role, 'model': model, 'condition_id': c['condition_id'],
                    'score': r['score'], 'answer': r['result']['answer'],
                    'source_file': str(origin / 'confirmation_evaluation' / model / (c['condition_id'] + '.json'))})
            rows[role][model] = rr
            values = [float(r['score']) for r in rr]
            scores[role][model] = values
            csvrows.append({'task': 'TextVQA-' + role, 'model': model, 'n_conditions': len(values), 'accuracy_percent': 100 * float(np.mean(values))})
        values = scores[role]
        summary['metrics'][role] = {a: {'accuracy': float(np.mean(v)), 'n': len(v)} for a, v in values.items()}
        comparisons = {}
        for left, right in [('coarse_s42', 'local_no_anchor'), ('coarse_s42', 'local_full_anchor'),
                            ('local_no_anchor', 'maa_trained'), ('local_full_anchor', 'maa_trained'),
                            ('coarse_s42', 'feature_only_s42')]:
            comparisons[left + '_vs_' + right] = group_gain(manifest[role], values[left], values[right])
        summary['anchor_comparisons'][role] = comparisons
    write_csv(p / 'textvqa_all_models.csv', csvrows)
    assert len(outputs) == 10800
    (p / 'textvqa_outputs_index.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in outputs))
    for model in ['coarse_s42'] + ARMS + ['three_seed_mean']:
        values = {role: np.mean([scores[role][a] for a in SEEDS], axis=0).tolist() if model == 'three_seed_mean'
                  else scores[role][model] for role in ['noisy', 'clean']}
        summary['degradation_advantage'][model] = paired_degradation_advantage(manifest, values['noisy'], values['clean'],
                                                                             scores['noisy']['maa_trained'], scores['clean']['maa_trained'])
    # Explicit type / severity / joint breakdowns; no favorable-stratum selection.
    strata_csv = []
    cases = manifest['noisy']
    for key in ['name', 'severity', 'name_and_severity']:
        labels = [str(c['corruption']['name']) + ':' + str(c['corruption']['severity']) if key == 'name_and_severity'
                  else str(c['corruption'][key]) for c in cases]
        for level in sorted(set(labels)):
            ix = [i for i, label in enumerate(labels) if label == level]
            subset = [cases[i] for i in ix]
            values = {a: [v[i] for i in ix] for a, v in scores['noisy'].items()}
            mean = np.mean([values[a] for a in SEEDS], axis=0).tolist()
            comparison = group_gain(subset, mean, values['maa_trained'])
            summary['strata'][key + '=' + level] = {'n_conditions': len(ix), 'n_groups': len({c['group_id'] for c in subset}),
                'accuracy': {a: float(np.mean(v)) for a, v in values.items()}, 'three_seed_mean_vs_own_MAA': comparison}
            for a, v in values.items():
                strata_csv.append({'factor': key, 'level': level, 'model': a, 'n': len(ix), 'accuracy_percent': 100 * float(np.mean(v))})
    write_csv(p / 'all_corruption_strata.csv', strata_csv)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, key, title in zip(axes, ['name', 'severity'], ['Corruption type', 'Severity code']):
        items = [(k.split('=', 1)[1], v) for k, v in summary['strata'].items() if k.startswith(key + '=')]
        gain = [v['three_seed_mean_vs_own_MAA']['gain_pp'] for _, v in items]
        bounds = [v['three_seed_mean_vs_own_MAA']['image_group_95_interval_pp'] for _, v in items]
        ax.errorbar(range(len(items)), gain, yerr=[[g - lo for g, (lo, hi) in zip(gain, bounds)],
                                                  [hi - g for g, (lo, hi) in zip(gain, bounds)]], fmt='o', capsize=4)
        ax.axhline(0, color='gray', linestyle='--')
        ax.set_xticks(range(len(items)), [a for a, _ in items], rotation=20, ha='right')
        ax.set_ylabel('Three-seed mean gain vs own MAA (pp)')
        ax.set_title(title + ' (descriptive 95% intervals)')
    fig.tight_layout()
    fig.savefig(p / 'corruption_gain.pdf')
    fig.savefig(p / 'corruption_gain.png', dpi=180)
    plt.close(fig)
    summary['efficiency'] = efficiency_summary(efficiency)
    summary['case_analysis'] = export_cases(p, manifest, rows)
    summary['generation_budget'] = read(run.phase_storage / 'generation_budget.json')
    summary['complete_manuscript_writing_can_start'] = True
    summary['publication_acceptance_guaranteed'] = False
    summary['coarse_anchor_independent_advantage_supported_on_new_sample'] = all(
        summary['anchor_comparisons']['noisy']['coarse_s42_vs_' + a]['image_group_95_interval_pp'][0] > 0 for a in ARMS)
    atomic_json(p / 'summary.json', summary)
    effrows = [{'model': a, **m} for a, m in summary['efficiency']['models'].items()]
    write_csv(p / 'efficiency_summary.csv', effrows)
    tables = '# 论文实验表格\n\n'
    for role in ['noisy', 'clean']:
        tables += f'## TextVQA {role}\n\n| 方法 | Soft accuracy (%) | 条件数 |\n| --- | ---: | ---: |\n'
        for a in models:
            m = summary['metrics'][role][a]
            tables += f"| {a} | {100*m['accuracy']:.3f} | {m['n']} |\n"
        ss = old['seed_summaries']['TextVQA-' + role]
        tables += f"| 三种子均值 ± 样本标准差 | {100*ss['mean_accuracy']:.3f} ± {ss['sample_std_pp']:.3f} | {summary['metrics'][role]['maa_trained']['n']} |\n\n"
        tables += '逐种子三行与均值必须一起报告；对照为seed42，不能把三种子均值当作同种子锚定消融。\n\n'
        tables += '| 配对比较 | 差值 (pp) | 图像组95%区间 (pp) |\n| --- | ---: | --- |\n'
        for a, stat in summary['anchor_comparisons'][role].items():
            lo, hi = stat['image_group_95_interval_pp']
            tables += f"| {a} | {stat['gain_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |\n"
        tables += '\n'
    for task in ['R-Bench-Dis', 'R-Bench-Ref']:
        tables += f'## {task}：免费本地统一评分\n\n| 方法 | 准确率 (%) |\n| --- | ---: |\n'
        for a, m in old['metrics'][task].items():
            tables += f"| {a} | {100*m['accuracy']:.3f} |\n"
        ss = old['seed_summaries'][task]
        tables += f"| 三种子均值 ± 标准差 | {100*ss['mean_accuracy']:.3f} ± {ss['sample_std_pp']:.3f} |\n\n"
    tables += '## 实际计算开销\n\n独立进程、batch1、固定16输出token。各输入3次预热、5次测量，先取每输入中位数，再跨输入汇总。表中显存为CUDA allocated峰值。\n\n'
    tables += '| 方法 | 实际总参数 | 新局部模块参数 | 输入中位耗时的均值 (ms) | 峰值显存 (MiB) |\n| --- | ---: | ---: | ---: | ---: |\n'
    for a, m in summary['efficiency']['models'].items():
        tables += f"| {a} | {m['total_parameters']} | {m['new_module_parameters']} | {m['mean_of_case_median_ms']:.2f} | {m['max_peak_allocated_MiB']:.1f} |\n"
    overhead = summary['efficiency']['paired_overhead']['coarse_s42_vs_maa_trained']
    tables += f"\n局部模块相对自己MAA：平均配对耗时差 {overhead['mean_paired_ms']:+.2f} ms；各输入相对开销的均值 {overhead['mean_paired_percent']:+.2f}%。单次硬件会话，不能将测量噪声造成的负差声称为加速。\n\n"
    tables += '模块参数量是新增部分，不代表整个MAA+模块只训练了这些参数；原MAA需单独训练。\n'
    (p / 'PAPER_TABLES.md').write_text(tables)
    primary = old['seed_summaries']['TextVQA-noisy']['seed_mean_comparisons']['maa_trained']
    advantage = summary['degradation_advantage']['three_seed_mean']
    anchor_supported = summary['coarse_anchor_independent_advantage_supported_on_new_sample']
    text = '# V17：论文必要补充实验完成\n\n'
    text += '**已完成本批约定补充实验，可以开始完整论文写作。这里的写作准备完成不等于保证SCI录用。**\n\n'
    text += '两组现有固定权重各评测1200条；不新增训练，不选新checkpoint。三种模型开销测量在独立GPU进程完成。全部使用免费评分，无付费评判服务。\n\n'
    text += f"V16新独立TextVQA退化集三种子均值相对自己MAA {primary['gain_pp']:+.3f} pp，条件于这三个模型的图像组95%区间 {primary['image_group_95_interval_pp']} pp。此结果保留原始定义，不因本轮补充改称新的独立确认。\n\n"
    text += '## 新补充的锚定对照\n\n'
    for role in ['noisy', 'clean']:
        text += f'### {role}\n\n'
        for a in ['maa_trained', 'coarse_s42'] + ARMS:
            text += f"- {a}：{100*summary['metrics'][role][a]['accuracy']:.3f}%。\n"
        text += '\n'
        for a in ARMS:
            s = summary['anchor_comparisons'][role]['coarse_s42_vs_' + a]
            lo, hi = s['image_group_95_interval_pp']
            text += f"coarse_s42 相对 {a}：{s['gain_pp']:+.3f} pp，95%区间 [{lo:+.3f}, {hi:+.3f}] pp。\n\n"
    text += ('粗尺度锚定在本批同种子对照中有正向区间，但本次属于看到数据后的补充分析，应限定表述。\n\n' if anchor_supported else
             '**未明确证明粗尺度锚定优于其他锚定方式；不能把粗尺度损失本身写成已被证实的核心创新。** 主线采用问题条件化的轻量局部残差适配及其效果分析。\n\n')
    text += f"退化收益减去配对干净收益（三种子均值）：{advantage['gain_pp']:+.3f} pp，95%区间 {advantage['image_group_95_interval_pp']} pp。区间若含零，不宣称专门修复退化机制已被证明。\n\n"
    text += '## 实际开销与材料\n\n'
    text += f"局部模块增加 {summary['efficiency']['models']['coarse_s42']['new_module_parameters']:,} 参数，相对MAA固定16-token推理的平均配对差 {overhead['mean_paired_ms']:+.2f} ms（每输入相对开销均值 {overhead['mean_paired_percent']:+.2f}%）。\n\n"
    text += '- [全部实验表格](PAPER_TABLES.md)，含两个新消融、旧R-Bench、三种子与实际开销。\n'
    text += '- [写作交接](WRITING_HANDOFF.md)，明确论文主线和论断边界。\n'
    text += '- [可用实验章节草稿](EXPERIMENTS_DRAFT.md)。\n'
    text += '- [案例](CASE_ANALYSIS.md)；全部变化索引 `all_changed_cases.jsonl`。\n'
    text += '- `all_corruption_strata.csv`、`corruption_gain.pdf/png`：全部类型、强度及交叉分组。\n'
    text += '- `textvqa_all_models.csv`、`textvqa_outputs_index.jsonl`、`efficiency_summary.csv`：可复核原始来源。\n\n'
    text += '## 保留的限制\n\nV13独立验证仅+0.425 pp且区间含零；V16新集+1.512 pp，但R-Bench平均收益较小。不得只报告最好的开发集或种子。答案CE对纯特征监督的配对区间仍含零。原MAA仅固定seed42，三种子是新增模块的种子。R-Bench本地exact matching不等同作者GPT-4.1评分，且仅覆盖Dis/Ref选择题，不代表整套R-Bench。新模块未测试其他基础VLM架构，不作跨骨干普遍性主张。所有本轮消融和分层区间是描述性补充，不作为事先独立确认或多重检验校正后的证据。\n'
    (p / 'FINAL_REPORT.md').write_text(text)
    handoff = '# 完整论文写作交接\n\n**本批必要补充完成，可以开始完整论文写作。** 不再把继续提高分数设为写作前提；无期刊录用保证。\n\n'
    handoff += '## 建议主线\n\n工作题目：Question-Conditioned Local Residual Adaptation for Visual Question Answering under Image Corruptions。\n\n'
    handoff += '研究问题：固定已适配视觉编码器与语言模型后，能否用少量新增参数，在原有视觉token网格上做问题条件化的局部残差调整，改善退化条件下回答，同时量化干净输入影响与实际推理成本？\n\n'
    handoff += '方法：CLIP选定层→局部残差模块→原视觉投影器→原anyres合并→冻结LLM。不改变图像视图数或token序列长度；问题嵌入是现有LLM词嵌入均值。局部分支由LayerNorm、两个同位置线性投影、问题投影、depthwise3×3卷积、混合层与零初始化输出组成。有效token掩码只约束增量，padding及原生布局不变。训练仅更新新增模块，答案CE+0.1粗尺度投影特征锚定+0.1干净恒等约束；训练时需要成对干净/退化样本，推理只用当前图像和问题。不是显式坏token分类或可证实的语义恢复。\n\n'
    handoff += '## 可写的贡献\n\n1. 在现有MAA上实现保持原生token布局的问题条件化局部适配，并提供一致性校验与参数、延时、显存测量。\n2. 在400组新独立TextVQA图像上完整报告三个模块训练种子；相对自己MAA的退化收益有初步正向证据，同时报告原始VLM及作者checkpoint。\n3. 使用同结构损失消融、纯特征监督对照、多个退化分组和完整失败案例，分析收益及其边界。\n\n'
    handoff += '这些是实现和实验证据的贡献陈述，不能替代相关工作新颖性比较；不声称首次使用任务监督、特征锚定或潜特征去噪。已有related-work审计在V14论文包，后续写引言时需核实引用原文。\n\n'
    handoff += '## 必须保留的反证与限定\n\n- R-Bench三种子均值Dis略低于作者、Ref略高于作者，不能写全面超越。\n- V13独立样本收益较弱，V11开发集+4.18 pp不能作为主结论。V13与V16分别列出，不用新的较好结果抹去旧确认。\n- 粗尺度相对其他锚定的结论以本批表格为准，未支持则写为训练配置与消融发现。\n- 任务监督独立收益的区间跨零，不把因果机制写成定论。\n- 仅单一VLM骨干、固定MAA起点；不能推广到所有VLM或把46.7万参数当作整个系统训练成本。\n- 本轮样本已被观察；本轮对照与分层是补充分析。区间条件于固定模型，三种子不是对整个训练分布的充分采样。\n\n'
    handoff += '## 论文组织与材料\n\n引言界定退化VQA与轻量适配的研究问题；相关工作比较MAA、latent denoising、adapter与任务蒸馏；方法给出残差网络与损失；实验按设置→独立确认→R-Bench补充→消融→开销→分层与案例→限制组织。优先使用PAPER_TABLES.md和EXPERIMENTS_DRAFT.md中的数字，不手抄旧截图。作者、单位、基金及贡献声明需用户后续提供，不能编造。选刊和排版在完整初稿之后进行。\n'
    (p / 'WRITING_HANDOFF.md').write_text(handoff)
    draft = '# 实验章节草稿（可用于完整论文初稿）\n\n'
    draft += '## 实验设置\n\n基础系统为本仓库使用的LLaVA骨干及其CLIP视觉编码器。我们区分原始VLM、作者公开MAA checkpoint、同仓库自己训练的MAA，以及在后者上增加局部残差模块。新增模块的三个种子为42、43、44，底层MAA固定为seed42。训练集包含1024个TextVQA训练图像组、2048个退化条件；目标答案在训练阶段按冻结的既有协议选定，评测答案不参与训练目标选择。模块训练256次更新、有效batch8、AdamW学习率1e-4、weight decay0.01，前16步预热后余弦衰减，梯度裁剪1。使用固定最终权重，无验证checkpoint择优。\n\n'
    draft += '模块在视觉编码器后、原视觉投影器前作用于原生patch网格；语言模型、视觉编码器及MAA参数冻结。训练在同一干净图与退化图之间施加投影后特征约束，并对干净输入施加恒等约束。粗尺度锚定按2×2有效支持池化；恒等项与锚定项都用冻结干净/退化投影差归一化（下限0.001）。锚定及恒等系数均为0.1，答案监督为包含EOS的token交叉熵。所有局部消融保持相同网络、初始化、数据顺序和身份约束，仅移除锚定或改为逐token锚定；纯特征控制移除答案CE、保留其他条件。\n\n'
    draft += '新确认集为400个此前未用于方法选择的官方TextVQA验证图像组，每图含两个固定退化条件及一个干净条件，共800+400条件；gaussian noise、gaussian blur、JPEG及brightness按冻结配置生成。采用TextVQA十人答案soft accuracy，贪心解码、最多32个新token，不提供OCR上下文。提示、图像ID、退化随机种子和清单哈希固定。新确认集用于V16事先固定候选的比较；本轮追加锚定消融在看到V16结果后执行，属于补充分析。既有V13的200组独立验证另外报告。\n\n'
    draft += 'R-Bench评测覆盖工具包Dis的495题和Ref的494题选择题，使用相同逐题随机种子、temperature0.2和最多1024新token。本文统一采用免费本地匹配评分，与MAA论文使用GPT-4.1评判的绝对分数不可直接对照；不将该子集称为完整R-Bench。报告配对图像组bootstrap区间：5000次重采样、固定随机种子42；三个模型先按条件取分数均值，再估计图像抽样区间，不把最好种子或三模型投票作为均值结果。该区间条件于固定训练模型，不估计整个训练随机性。分层和本轮消融为描述性补充。\n\n'
    draft += '## 结果与分析\n\n'
    draft += f"新独立退化集三种子平均soft accuracy为{100*old['seed_summaries']['TextVQA-noisy']['mean_accuracy']:.3f}%，种子间样本标准差{old['seed_summaries']['TextVQA-noisy']['sample_std_pp']:.3f}个百分点。相对自己MAA的平均变化为{primary['gain_pp']:+.3f}个百分点，图像组95%区间为[{primary['image_group_95_interval_pp'][0]:+.3f}, {primary['image_group_95_interval_pp'][1]:+.3f}]个百分点，三个模块种子均为正。此前V13独立验证仅观察到+0.425个百分点且区间跨零，因此本文将效果描述为在不同样本上存在波动的有限收益，不声称稳定的大幅提升。完整基线、干净输入、同结构消融及R-Bench结果见PAPER_TABLES.md。\n\n"
    draft += ('本批粗尺度消融在图像组区间上支持正向差异，但属于事后补充，需限制推断。\n\n' if anchor_supported else
              '本批同结构消融未确立粗尺度锚定的独立优势。我们将局部模块作为待评估的适配策略，粗尺度项作为训练配置，不宣称其优于所有特征约束。\n\n')
    draft += '固定seed42的答案监督与纯特征监督比较在TextVQA退化集点估计为+1.062个百分点，但95%区间包含零，因此不能据此证明答案监督是收益的唯一原因。图像退化类型、强度及干净/退化配对差见all_corruption_strata.csv与summary.json；全部改善和损害案例索引保留，展示案例只用于解释，不能代替总体统计。\n\n'
    draft += f"计算开销在{efficiency['coarse_s42']['device']}上实测，三个系统各在独立进程加载，batch为1，同一组输入按原生视图数分层。每输入先预热3次，固定生成16个token并测5次。新模块共{summary['efficiency']['models']['coarse_s42']['new_module_parameters']:,}参数；相对MAA，平均配对耗时变化为{overhead['mean_paired_ms']:+.2f} ms，各输入相对变化均值{overhead['mean_paired_percent']:+.2f}%。测量包括一次视觉编码、投影、LLM预填充和解码；局部方法另含问题嵌入和残差计算，预处理及计数日志不计入计时。该结果是固定生成长度的单硬件会话开销，不能当作自然回答的通用延时或硬件无关结论。\n"
    (p / 'EXPERIMENTS_DRAFT.md').write_text(draft)
    run.verify_history()
    print(json.dumps({'status': 'completed', 'complete_manuscript_writing_can_start': True,
        'coarse_anchor_independent_advantage_supported': anchor_supported, 'budget': summary['generation_budget']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
