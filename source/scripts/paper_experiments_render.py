#!/usr/bin/env python3
"""Insert the completed section and create the reading versions."""
import argparse
import json
from pathlib import Path

ROOT=Path('/home/MAA')
PAPER=ROOT/'sn-article-template'
OUT=ROOT/'reports/experiments_section_20261022'


def signed(v,n=2):return f'{v:+.{n}f}'
def interval(d):return '['+', '.join(signed(v) for v in d['image_group_95_interval_pp'])+']'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--draft',action='store_true');args=parser.parse_args()
    tex=(PAPER/'experiments-section.tex').read_text()
    zh=(PAPER/'Experiments_中文稿与写作逻辑.md').read_text()
    summary=json.loads((OUT/'verified_summary.json').read_text())
    if args.draft:
        replacements={'@@BASE_REF@@':'--','@@INTERVENTION_TABLE@@':'\\emph{Supplementary evaluation in progress.}',
                      '@@INTERVENTION_DISCUSSION@@':'', '@@INTERVENTION_TABLE_ZH@@':'补充评测进行中。',
                      '@@INTERVENTION_DISCUSSION_ZH@@':''}
    else:
        assert summary['records_rescored']==10800
        assert summary['base_ref']['completed']==494
        assert all(v['completed']==v['expected']==800 for v in summary['interventions'].values())
        status=json.loads((OUT/'supplement_status.json').read_text())
        assert status['stage']=='completed' and status['historical_checkpoints_unchanged']
        assert json.loads((OUT/'native_parity.json').read_text())['passed']
        rows=[];zrows=[]
        labels=[('question_derangement','Question reassigned','问题向量跨图像组重分配'),
                ('center_only_convolution','Center-only kernel','仅保留卷积核中心系数')]
        for arm,label,zlabel in labels:
            d=summary['interventions'][arm];g=d['vs_full_seed42']
            rows.append(f'{label} & {d["accuracy_percent"]:.4f} & {signed(g["gain_pp"],4)} & ${interval(g)}$ '+r'\\')
            zrows.append(f'| {zlabel} | {d["accuracy_percent"]:.4f} | {signed(g["gain_pp"],4)} | {interval(g)} |')
        table=r'''\begin{table}[!t]
\caption{Fixed-checkpoint sensitivity on 800 corrupted conditions. Differences and nominal image-group 95\% intervals are relative to the unchanged seed-42 local model. Only inference is modified; no intervention model is retrained.}\label{tab:exp_sensitivity}
\centering\small
\begin{tabular}{@{}lrrl@{}}
\toprule
Condition & Accuracy (\%) & Difference (pp) & 95\% interval (pp) \\
\midrule
Unchanged local model & 61.0625 & 0.0000 & --- \\
'''+ '\n'.join(rows)+r'''
\botrule
\end{tabular}
\end{table}'''
        ztable='**表 6　固定 seed-42 检查点的推理敏感性，800 个退化条件。**\n\n| 条件 | Soft accuracy，% | 相对完整模型差值，pp | 图像组 95% 区间，pp |\n| --- | ---: | ---: | --- |\n| 完整局部模型 | 61.0625 | 0.0000 | — |\n'+'\n'.join(zrows)
        q=summary['interventions']['question_derangement'];s=summary['interventions']['center_only_convolution']
        discussion=(f'Table~\\ref{{tab:exp_sensitivity}} reports the complete results. Reassigning the residual question changes the soft score on {q["scores_changed_from_full"]} conditions, with an aggregate difference of {signed(q["vs_full_seed42"]["gain_pp"],4)} pp from the unchanged model. Restricting the convolution to its center changes scores on {s["scores_changed_from_full"]} conditions and gives a difference of {signed(s["vs_full_seed42"]["gain_pp"],4)} pp. These outcomes quantify the observed sensitivity of the learned checkpoint and should be read alongside the reported uncertainty.')
        zdiscussion=(f'表 6 报告完整结果。替换残差问题向量后，{q["scores_changed_from_full"]} 个条件的 soft score 发生变化，整体相对完整模型变化 {signed(q["vs_full_seed42"]["gain_pp"],4)} 个百分点。仅保留卷积核中心后，{s["scores_changed_from_full"]} 个条件的得分发生变化，整体差为 {signed(s["vs_full_seed42"]["gain_pp"],4)} 个百分点。这些结果量化了固定已训练检查点在当前协议下的敏感性，并应结合表中区间解释。')
        if q['scores_changed_from_full']==0:
            discussion+=' Question reassignment leaves every observed soft score unchanged. Its degenerate empirical interval reflects those identical score pairs and does not establish population-level invariance.'
            zdiscussion+=' 问题重分配后的全部观测得分一致，因此经验 bootstrap 区间退化为 [0, 0]；它不构成总体不变性的证明。'
        discussion+=(f' Answer strings change on {q["answers_changed_from_full"]} conditions under reassignment and {s["answers_changed_from_full"]} under the center-only intervention. The small observed answer-score effects do not isolate question conditioning or off-center interactions as the source of the aggregate robustness gain.')
        zdiscussion+=(f' 两项干预分别改变 {q["answers_changed_from_full"]} 和 {s["answers_changed_from_full"]} 个条件的答案字符串。当前较小的评分变化未能把总体鲁棒性收益明确归因于问题条件或非中心邻域交互。')
        replacements={'@@BASE_REF@@':f'{summary["base_ref"]["accuracy_percent"]:.2f}',
                      '@@INTERVENTION_TABLE@@':table,'@@INTERVENTION_DISCUSSION@@':discussion,
                      '@@INTERVENTION_TABLE_ZH@@':ztable,'@@INTERVENTION_DISCUSSION_ZH@@':zdiscussion}
    for key,value in replacements.items():tex=tex.replace(key,value);zh=zh.replace(key,value)
    if not args.draft:
        comp=summary['base_ref']['local_mean_vs_base']
        marker='These results delimit the current transfer evidence and do not establish superiority across R-Bench.'
        new_sentence=(f'The completed original-VLM Ref baseline scores {summary["base_ref"]["accuracy_percent"]:.2f}\\%; the local three-seed mean differs from it by {signed(comp["gain_pp"])} pp, with interval ${interval(comp)}$ pp. ')
        if new_sentence not in tex:tex=tex.replace(marker,new_sentence+marker)
        zmarker='因此，该基准上的迁移收益较小且并不一致。'
        znew=f'本次补齐的原始 VLM Ref 准确率为 {summary["base_ref"]["accuracy_percent"]:.2f}%，局部模块三种子均值相对它变化 {signed(comp["gain_pp"])} 个百分点，区间为 {interval(comp)}。'
        if znew not in zh:zh=zh.replace(zmarker,znew+zmarker)
    assert '@@' not in tex and '@@' not in zh
    source=PAPER/'sn-article.tex';full=source.read_text(errors='surrogateescape')
    start=full.index('\\section{Experiments}') if '\\section{Experiments}' in full else full.index('\\section{Results}')
    end=full.index('\\section{This is an example for first level head',start)
    prefix=full[:start]
    preview=prefix+tex+'\n\\clearpage\n\\bibliography{paper-references}\n\\end{document}\n'
    (PAPER/('experiments-draft-preview.tex' if args.draft else 'experiments-preview.tex')).write_text(preview,errors='surrogateescape')
    preamble=full[:full.index('\\begin{document}')]
    only=preamble+'\\begin{document}\n\\setcounter{section}{3}\n\\setcounter{figure}{2}\n\\setcounter{equation}{10}\n'+tex+'\n\\clearpage\n\\bibliography{paper-references}\n\\end{document}\n'
    (PAPER/('experiments-only-draft-preview.tex' if args.draft else 'experiments-only-preview.tex')).write_text(only,errors='surrogateescape')
    if not args.draft:
        backup=OUT/'manuscript_before_section4.tex'
        if not backup.exists():backup.write_bytes(source.read_bytes())
        source.write_text(prefix+tex+'\n'+full[end:],errors='surrogateescape')
        (PAPER/'experiments-section.tex').write_text(tex)
        (PAPER/'Experiments_中文稿与写作逻辑.md').write_text(zh)
        (OUT/'supplement_results.md').write_text('# 新增固定权重补充实验\n\n'+ztable+'\n\n'+zdiscussion+'\n\n原始 VLM 的 R-Bench-Ref 准确率：'+replacements['@@BASE_REF@@']+'%，共 494 道选择题。\n\n完整调用账本包含 2,098 次生成：1,600 条干预预测、494 条 Ref 基线预测和 4 条原模型重放。全部为真实模型推理，无新增训练。\n')
    print('Rendered draft' if args.draft else 'Inserted completed Section 4 and rendered English/Chinese reading versions.')


if __name__=='__main__':main()
