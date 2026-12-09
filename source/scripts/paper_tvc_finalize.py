#!/usr/bin/env python3
"""Build the final revision, its review response, and clean submission artifacts."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT=Path('/home/MAA')
REV=ROOT/'reports/tvc_revision_20261022'
PAPER=ROOT/'sn-article-template'
ORIGINAL=ROOT/'reports/independent_multibench_20261022'


def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def review_report(primary,additional,verification):
    keys=['TextVQA-noisy','GQA-noisy','RBench-noisy','RBench-clean']
    names=['TextVQA 退化','GQA 退化','R-Bench Dis','R-Bench Ref']
    metric_rows=[]
    for key,name in zip(keys,names):
        a=additional['metrics'][key]
        delta=additional['comparisons'][key]['ours_seed42_minus_bottleneck_seed42']
        lo,hi=delta['image_group_95_interval_pp']
        metric_rows.append(f'| {name} | {primary["metrics"][key]["ours"]["accuracy_percent"]:.2f} | {a["ours_s42"]["accuracy_percent"]:.2f} | {a["bottleneck_s42"]["accuracy_percent"]:.2f} | {delta["gain_pp"]:+.2f} [{lo:+.2f}, {hi:+.2f}] |')
    return '''# TVC 内容审校与逐项修改记录

本文件是内部模拟审稿和修订记录，不代表 TVC 编辑部或外审意见。沿用现有 Springer 单栏格式；作者、单位、资助及利益冲突等事实按你的要求留待自行填写。

## 核心判断

稿件的结构、英文表达、对比口径和证据可追溯性已经修订。现有结果支持“紧凑的任务监督特征适配在所评估 TextVQA 子集上具有一定准确率收益和部署成本优势”。它们仍不足以证明全部设计不可替代、所有数据集均优于对手，或具有统计显著的全面优势。题目和贡献表述已围绕数据支持的范围重写。

## 本轮补跑的直接对照

新增 466,146 参数的标准瓶颈控制，与完整方法的 466,752 参数相差约 0.13%；使用相同训练样本、答案目标、三个损失、256 次更新、优化器及最终检查点规则。两者均以种子 42 比较，评估全部 2,789 条条件。另补跑原始未适配模型的 600 条 GQA 条件，并独立复核其已有 TextVQA 与 R-Bench 记录。新增控制是在已有结果之后固定的单种子探索性比较。

| 任务 | 完整方法三种子均值 | 完整方法种子 42 | 瓶颈控制种子 42 | 完整方法 − 瓶颈：pp [95% 区间] |
| --- | ---: | ---: | ---: | --- |
'''+ '\n'.join(metric_rows)+'''

三种子均值不与单种子控制混用来归因。正文分别呈现部署比较和同等训练条件下的结构比较，原有 12 项主要检验的检验族保持不变。原始未适配模型在 GQA 退化子集为 77.25%，高于完整方法三种子均值 75.50%；共享视觉检查点本身也为 75.50%。因此，共享检查点下的持平不能被描述成相对原始模型的泛化提升。

## 审稿问题与处理

| 问题 | 修改与核验 | 当前状态 |
| --- | --- | --- |
| 创新表述混入了已知机制 | 区分瓶颈、残差、条件化等既有机制与本文的接口组合和受控研究；重写题目、引言、贡献和相关工作 | 表述已修订；新颖性评价仍有风险 |
| 对既有视觉检查点的训练交代不足 | 正文明确其既有 25,312,008 参数、71,849 对图像和 2,246 次更新；所有主要方法继承同一检查点 | 已补充，未计为本文新参数 |
| 四个复原对手没有使用相同答案监督 | 明确这是部署方案比较；新增参数与训练预算相近的任务监督瓶颈控制 | 已补实验；单种子限制保留 |
| 缺少原始未适配模型作为背景参考 | 主表单独分隔该行；补齐 GQA；先通过历史输出 token 一致性检查 | 已补充，不与共享检查点增益混淆 |
| 问题条件和邻域设计的必要性证据弱 | 保留所有重新训练的结构消融及逐题变化；不把微小或零差异写成显著贡献 | 已纠正结论；实证限制仍存在 |
| 忽视多重比较与抽样不确定性 | 保留 5,000 次组级 bootstrap、10,000 次符号置换和全部 12 项 Holm 校正；明确无一通过校正阈值 | 已规范并独立复算 |
| 子集和开发集被误读为完整独立测试 | 写明 400/200 图像组及 R-Bench 覆盖；交代已观察集合、重复排除和基础模型预训练重叠未知 | 已界定范围，不能外推完整榜单 |
| 额外参数与模型总参数容易混淆 | 分列新增与总参数；解释两个同输入投影的有效和式，并补物理参数分解 | 已核对实际模块 |
| 速度差异可能来自精度和部署配置 | 明确 FP32/FP16/BF16、512 分块、固定输出长度和六个计时输入；将相对冻结模型的小负耗时差视为波动 | 已限定推论，不声称算法本身加速 |
| 原生布局保持被等同于能力不变 | 分开报告形状/掩码检查与干净问答分数；不以结构性质替代行为证据 | 已修订 |
| 方法和实现细节不全 | 补充 EOS 目标、选答规则、池化尺度、梯度路径、评分细节、库版本和重复图像阈值 | 已补充；独立损失梯度审计通过 |
| 相关工作遗漏及文献版本不精确 | 补充 Robust-R1 和 LLaVA-NeXT 原始出处，核对近期相关工作与四个对手的原始页面，补 DOI 与页码 | 已修订；仅保留正文实际引用 |
| 图表和正文衔接不够紧凑 | 调整实验顺序；统一统计图坐标尺度和字号；改善表格浮动位置；保持五张实际使用的矢量图 | 已编译和视觉检查 |
| 仅有汇总表，独立核查困难 | 打包原始回答、参考标注、协议、检查点、源代码及可移植 CPU 审计；复算分数和区间 | 已完成独立审计 |
| 缺少内容相关投稿信息 | 增加数据/代码获取说明及方法部分的真实 AI 辅助说明；提供 Online Resource 文件与说明 | 已补充；作者事实未代填 |

## 验证结果与文件

正文保留五个主章节、五个实验小节、五张图、五张表和 13 个数学等价公式。补充材料含 11 张表。两份 PDF 编译通过，引用和交叉引用完整，无超出版心的文本框。CPU 审计重评分 37,879 条主评估/新增控制回答及 1,200 条早期确认回答，共 39,079 条；复现主要指标、配对区间、原有 12 项检验与 Holm 校正，以及 18 项新增配对比较。原实验的模型评测源码和固定协议未改写。

最终文件：正文 `sn-article-template/sn-article.pdf`；补充数值 `submission_files/ESM_1.pdf`；复现材料 `ESM_2.zip`；可编辑论文源包 `TVC-manuscript-source.zip`。`FINAL_VERIFICATION.json` 记录本轮核验结果和 PDF 哈希。

## 仍需如实面对的投稿风险

主要风险来自证据强度：复杂条件化/空间设计的独立增益有限，跨数据集改善不一致，主要比较未通过多重校正，且新增直接控制只有一个训练种子。这些是实际研究结论，无法通过语言润色消除；稿件已保留这些边界。没有保证“完美稿件”或保证录用。

TVC 的摘要、数据可用性、辅助工具披露和补充材料命名依据[期刊作者指南](https://link.springer.com/journal/371/submission-guidelines)核对；原有版式按你的指示保留。作者事实和作者最终确认由你后续处理。
'''


def main():
    additional=read(REV/'additional_comparisons.json')
    primary=read(ORIGINAL/'summary.json')
    assert additional['status']=='complete'
    assert read(REV/'reproducibility_bundle/AUDIT_RESULT.json')['passed']
    build_archive=REV/'archived_root_build_files'
    for p in PAPER.iterdir():
        if p.is_file() and any(p.name.endswith(suffix) for suffix in ['.aux','.bbl','.blg','.fdb_latexmk','.fls','.log','.out','.synctex.gz']):
            build_archive.mkdir(exist_ok=True)
            shutil.move(str(p),str(build_archive/p.name))
    subprocess.run(['python','scripts/paper_tvc_revise.py'],cwd=ROOT,check=True)
    repro=PAPER/'reproducibility'
    for source,name in [(REV/'additional_comparisons.json','additional_comparisons.json'),
        (REV/'matched_control/protocol.json','matched_control_protocol.json'),
        (REV/'unadapted_reference/protocol.json','unadapted_reference_protocol.json'),
        (REV/'matched_control/gradient_audit.json','gradient_audit.json'),
        (REV/'reproducibility_bundle/AUDIT_RESULT.json','portable_audit_result.json'),
        (REV/'reproducibility_bundle/scores.csv','verified_predictions.csv'),
        (REV/'plot_environment.json','plot_environment.json')]:shutil.copyfile(source,repro/name)
    (repro/'summary.json').write_text(json.dumps({'revision':'TVC, 2026-10-22','original_primary_analysis':primary,
        'additional_controls':additional},indent=2)+'\n')
    with (ORIGINAL/'main_results.csv').open(newline='') as f:original_rows=list(csv.DictReader(f))
    rows=[{'scope':'shared-checkpoint deployment','benchmark':r['benchmark'],'role':r['role'],'method':r['method'],
        'training_seeds':'42|43|44' if r['method']=='Ours' else 'fixed weights','n':r['n'],
        'accuracy_percent':r['accuracy_percent']} for r in original_rows]
    for scope,method,label in [('contextual untouched encoder','unadapted_base','Untouched VLM'),
        ('matched feature control','bottleneck_s42','Bottleneck, seed 42'),('matched full module','ours_s42','Full module, seed 42')]:
        for key,metrics in additional['metrics'].items():
            benchmark,role=key.rsplit('-',1)
            rows.append({'scope':scope,'benchmark':benchmark,'role':role,'method':label,
                'training_seeds':'fixed weights' if method=='unadapted_base' else '42',
                'n':metrics[method]['n'],'accuracy_percent':metrics[method]['accuracy_percent']})
    with (repro/'main_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (repro/'README.md').write_text('''# Experimental records for the TVC content revision

`summary.json` separates the original primary analysis from the additional exploratory controls. `main_results.csv` distinguishes shared-checkpoint deployment rows, the untouched-encoder context, and the seed-42 matched feature comparison. The three-seed proposed score is a mean of separately evaluated models.

`verified_predictions.csv` indexes 37,879 unique saved answers. Its relative prediction paths resolve inside Online Resource 2 (`ESM_2.zip`), which also contains the 1,200 earlier-cohort answers and the portable CPU audit. Exact original protocols and component provenance remain unchanged. The current publication verification supersedes the archived pre-review layout verification.
''')
    (PAPER/'README.md').write_text('''# 完整论文：TVC 内容修订版

- `sn-article.pdf`：五个主章节、五张图、五张表和全部实际引用的参考文献。
- `supplementary-material.pdf`：Online Resource 1，包含全部种子、统计检验、分层、诊断和新增直接对照。
- `sn-article.tex`、`paper-references.bib`、`figures/`：可编辑源码和五张矢量图。
- `build.sh`：执行 `bash build.sh` 编译两份 PDF；中间文件写入 `.build/`。
- `reproducibility/`：固定协议、来源、汇总指标和逐题索引；完整回答、检查点及可移植审计另见 Online Resource 2。

保留原有 Springer 单栏格式。作者、单位、资助及利益冲突等资料按用户要求不代填。审稿问题与修改说明、实验复现包和投稿文件别名位于 `reports/tvc_revision_20261022/`，不混入论文正文。旧版论文生成器保留作历史记录；本版由 `scripts/paper_tvc_revise.py` 组装，使用 `scripts/paper_tvc_verify.py` 验证。
''')
    with (REV/'final_build.log').open('w') as log:subprocess.run(['bash',str(PAPER/'build.sh')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    subprocess.run(['python','scripts/paper_tvc_verify.py'],cwd=ROOT,check=True)
    verification=read(REV/'FINAL_VERIFICATION.json')
    submission=REV/'submission_files';submission.mkdir(exist_ok=True)
    shutil.copyfile(PAPER/'sn-article.pdf',submission/'manuscript.pdf')
    shutil.copyfile(PAPER/'supplementary-material.pdf',submission/'ESM_1.pdf')
    (submission/'supplementary-captions.txt').write_text('''Online Resource 1 (ESM_1.pdf). Additional seed-level scores, paired statistical comparisons, corruption and question strata, answer-change diagnostics, and matched-control results.

Online Resource 2 (ESM_2.zip). Saved predictions and references, fixed manifests and protocols, adapter checkpoints, execution source records, result summaries, and a portable CPU scoring/statistical audit.
''')
    (REV/'审稿问题与修改说明.md').write_text(review_report(primary,additional,verification))
    with zipfile.ZipFile(REV/'TVC-manuscript-source.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for p in sorted(PAPER.rglob('*')):
            if p.is_file() and '.build' not in p.parts:archive.write(p,str(p.relative_to(PAPER.parent)))
    with zipfile.ZipFile(REV/'ESM_2.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for p in sorted((REV/'reproducibility_bundle').rglob('*')):
            if p.is_file():archive.write(p,str(p.relative_to(REV/'reproducibility_bundle')))
    for name in ['TVC-manuscript-source.zip','ESM_2.zip']:
        with zipfile.ZipFile(REV/name) as archive:assert archive.testzip() is None
    record={'status':'content_revision_complete','scientific_limitations_retained':True,
        'author_metadata_left_to_user':True,'validation':verification,
        'artifacts':{name:{'bytes':(REV/name).stat().st_size,'sha256':digest(REV/name)} for name in ['TVC-manuscript-source.zip','ESM_2.zip']}}
    (REV/'COMPLETION.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({'status':record['status'],'artifacts':record['artifacts']},indent=2))


if __name__=='__main__':main()
