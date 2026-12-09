#!/usr/bin/env python3
"""Export an implementation-faithful vector figure and equation notes."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from maa.research_runtime import ROOT, ResearchRun, atomic_json, digest_file, now


def main():
    run = ResearchRun()
    out = run.reports / 'v17_paper_supplement'
    fig, ax = plt.subplots(figsize=(15, 5.8))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 6)
    ax.axis('off')
    def box(x, y, w, h, label, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08', facecolor=color, edgecolor='#45536a'))
        ax.text(x+w/2, y+h/2, label, ha='center', va='center', fontsize=10)
    def arrow(a, b, label=None, color='#45536a', dashed=False):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=14,
            color=color, linestyle='--' if dashed else '-', linewidth=1.3))
        if label:
            ax.text((a[0]+b[0])/2, (a[1]+b[1])/2+.14, label, fontsize=9, ha='center', color=color)
    box(.2, 3.5, 1.5, 1.0, 'Current image\n(native anyres)', '#edf1f7')
    box(2.3, 3.5, 2.0, 1.0, 'CLIP + MAA\n(frozen)', '#edf1f7')
    box(5.0, 3.3, 3.4, 1.4, 'Local residual adapter\nLN + local/question projection\nDW 3×3 + MLP + masked skip\n466,752 parameters', '#d9eedf')
    box(9.1, 3.5, 2.0, 1.0, 'Visual projector\n+ native merge\n(frozen)', '#edf1f7')
    box(11.8, 3.5, 2.8, 1.0, 'Language model\n(frozen) → answer', '#edf1f7')
    for a, b, label in [((1.7,4),(2.3,4),None),((4.3,4),(5,4),'F'),((8.4,4),(9.1,4),'F + Δ'),((11.1,4),(11.8,4),None)]:
        arrow(a,b,label)
    box(5.2, 5.1, 3.0, .55, 'Question → frozen embedding mean', '#edf1f7')
    arrow((6.7,5.1),(6.7,4.7))
    box(.3, .5, 4.0, 1.7, 'Training only: paired clean image\nSame frozen CLIP + MAA + projector\nClean features used as reference\nNo clean image needed at inference', '#fff0d9')
    box(5.1, .5, 4.2, 1.7, 'Training objective\nAnswer CE + 0.1 coarse anchor\n+ 0.1 clean-input identity\nOnly local adapter is updated', '#fff0d9')
    arrow((4.3,1.35),(5.1,1.35),'reference',dashed=True)
    arrow((7.2,2.2),(7.2,3.3),'gradient',color='#2e7547',dashed=True)
    box(10.1, .5, 4.4, 1.7, 'Evaluation\nNo extra views or visual tokens\nAll three module training seeds\nSame-architecture loss controls\nFixed-length runtime + memory', '#edf1f7')
    ax.text(.2, 2.8, 'Inference path (solid arrows); training-only references and updates (dashed arrows)', fontsize=11)
    fig.tight_layout()
    for extension in ['pdf','svg','png']:
        fig.savefig(out / ('method_overview.'+extension), dpi=180, bbox_inches='tight')
    plt.close(fig)
    notes = r'''# 与实际实现一致的方法说明

方法源码为 `maa/spatial_evidence_repair.py`，当前候选固定 `use_cross_view=False`。此文档解释真实实现，不新增网络或训练。

## 推理

令 $F\in\mathbb{R}^{V\times576\times1024}$ 为固定CLIP+MAA选定层输出；$V$为原生anyres视图数。$q\in\mathbb{R}^{4096}$为原问题（不含选项或回答格式后缀）在冻结LLM词嵌入上的均值。$m$为原生有效patch掩码。

$$H=\mathrm{GELU}[(W_l+W_s)\mathrm{LN}(F)+b_l+b_s+W_q q].$$

$$\widetilde H=H+W_m\mathrm{GELU}[\mathrm{DWConv}_{3\times3}(H)]+b_m,$$

$$R_\theta(F,q,m)=F+m\odot[W_o\mathrm{GELU}(\widetilde H)+b_o].$$

隐藏宽度64；卷积在每个视图的24×24网格分别计算，既不跨视图，也不读取干净图或答案。输出投影零初始化，初始残差为零。实际实现保留local和global_support两个线性层；关闭跨视图后它们输入相同，可代数合并，不能宣称为互补的全局/局部证据。现有计时与参数量仍对应未经折叠的真实实现。

恢复原CLIP去CLS后带stride间隙的内存布局，再进入冻结视觉投影器与原anyres合并，避免fp16不同矩阵内存布局导致数值漂移。零残差对原生回答的逐token一致性已检查。空间mask只约束增量，不重新排序或删除token；视图数、token数及LLM参数均不变。

参数量：LayerNorm 2048；local线性65600；support线性65600；question投影262144；depthwise卷积640；mix线性4160；output线性66560；合计466752。此数只计新增模块，MAA的既有训练成本需另外报告。

## 训练

令干净及退化图的冻结特征分别为 $F_c,F_n$，原投影器为 $P$，修改后特征为 $\hat F_c=R_\theta(F_c,q,m_c)$、$\hat F_n=R_\theta(F_n,q,m_n)$。

$$d=\max\{\operatorname{mean}_{m_n}[P(F_n)-P(F_c)]^2,0.001\},$$

$$\mathcal L=\mathcal L_{\rm answer}+0.1\mathcal L_{\rm anchor}+0.1\mathcal L_{\rm identity}.$$

答案项为冻结LLM在修改后视觉特征条件下对固定答案tokens（含EOS）的平均交叉熵。用于训练的1024个问题，优先采用在干净输入上达到最高人工soft score且正常EOS结束的原生回答tokens；否则在最高人工soft score的候选表面答案中，按冻结干净输入的NLL选定。该答案选择只在训练集执行，所有控制复用相同固定tokens，评测不使用真值或干净图。

粗尺度锚定：对 $P(\hat F_n)$、$P(F_c)$各做2×2有效mask加权平均，计算各池化格点的通道平均平方差，再按池化有效支持比例加权平均，最后除以$d$。不要把它简写成无mask的普通全图MSE。

恒等约束：$\mathcal L_{\rm identity}=\operatorname{mean}_{m_c}[P(\hat F_c)-P(F_c)]^2/d$。同一对样本共用$d$；不从评测集估计阈值或噪声标签。教师是固定的同一MAA视觉编码器加投影器，不是裸CLIP，也不是额外大模型。

消融：no_anchor仅移除锚定，保留答案CE和0.1恒等项；full_anchor把2×2池化锚定换成有效token上的逐元素MSE/d，其他条件相同；feature_only移除答案CE，保留0.1粗尺度锚定和0.1恒等项。所有局部消融同结构，seed42配对；42/43/44多种子仅覆盖新增模块，不覆盖基础MAA重新训练。

## 论文措辞

可称“问题条件化局部残差适配”。不能称显式坏token检测、被证实的语义恢复、跨视图修复、首次特征去噪或无需额外训练成本。粗尺度项及答案项的独立优势以实际配对消融为准。新颖性需要与原MAA、latent denoising及adapter/任务蒸馏相关研究作具体比较，实验完成并不自动证明首次性。
'''
    (out/'METHODS_NOTES.md').write_text(notes)
    atomic_json(out/'methods_artifacts_status.json', {'utc':now(),'status':'completed',
        'sources':{p:digest_file(ROOT/p) for p in ['maa/spatial_evidence_repair.py','scripts/research_spatial_evidence_repair.py',
            'scripts/research_v15_train_controls.py','scripts/research_v16_train.py','scripts/research_v17_methods_artifacts.py']},
        'adds_experiments':False,'changes_frozen_models':False})


if __name__=='__main__':main()
