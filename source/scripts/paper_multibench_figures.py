#!/usr/bin/env python3
"""Draw only verified numeric results, independently of the GPU scoring environment."""
import hashlib
import json
from pathlib import Path
import platform
import sys

ROOT=Path(__file__).resolve().parents[1]
METHODS=['instructir','ram','adair','moce_ir_s']
LABELS={'frozen':'Frozen backbone','instructir':'InstructIR','ram':'RAM','adair':'AdaIR','moce_ir_s':'MoCE-IR-S',
        'ours':'Ours','ours_s42':'Ours, seed 42','ours_s43':'Ours, seed 43','ours_s44':'Ours, seed 44',
        'question_independent':'Question-independent','pointwise_spatial':'Pointwise spatial control',
        'feature_only':'Without answer loss','no_anchor':'Without paired anchor','token_anchor':'Tokenwise anchor'}

def draw(summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figdir=ROOT/'sn-article-template/figures'
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'pdf.fonttype':42,'svg.fonttype':'none',
        'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        for ext in ['pdf','svg','png']:fig.savefig(figdir/(name+'.'+ext),dpi=240,bbox_inches='tight',facecolor='white')
        plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(5.15,5.1))
    baselines=['frozen']+METHODS
    for ax,task in zip(axes,['TextVQA','GQA','RBench']):
        for i,m in enumerate(baselines):
            d=summary['ours_vs_others'][task+'-noisy'][m];v=d['gain_pp'];lo,hi=d['image_group_95_interval_pp']
            ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',color='#26765A',capsize=3)
        ax.axvline(0,color='#737E87',ls='--',lw=1);ax.set_yticks(range(5),[LABELS[m] for m in baselines])
        ax.invert_yaxis();ax.set_title('R-Bench' if task=='RBench' else task);ax.set_xlabel('Ours minus comparator (pp)');ax.grid(axis='x',alpha=.18)
    fig.tight_layout(h_pad=1.6);save(fig,'experiments_recent_comparison')
    fig,axes=plt.subplots(2,2,figsize=(5.15,4.5))
    for row,task in enumerate(['TextVQA','GQA']):
        for col,factor in enumerate(['name','severity']):
            ax=axes[row,col]
            items=[('gaussian_noise','Noise'),('gaussian_blur','Blur'),('jpeg','JPEG'),('brightness','Brightness')] if factor=='name' else [(str(i),f'Level {i}') for i in [1,2,3]]
            for i,(level,label) in enumerate(items):
                d=summary['strata'][task+'-'+factor+'='+level];g=d['gain'];v=g['gain_pp'];lo,hi=g['image_group_95_interval_pp']
                ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',color='#26765A',capsize=3)
            ax.axvline(0,color='#737E87',ls='--',lw=1)
            ax.set_yticks(range(len(items)),[t[1] for t in items]);ax.invert_yaxis()
            ax.set_title(task+(' / corruption' if factor=='name' else ' / severity'))
            ax.set_xlabel('Gain over backbone (pp)');ax.grid(axis='x',alpha=.18)
            ax.xaxis.set_major_locator(MaxNLocator(4))
    fig.tight_layout(w_pad=1.1,h_pad=1.8);save(fig,'experiments_cross_dataset_corruptions')
    fig,axes=plt.subplots(1,2,figsize=(5.15,3.1),sharey=True)
    methods=['frozen','question_independent','pointwise_spatial','feature_only','no_anchor','token_anchor']
    short=['Frozen backbone','Fixed question','No neighbors','No answer loss','No paired anchor','Tokenwise anchor']
    for ax,task in zip(axes,['TextVQA','GQA']):
        for i,m in enumerate(methods):
            d=summary['ablations'][task+'-noisy'][m];v=d['gain_pp'];lo,hi=d['image_group_95_interval_pp']
            ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',color='#26765A',capsize=3)
        ax.axvline(0,color='#737E87',ls='--',lw=1)
        ax.set_yticks(range(len(methods)),short)
        ax.set_title(task);ax.set_xlabel('Full minus control (pp)');ax.grid(axis='x',alpha=.18)
        ax.xaxis.set_major_locator(MaxNLocator(4))
    axes[0].invert_yaxis();axes[1].tick_params(axis='y',labelleft=False)
    fig.tight_layout(w_pad=1.3);save(fig,'experiments_design_ablation')

if __name__=='__main__':
    summary_path=Path(sys.argv[1])
    draw(json.loads(summary_path.read_text()))
    import matplotlib, numpy, PIL
    names=['experiments_recent_comparison','experiments_design_ablation','experiments_cross_dataset_corruptions']
    record={'python':platform.python_version(),'interpreter':sys.executable,
            'matplotlib':matplotlib.__version__,'numpy':numpy.__version__,'Pillow':PIL.__version__,
            'summary_sha256':hashlib.sha256(summary_path.read_bytes()).hexdigest(),
            'figures':{name+'.'+ext:hashlib.sha256((ROOT/'sn-article-template/figures'/(name+'.'+ext)).read_bytes()).hexdigest()
                       for name in names for ext in ['pdf','svg','png']}}
    (summary_path.parent/'plot_environment.json').write_text(json.dumps(record,indent=2))
