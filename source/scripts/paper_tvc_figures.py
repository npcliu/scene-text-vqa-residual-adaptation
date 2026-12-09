#!/usr/bin/env python3
"""Compact, consistently scaled vector plots from the unchanged verified results."""
import hashlib
import json
from pathlib import Path
import platform
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

ROOT=Path('/home/MAA')
REV=ROOT/'reports/tvc_revision_20261022'
FIG=ROOT/'sn-article-template/figures'
SOURCE=ROOT/'reports/independent_multibench_20261022/summary.json'


def main():
    summary=json.loads(SOURCE.read_text())
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'pdf.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False})
    outputs={}
    def save(fig,name):
        path=FIG/(name+'.pdf')
        fig.savefig(path,bbox_inches='tight',pad_inches=.05,facecolor='white',
            metadata={'Title':name,'Creator':'Matplotlib; values from verified saved predictions'})
        outputs[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        plt.close(fig)
    def point(ax,d,i):
        v=d['gain_pp'];lo,hi=d['image_group_95_interval_pp']
        ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',color='#26765A',capsize=2.5,markersize=4)
    def style(ax):
        ax.axvline(0,color='#737E87',ls='--',lw=.8)
        ax.grid(axis='x',alpha=.18)
        ax.invert_yaxis()
    methods=['frozen','instructir','ram','adair','moce_ir_s']
    labels=['Frozen backbone','InstructIR','RAM','AdaIR','MoCE-IR-S']
    fig,axes=plt.subplots(3,1,figsize=(5.15,4.05),sharex=True)
    for ax,task in zip(axes,['TextVQA','GQA','RBench']):
        for i,m in enumerate(methods):point(ax,summary['ours_vs_others'][task+'-noisy'][m],i)
        ax.set_yticks(range(5),labels)
        ax.set_title('R-Bench Dis' if task=='RBench' else task,loc='left',fontsize=9,pad=4)
        ax.set_xlim(-3.8,3.8)
        ax.set_xticks([-3,-1.5,0,1.5,3])
        style(ax)
    axes[-1].set_xlabel('Ours minus comparator (percentage points)')
    fig.tight_layout(h_pad=.75)
    save(fig,'experiments_recent_comparison')
    fig,axes=plt.subplots(1,2,figsize=(5.15,2.7),sharey=True)
    controls=['frozen','question_independent','pointwise_spatial','feature_only','no_anchor','token_anchor']
    labels=['Frozen backbone','Fixed question','No neighbors','No answer loss','No paired anchor','Tokenwise anchor']
    for ax,task in zip(axes,['TextVQA','GQA']):
        for i,m in enumerate(controls):point(ax,summary['ablations'][task+'-noisy'][m],i)
        ax.set_yticks(range(len(controls)),labels)
        ax.set_title(task,fontsize=9)
        ax.set_xlim(-1.7,2.9)
        ax.set_xticks([-1,0,1,2])
        ax.set_xlabel('Full minus control (pp)')
        ax.axvline(0,color='#737E87',ls='--',lw=.8)
        ax.grid(axis='x',alpha=.18)
    axes[0].invert_yaxis()
    axes[1].tick_params(axis='y',labelleft=False)
    fig.tight_layout(w_pad=1)
    save(fig,'experiments_design_ablation')
    fig,axes=plt.subplots(2,2,figsize=(5.15,3.75))
    for row,task in enumerate(['TextVQA','GQA']):
        for col,factor in enumerate(['name','severity']):
            ax=axes[row,col]
            items=[('gaussian_noise','Noise'),('gaussian_blur','Blur'),('jpeg','JPEG'),('brightness','Brightness')] if factor=='name' else [(str(i),f'Level {i}') for i in [1,2,3]]
            for i,(level,label) in enumerate(items):point(ax,summary['strata'][task+'-'+factor+'='+level]['gain'],i)
            ax.set_yticks(range(len(items)),[v[1] for v in items])
            ax.set_title(task+(' / corruption' if factor=='name' else ' / severity'),fontsize=9)
            ax.set_xlabel('Gain over reference (pp)')
            ax.set_xlim(-3.0,5.6)
            ax.set_xticks([-2,0,2,4])
            style(ax)
    fig.tight_layout(w_pad=.9,h_pad=1)
    save(fig,'experiments_cross_dataset_corruptions')
    (REV/'plot_environment.json').write_text(json.dumps({'python':platform.python_version(),
        'interpreter':sys.executable,'matplotlib':matplotlib.__version__,'numpy':np.__version__,
        'summary_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'figures':outputs,
        'scientific_values_changed':False,'consistent_axes_within_each_figure':True},indent=2))


if __name__=='__main__':main()
