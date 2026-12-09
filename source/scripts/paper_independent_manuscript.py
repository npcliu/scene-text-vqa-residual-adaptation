#!/usr/bin/env python3
"""Write the independent, method-centred chapter from completed measurements."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT=Path('/home/MAA')
OUT=ROOT/'reports/independent_multibench_20261022'
PAPER=ROOT/'sn-article-template'
METHODS=['frozen','instructir','ram','adair','moce_ir_s','ours']
LABELS={'frozen':'Frozen backbone','instructir':'InstructIR','ram':'RAM','adair':'AdaIR','moce_ir_s':'MoCE-IR-S','ours':'Ours',
        'ours_s42':'Full method (seed 42)','question_independent':'Fixed question vector',
        'pointwise_spatial':'Without spatial neighbors','feature_only':'Without answer loss',
        'no_anchor':'Without paired anchor','token_anchor':'Tokenwise anchor'}


def score(s,task,role,model):return s['metrics'][task+'-'+role][model]['accuracy_percent']


def interval(d):
    lo,hi=d['image_group_95_interval_pp']
    return f"{d['gain_pp']:+.2f} pp (95\\% CI [{lo:+.2f}, {hi:+.2f}])"


def table(caption,label,header,rows,spec):
    return ('\\begin{table}[!t]\n\\caption{'+caption+'}\\label{'+label+'}\n'
            '\\centering\\small\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{@{}'+spec+'@{}}\n\\toprule\n'
            +' & '.join(header)+' \\\\\n\\midrule\n'
            +'\n'.join(' & '.join(row)+' \\\\' for row in rows)
            +'\n\\botrule\n\\end{tabular}\n\\end{table}\n')


def figure(name,caption,label,width='\\textwidth'):
    return ('\\begin{figure}[!t]\n\\centering\n\\includegraphics[width='+width+']{figures/'+name+'.pdf}\n'
            '\\caption{'+caption+'}\\label{'+label+'}\n\\end{figure}\n')


def comparison_text(s,task):
    ds=s['ours_vs_others'][task+'-noisy']
    wins=[m for m in METHODS[1:-1] if ds[m]['gain_pp']>1e-10]
    ties=[m for m in METHODS[1:-1] if abs(ds[m]['gain_pp'])<=1e-10]
    significant=[m for m in wins if ds[m]['holm_adjusted_p']<.05]
    ranges=[ds[m]['gain_pp'] for m in METHODS[1:-1]]
    sentence=(f"On {'R-Bench' if task=='RBench' else task}, our mean exceeds {'all four' if len(wins)==4 else str(len(wins))+' of the four'} restoration alternatives in point accuracy"
              + (f" and ties {len(ties)}" if ties else '')
              + f"; its differences range from {min(ranges):+.2f} to {max(ranges):+.2f} pp. ")
    if significant:
        sentence+='The comparisons with '+', '.join(LABELS[m] for m in significant)+' survive Holm correction across the 12 prespecified corrupted-task comparisons. '
    unfavorable=[m for m in METHODS[1:-1] if ds[m]['gain_pp']<0 and ds[m]['holm_adjusted_p']<.05]
    if unfavorable:
        sentence+='The comparisons with '+', '.join(LABELS[m] for m in unfavorable)+' favor the comparator after Holm correction. '
    return sentence


def render(s):
    assert s['status']=='completed'
    for model in METHODS[:-1]+['ours_s42','ours_s43','ours_s44','question_independent','pointwise_spatial','feature_only','no_anchor','token_anchor']:
        p=OUT/(model+'_status.json')
        assert json.loads(p.read_text())['stage']=='completed',p
    backup=OUT/'before_method_centred_revision'
    backup.mkdir(exist_ok=True)
    for name in ['sn-article.tex','experiments-section.tex','Experiments_中文稿与写作逻辑.md']:
        p=PAPER/name
        if p.exists() and not (backup/name).exists():shutil.copy2(p,backup/name)
    m=s['metrics'];d=s['ours_vs_others']
    chapter=r'''\section{Experiments}\label{sec:experiments}

We evaluate whether question-conditioned local residual adaptation improves answer quality under image degradation while retaining the native visual interface. The experiments compare the complete method with four recent image-restoration alternatives, isolate its conditioning and spatial designs through matched retraining, quantify complete inference costs, and examine transfer beyond the training dataset. All comparisons use generated answers under a common downstream protocol.

\subsection{Experimental Setup}\label{sec:exp_setup}

\textbf{Backbone and comparison methods.}
We use LLaVA-1.6-Mistral-7B with a CLIP ViT-L/14-336 visual encoder \cite{liu2023llava,liu2024llava15,radford2021clip}. The visual checkpoint, original projector, embedding table, native view construction, and language model are identical and frozen across all methods. The ``Frozen backbone'' reference disables the proposed residual module. It uses the same visual checkpoint as all other rows, rather than a different, unadapted checkpoint. Component origins, checkpoint hashes, and fixed source revisions are provided in the reproducibility manifest; previously trained components are not counted as new contributions.

Four publicly released alternatives are evaluated: InstructIR (ECCV 2024, 7D) \cite{conde2024instructir}, RAM (ECCV 2024, released PromptIR fine-tune) \cite{qin2024ram}, AdaIR (ICLR 2025, 5D) \cite{cui2025adair}, and MoCE-IR-S (CVPR 2025, AIO5) \cite{zamfir2025moceir}. These methods restore RGB inputs before the common VQA backbone, whereas ours adjusts encoded features at the encoder--projector interface. We select released configurations that fit the single-GPU budget and fix their weights before evaluation. This comparison tests restoration versus feature adaptation for downstream answering; it is not an exhaustive image-restoration leaderboard comparison. No external method is retrained on our answer supervision.

Training degradation coverage differs between the released configurations, particularly for JPEG compression. The main comparison covers all four synthetic corruptions. Supplementary results additionally report each type and the joint noise/brightness subset, providing a comparison within the models' shared restoration task families.

\textbf{Datasets and corruption protocol.}
Table~\ref{tab:exp_data} lists all training and primary evaluation conditions. The residual module is trained using 1,024 TextVQA training image groups, one question per group, and two corrupted versions per question. Evaluation uses constructed subsets of the official TextVQA validation split \cite{singh2019textvqa}, the GQA balanced validation split \cite{hudson2019gqa}, and the multiple-choice Dis and Ref subsets of R-Bench \cite{li2025rbench}. Scores refer to these stated subsets rather than full official leaderboard evaluations. TextVQA and GQA each provide two corrupted conditions and one clean condition per selected image. R-Bench Dis and Ref are distinct subsets and are not treated as paired clean/corrupted images.

'''
    chapter+=table('Training and primary evaluation coverage. Every comparison method is evaluated on the same 2,789 downstream conditions. Clean training images provide paired feature targets.',
                   'tab:exp_data',['Data','Image groups/questions','Corrupted/Dis','Clean/Ref'],[
                       ['TextVQA training','1,024 / 1,024','2,048','1,024'],
                       ['TextVQA evaluation','400 / 400','800','400'],
                       ['GQA evaluation','200 / 200','400','200'],
                       ['R-Bench multiple choice','989 questions','495','494']], 'llrr')
    chapter+=r'''
The synthetic corruptions are Gaussian noise, Gaussian blur, JPEG compression, and reduced brightness. Severity levels 1--3 use noise standard deviations $10/25/50$ on the 0--255 scale, blur radii $1/2/4$, JPEG qualities $50/20/5$, and brightness factors $0.8/0.5/0.25$, respectively. Each image receives two conditions from a fixed manifest, rather than every type--severity combination. Corruption seeds and resulting RGB hashes are recorded. Evaluation images are screened against our training and preceding research images using identifiers, exact RGB hashes, and confirmed perceptual near-duplicate checks. This does not establish absence of overlap with backbone pretraining data. The additional GQA images are downloaded from the official distribution, screened, and fixed before any model predictions. TextVQA and R-Bench were observed in preceding development; no newly compared method is tuned on them.

\textbf{Module training and controls.}
The proposed module has hidden width 64 and 466,752 parameters. A $3\times3$ depthwise convolution processes each native $24\times24$ patch grid independently; cross-view transfer is disabled. The output projection is initialized to zero. The VQA backbone uses FP16, and the residual module uses BF16 autocast before returning to the original FP16 projector interface. All other model parameters are frozen, while gradients through the original projector and language model train the residual module. We optimize
\begin{equation}
\mathcal L=\mathcal L_{\mathrm{ans}}+0.1\mathcal L_{\mathrm{anchor}}+0.1\mathcal L_{\mathrm{id}}.
\label{eq:e_total}
\end{equation}
Here, $\mathcal L_{\mathrm{ans}}$ is teacher-forced answer-token cross-entropy including EOS and excluding the prompt. Answer targets are selected once using training annotations and clean training inputs: retain an EOS-terminated frozen-model response if it attains maximal annotation agreement; otherwise select the lowest frozen-model negative-log-likelihood surface form among maximally agreed annotated answers. Every control uses the same fixed targets.

For projected feature width $d_\ell$, valid-patch mask $m$, and paired frozen clean/corrupted features $Z_c,Z_n$, define
\begin{equation}
D_m(A,B)=\frac{\sum_{v,i}m_{vi}\lVert a_{vi}-b_{vi}\rVert_2^2}{d_\ell\sum_{v,i}m_{vi}},\qquad
g=\max\{D_{m_n}(Z_n,Z_c),10^{-3}\}.
\label{eq:e_scale}
\end{equation}
The clean identity term is $D_{m_c}(\widehat Z_c,Z_c)/g$. The paired anchor compares adapted corrupted and frozen clean features after valid-support-weighted, nonoverlapping $2\times2$ averaging:
\begin{equation}
\mathcal L_{\mathrm{anchor}}=
\frac{\sum_{v,k}\rho_{vk}\lVert A_2(\widehat Z_n)_{vk}-A_2(Z_c)_{vk}\rVert_2^2}
{g\,d_\ell\,\max\{\sum_{v,k}\rho_{vk},1\}}.
\label{eq:e_anchor}
\end{equation}
Both pooled tensors use the corrupted branch's mask; $\rho$ is the valid fraction and empty windows contribute zero. The pooling output is $12\times12$. We use AdamW with learning rate $10^{-4}$, weight decay 0.01, effective batch size 8, 256 updates, 16 warmup updates followed by cosine decay, and gradient clipping at 1. Final weights are fixed without evaluation-set checkpoint selection. We report three module training seeds (42, 43, 44) on the same frozen backbone. Structural and loss ablations use seed 42, the same initialization where applicable, training order, targets, and update budget.

\textbf{Restoration deployment and answer scoring.}
Restorers use author-released weights in FP32 and evaluation mode, including RAM's original input/output normalization. Images retain their original dimensions: inputs are padded to a multiple of 16 and outputs cropped back; dimensions exceeding 512 pixels use fixed 512-pixel tiles with 64-pixel overlap and average blending. This shared memory-constrained deployment differs from each restoration paper's original benchmark protocol. InstructIR receives a fixed, type-specific instruction on synthetic corruptions, giving it extra corruption-type information; clean and R-Bench inputs use a fixed generic author-provided instruction. No restoration model receives answers or clean target images at inference. The released MoCE-IR routing noise is retained, with one seed derived from the input RGB hash and seed 42; there is no seed search.

TextVQA and GQA use identical short-answer prompts, greedy decoding, at most 32 new tokens, and no external OCR. We report the original ten-annotator TextVQA soft accuracy and GQA exact-match accuracy. GQA predictions are lowercased and stripped of surrounding whitespace; punctuation is retained, and no reference-aware parsing is used. R-Bench retains its supplied multiple-choice prompts, temperature 0.2, at most 1,024 new tokens, and identical per-question generation seeds. All methods use the same local option matcher; unresolved outputs count as incorrect. Thus published scores obtained with different judges are not mixed into our tables.

We report the mean and sample standard deviation of the three complete-method runs, not an inference ensemble. Paired gains use 5,000 image-group bootstrap resamples (seed 42), retaining all conditions of an image together. For the three-seed result, condition scores are averaged across the three fixed models before resampling; intervals describe image-sampling uncertainty conditional on these models. The 12 primary comparisons (four restorers on three corrupted/Dis tasks) additionally use 10,000 group sign permutations and Holm correction. Component and corruption-stratum intervals are descriptive. Experiments run on one NVIDIA GeForce RTX 4090 D.

\subsection{Comparison with Recent Methods}\label{sec:exp_results}

'''
    rows=[]
    for model in METHODS:
        cells=[LABELS[model]]
        for task in ['TextVQA','GQA','RBench']:
            for role in ['noisy','clean']:
                v=score(s,task,role,model)
                cell=f'{v:.2f}'
                best=max(score(s,task,role,c) for c in METHODS)
                if abs(v-best)<1e-8:cell='\\textbf{'+cell+'}'
                cells.append(cell)
        rows.append(cells)
    chapter+=table('Answer accuracy (\\%) under the common backbone. C/Clean denote corrupted/clean constructed validation subsets; Dis/Ref denote the separate R-Bench subsets. Ours reports the mean of three module seeds; individual seeds and sample standard deviations accompany the results. Other rows use fixed released weights. The highest point estimates in each column are bold.',
                   'tab:exp_main',['Method',r'\shortstack{TextVQA\\C}',r'\shortstack{TextVQA\\Clean}',r'\shortstack{GQA\\C}',r'\shortstack{GQA\\Clean}',r'\shortstack{R-Bench\\Dis}',r'\shortstack{R-Bench\\Ref}'],rows,'lrrrrrr')
    chapter+=(r'\textbf{Answer quality under corruption.} '
              +f"The complete method attains ${score(s,'TextVQA','noisy','ours'):.2f}\\pm{m['TextVQA-noisy']['ours']['sample_std_pp']:.2f}$\\% TextVQA soft accuracy and ${score(s,'GQA','noisy','ours'):.2f}\\pm{m['GQA-noisy']['ours']['sample_std_pp']:.2f}$\\% GQA exact-match accuracy on corrupted inputs (Table~\\ref{{tab:exp_main}}). "
              +comparison_text(s,'TextVQA')+comparison_text(s,'GQA')+'\n\n')
    chapter+=(f"Relative to the shared frozen reference, the paired gain is {interval(d['TextVQA-noisy']['frozen'])} on TextVQA and {interval(d['GQA-noisy']['frozen'])} on GQA. Figure~\\ref{{fig:exp_comparison}} shows all comparator differences and their uncertainty, so the claim depends on the measured opponent and dataset.\n\n")
    chapter+=figure('experiments_recent_comparison','Paired corrupted-input accuracy differences between the three-seed mean of our method and every comparator. Horizontal bars are image-group bootstrap 95\\% intervals. Intervals are not adjusted for multiple comparisons; the text uses Holm-adjusted tests for the 12 restoration comparisons.','fig:exp_comparison')
    chapter+=(r'\textbf{Clean inputs and multiple-choice transfer.} '
              +f"Clean-input changes relative to the common reference are {interval(d['TextVQA-clean']['frozen'])} on TextVQA and {interval(d['GQA-clean']['frozen'])} on GQA. "
              +'These paired measurements characterize preservation of answering performance; retaining the interface alone does not imply unchanged accuracy. '
              +comparison_text(s,'RBench')
              +f"On R-Bench, the gains over the common reference are {interval(d['RBench-noisy']['frozen'])} on Dis and {interval(d['RBench-clean']['frozen'])} on Ref. "
              +'Dis and Ref are reported separately, without interpreting their difference as a paired corruption penalty. The complete score and unresolved-answer records accompany the paper.\n\n')
    primary=[d[t+'-noisy'][name] for t in ['TextVQA','GQA','RBench'] for name in METHODS[1:-1]]
    if not any(v['holm_adjusted_p']<.05 for v in primary):
        chapter+='None of the 12 primary restoration comparisons reaches the Holm-adjusted 0.05 threshold. Their point differences are therefore interpreted together with the paired intervals rather than as established statistical superiority.\n\n'
    chapter+=r'''\subsection{Ablation of the Proposed Designs}\label{sec:exp_ablation}

The ablations directly test the three interface designs in Section~\ref{sec:method}; Table~\ref{tab:exp_ablation} and Figure~\ref{fig:exp_ablation} summarize their answering performance. A fixed-question control replaces the module's question vector by the mean of the 1,024 training-question embeddings during both training and inference, while the language model still receives the original question. A spatial control masks the eight off-center convolution coefficients throughout training and inference, retaining the center coefficient, bias, channel mixing, and parameter tensor dimensions. Both controls are retrained for the same 256 updates; they are not fixed-weight inference perturbations. Additional matched controls remove answer cross-entropy, remove the paired anchor, or replace pooled anchoring with tokenwise anchoring. The identity term is retained in these objective controls.

'''
    controls=['frozen','question_independent','pointwise_spatial','feature_only','no_anchor','token_anchor','ours_s42']
    rows=[[LABELS[c]]+[f'{score(s,t,r,c):.2f}' for t in ['TextVQA','GQA'] for r in ['noisy','clean']] for c in controls]
    chapter+=table('Matched ablations, accuracy (\\%). All trained rows use seed 42. Fixed question removes question specificity only from the proposed module; the original language-model question input is retained. Spatial-neighbor removal is enforced during retraining.',
                   'tab:exp_ablation',['Variant','Text C','Text Clean','GQA C','GQA Clean'],rows,'lrrrr')
    for c,title in [('question_independent','Question conditioning'),('pointwise_spatial','Local spatial interaction'),('feature_only','Answer-oriented learning')]:
        chapter+='\\textbf{'+title+'.} '
        chapter+=(f"The full seed-42 model differs from {LABELS[c].lower()} by {interval(s['ablations']['TextVQA-noisy'][c])} on TextVQA and {interval(s['ablations']['GQA-noisy'][c])} on GQA. ")
        lo1=s['ablations']['TextVQA-noisy'][c]['image_group_95_interval_pp'][0]
        lo2=s['ablations']['GQA-noisy'][c]['image_group_95_interval_pp'][0]
        if lo1>0 and lo2>0:
            chapter+='The positive paired intervals on both datasets support a contribution under the matched training budget. '
        elif c in ['question_independent','pointwise_spatial']:
            ct=s['answer_changes']['TextVQA-noisy'][c];cg=s['answer_changes']['GQA-noisy'][c]
            chapter+=f"Compared with the full model, this retrained control changes {ct['strings_changed']} of {ct['n']} corrupted TextVQA answers and {cg['strings_changed']} of {cg['n']} corrupted GQA answers. The resulting marginal accuracy contribution is small under the stated training budget. "
        elif s['ablations']['TextVQA-noisy'][c]['gain_pp']>0 and s['ablations']['GQA-noisy'][c]['gain_pp']<0:
            chapter+='Answer supervision improves the TextVQA point estimate while reducing the GQA point estimate, indicating a task-dependent adaptation effect. The paired intervals quantify uncertainty in these differences. '
        else:
            chapter+='The paired intervals quantify the evidence for this objective under the fixed training budget. '
        chapter+='\n\n'
    chapter+=(r'\textbf{Feature constraints and residual design.} '
              +f"Differences between pooled and tokenwise anchoring (full minus tokenwise) are {interval(s['ablations']['TextVQA-noisy']['token_anchor'])} on corrupted TextVQA and {interval(s['ablations']['GQA-noisy']['token_anchor'])} on corrupted GQA. "
              +f"Relative to removing the paired anchor, the full model changes corrupted accuracy by {s['ablations']['TextVQA-noisy']['no_anchor']['gain_pp']:+.2f}/{s['ablations']['GQA-noisy']['no_anchor']['gain_pp']:+.2f} pp and clean accuracy by {s['ablations']['TextVQA-clean']['no_anchor']['gain_pp']:+.2f}/{s['ablations']['GQA-clean']['no_anchor']['gain_pp']:+.2f} pp on TextVQA/GQA. This comparison characterizes a regularization tradeoff with the inference architecture held fixed. "
              +'The frozen reference measures the contribution of the complete trained residual pathway. Section~\\ref{sec:exp_efficiency} directly verifies the residual initialization and layout properties, complemented by clean-input answering measurements.\n\n')
    chapter+=figure('experiments_design_ablation','Paired corrupted-input accuracy differences between the full seed-42 method and each matched control on TextVQA and GQA. Positive values favor the full method. Bars are descriptive image-group bootstrap 95\\% intervals; complete absolute accuracies appear in Table~\\ref{tab:exp_ablation}.','fig:exp_ablation')
    chapter+=r'''\subsection{Efficiency and Representation Preservation}\label{sec:exp_efficiency}

\textbf{Complete inference cost.}
We time the complete image-to-answer pipeline, including restoration when present, native preprocessing, visual encoding, question conditioning, projection, and language-model decoding. Model loading and image-file reading are excluded. All systems use batch size 1 and exactly 16 generated tokens on the same six fixed clean TextVQA inputs (three with four native views and three with five), with three warmups and five timed repeats per input. We average the six per-input median latencies and report peak CUDA allocated memory. Restoration is recomputed inside the timed region; cached restored images are not used. InstructIR's fixed instruction embeddings are precomputed once, and its text encoder is included in the parameter count.

'''
    rows=[]
    for model in METHODS[:-1]+['ours_s42']:
        e=s['efficiency'][model]
        rows.append([LABELS[model] if model!='ours_s42' else 'Ours',f"{e['added_parameters']/1e6:.3f}",f"{e['total_parameters']/1e9:.4f}",f"{e['pipeline_ms']:.1f}",f"{e['peak_allocated_MiB']/1024:.2f}"])
    chapter+=table('Complete inference measurements on the same GPU and inputs. Added parameters count the restorer or proposed module; total parameters also include the identical frozen backbone. Allocated memory is reported in GiB, not reserved device memory.',
                   'tab:exp_efficiency',['Method','Added (M)','Total (B)','Latency (ms)','Peak (GiB)'],rows,'lrrrr')
    e=s['efficiency'];overhead=100*(e['ours_s42']['pipeline_ms']/e['frozen']['pipeline_ms']-1)
    chapter+=(f"The proposed module adds 0.467 million parameters, compared with {min(e[x]['added_parameters'] for x in METHODS[1:-1])/1e6:.2f}--{max(e[x]['added_parameters'] for x in METHODS[1:-1])/1e6:.2f} million for the released restorers. Its measured pipeline latency changes by {overhead:+.2f}\\% relative to the frozen reference. "
              +'The two recorded times are close in this hardware session, while the module still executes additional computation. The parameter figure describes the new module, not the entire model or all prior adaptation training. ')
    savings={name:100*(1-e['ours_s42']['pipeline_ms']/e[name]['pipeline_ms']) for name in METHODS[1:-1]}
    if all(value>0 for value in savings.values()):
        chapter+=f"Relative to the four restoration pipelines, the measured complete-pipeline latency is {min(savings.values()):.1f}--{max(savings.values()):.1f}\\% lower. This saving accompanies the accuracy comparisons in Table~\\ref{{tab:exp_main}}, locating the method's benefit in the joint answering-quality and deployment-cost tradeoff. "
    chapter+='Timing results apply to the stated image/view distribution and fixed decoding length; they do not establish throughput for every image resolution.\n\n'
    layout=[]
    for p in (OUT/'predictions/ours_s42').glob('*.json'):
        r=json.loads(p.read_text());layout.append(r['layout'])
    assert len(layout)==600 and all(x['invalid_positions_unchanged'] and x['feature_shape_preserved'] for x in layout)
    changes=sorted(x['relative_feature_change'] for x in layout)
    import statistics
    median=statistics.median(changes)
    chapter+=(r'\textbf{Preserving the native interface.} '
              +f"All {len(layout)} additional GQA inference records pass exact shape and invalid-position checks: adjusted features retain their view count, 576 patches per view, channel width, and patch correspondence, while masked positions equal the original features. "
              +f"The median valid-feature relative RMS update is {median:.4f}. "
              +'The zero-initialized output projection gives an identity feature mapping before training; the existing projector and native merge require no new visual tokens. These checks verify the structural properties of the residual interface, while the clean-input scores in Table~\\ref{tab:exp_main} quantify behavioral preservation.\n\n')
    chapter+=r'''\subsection{Cross-Dataset Generalization and Corruption Analysis}\label{sec:exp_analysis}

\textbf{Transfer without additional training.}
Only TextVQA training images and answers supervise the module. The final weights are applied unchanged to GQA and R-Bench. GQA is an additional image-disjoint evaluation fixed before the new predictions and tests transfer from text-oriented answering to general visual questions. R-Bench tests the same transformation with a different multiple-choice prompt and response format. Table~\ref{tab:exp_main} and Figure~\ref{fig:exp_comparison} report all three tasks, including any transfer regression; dataset diversity is not equated with uniform superiority.

'''
    ret=s['retention']
    chapter+=(f"For paired synthetic inputs, corrupted-to-clean accuracy retention is {ret['TextVQA']['ours']:.2f}\\% on TextVQA and {ret['GQA']['ours']:.2f}\\% on GQA, compared with {ret['TextVQA']['frozen']:.2f}\\% and {ret['GQA']['frozen']:.2f}\\% for the frozen reference. "
              +'Retention is reported with absolute clean and corrupted accuracy because a lower clean denominator can inflate this ratio. It is not computed between the unpaired R-Bench Dis and Ref subsets.\n\n')
    chapter+=r'''\textbf{All corruption types and severities.}
Figure~\ref{fig:exp_corruptions} reports every predefined corruption type and severity on both paired datasets. Each panel compares the same three fixed models with the frozen reference. Groups contain different images and unequal numbers of conditions, so the plots describe where measured gains occur rather than causal effects of increasing severity on an identical image set. The complete per-stratum sample counts, absolute accuracies, and paired intervals are provided with the results.

\textbf{Question-type diagnostics.}
Using GQA's official semantic and structural labels, we also report all observed question types with their sample counts in the supplement. For each type, the complete-method comparison includes all four restorers, while component differences compare the full seed-42 model with the matched question-independent and spatial controls. This descriptive analysis was specified before the additional GQA predictions and helps distinguish question-type-specific effects from an aggregate dataset difference. Small categories retain their original sample counts and nominal uncertainty intervals.

'''
    chapter+=figure('experiments_cross_dataset_corruptions','Complete corruption-type and severity analysis on TextVQA and GQA. Points show three-seed mean accuracy gains over the common frozen reference; bars are descriptive image-group bootstrap 95\\% intervals. All four types and all three severity levels are retained.','fig:exp_corruptions')
    chapter+=r'''An earlier independent TextVQA confirmation cohort (200 image groups, 400 corrupted and 200 clean conditions) gave a seed-42 corrupted gain of $+0.43$ pp (95\% interval $[-1.80,2.48]$) and a clean change of $-0.55$ pp; its full records are retained in the supplement. Together, the evaluations show a dataset-dependent effect: the clearest gain over the frozen reference occurs on TextVQA, where module training also takes place; mean corrupted GQA accuracy is retained, and multiple-choice transfer changes are small. The evidence is strongest for the complete compact residual pathway, while effects unique to question-specific conditioning and neighborhood mixing are small on these evaluation sets.
'''
    assert 'MAA' not in chapter
    (OUT/'generated_experiments_section.tex').write_text(chapter)
    main=PAPER/'sn-article.tex'
    previous=main.read_text(errors='surrogateescape')
    start=previous.index('\\section{Experiments}')
    boundary='\\clearpage\n\\section{Conclusion}'
    end=previous.index(boundary,start) if boundary in previous[start:] else previous.index('\\section{Conclusion}',start)
    main.write_text(previous[:start]+chapter+'\n'+previous[end:],errors='surrogateescape')
    chinese(s,chapter)
    supplement(s)
    # Keep one publication manuscript; the assembly step places training details
    # in Method and generates the complete numeric supplement without previews.
    from scripts.paper_finalize_manuscript import assemble
    assemble()
    with (OUT/'final_manuscript_compile.log').open('w') as log:
        subprocess.run(['bash','build.sh'],cwd=PAPER,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
    actual=main.read_text()
    a=actual.index('\\section{Experiments}');b=actual.index('\\section{Conclusion}',a)
    published=actual[a:b]
    (OUT/'manuscript_render.json').write_text(json.dumps({'status':'completed',
        'manuscript_sha256':hashlib.sha256(actual.encode()).hexdigest(),
        'chapter_sha256':hashlib.sha256(published.encode()).hexdigest(),
        'subsections':published.count('\\subsection{'),
        'tables':published.count('\\begin{table}'),'figures':published.count('\\begin{figure}'),
        'all_included_methods':METHODS,'source':'summary.json; original per-condition answers independently rescored',
        'training_objective_in_method':True,'single_complete_manuscript':True},indent=2))


def chinese(s,chapter):
    text='''# 第四部分：实验（中文稿）

本节围绕问题条件化局部残差适配本身组织论证，依次回答：与近期方法相比问答质量如何；问题条件和局部交互各有多少贡献；新增计算与表征改动有多大；在未参与训练的数据和不同退化上是否有效。所有数字来自统一评测的逐题输出，论文中的结论受配对区间和实际对比范围约束。

| 小节 | 要回答的问题 | 对应证据 |
| --- | --- | --- |
| 4.1 Experimental Setup | 如何保证可复现、可比较？ | 统一骨干、固定权重、数据清单、评分与统计协议 |
| 4.2 Comparison with Recent Methods | 完整方法是否提高回答质量？ | 四种近期方法、三个数据集、退化与干净成绩、配对区间 |
| 4.3 Ablation of the Proposed Designs | 哪些设计产生了可测量的作用？ | 固定问题、移除邻域的同预算重训及损失消融 |
| 4.4 Efficiency and Representation Preservation | 收益需要多大额外成本？ | 完整流水线延时、显存、参数和布局一致性检查 |
| 4.5 Cross-Dataset Generalization and Corruption Analysis | 效果适用于哪些数据与退化？ | 未重新训练的迁移、全部退化类型及强度分层 |

## 4.1 实验设置

所有系统共享同一个冻结的 LLaVA-1.6-Mistral-7B 问答骨干、CLIP ViT-L/14-336 视觉检查点、原始投影器与原生视图规则。Frozen backbone 行关闭本文残差模块，作为共有骨干参考。既有组件的来源和训练成本在复现清单中单独保留，不计作本文创新。

外部比较选用具有作者公开权重、符合单卡预算的四种近期方法：InstructIR（ECCV 2024，7D）、RAM（ECCV 2024，PromptIR 微调权重）、AdaIR（ICLR 2025，5D）和 MoCE-IR-S（CVPR 2025，AIO5）。它们先恢复图像，再进入同一问答骨干；本文方法直接在编码器与投影器之间调整视觉特征。比较针对恢复或特征适配对下游问答的影响，不代表完整图像恢复排行榜。对手没有使用本文问答监督重新训练，所有权重在预测前固定。不同发布配置的训练退化覆盖存在差异，尤其是 JPEG；补充材料同时报告逐退化结果与噪声、亮度共同任务子集。

模块仅使用 TextVQA 训练集 1,024 个图像组、每图一题、每题两个退化条件训练。主评测包含 TextVQA 验证集 400 图像组（800 退化、400 干净）、新下载并排重的 GQA balanced-val 200 图像组（400 退化、200 干净），以及 R-Bench 495 道 Dis 与 494 道 Ref 选择题。共 2,789 条条件，四个对手覆盖完全相同的清单。下文分数对应这些固定验证子集。R-Bench 两个子集不作逐图干净与退化配对。

退化包括高斯噪声、模糊、JPEG 压缩、亮度降低，每类三个强度：噪声标准差 10/25/50，模糊半径 1/2/4，JPEG quality 50/20/5，亮度倍数 0.8/0.5/0.25。每图使用清单固定的两个条件，保留随机种子与 RGB 哈希。评测图像与训练、前期研究图像进行标识、精确像素和确认近重复排查；该过程不能排除模型预训练中的重合。

模块隐藏宽度 64，参数 466,752，采用每视图独立的 3×3 深度卷积、零初始化输出层，不启用跨视图传递。训练目标为答案交叉熵加 0.1 倍局部平均锚定与 0.1 倍干净恒等约束；2×2 池化得到 12×12 网格。答案目标仅由训练标注和干净训练输入确定并固定。AdamW 学习率 1e-4、权重衰减 0.01、有效批量 8，共 256 次更新；预热 16 次后余弦衰减，梯度裁剪 1。完整方法报告模块训练种子 42/43/44，底层骨干相同；消融均为种子 42 的同预算训练。

共有问答骨干使用 FP16，新增模块使用 BF16 autocast，随后回到原始 FP16 投影接口。恢复模型使用作者归一化、FP32 及 eval 模式，保留原始图像大小，超出 512 像素采用 512 窗口、64 像素重叠平均融合。这是明确的单卡部署策略。InstructIR 在合成数据上获得固定的已知退化类型指令；干净与 R-Bench 使用固定通用指令。MoCE-IR 的发布版随机路由保留，单次随机种子按输入 RGB 哈希固定，不作种子择优。任何恢复推理都不读取答案或干净目标图。

TextVQA 使用十标注者 soft accuracy，GQA 使用 exact match，二者贪心解码最多 32 个 token，不额外输入 OCR。R-Bench 使用相同选择题提示、逐题固定生成种子、temperature 0.2、最多 1,024 token，采用统一本地选项匹配，无法解析计错。统计报告 5,000 次图像组配对 bootstrap 区间；四对手乘三个退化任务的 12 项主要比较再作 10,000 次组级符号置换和 Holm 校正。三个模块种子报告均值与样本标准差，逐条件平均只用于统计，不是推理集成。

## 4.2 与近期方法比较

下表分数均为百分比，本文方法是三个固定训练模型的平均。

| 方法 | TextVQA 退化 | TextVQA 干净 | GQA 退化 | GQA 干净 | R-Bench Dis | R-Bench Ref |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
'''
    for model in METHODS:
        cells=[]
        for task in ['TextVQA','GQA','RBench']:
            for role in ['noisy','clean']:
                v=score(s,task,role,model);cell=f'{v:.2f}'
                if model=='ours':cell+=f"±{s['metrics'][task+'-'+role]['ours']['sample_std_pp']:.2f}"
                cells.append(cell)
        text+='| '+LABELS[model]+' | '+' | '.join(cells)+' |\n'
    text+='\n'
    for task in ['TextVQA','GQA','RBench']:
        comparisons=s['ours_vs_others'][task+'-noisy'];wins=sum(comparisons[x]['gain_pp']>1e-10 for x in METHODS[1:-1])
        display='R-Bench Dis 子集' if task=='RBench' else task+' 退化输入'
        text+=f'{display}上，本文方法点估计高于四个恢复对手中的 {wins} 个。'
        text+='与共有骨干的差值为 '+interval(comparisons['frozen']).replace('\\%','%')+'。'
        sig=[LABELS[x] for x in METHODS[1:-1] if comparisons[x]['gain_pp']>0 and comparisons[x]['holm_adjusted_p']<.05]
        adverse=[LABELS[x] for x in METHODS[1:-1] if comparisons[x]['gain_pp']<0 and comparisons[x]['holm_adjusted_p']<.05]
        if sig:text+='通过 12 项 Holm 校正的正向比较：'+ '、'.join(sig)+'。'
        if adverse:text+='校正后支持对手成绩更高的比较：'+ '、'.join(adverse)+'。'
        # Report a null family once below, rather than repeating it for every dataset.
        text+='\n\n'
    primary=[s['ours_vs_others'][t+'-noisy'][m] for t in ['TextVQA','GQA','RBench'] for m in METHODS[1:-1]]
    if not any(v['holm_adjusted_p']<.05 for v in primary):text+='12 项主要恢复方法比较均未达到 Holm 校正后的 0.05 显著性阈值，因此点估计优势尚不足以确立统计显著的全面优越性。\n\n'
    for task in ['TextVQA','GQA']:
        text+=f"在干净 {task} 上，相对共有骨干的变化为 {interval(s['ours_vs_others'][task+'-clean']['frozen'])}。\n\n".replace('\\%','%')
    text+='R-Bench 的 Dis 与 Ref 为不同题目集合，分别评价两者表现，不将它们的差值解释为逐图退化损失。各对手的完整配对差值见下图。\n\n![三个数据集上的配对性能比较](figures/experiments_recent_comparison.png)\n\n## 4.3 关键设计消融\n\n'
    text+='固定问题控制在训练和推理时均使用 1,024 个训练问题嵌入的均值，但 LLM 仍接收真实问题；空间控制在训练与推理时关闭八个非中心卷积系数，保留中心、偏置、通道混合与张量尺寸。两项均重新训练 256 次更新。其他控制移除答案交叉熵、移除成对锚定或使用逐 token 锚定，均保留干净恒等项。\n\n| 变体（种子 42） | Text 退化 | Text 干净 | GQA 退化 | GQA 干净 |\n| --- | ---: | ---: | ---: | ---: |\n'
    for model in ['frozen','question_independent','pointwise_spatial','feature_only','no_anchor','token_anchor','ours_s42']:
        text+='| '+LABELS[model]+' | '+' | '.join(f'{score(s,t,r,model):.2f}' for t in ['TextVQA','GQA'] for r in ['noisy','clean'])+' |\n'
    text+='\n'
    for c in ['question_independent','pointwise_spatial','feature_only','no_anchor','token_anchor']:
        text+=f"完整方法相对 {LABELS[c]}：TextVQA {interval(s['ablations']['TextVQA-noisy'][c])}；GQA {interval(s['ablations']['GQA-noisy'][c])}。\n\n".replace('\\%','%')
    text+='这组同预算重训表明，当前设置下，问题特定输入与邻域交互带来的额外准确率变化很小，完整模块的总体收益与单个分支的贡献需要分别解读。答案监督在 TextVQA 与 GQA 上的作用方向也有差异，说明其适配效果依赖任务。共有骨干参考量化整个训练残差路径的作用；布局保持和零初始化则由结构检查直接验证。\n\n![完整方法相对各控制组的配对差值](figures/experiments_design_ablation.png)\n\n## 4.4 效率与表征保持\n\n'
    text+='完整流水线包含恢复、原生预处理、视觉编码、问题条件计算、投影和解码，排除文件读取与模型加载。相同六个输入、batch 1、固定生成 16 token，每输入预热三次、记录五次，汇总各输入中位数。计时中重新运行恢复，不复用缓存；InstructIR 固定指令嵌入预计算一次，文本编码器计入参数。\n\n| 方法 | 新增参数 M | 总参数 B | 完整延时 ms | 峰值 allocated GiB |\n| --- | ---: | ---: | ---: | ---: |\n'
    for model in METHODS[:-1]+['ours_s42']:
        e=s['efficiency'][model]
        text+=f"| {LABELS[model]} | {e['added_parameters']/1e6:.3f} | {e['total_parameters']/1e9:.4f} | {e['pipeline_ms']:.1f} | {e['peak_allocated_MiB']/1024:.2f} |\n"
    e=s['efficiency'];savings=[100*(1-e['ours_s42']['pipeline_ms']/e[m]['pipeline_ms']) for m in METHODS[1:-1]]
    if all(v>0 for v in savings):text+=f"\n在相同计时条件下，本文完整流水线延时比四种恢复流水线低 {min(savings):.1f}%—{max(savings):.1f}%。结合主比较表，这一结果体现了问答性能与部署成本之间的实际取舍。\n"
    text+='\n466,752 是新增模块的参数，不是整个模型或全部历史训练成本。新增 GQA 的 600 条完整方法记录均检查了特征形状与无效位置完全保持。零初始化对应恒等映射；布局保持是结构性质，干净问答分数才是行为保持证据。\n\n## 4.5 跨数据集与退化分析\n\n'
    text+='模块只在 TextVQA 训练，固定最终权重直接用于新 GQA 与 R-Bench，没有目标数据集微调。全部四种退化与三个强度均纳入分析，各组样本数与区间见补充材料。每图只有清单规定的两个退化条件，各强度样本并非完全相同，不能将组间差异当作同一图像严重度的因果效应。\n\n'
    for task in ['TextVQA','GQA']:
        text+=f"{task} 的退化/干净保持率：本文 {s['retention'][task]['ours']:.2f}%，共有骨干 {s['retention'][task]['frozen']:.2f}%。保持率也受到干净输入准确率这一分母的影响，因此同时报告绝对准确率。\n\n"
    text+='![全部退化类型与强度的分层结果](figures/experiments_cross_dataset_corruptions.png)\n\n补充材料还保留 GQA 官方语义与结构问题类型的全部分组，给出样本数、所有比较方法及组件控制的结果。小样本类别使用描述性区间，不另增主要显著性检验。\n\n'
    text+='前期独立 TextVQA 200 图像组的结果一并保留：种子 42 退化提升 0.43 pp，95% 区间 [-1.80, 2.48]，干净变化 -0.55 pp。综合各组实验，完整紧凑残差路径的收益主要体现在 TextVQA；迁移到 GQA 后，平均退化准确率与共有骨干持平，R-Bench 上的变化较小。当前证据支持任务相关的完整模块适配效果，对问题特定条件与空间邻域的独立贡献仍缺少稳定的准确率证据。\n\n'
    text+='配套英文正文、三张矢量图、逐题核验表、全部区间、显著性检验、数据与权重来源分别见同目录预览 PDF 和 reports/independent_multibench_20261022。\n'
    (OUT/'Experiments_中文稿与写作逻辑.md').write_text(text)


def supplement(s):
    text='# 完整实验补充材料\n\n本文件保留全部种子、检验与分层结果。组件来源见 component_provenance.json；下载权重及代码版本见 asset_manifest.json。\n\n'
    text+='## 三个完整模型种子\n\n| 数据/条件 | seed42 | seed43 | seed44 | 均值 | 样本标准差 pp |\n| --- | ---: | ---: | ---: | ---: | ---: |\n'
    for key,m in s['metrics'].items():
        text+='| '+key+' | '+' | '.join(f"{m[x]['accuracy_percent']:.4f}" for x in ['ours_s42','ours_s43','ours_s44','ours'])+f" | {m['ours']['sample_std_pp']:.4f} |\n"
    text+='\n## 所有主要比较\n\n| 数据 | 对手 | 差值 pp | 95% 区间 pp | 配对置换 p | Holm p |\n| --- | --- | ---: | --- | ---: | ---: |\n'
    for key in ['TextVQA-noisy','GQA-noisy','RBench-noisy']:
        for name,d in s['ours_vs_others'][key].items():
            if name=='frozen':continue
            lo,hi=d['image_group_95_interval_pp']
            text+=f"| {key} | {LABELS[name]} | {d['gain_pp']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {d['paired_group_permutation_p']:.6f} | {d['holm_adjusted_p']:.6f} |\n"
    text+='\n## 全部退化分层\n\n| 分层 | 条件数 | 本文 % | 骨干 % | 差值 pp | 95% 区间 pp |\n| --- | ---: | ---: | ---: | ---: | --- |\n'
    for key,v in s['strata'].items():
        lo,hi=v['gain']['image_group_95_interval_pp']
        text+=f"| {key} | {v['n']} | {v['ours_accuracy']:.4f} | {v['frozen_accuracy']:.4f} | {v['gain']['gain_pp']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |\n"
    text+='\n## 各分层的全部外部方法\n\n| 分层 | n | 骨干 | InstructIR | RAM | AdaIR | MoCE-IR-S | Ours |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n'
    for key,v in s['strata'].items():
        text+=f"| {key} | {v['n']} | "+' | '.join(f"{v['all_comparison_accuracy'][m]:.4f}" for m in METHODS)+' |\n'
    text+='\n## 噪声与亮度子集（补充描述性分析）\n\n该分析在新增下游预测前登记于 ANALYSIS_ADDENDUM.md，检查结论是否仅来自不同恢复器训练覆盖差异较大的 JPEG 或模糊条件。它不改变 12 项主要比较及其校正。\n\n| 数据 | n | 骨干 | InstructIR | RAM | AdaIR | MoCE-IR-S | Ours |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n'
    for key,v in s['shared_noise_brightness'].items():
        text+=f"| {key} | {v['n']} | "+' | '.join(f"{v['accuracy'][m]:.4f}" for m in METHODS)+' |\n'
    text+='\n## GQA 官方问题类型（补充描述性分析）\n\n语义与结构类型来自固定官方清单，所有出现的类型均保留。类型比较属于描述性分析，不添加主要检验；组件差值使用相同种子 42。\n\n| 类型 | 图像组 | 条件数 | 骨干 | InstructIR | RAM | AdaIR | MoCE-IR-S | Ours 均值 | 全方法−固定问题 pp | 全方法−无邻域 pp |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n'
    for key,v in s['question_types'].items():
        text+=f"| {key} | {v['image_groups']} | {v['n']} | "+' | '.join(f"{v['accuracy'][m]:.4f}" for m in METHODS)+f" | {v['full_seed42_vs_controls']['question_independent']['gain_pp']:+.4f} | {v['full_seed42_vs_controls']['pointwise_spatial']['gain_pp']:+.4f} |\n"
    text+='\n## R-Bench 无法解析回答\n\n| 条件/方法 | 无法解析 | 总数 | 比例 % |\n| --- | ---: | ---: | ---: |\n'
    for key,v in s['unresolved_RBench'].items():text+=f"| {key} | {v['count']} | {v['n']} | {v['percent']:.4f} |\n"
    text+='\n## 消融对应的逐题回答变化\n\n下表均以完整方法种子 42 为参考；较高、较低表示完整方法的逐题评分相对控制组的方向。字符或 token 改变不等同于正确性改变。\n\n| 数据/条件 | 控制 | n | 回答字符串改变 | token 序列改变 | 完整方法较高 | 较低 | 同分 |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n'
    for key,controls in s['answer_changes'].items():
        for model,v in controls.items():
            text+=f"| {key} | {LABELS[model]} | {v['n']} | {v['strings_changed']} | {v['token_sequences_changed']} | {v['full_higher_score']} | {v['full_lower_score']} | {v['equal_score']} |\n"
    text+='\n## 复现\n\n在 /home/MAA 下加载 scripts/research_env.sh 并设置 TMPDIR=/tmp，使用激活后的 python 运行 scripts/paper_multibench_summarize.py 可从已有逐题输出重新核验评分、绘图和编译正文。scripts/paper_multibench_queue.py 负责全量新预测；scripts/paper_design_ablation.py 负责真实重训，已完成结果按固定协议续用。不得把未完成的预测或旧版指标填入新表。\n'
    (OUT/'SUPPLEMENT.md').write_text(text)


if __name__=='__main__':render(json.loads((OUT/'summary.json').read_text()))
