#!/usr/bin/env python3
"""Assemble the TVC content revision from its archived, immutable starting draft."""
import json
from pathlib import Path
import re
import zipfile

ROOT=Path('/home/MAA')
REV=ROOT/'reports/tvc_revision_20261022'
PAPER=ROOT/'sn-article-template'
TITLE='Compact Residual Feature Adaptation for Visual Question Answering under Image Corruptions'


def replace(s, old, new):
    assert s.count(old)==1, (old[:120],s.count(old))
    return s.replace(old,new)


def vector_notation(text):
    """Bold explicit feature vectors/matrices in math, retaining scalar indices."""
    pattern=re.compile(r'(?<![A-Za-z\\_])([FZUHCWABfhcqabm])(?![A-Za-z])')
    def part(match):
        pieces=re.split(r'(\\label\{[^}]*\})',match.group(0))
        result=[]
        for piece in pieces:
            if piece.startswith(r'\label{'):
                result.append(piece)
                continue
            def symbol(m):
                letter=m.group(1)
                rest=piece[m.end():]
                if letter=='A' and rest.startswith('_2'):return letter
                if letter=='m' and rest.startswith('_{vi}'):return letter
                if letter=='h' and rest.startswith('_g'):return letter
                return r'{\mathbf{'+letter+'}}'
            result.append(pattern.sub(symbol,piece))
        return ''.join(result)
    return re.sub(r'\$(?:[^$]|\\\$)*?\$|\\begin\{equation\}.*?\\end\{equation\}',part,text,flags=re.S)


def revise():
    with zipfile.ZipFile(REV/'before_review.zip') as z:
        original=z.read('sn-article-template/sn-article.tex').decode()
        supplement=z.read('sn-article-template/supplementary-material.tex').decode()
        bib=z.read('sn-article-template/paper-references.bib').decode()
    text=original
    text=re.sub(r'\\title\[.*?\]\{[^\n]+\}',r'\\title[Compact Residual Feature Adaptation for VQA]{'+TITLE+'}',text,count=1)
    abstract=r'''Image corruptions can obscure the evidence needed for visual question answering. We study compact residual feature adaptation at the interface between a frozen visual encoder and its original multimodal projector. The module combines question embeddings with spatial interactions within each native patch grid and predicts masked additive updates. Zero initialization preserves the original mapping before training, and the module retains the existing image views and visual token count. Learning uses answer supervision, paired clean-feature anchoring, and clean-input identity regularization, with 466,752 new trainable parameters. We evaluate four released image-restoration alternatives and matched feature controls on fixed TextVQA, GQA, and R-Bench subsets using a shared corruption-adapted backbone. On corrupted TextVQA, the three-seed mean is 61.39\% soft accuracy, 1.51 percentage points above the shared frozen reference, with 66.23\% clean accuracy. Under a fixed deployment protocol, complete inference latency is 15.9--56.9\% lower than for the restoration pipelines. Mean corrupted GQA accuracy is unchanged from the reference, and R-Bench changes are small. Matched ablations show limited marginal benefits from question specificity and spatial neighbors. These results characterize the accuracy--cost tradeoff and transfer limits of small task-supervised feature updates.'''
    text=re.sub(r'\\abstract\{.*?\}\n\\keywords',lambda m:r'\abstract{'+abstract+'}\n\\keywords'.replace('\\n','\n'),text,count=1,flags=re.S)
    # Keep the original method, equations, and measurements; replace repetitive front matter.
    a=text.index(r'\section{Introduction}')
    b=text.index(r'\section{Method}')
    front=(REV/'polished_front_sections.tex').read_text()
    front=front.replace('The contribution is this interface-level design and its controlled evaluation; its constituent residual, conditioning, and bottleneck operations are established mechanisms.',
        'The study evaluates this combination under a fixed visual-processing budget.')
    front=front.replace('These works establish efficient adaptation and multimodal interfacing; neither compactness nor freezing the backbone is itself a new principle.',
        'These works provide the established foundations for compact adaptation and frozen multimodal interfacing.')
    text=text[:a]+front+text[b:]
    text=replace(text,
        'We present question-conditioned local residual adaptation for VQA under image corruptions. The method addresses three connected requirements: making visual adjustment depend on the requested information, incorporating neighboring spatial context, and retaining the original visual interface. These requirements are implemented through question-conditioned projection, local hidden-feature mixing, and a layout-preserving residual update.',
        'We adapt encoded visual features using a question-conditioned local residual module. The design combines question information and neighboring patch context before the original projector, while retaining the model\'s native visual interface. Figure~\\ref{fig:system_overview} summarizes the inference pathway; Section~\\ref{sec:method_training} specifies its training objective.')
    # Disclose the implemented redundant projections, rather than silently simplifying the parameter count.
    marker='This representation uses the original question content. The language model continues to receive the full question through its standard text pathway.'
    text=replace(text,marker,'The embedding is computed from the question tokens without answer tokens or a clean reference. The language model independently receives the full question through its standard text pathway.')
    marker="The hidden width $r$ defines the module's compact feature space."
    text=replace(text,marker,marker+' The implementation sums two biased $d_v\\!\\to r$ projections of the same normalized patch feature. Their effective weights and biases are $W_v=W_a+W_b$ and $b_v=b_a+b_b$ in Eq.~\\ref{eq:m_conditioning}; both physical projections are included in the parameter count.')
    text=replace(text,'It restricts updates to retained patch positions.','It gates only the output increment at retained patch positions; it is not applied inside the convolution.')
    text=replace(text,'The residual form retains a direct path through the original representation. A zero increment gives',
        'We initialize $W_o$ and $b_o$ to zero, giving an exact identity feature mapping before optimization. A zero increment gives')
    # Remove redundant explanations without changing mathematical definitions.
    text=replace(text,'This sequence separates spatial aggregation from channel interaction. The convolution supplies neighborhood information, and the subsequent projection mixes the resulting channel responses. The inner skip carries the question-conditioned feature $h_{vi}$ alongside this contextual contribution.\n\n','')
    text=replace(text,'The complete execution consists of native image encoding, question embedding, local residual adjustment, original projection and merging, and answer decoding. It uses the current image and question and preserves the existing image views and visual token count.\n\n','')
    text=replace(text,
        'We evaluate whether question-conditioned local residual adaptation improves answer quality under image degradation while retaining the native visual interface. The experiments compare the complete method with four recent image-restoration alternatives, isolate its conditioning and spatial designs through matched retraining, quantify complete inference costs, and examine transfer beyond the training dataset. All comparisons use generated answers under a common downstream protocol; additional statistics appear in the Supplementary Material.',
        'We evaluate answer accuracy under corruption, clean-input behavior, complete inference cost, component contributions, and cross-dataset transfer. Deployment comparisons use four released restorers; matched retraining tests the proposed architectural choices. Every score is computed from generated answers on an explicitly specified subset. Online Resource~1 reports seed-level results, paired uncertainty, complete strata, and supplementary controls.')
    text=replace(text,
        'We use LLaVA-1.6-Mistral-7B with a CLIP ViT-L/14-336 visual encoder \\cite{liu2023llava,liu2024llava15,radford2021clip}. The visual checkpoint, original projector, embedding table, native view construction, and language model are identical and frozen across all methods. The ``Frozen backbone\'\' reference disables the proposed residual module. It uses the same visual checkpoint as all other rows, rather than a different, unadapted checkpoint. The Supplementary Material and reproducibility records document the shared checkpoint, component origins, and fixed source revisions.',
        'We use LLaVA-1.6-Mistral-7B with a CLIP ViT-L/14-336 visual encoder \\cite{liu2024llavanext,radford2021clip}. The primary pipelines share a fixed corruption-adapted visual checkpoint, whose existing 25,312,008 adapter parameters were previously trained on 71,849 image pairs for 2,246 updates \\cite{li2026maa}. This prior adaptation is inherited by every primary method and is excluded from the new module\'s parameter count. The visual checkpoint, original projector, embedding table, native views, and language model remain identical and frozen across these comparisons. The ``Frozen backbone\'\' reference disables only our residual module. Thus the primary comparison measures incremental adaptation of this shared checkpoint. Component origins, hashes, and prior training are documented in Online Resource~1 and the reproducibility archive.')
    text=replace(text,
        'No external method is retrained on our answer supervision.',
        'The released restorers are not retrained on our answer supervision, so this deployment comparison combines differences in training objective, training data, and processing location. It cannot isolate architectural superiority. A separate parameter-matched bottleneck control uses our answer targets, losses, and training budget, as described in Section~\\ref{sec:exp_ablation}.')
    text=replace(text,
        'TextVQA and R-Bench were observed in preceding development; no newly compared method is tuned on them.',
        'TextVQA and R-Bench were observed in preceding development; no newly compared method is tuned on them. Their comparisons remain exploratory, including nominal intervals that exclude zero. The newly fixed GQA cohort probes transfer beyond those previously observed images.')
    text=replace(text,'The proposed module has hidden width 64 and 466,752 parameters.','The encoder and language-embedding widths are 1,024 and 4,096. The proposed module has hidden width 64 and 466,752 parameters.')
    text=text.replace('effective batch size 8, 256 updates','effective batch size 8 (microbatch 1 with eight-step accumulation), 256 updates')
    text=replace(text,
        'We report the original ten-annotator TextVQA soft accuracy and GQA exact-match accuracy.',
        'We report ten-annotator TextVQA soft accuracy, averaging $\\min(n/3,1)$ over the ten leave-one-annotator-out sets, where $n$ is the number of matching remaining answers after the official normalization. GQA uses exact-match accuracy.')
    text=replace(text,
        'All methods use the same local option matcher; unresolved outputs count as incorrect.',
        'R-Bench accuracy is the fraction of correctly matched option letters. All methods use the same local option matcher, consisting of option-letter matching followed by case-insensitive option-text substring matching; unresolved outputs count as incorrect.')
    text=replace(text,'Component and corruption-stratum intervals are descriptive.','Comparisons with the shared frozen reference, component controls, and corruption strata are descriptive.')
    text=replace(text,
        'Experiments run on one NVIDIA GeForce RTX 4090 D.',
        'Experiments run on one NVIDIA GeForce RTX 4090 D (24 GB) with PyTorch 2.9.1, Transformers 4.46.3, and a CUDA 12.8 PyTorch build. Exact library versions and source revisions accompany the archive.')
    text=replace(text,
        'The two recorded times are close in this hardware session, while the module still executes additional computation.',
        'This small negative difference is treated as timing variability, not evidence that adding the module accelerates the frozen model.')
    text=replace(text,
        'Timing results apply to the stated image/view distribution and fixed decoding length; they do not establish throughput for every image resolution.',
        'The comparison uses FP32 released restorers, an FP16 backbone, and BF16 module autocast, together with fixed tiling for large restoration inputs. These are deployment-specific measurements; their latency differences do not isolate an algorithmic advantage at matched precision. Six inputs and one GPU session also limit conclusions about runtime variability and other resolutions.')
    text=replace(text,
        'The ablations directly test the three interface designs in Section~\\ref{sec:method};',
        'The ablations examine which aspects of the complete module affect generated answers;')
    text=replace(text,
        'The frozen reference measures the contribution of the complete trained residual pathway.',
        'The frozen reference measures the net effect of the complete trained residual pathway. Clean-input scores and initialization checks do not isolate the causal contribution of the identity loss or zero initialization, neither of which is independently ablated here.')
    text=replace(text,
        'Each panel compares the same three fixed models with the frozen reference.',
        'Each panel compares the mean condition score of the same three trained modules with the frozen reference.')
    # Restore the intended narrative: setup, effectiveness, efficiency, attribution, transfer.
    begin=text.index(r'\FloatBarrier'+'\n'+r'\subsection{Ablation')
    middle=text.index(r'\FloatBarrier'+'\n'+r'\subsection{Efficiency',begin)
    end=text.index(r'\FloatBarrier'+'\n'+r'\subsection{Cross-Dataset',middle)
    text=text[:begin]+text[middle:end]+text[begin:middle]+text[end:]
    text=text.replace('Supplementary Material','Online Resource~1')
    text=text.replace('The full seed-42 model differs from fixed question vector by',
        'The full seed-42 module minus the fixed-question control gives')
    text=text.replace('The full seed-42 model differs from without spatial neighbors by',
        'The full seed-42 module minus the center-only spatial control gives')
    text=text.replace('The full seed-42 model differs from without answer loss by',
        'Compared with feature-only training, the full seed-42 module changes accuracy by')
    text=text.replace('and each matched control on TextVQA and GQA','and the shared frozen reference and five retrained component controls on TextVQA and GQA')
    text=text.replace('quantify behavioral preservation','measure answering behavior on clean inputs')
    text=text.replace('shows all comparator differences and their uncertainty','shows the primary shared-checkpoint differences and their uncertainty')
    text=text.replace('and every comparator. Horizontal bars','and the shared frozen reference and four restoration comparators. Horizontal bars')
    text=text.replace(r'\begin{table}[!t]',r'\begin{table}[!htbp]')
    text=text.replace(r'\clearpage'+'\n'+r'\section{Conclusion}',r'\FloatBarrier'+'\n'+r'\section{Conclusion}')
    text=text.replace('lowest frozen-model negative-log-likelihood surface form','lowest frozen-model mean answer-token negative-log-likelihood surface form')
    # Supplementary formatting and provenance; author declarations are intentionally left to the user.
    supplement=supplement.replace('Supplementary Material','Online Resource 1').replace(
        'Visual Question Answering under Image Corruptions via Question-Conditioned Local Residual Adaptation',TITLE)
    supplement=supplement.replace('These parameters and their training are inherited by every row',
        'These parameters and their training are inherited by every primary shared-checkpoint row')
    marker='Released restoration weights, strict loading checks, source revisions, image manifests, input RGB hashes, and per-answer source hashes accompany the reproducibility files.'
    supplement=replace(supplement,marker,marker+' Evaluation image selection uses deterministic hash ordering and one question per selected TextVQA or GQA image. Duplicate screening rejects an identical RGB hash and size, or a confirmed perceptual match with 64-bit average-hash Hamming distance at most 4, aspect-ratio deviation at most 1\\%, and RGB root-mean-square difference at most 8 after $32\\times32$ Lanczos resizing on the 0--255 scale. These checks screen the known training and research pools; they cannot audit inaccessible backbone pretraining data.')
    conclusion=r'''\section{Conclusion}\label{sec:conclusion}

We presented a compact residual interface for visual question answering under image corruptions. The module combines pooled question embeddings with local spatial processing before the original projector, uses masked updates to retain the native token layout, and starts from an exact identity feature mapping. Answer supervision and paired feature constraints train 466,752 additional parameters while the existing multimodal components remain frozen.

On the evaluated TextVQA subset, the three-seed mean is 61.39\% corrupted-input soft accuracy, a 1.51 percentage-point gain over the shared corruption-adapted reference, with 66.23\% clean accuracy. Complete inference latency is 15.9--56.9\% lower than for the four released restoration pipelines under the stated precision and tiling configuration. These results support further study of small task-supervised feature updates for text-oriented VQA under a constrained deployment budget.

The evidence does not establish uniform cross-dataset or component-wise gains. Mean corrupted GQA accuracy matches the shared reference, R-Bench changes are small, and no primary restoration comparison passes Holm correction. Question-specific conditioning and spatial neighbors have small marginal effects in the matched ablations. Larger unseen cohorts, additional backbones, multiple questions per image, and matched training of competing adaptation methods are needed to determine when these design choices provide a consistent advantage.
'''
    start=text.index(r'\section{Conclusion}')
    end=text.index(r'\clearpage'+'\n'+r'\bibliography',start)
    text=text[:start]+conclusion+text[end:]
    declarations=r'''\section*{Data and Code Availability}
TextVQA, GQA, and R-Bench are available from their original distributions \cite{singh2019textvqa,hudson2019gqa,li2025rbench}. The accompanying reproducibility archive (Online Resource~2) supplies evaluation manifests, prompts, corruption settings and image hashes, saved predictions, scoring and analysis scripts, source and checkpoint provenance, and result summaries. Images and third-party base models are obtained from their original distributions. Online Resource~1 provides the supplementary numerical results.

\section*{Generative-AI Assistance}
An OpenAI coding and language assistant supported manuscript drafting and editing, preparation of experimental scripts, and organization of analyses. Reported measurements derive from saved model outputs and execution records.

'''
    text=text.replace(r'\clearpage'+'\n'+r'\bibliography',declarations+r'\clearpage'+'\n'+r'\bibliography')
    ai=r'\section*{Generative-AI Assistance}'
    a=text.index(ai); b=text.index(r'\clearpage',a)
    assistance=text[a:b].replace(ai,r'\textbf{Implementation assistance.}')
    text=text[:a]+text[b:]
    a=text.index(r'\section{Experiments}')
    text=text[:a]+assistance+text[a:]
    bib=bib.replace('% Research references checked against primary sources on 2026-10-21.',
        '% Research references; additional primary-source audit and TVC revision on 2026-10-22.')
    bib+=r'''

@misc{liu2024llavanext,
  author={Liu, Haotian and Li, Chunyuan and Li, Yuheng and Li, Bo and Zhang, Yuanhan and Shen, Sheng and Lee, Yong Jae},
  title={{LLaVA-NeXT}: Improved Reasoning, {OCR}, and World Knowledge},
  year={2024},
  howpublished={Official project release, 30 January 2024},
  url={https://llava-vl.github.io/blog/2024-01-30-llava-next/}
}

@inproceedings{tang2026robustr1,
  author={Tang, Jiaqi and Chen, Jianmin and Wei, Wei and Xu, Xiaogang and Liu, Runtao and Wu, Xiangyu and Xie, Qipeng and Wu, Jiafei and Zhang, Lei and Chen, Qifeng},
  title={{Robust-R1}: Degradation-Aware Reasoning for Robust Visual Understanding},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2026}, volume={40}, number={11}, pages={9421--9429},
  doi={10.1609/aaai.v40i11.37902},
  url={https://ojs.aaai.org/index.php/AAAI/article/view/37902}
}
'''
    # Prefer publisher metadata and DOI locators where available.
    bib_updates={
        'conde2024instructir':{'year':'2025','pages':'1--21','doi':'10.1007/978-3-031-72764-1_1'},
        'qin2024ram':{'year':'2025','doi':'10.1007/978-3-031-72995-9_21'},
        'zamfir2025moceir':{'pages':'12753--12763','doi':'10.1109/CVPR52734.2025.01190'}}
    entries=re.split(r'\n(?=@)',bib)
    for i,entry in enumerate(entries):
        key=re.search(r'@\w+\{([^,]+)',entry)
        if key and key.group(1) in bib_updates:
            for field,value in bib_updates[key.group(1)].items():
                expression=rf'\b{field}\s*=\s*\{{[^}}]*\}}'
                if re.search(expression,entry):entry=re.sub(expression,lambda m:field+'={'+value+'}',entry)
                else:entry=entry.rsplit('}',1)[0].rstrip().rstrip(',')+',\n  '+field+'={'+value+'}\n}'
        if re.search(r'\bdoi\s*=',entry):
            entry=re.sub(r',?\s*url\s*=\s*\{[^}]*\}', '',entry)
        entries[i]=entry
    bib='\n'.join(entries)+'\n'
    # Additional experiment cells are inserted only when the entire registered run has finished.
    result=REV/'additional_comparisons.json'
    if result.exists():
        data=json.loads(result.read_text())
        assert data['status']=='complete'
        text,supplement=include_additional(text,supplement,data)
    text=vector_notation(text)
    supplement=vector_notation(supplement)
    text=text.replace(chr(92)+"'", "'")
    supplement=supplement.replace(chr(92)+"'", "'")
    text=text.replace(r'\hypersetup{hidelinks}',r'\hypersetup{hidelinks,pdftitle={'+TITLE+r'},pdfsubject={Visual question answering under image corruptions}}')
    supplement=supplement.replace(r'\hypersetup{hidelinks}',r'\hypersetup{hidelinks,pdftitle={Online Resource 1: '+TITLE+r'}}')
    (PAPER/'sn-article.tex').write_text(text)
    (PAPER/'supplementary-material.tex').write_text(supplement)
    (PAPER/'paper-references.bib').write_text(bib)
    # This revision preserves all original equations; tables and prose can change explicitly.
    equations=lambda s:re.findall(r'\\begin\{equation\}.*?\\end\{equation\}',s,re.S)
    canonical=lambda s:re.sub(r'\{\\mathbf\{([A-Za-z])\}\}',r'\1',s)
    assert equations(original)==equations(canonical(text))
    assert len(equations(text))==13
    assert len(re.findall(r'\\section\{',text))==5
    assert text.count(r'\subsection{',text.index(r'\section{Experiments}'),text.index(r'\section{Conclusion}'))==5
    print(json.dumps({'main_characters':len(text),'original_characters':len(original),'equations_mathematically_unchanged':13,
        'additional_experiments_included':result.exists(),'title':TITLE},indent=2))


def include_additional(text,supplement,data):
    keys=['TextVQA-noisy','TextVQA-clean','GQA-noisy','GQA-clean','RBench-noisy','RBench-clean']
    labels=['TextVQA C','TextVQA Clean','GQA C','GQA Clean','R-Bench Dis','R-Bench Ref']
    metric=lambda key,model:data['metrics'][key][model]['accuracy_percent']
    signed=lambda x:f'{x:+.2f}' if abs(x)>1e-10 else '0.00'
    interval=lambda d:'['+', '.join(signed(x) for x in d['image_group_95_interval_pp'])+']'
    text=replace(text,
        'Component origins, hashes, and prior training are documented in Online Resource~1 and the reproducibility archive.',
        'Component origins, hashes, and prior training are documented in Online Resource~1 and the reproducibility archive. We additionally report the untouched base VLM as a contextual reference. That row uses the original visual encoder without the inherited adaptation and is distinct from the shared-checkpoint comparisons.')
    # Keep the unadapted row visually separate so it cannot be mistaken for the shared encoder.
    a=text.index(r'\label{tab:exp_main}')
    b=text.index(r'\end{table}',a)
    table=text[a:b]
    matched_rows='Bottleneck (seed 42) & '+' & '.join(f'{metric(k,"bottleneck_s42"):.2f}' for k in keys)+r' \\'+'\n'
    matched_rows+='Full module (seed 42) & '+' & '.join(f'{metric(k,"ours_s42"):.2f}' for k in keys)+r' \\'+'\n'
    row='Untouched VLM$^{\\dagger}$ & '+' & '.join(f'{metric(k,"unadapted_base"):.2f}' for k in keys)+r' \\'+'\n'
    table=table.replace(r'\botrule',r'\midrule'+'\n'+matched_rows+r'\midrule'+'\n'+row+r'\botrule')
    table=re.sub(r'\\textbf\{([0-9.]+)\}',r'\1',table)
    text=text[:a]+table+text[b:]
    text=replace(text,'The highest point estimates in each column are bold.',
        'The middle block gives the matched seed-42 comparison. $\\dagger$ The untouched VLM uses the original visual encoder and is included as context.')
    text=text.replace('Answer accuracy (\\%) under the common backbone.','Answer accuracy (\\%) under the stated comparison conditions.')
    text=replace(text,'Other rows use fixed released weights.',
        'Restoration rows use fixed released weights.')
    a=text.index(r'\subsection{Ablation of the Proposed Designs}')
    b=text.index(r'\label{tab:exp_ablation}',a)
    end=text.index(r'\end{table}',b)+len(r'\end{table}')
    content=r'''

\textbf{Parameter-matched task-supervised control.}
To distinguish the complete design from generic task-supervised adaptation, we train a question-independent bottleneck of the conventional form $f+m\odot W_{\rm up}\sigma(W_{\rm down}\operatorname{LN}(f)+b_{\rm down})+m\odot b_{\rm up}$ \cite{houlsby2019adapters}. Its hidden width is 226 and its physical parameter count is 466,146, within 0.13\% of the full module. The insertion point, zero-initialized output, frozen backbone, training examples, answer targets, three loss terms, optimizer, update budget, and final-checkpoint rule are identical. Both modules use seed 42; Table~\ref{tab:exp_matched} reports their paired differences. This is an architectural control inspired by the bottleneck principle, not a reproduction of the original NLP experiments. It was specified after the existing results were observed and uses one training seed; its paired intervals are exploratory.

\begin{table}[!htbp]
\caption{Paired full-module minus bottleneck accuracy differences (pp), seed 42. Intervals are nominal image-group bootstrap 95\% intervals. Absolute accuracies appear in Table~\ref{tab:exp_main}.}
\label{tab:exp_matched}
\centering\small\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrr@{}}
\toprule
Data & $n$ & $\Delta$ pp & 95\% interval \\
\midrule
'''
    for key,label in zip(keys,labels):
        gain=data['comparisons'][key]['ours_seed42_minus_bottleneck_seed42']
        content+=f'{label} & {gain["n"]} & {signed(gain["gain_pp"])} & {interval(gain)}'+r' \\'+'\n'
    content+=r'''\botrule
\end{tabular}
\end{table}
'''
    gains={k:data['comparisons'][k]['ours_seed42_minus_bottleneck_seed42'] for k in keys}
    content+='The full module minus bottleneck difference is '+signed(gains[keys[0]]['gain_pp'])+' pp (95\\% CI '+interval(gains[keys[0]])+') on corrupted TextVQA and '+signed(gains[keys[2]]['gain_pp'])+' pp (95\\% CI '+interval(gains[keys[2]])+') on corrupted GQA. On R-Bench Dis and Ref, the corresponding point differences are '+signed(gains[keys[4]]['gain_pp'])+' and '+signed(gains[keys[5]]['gain_pp'])+' pp. These measurements qualify the attribution of the complete method\'s gains to its particular conditioning and spatial architecture. Online Resource~1 reports all six paired comparisons.\n\n'
    text=text[:end]+content+text[end:]
    if gains['TextVQA-noisy']['gain_pp']<=0 and gains['GQA-noisy']['gain_pp']<=0:
        text=text.replace('Matched ablations show limited marginal benefits from question specificity and spatial neighbors.',
            'The matched bottleneck has higher point accuracy than the full seed-42 module on corrupted TextVQA and GQA, while component ablations show small marginal effects.')
        marker='Transfer gains on GQA and R-Bench are smaller, and the observed marginal effects of question-specific conditioning and spatial neighbors are limited.'
        text=text.replace(marker,marker+' A parameter-matched bottleneck has higher point accuracy than the full seed-42 module on both synthetic corrupted-input cohorts, so the benefits cannot be attributed uniquely to this architecture.')
        marker='The evidence does not establish uniform cross-dataset or component-wise gains.'
        text=text.replace(marker,marker+' The parameter-matched bottleneck exceeds the full seed-42 module by '+f'{-gains["TextVQA-noisy"]["gain_pp"]:.2f}'+' pp on corrupted TextVQA and '+f'{-gains["GQA-noisy"]["gain_pp"]:.2f}'+' pp on corrupted GQA; this single-seed comparison does not establish an architectural advantage for the complete design.')
    # Contextual base comparisons do not mix a different encoder into the primary test family.
    marker='None of the 12 primary restoration comparisons reaches the Holm-adjusted 0.05 threshold.'
    d1=data['comparisons']['TextVQA-noisy']['ours_mean_minus_unadapted']
    d2=data['comparisons']['RBench-clean']['ours_mean_minus_unadapted']
    d3=data['comparisons']['GQA-noisy']['ours_mean_minus_unadapted']
    context='The untouched VLM scores '+f'{metric(keys[0],"unadapted_base"):.2f}'+r'\% on corrupted TextVQA and '+f'{metric(keys[2],"unadapted_base"):.2f}'+r'\% on corrupted GQA. Relative to that different visual checkpoint, the complete method\'s three-seed mean changes TextVQA corrupted accuracy by '+signed(d1['gain_pp'])+' pp (95\\% CI '+interval(d1)+') and R-Bench Ref accuracy by '+signed(d2['gain_pp'])+' pp (95\\% CI '+interval(d2)+'). These contextual differences include the effect of prior visual adaptation and cannot be assigned entirely to the new module.\n\n'
    context=context.rstrip()+' On corrupted GQA, the full-method mean is '+signed(d3['gain_pp'])+' pp (95\\% CI '+interval(d3)+') below the untouched-model reference in signed difference. The same point reduction already occurs in the shared frozen checkpoint; the new module does not improve its mean corrupted GQA score.\n\n'
    context=context.replace('is '+signed(d3['gain_pp'])+' pp (95\\% CI '+interval(d3)+') below the untouched-model reference in signed difference',
        'differs from the untouched-model reference by '+signed(d3['gain_pp'])+' pp (95\\% CI '+interval(d3)+')')
    text=replace(text,marker,context+marker)
    text=text.replace('Mean corrupted GQA accuracy matches the shared reference,',
        'Mean corrupted GQA accuracy matches the shared reference and is below the untouched-model point accuracy,')
    text=text.replace('and matched training of competing adaptation methods are needed',
        'and multi-seed comparisons with additional task-supervised adapters are needed')
    supplement_add=r'''

\section{Additional Task-Supervised and Untouched-Model Controls}
The parameter-matched bottleneck uses LayerNorm, a $1024\to226$ linear layer, GELU, and a $226\to1024$ zero-initialized output, followed by the native valid-position mask and outer residual. It uses seed 42, the same 2,048 corrupted training examples, fixed targets, 256 AdamW updates, and all three losses as the complete seed-42 method. The protocol was fixed before its training and predictions, after the previous evaluation results were known. No new test-set independence is claimed. Its checkpoint is the final update, with no architecture search or checkpoint selection. All 2,789 conditions are retained.

An independent gradient audit verifies exact zero-initialized feature parity, nonzero module gradients from each loss, and absent backbone gradients. For the identity-loss derivative check only, the zero output is temporarily perturbed; the original initialization is restored before optimization. The untouched base model uses no inherited visual adapter. Its 600 new GQA predictions pass token-parity checks against two historical untouched-model TextVQA responses before evaluation; the other 2,189 contextual responses are independently rescored from existing records.

\begin{table}[!htbp]
\caption{Additional paired differences (pp) with nominal image-group bootstrap 95\% intervals. Adapter compares the full seed-42 module with the seed-42 bottleneck. Base compares the three-seed full-method mean with the untouched VLM and includes the inherited visual adaptation. These exploratory controls are separate from the original 12-test restoration family.}
\centering\small\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Data & $n$ & $\Delta$ Adapter & 95\% interval & $\Delta$ Base & 95\% interval \\
\midrule
'''
    for key,label in zip(keys,labels):
        a=data['comparisons'][key]['ours_seed42_minus_bottleneck_seed42']
        b=data['comparisons'][key]['ours_mean_minus_unadapted']
        supplement_add+=f'{label} & {a["n"]} & {signed(a["gain_pp"])} & {interval(a)} & {signed(b["gain_pp"])} & {interval(b)}'+r' \\'+'\n'
    supplement_add+=r'''\botrule
\end{tabular}
\end{table}

\begin{table}[!htbp]
\caption{Physical trainable-parameter accounting for the two feature modules. The full module stores two visual projections, whose outputs are summed.}
\centering\small
\begin{tabular}{@{}lrr@{}}
\toprule
Component & Full module & Bottleneck \\
\midrule
Layer normalization & 2,048 & 2,048 \\
Visual input projection(s) & 131,200 & 231,650 \\
Question projection & 262,144 & 0 \\
Depthwise spatial convolution & 640 & 0 \\
Hidden channel mixing & 4,160 & 0 \\
Output projection & 66,560 & 232,448 \\
\midrule
Total & 466,752 & 466,146 \\
\botrule
\end{tabular}
\end{table}
'''
    supplement=supplement.replace(r'\end{document}',supplement_add+'\n'+r'\end{document}')
    return text,supplement


if __name__=='__main__':
    revise()
