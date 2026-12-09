#!/usr/bin/env python3
"""Assemble the research manuscript and numeric supplement without running models."""
from pathlib import Path
import hashlib
import json
import re
import shutil
import subprocess
import zipfile

ROOT = Path('/home/MAA')
PAPER = ROOT / 'sn-article-template'
RESULTS = ROOT / 'reports/independent_multibench_20261022'
AUDIT = ROOT / 'reports/manuscript_cleanup_20261022'
MODELS = ['frozen', 'instructir', 'ram', 'adair', 'moce_ir_s', 'ours']
LABELS = ['Frozen', 'InstructIR', 'RAM', 'AdaIR', 'MoCE-S', 'Ours']
FIGURES = ['system_overview', 'native_grid_update', 'experiments_recent_comparison',
           'experiments_design_ablation', 'experiments_cross_dataset_corruptions']

PREAMBLE = r'''\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}
\usepackage{graphicx}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{booktabs}
\usepackage{xurl}
\usepackage{flafter}
\usepackage[section]{placeins}
\let\burl\url
\hypersetup{hidelinks}
\raggedbottom
'''


def table(caption, columns, rows, spec):
    return ('\n\\begin{table}[!htbp]\n\\centering\\small\\setlength{\\tabcolsep}{3pt}\n'
            '\\caption{' + caption + '}\n\\begin{tabular}{@{}' + spec + '@{}}\n\\toprule\n'
            + ' & '.join(columns) + ' \\\\\n\\midrule\n'
            + '\n'.join(' & '.join(map(str, row)) + ' \\\\' for row in rows)
            + '\n\\botrule\n\\end{tabular}\n\\end{table}\n')


def supplement(s):
    text = PREAMBLE + r'''
\begin{document}
\title{Supplementary Material}
\abstract{Additional results for Visual Question Answering under Image Corruptions via Question-Conditioned Local Residual Adaptation. This document reports all module seeds, primary paired comparisons, predefined corruption strata, question types, and answer-change diagnostics.}
\maketitle
\renewcommand{\thesection}{S\arabic{section}}
\renewcommand{\thetable}{S\arabic{table}}

\section{Reproducibility and Evaluation Scope}
All primary methods use the same frozen visual checkpoint and downstream backbone. The shared checkpoint contains a previously trained visual adapter with 25,312,008 parameters, trained on 71,849 image pairs for 2,246 optimizer updates. These parameters and their training are inherited by every row and are excluded from the proposed module's 466,752 new parameters. Their original source, training record, and checkpoint hash are preserved in the accompanying component-provenance record; the new module is the contribution evaluated here. MoCE-S denotes the released MoCE-IR-S configuration throughout the tables.

Released restoration weights, strict loading checks, source revisions, image manifests, input RGB hashes, and per-answer source hashes accompany the reproducibility files. Scores below correspond to the fixed subsets described in the main paper. Three-seed means are averages of separately evaluated models, not an inference ensemble. Paired intervals use 5,000 image-group bootstrap resamples, conditional on these trained models. The 12 primary restoration comparisons use 10,000 group sign permutations and Holm correction; other intervals and strata are descriptive.

In the implementation, two channel projections read the same normalized visual patch feature and are summed. Their effective projection is the sum of their weight matrices and biases, as represented in the method equations. Structural controls retain the tensor dimensions and training budget, while either fixing the question vector or masking the eight off-center convolution coefficients throughout training and inference.

\section{Results for Individual Module Seeds}
The three runs vary the residual-module training seed while retaining the same frozen backbone and evaluation conditions.
'''
    tasks = {'TextVQA': 'TextVQA', 'GQA': 'GQA', 'RBench': 'R-Bench'}
    rows = []
    for key, metric in s['metrics'].items():
        task, role = key.split('-')
        role = ('Dis' if role == 'noisy' else 'Ref') if task == 'RBench' else ('C' if role == 'noisy' else 'Clean')
        rows.append([tasks[task] + ' ' + role] + [f"{metric[m]['accuracy_percent']:.4f}" for m in ['ours_s42','ours_s43','ours_s44','ours']]
                    + [f"{metric['ours']['sample_std_pp']:.4f}"])
    text += table('Individual seeds and their arithmetic mean, accuracy (\\%). SD is the sample standard deviation across the three trained modules.',
                  ['Data', '42', '43', '44', 'Mean', 'SD (pp)'], rows, 'lrrrrr')
    text += '\n\\section{All Primary Paired Comparisons}\n'
    text += 'The primary family contains four restorers evaluated on each of three corrupted-input or Dis tasks.\n'
    rows = []
    for task in tasks:
        for model, name in zip(MODELS[1:-1], LABELS[1:-1]):
            d = s['ours_vs_others'][task + '-noisy'][model]
            lo, hi = d['image_group_95_interval_pp']
            rows.append([tasks[task], name, f"{d['gain_pp']:+.3f}", f'[{lo:+.3f}, {hi:+.3f}]',
                         f"{d['paired_group_permutation_p']:.4f}", f"{d['holm_adjusted_p']:.4f}"])
    text += table('Ours minus each recent restorer on corrupted inputs or R-Bench Dis. Intervals are nominal image-group bootstrap intervals; Holm p-values adjust the full family of 12 tests. None reaches the adjusted 0.05 threshold.',
                  ['Data', 'Restorer', '$\\Delta$ pp', '95\\% interval', '$p$', '$p_{\\rm Holm}$'], rows, 'llrrrr')
    text += '\n\\section{All Corruption Types and Severity Levels}\n'
    text += 'Every predefined corruption type and severity is retained with its original sample count.\n'
    strata = [('name=gaussian_noise','Noise'), ('name=gaussian_blur','Blur'), ('name=jpeg','JPEG'),
              ('name=brightness','Brightness')] + [(f'severity={i}',f'Severity {i}') for i in [1,2,3]]
    for task in ['TextVQA', 'GQA']:
        rows = []
        for key, label in strata:
            d = s['strata'][task + '-' + key]
            rows.append([label, d['n']] + [f"{d['all_comparison_accuracy'][m]:.2f}" for m in MODELS])
        text += table(task + ' accuracy (\\%) for every predefined stratum. Strata use different images and do not form severity trajectories of identical images.',
                      ['Stratum', '$n$'] + LABELS, rows, 'lrrrrrrr')
    rows = []
    for task in ['TextVQA','GQA']:
        for key, label in strata:
            d = s['strata'][task + '-' + key];g = d['gain'];lo,hi = g['image_group_95_interval_pp']
            rows.append([task, label, d['n'], f"{g['gain_pp']:+.3f}", f'[{lo:+.3f}, {hi:+.3f}]'])
    text += table('Three-seed mean gains over the frozen reference in all corruption strata. Zero-width intervals describe identical observed paired scores and do not establish population equivalence.',
                  ['Data','Stratum','$n$','$\\Delta$ pp','95\\% interval'], rows, 'llrrr')
    text += '\n\\section{Shared Noise and Brightness Tasks}\n'
    text += 'This descriptive subset was specified before the new downstream predictions to examine sensitivity to differences in the released restorers\' training-task coverage. It does not replace the full primary comparison.\n'
    rows = [[task, d['n']] + [f"{d['accuracy'][m]:.3f}" for m in MODELS] for task,d in s['shared_noise_brightness'].items()]
    text += table('Accuracy (\\%) on the combined Gaussian-noise and reduced-brightness subset.',
                  ['Data','$n$'] + LABELS, rows, 'lrrrrrrr')
    text += '\n\\section{All Official GQA Question Types}\n'
    text += 'Semantic and structural categories follow the fixed official annotations. All observed types are retained with their original sample sizes. Under the matched seed-42 comparison, removing question specificity or spatial neighbors changes none of the 400 corrupted GQA answer strings. Their score differences are zero in every observed type.\n'
    rows = []
    for key,d in s['question_types'].items():
        factor,level=key.split('=')
        rows.append([('Sem. ' if factor=='semantic' else 'Str. ') + level, d['image_groups'], d['n']] + [f"{d['accuracy'][m]:.2f}" for m in MODELS])
    text += table('Corrupted GQA accuracy (\\%) by official question type. Sem. and Str. denote semantic and structural labels. Small categories are descriptive.',
                  ['Type','Groups','$n$'] + LABELS, rows, 'lrrrrrrrr')
    text += '\n\\section{Per-Answer Changes in Matched Ablations}\n'
    text += 'The diagnostics distinguish output variation from changes in answer correctness.\n'
    names={'question_independent':'Fixed question','pointwise_spatial':'No neighbors','feature_only':'No answer loss','no_anchor':'No paired anchor','token_anchor':'Tokenwise anchor'}
    rows=[]
    for key,controls in s['answer_changes'].items():
        task,role=key.split('-');role=('Dis' if role=='noisy' else 'Ref') if task=='RBench' else ('C' if role=='noisy' else 'Clean')
        for model,d in controls.items():
            rows.append([tasks[task]+' '+role,names[model],d['n'],d['strings_changed'],d['token_sequences_changed'],d['full_higher_score'],d['full_lower_score'],d['equal_score']])
    text += table('All answer-change diagnostics relative to the full seed-42 model. Text/Tok count changed strings/token sequences; Higher, Lower and Same compare the full model\'s score with the control. A changed string need not change correctness.',
                  ['Data','Control','$n$','Text','Tok','Higher','Lower','Same'], rows, 'llrrrrrr')
    text += '\n\\section{Unresolved Multiple-Choice Answers}\n'
    text += 'Dis and Ref are separate, unpaired subsets, and their unresolved-answer counts are reported independently.\n'
    model_names=dict(zip(MODELS,LABELS));model_names.update({'ours_s42':'Ours 42','ours_s43':'Ours 43','ours_s44':'Ours 44','feature_only':'No answer loss'})
    rows=[]
    for key,d in s['unresolved_RBench'].items():
        role,model=key.split('-',1)
        rows.append(['Dis' if role=='noisy' else 'Ref',model_names[model],d['count'],d['n'],f"{d['percent']:.3f}"])
    text += table('Unresolved outputs under the common local option matcher. Every unresolved answer is scored as incorrect.',
                  ['Subset','Model','Unresolved','$n$','Rate (\\%)'], rows, 'llrrr')
    text += r'''
\section{Earlier Confirmation Cohort and Timing Scope}
The earlier independent TextVQA confirmation cohort contains 200 image groups, 400 corrupted conditions, and 200 clean conditions. The seed-42 module's gain over the common frozen reference was $+0.425$ pp on corrupted inputs, with a nominal 95\% interval $[-1.800,2.475]$ pp; its clean change was $-0.550$ pp. These records are retained alongside the primary evaluation rather than discarded after the later cohort became available.

Complete-pipeline timings in the main paper use the same six images, three with four native views and three with five, batch size one, and exactly 16 generated tokens. Each image has three warmups and five timed repeats. Loading weights and reading image files are excluded; restoration, native preprocessing, visual encoding, question conditioning, projection, and decoding are included. Restored-image caches are bypassed in timing. These measurements apply to the stated hardware session and deployment configuration. The small negative measured difference between the full module and frozen reference does not establish an algorithmic speedup over that reference.
\end{document}
'''
    return text


def assemble():
    AUDIT.mkdir(exist_ok=True, parents=True)
    backup=AUDIT/'before_cleanup.zip'
    if not backup.exists():
        with zipfile.ZipFile(backup,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(PAPER.rglob('*')):
                if p.is_file():z.write(p,p.relative_to(PAPER))
    main=PAPER/'sn-article.tex'
    old=main.read_text(errors='surrogateescape')
    body=old[old.index('\\section{Introduction}'):]
    objective_start='We optimize\n\\begin{equation}'
    if body.find(objective_start,body.index('\\section{Experiments}')) >= 0:
        a=body.index(objective_start,body.index('\\section{Experiments}'))
        b=body.index(' We use AdamW',a)
        objective=body[a:b]
        body=body[:a]+('Training uses the objective in Section~\\ref{sec:method_training}.')+body[b:]
        if '\\label{sec:method_training}' not in body:
            objective=objective.replace('We optimize','We train only the residual module using paired clean and corrupted training images and answer supervision. The visual encoder, original projector, and language model remain frozen, while gradients through the latter two components update the module. We optimize',1)
            objective+='\n\nAt inference, the clean target and training annotations are not required; the model uses only the current image and question.\n\n'
            anchor='\\section{Experiments}'
            body=body.replace(anchor,'\\subsection{Training Objective}\\label{sec:method_training}\n\n'+objective+anchor,1)
    # The implementation detail is documented in the supplement.
    body=re.sub(r'In the implemented module, two channel projections.*?following local interaction\.\n\n','',body,flags=re.S)
    body=re.sub(r"The method's implementation brings together three design choices.*?already encoded by the model\.\n\n",'',body,flags=re.S)
    body=body.replace('\\begin{samepage}\n','').replace('\\end{samepage}\n','')
    if 'An earlier independent TextVQA confirmation cohort' in body:
        a=body.index('An earlier independent TextVQA confirmation cohort')
        b=body.index('Together, the evaluations show',a)
        body=body[:a]+'Additional seed-level results, predefined strata, answer-change diagnostics, and the earlier confirmation cohort are reported in the Supplementary Material. '+body[b:]
    body=body.replace('Component origins, checkpoint hashes, and fixed source revisions are provided in the reproducibility manifest; previously trained components are not counted as new contributions.',
                      'The Supplementary Material and reproducibility records document the shared checkpoint, component origins, and fixed source revisions.')
    body=body.replace('All comparisons use generated answers under a common downstream protocol.',
                      'All comparisons use generated answers under a common downstream protocol; additional statistics appear in the Supplementary Material.')
    body=body.replace('\\begin{figure}[!t]','\\begin{figure}[!htbp]')
    for name in ['Ablation of the Proposed Designs','Efficiency and Representation Preservation','Cross-Dataset Generalization and Corruption Analysis']:
        body=body.replace('\\subsection{'+name+'}', '\\FloatBarrier\n\\subsection{'+name+'}') if '\\FloatBarrier\n\\subsection{'+name+'}' not in body else body
    abstract=r'''Image corruptions obscure visual evidence and reduce the reliability of visual question answering. We propose question-conditioned local residual adaptation to adjust encoded visual features while retaining the original multimodal interface. A compact module between a frozen visual encoder and its original projector combines question embeddings with spatial interactions within each native patch grid. Masked residual updates preserve the original views and visual token count, and zero initialization retains the original feature mapping before training. Learning combines answer supervision, paired feature anchoring, and clean-input identity regularization, optimizing only 466,752 additional parameters. We evaluate the method against four recent image-restoration alternatives on fixed TextVQA, GQA, and R-Bench subsets. On corrupted TextVQA inputs, three training seeds achieve 61.39\% mean soft accuracy, 1.51 percentage points above the shared frozen reference, with 66.23\% accuracy on paired clean inputs. Under the fixed timing protocol, complete-pipeline latency is 15.9--56.9\% lower than the restoration pipelines. Transfer gains and component contributions are dataset-dependent, supporting further study of compact feature adaptation under constrained inference budgets.'''
    front=PREAMBLE+r'''
\begin{document}
\title[Question-Conditioned Local Residual Adaptation for VQA]{Visual Question Answering under Image Corruptions via Question-Conditioned Local Residual Adaptation}
\abstract{'''+abstract+r'''}
\keywords{Visual question answering, Corruption robustness, Question-conditioned adaptation, Parameter-efficient learning}
\maketitle

'''
    # Author metadata is optional and must come from the user, never the publisher example.
    author_file=RESULTS/'author_metadata.tex'
    if author_file.exists():front=front.replace('\\abstract{',author_file.read_text().rstrip()+'\n\\abstract{',1)
    main.write_text(front+body)
    (PAPER/'supplementary-material.tex').write_text(supplement(json.loads((RESULTS/'summary.json').read_text())))
    provenance=PAPER/'reproducibility';provenance.mkdir(exist_ok=True)
    for name in ['EXPERIMENT_PROTOCOL.md','ANALYSIS_ADDENDUM.md','ANALYSIS_REGISTRATION.json',
                 'QUESTION_TYPE_ANALYSIS_REGISTRATION.json','asset_manifest.json','component_provenance.json',
                 'summary.json','main_results.csv','plot_environment.json','verified_predictions.csv',
                 'input_pixel_audit.json']:
        shutil.copy2(RESULTS/name,provenance/name)
    build='''#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .build
for name in sn-article supplementary-material; do
  latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=.build "$name.tex"
  cp ".build/$name.pdf" "$name.pdf"
done
'''
    (PAPER/'build.sh').write_text(build);(PAPER/'build.sh').chmod(0o755)
    (PAPER/'README.md').write_text('''# 完整论文

- sn-article.pdf：正文、五张图、四张表和参考文献。
- supplementary-material.pdf：全部种子、统计检验、预定分层和逐题变化诊断。
- sn-article.tex、paper-references.bib、figures/：论文源码、34 条引用及实际使用的五张矢量图。
- build.sh：在本目录执行 bash build.sh 即可编译两份 PDF；中间文件写入 .build/。
- reproducibility/：固定实验协议、模型与组件来源、完整汇总指标及主比较表。

当前为无署名稿，模板虚构作者、邮箱与单位已移除。真实署名待作者提供，不使用虚构信息填充。原模板、分节预览、写作说明和历史图表已从论文目录移除，归档于 reports/manuscript_cleanup_20261022/before_cleanup.zip。

实验原始记录与协议保留在 reports/independent_multibench_20261022。本文结果仅覆盖已说明的固定验证子集；负向结果与统计限制均保留。
''')
    keep={'sn-article.tex','sn-article.pdf','paper-references.bib','sn-jnl.cls','sn-mathphys-num.bst',
          'supplementary-material.tex','supplementary-material.pdf','build.sh','README.md','reproducibility'}
    removed=[]
    for p in sorted(PAPER.iterdir()):
        if p.name in keep or p.name=='.build':continue
        if p.name=='figures':
            for f in sorted(p.iterdir()):
                if f.name not in {x+'.pdf' for x in FIGURES}:
                    removed.append(str(f.relative_to(PAPER)))
                    shutil.rmtree(f) if f.is_dir() else f.unlink()
        else:
            removed.append(str(p.relative_to(PAPER)))
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    action_file=AUDIT/'cleanup_actions.json'
    if action_file.exists():removed=sorted(set(removed+json.loads(action_file.read_text())['removed_from_active_paper_directory']))
    action_file.write_text(json.dumps({'backup':str(backup),'removed_from_active_paper_directory':removed,
        'authors_supplied':author_file.exists(),'experimental_summary_sha256':hashlib.sha256((RESULTS/'summary.json').read_bytes()).hexdigest()},indent=2))
    print('Clean manuscript and numeric supplement assembled; previous files archived.')


def verify():
    """Check document integrity against the archived, already verified research."""
    main=(PAPER/'sn-article.tex').read_text()
    with zipfile.ZipFile(AUDIT/'before_cleanup.zip') as z:
        before=z.read('sn-article.tex').decode('utf-8',errors='surrogateescape')
        for name in FIGURES:
            assert hashlib.sha256(z.read('figures/'+name+'.pdf')).digest()==hashlib.sha256((PAPER/'figures'/(name+'.pdf')).read_bytes()).digest()
    equations=lambda s: re.findall(r'\\begin\{equation\}.*?\\end\{equation\}',s,re.S)
    tables=lambda s: re.findall(r'\\begin\{table\}.*?\\end\{table\}',s,re.S)
    assert equations(before)==equations(main) and len(equations(main))==13
    assert tables(before)==tables(main) and len(tables(main))==4
    headings=re.findall(r'^\\section\{([^}]+)\}',main,re.M)
    assert headings==['Introduction','Related Work','Method','Experiments','Conclusion']
    assert main.index('\\label{sec:method_training}') < main.index('\\section{Experiments}')
    assert not any(t in main for t in ['First} \\sur{Author','iauthor@gmail.com','Sample body text','Please do not use','These authors contributed equally'])
    keys=set(k.strip() for group in re.findall(r'\\cite\w*\{([^}]+)\}',main) for k in group.split(','))
    bib=set(re.findall(r'^@\w+\s*\{\s*([^,\s]+)',(PAPER/'paper-references.bib').read_text(),re.M))
    assert keys==bib and len(bib)==34
    assert len(list((PAPER/'figures').iterdir()))==5
    pages={}
    for name in ['sn-article','supplementary-material']:
        log=(PAPER/'.build'/(name+'.log')).read_text(errors='replace')
        assert not re.search(r'Overfull \\hbox|LaTeX Error|Citation .*undefined|There were undefined references|multiply defined',log),name
        assert (PAPER/(name+'.pdf')).read_bytes()==(PAPER/'.build'/(name+'.pdf')).read_bytes()
        rendered=subprocess.check_output(['pdftotext','-layout',str(PAPER/(name+'.pdf')),'-'],text=True)
        pages[name]=len([p for p in rendered.split('\f') if p.strip()])
        assert not any(t in rendered for t in ['First Author','Second Author','Third Author','iauthor@gmail.com'])
    report={'passed':True,'single_complete_manuscript':True,'section_headings':headings,
            'training_objective_in_method':True,'all_13_equations_preserved':True,
            'all_four_main_result_tables_preserved':True,'all_five_figure_hashes_preserved':True,
            'references':34,'supplementary_tables':(PAPER/'supplementary-material.tex').read_text().count('\\begin{table}'),
            'no_placeholder_authors':True,'author_metadata_supplied':(RESULTS/'author_metadata.tex').exists(),
            'pdfs_compile_and_references_resolve':True,'pages':pages,
            'main_sha256':hashlib.sha256(main.encode()).hexdigest(),
            'experimental_summary_sha256':hashlib.sha256((RESULTS/'summary.json').read_bytes()).hexdigest()}
    (AUDIT/'FINAL_MANUSCRIPT_VERIFICATION.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    assemble()
    with (AUDIT/'build.log').open('w') as log:
        subprocess.run(['bash','build.sh'],cwd=PAPER,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
    print('Main manuscript and supplementary material compiled.')
    verify()
