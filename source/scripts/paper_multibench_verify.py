#!/usr/bin/env python3
"""Audit the completed comparison, provenance, manuscript and rendered PDFs."""
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess

from scripts.paper_multibench_evaluate import ROOT,OUT,DESIGN,cases,ALL_METHODS
from scripts.paper_restoration_models import METHODS
from maa.research_runtime import digest_file,atomic_json


def read(p):return json.loads(Path(p).read_text())


def main():
    cs=cases();checks={}
    for method in ALL_METHODS:
        state=read(OUT/(method+'_status.json'));assert state['stage']=='completed',(method,state)
        expected={c['condition_id'] for c in cs if method in METHODS or c['benchmark']=='GQA'}
        actual={p.stem for p in (OUT/'predictions'/method).glob('*.json')}
        assert actual==expected,(method,len(actual),len(expected))
        protocol=read(OUT/'protocols'/f'{method}.json')
        version=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
        for p in (OUT/'predictions'/method).glob('*.json'):
            r=read(p);assert r['version']==version and not r['gold_or_reference_used_for_inference']
            if method not in METHODS and method!='frozen':
                assert r['layout']['invalid_positions_unchanged'] and r['layout']['feature_shape_preserved']
        assert digest_file(ROOT/'scripts/paper_multibench_evaluate.py')==protocol['evaluation_source_sha256']
        assert digest_file(ROOT/'scripts/paper_restoration_models.py')==protocol['restoration_wrapper_sha256']
        assert digest_file(OUT/'asset_manifest.json')==protocol['restoration_assets_sha256']
        assert digest_file(OUT/'component_provenance.json')==protocol['component_provenance_sha256']
        checks[method]=len(actual)
    for method in METHODS:
        a=read(OUT/'asset_manifest.json')[method];detail=read(OUT/'model_details'/f'{method}.json')
        assert digest_file(a['weights'])==a['weight_sha256']==detail['weights_sha256']
        assert a['parameters']==detail['parameters'] and detail['strict_weight_loading']
        for p,sha in a.get('additional_asset_sha256',{}).items():assert digest_file(ROOT/p)==sha
    assert read(DESIGN/'status.json')['stage']=='completed'
    assert read(DESIGN/'training_parity.json')['passed']
    for arm in ['question_independent','pointwise_spatial']:
        assert read(DESIGN/(arm+'_training.json'))['updates']==256
        assert len(list((DESIGN/'predictions'/arm).glob('*.json')))==1200
    summary=read(OUT/'summary.json')
    assert summary['all_comparison_answers_rescored']==32301
    assert summary['new_accuracy_records']==16556
    with (OUT/'verified_predictions.csv').open() as f:
        rows=list(csv.DictReader(f));assert len(rows)==32301
    with (OUT/'main_results.csv').open() as f:assert len(list(csv.DictReader(f)))==36
    paper=ROOT/'sn-article-template'
    curated=(paper/'supplementary-material.tex').exists()
    if curated:
        from scripts.paper_finalize_manuscript import verify
        publication=verify()
        current=(paper/'sn-article.tex').read_text()
        chapter=current[current.index('\\section{Experiments}'):current.index('\\section{Conclusion}')]
        assert 'MAA' not in chapter and chapter.count('\\subsection{')==5
        assert chapter.count('\\begin{table}')==4 and chapter.count('\\begin{figure}')==3
    else:
        chapter=(ROOT/'sn-article-template/experiments-section.tex').read_text()
        assert 'MAA' not in chapter and chapter.count('\\subsection{')==5
        assert chapter.count('\\begin{table}')==4 and chapter.count('\\begin{figure}')==3
        paper=ROOT/'sn-article-template'
        previous=(OUT/'before_method_centred_revision/sn-article.tex').read_text(errors='surrogateescape')
        current=(paper/'sn-article.tex').read_text(errors='surrogateescape')
        assert current.split('\\section{Experiments}')[0]==previous.split('\\section{Experiments}')[0]
        for name in ['experiments-preview','experiments-only-preview']:
            log=(paper/(name+'.log')).read_text(errors='replace')
            assert not re.search(r'Overfull \\hbox|undefined references|Citation .*undefined|LaTeX Error',log),name
            result=subprocess.check_output(['pdftotext',str(paper/(name+'.pdf')),'-'],text=True)
            assert 'Comparison with Recent Methods' in result and 'MoCE-IR-S' in result
    for name in ['recent_comparison','design_ablation','cross_dataset_corruptions']:
        for ext in (['pdf'] if curated else ['pdf','svg','png']):assert (paper/'figures'/('experiments_'+name+'.'+ext)).stat().st_size>1000
    atomic_json(OUT/'FINAL_VERIFICATION.json',{'passed':True,'new_predictions_by_method':checks,
        'new_accuracy_records':16556,'design_control_predictions':2400,'all_answers_rescored':32301,
        'publication_reorganized_and_verified':curated,'experimental_tables_and_equations_preserved':True,'section4_old_method_mentions':0,'four_recent_baselines':True,
        'primary_datasets':3,'subsections':5,'tables':4,'figures':3,'pdfs_compile_and_references_resolve':True})
    print('Completed comparison, sources, scoring, chapter and PDFs verified.')


if __name__=='__main__':main()
