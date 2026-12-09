#!/usr/bin/env python3
"""Final content, provenance and compilation checks for Section 4."""
import hashlib
import json
from pathlib import Path
import re

ROOT=Path('/home/MAA');PAPER=ROOT/'sn-article-template';OUT=ROOT/'reports/experiments_section_20261022'


def main():
    summary=json.loads((OUT/'verified_summary.json').read_text())
    status=json.loads((OUT/'supplement_status.json').read_text())
    assert status['stage']=='completed' and status['historical_checkpoints_unchanged']
    assert summary['records_rescored']==10800
    assert len((OUT/'generation_calls.jsonl').read_text().splitlines())==2098
    assert len(list((OUT/'predictions').glob('*/*.json')))==2094
    assert summary['base_ref']['completed']==494
    assert all(d['completed']==800 for d in summary['interventions'].values())
    section=(PAPER/'experiments-section.tex').read_text()
    full=(PAPER/'sn-article.tex').read_text(errors='surrogateescape')
    old=(OUT/'manuscript_before_section4.tex').read_text(errors='surrogateescape')
    assert section in full
    assert old[:old.index('\\section{Results}')]==full[:full.index('\\section{Experiments}')]
    assert section.count('\\subsection{')==5
    assert section.count('\\begin{table}')==6 and section.count('\\begin{figure}')==3
    assert '@@' not in section
    labels=re.findall(r'\\label\{([^}]+)\}',section)
    assert len(labels)==len(set(labels))
    refs=re.findall(r'\\ref\{([^}]+)\}',section)
    assert set(refs)<=set(labels)
    bib=(PAPER/'paper-references.bib').read_text()
    for keys in re.findall(r'\\cite\{([^}]+)\}',section):
        for key in keys.split(','):assert re.search(r'@\w+\s*\{\s*'+re.escape(key)+r'\s*,',bib)
    for arm,label in [('question_derangement','Question reassigned'),('center_only_convolution','Center-only kernel')]:
        assert f'{label} & {summary["interventions"][arm]["accuracy_percent"]:.4f}' in section
    assert f'Original VLM & 57.37 & {summary["base_ref"]["accuracy_percent"]:.2f}' in section
    logs={}
    for stem in ['experiments-preview','experiments-only-preview']:
        log=(PAPER/(stem+'.log')).read_text(errors='replace')
        assert 'Output written on' in log
        assert not re.search(r'Overfull|undefined|^!|Fatal error',log,re.M),stem
        logs[stem]={'no_overfull_boxes':True,'no_undefined_references_or_citations':True}
    paths=[PAPER/'sn-article.tex',PAPER/'experiments-section.tex',PAPER/'Experiments_中文稿与写作逻辑.md',
           PAPER/'experiments-preview.pdf',PAPER/'experiments-only-preview.pdf']
    paths+=list((PAPER/'figures').glob('experiments_*.pdf'))
    paths+=[OUT/'verified_summary.json',OUT/'supplement_protocol.json',OUT/'generation_calls.jsonl']
    result={'status':'passed','textvqa_records_rescored':10800,'new_generation_calls':2098,
            'new_prediction_records':2094,'subsections':5,'tables':6,'figures':3,
            'preexisting_sections_unchanged':True,'historical_checkpoints_unchanged':True,
            'latex':logs,'artifact_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='artifact_sha256'},indent=2))


if __name__=='__main__':main()
