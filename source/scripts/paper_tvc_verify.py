#!/usr/bin/env python3
"""Final scientific/provenance, manuscript, and build verification for this revision."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zipfile

ROOT=Path('/home/MAA')
REV=ROOT/'reports/tvc_revision_20261022'
PAPER=ROOT/'sn-article-template'
ORIGINAL=ROOT/'reports/independent_multibench_20261022'


def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert read(REV/'additional_comparisons.json')['status']=='complete'
    audit=read(REV/'reproducibility_bundle/AUDIT_RESULT.json')
    assert audit['passed'] and audit['total_saved_answers_rescored']==39079
    assert read(REV/'matched_control/status.json')['checkpoint_unchanged']
    parameter_audit=read(REV/'parameter_audit.json')
    assert parameter_audit['full']['total']==466752 and parameter_audit['bottleneck']['total']==466146
    encoder_hash=digest(ROOT/'runs/maa_full_4090/seed42/best_adapter.pth')
    for p in (ORIGINAL/'protocols').glob('*.json'):
        protocol=read(p)
        assert digest(ROOT/'scripts/paper_multibench_evaluate.py')==protocol['evaluation_source_sha256']
        assert digest(ROOT/'scripts/paper_restoration_models.py')==protocol['restoration_wrapper_sha256']
        assert digest(ORIGINAL/'asset_manifest.json')==protocol['restoration_assets_sha256']
        assert digest(ORIGINAL/'component_provenance.json')==protocol['component_provenance_sha256']
        assert encoder_hash==protocol['encoder_checkpoint_sha256']
    for name,script in [('matched_control','paper_tvc_matched_control.py'),('unadapted_reference','paper_tvc_unadapted_reference.py')]:
        protocol=read(REV/name/'protocol.json')
        assert digest(ROOT/'scripts'/script)==protocol['source_sha256']
        version=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
        predictions=list((REV/name/'predictions').glob('*.json'))
        assert len(predictions)==(2789 if name=='matched_control' else 600)
        for p in predictions:
            row=read(p)
            assert row['version']==version and not row['gold_or_reference_used_for_inference']
            if name=='matched_control':
                assert row['layout']['feature_shape_preserved'] and row['layout']['invalid_positions_unchanged']
    text=(PAPER/'sn-article.tex').read_text()
    supplementary=(PAPER/'supplementary-material.tex').read_text()
    with zipfile.ZipFile(REV/'before_review.zip') as z:before=z.read('sn-article-template/sn-article.tex').decode()
    canonical=lambda s:re.sub(r'\{\\mathbf\{([A-Za-z])\}\}',r'\1',s)
    equations=lambda s:re.findall(r'\\begin\{equation\}.*?\\end\{equation\}',s,re.S)
    assert equations(before)==equations(canonical(text))
    assert len(equations(text))==13
    assert re.findall(r'\\section\{([^}]+)',text)==['Introduction','Related Work','Method','Experiments','Conclusion']
    chapter=text[text.index(r'\section{Experiments}'):text.index(r'\section{Conclusion}')]
    assert chapter.count(r'\subsection{')==5
    assert chapter.count(r'\begin{table}')==5 and chapter.count(r'\begin{figure}')==3
    assert 'MAA' not in chapter and 'MAA' not in text[text.index(r'\section{Conclusion}'):]
    assert len(re.findall(r'\\begin\{figure\}',text))==5
    assert supplementary.count(r'\begin{table}')==11
    assert set(p.name for p in (PAPER/'figures').iterdir())=={
        'system_overview.pdf','native_grid_update.pdf','experiments_recent_comparison.pdf',
        'experiments_design_ablation.pdf','experiments_cross_dataset_corruptions.pdf'}
    abstract=re.search(r'\\abstract\{(.*?)\}\n\\keywords',text,re.S).group(1)
    assert 150<=len(abstract.split())<=250
    keywords=re.search(r'\\keywords\{([^}]+)',text).group(1).split(',')
    assert 4<=len(keywords)<=6
    assert r'\author' not in text and r'\affil' not in text
    assert 'Implementation assistance.' in text[:text.index(r'\section{Experiments}')]
    assert 'Data and Code Availability' in text
    citations={key.strip() for block in re.findall(r'\\cite\{([^}]+)',text) for key in block.split(',')}
    references=set(re.findall(r'@\w+\{([^,]+)',(PAPER/'paper-references.bib').read_text()))
    assert citations==references,(citations-references,references-citations)
    output={}
    for name in ['sn-article','supplementary-material']:
        log=(PAPER/'.build'/(name+'.log')).read_text(errors='replace')
        assert not re.search(r'Overfull \\hbox|undefined references|Citation .*undefined|LaTeX Error|^! ',log,re.M),name
        pdftext=subprocess.check_output(['pdftotext',str(PAPER/(name+'.pdf')),'-'],text=True)
        assert '??' not in pdftext
        assert 'Untouched' in pdftext if name=='sn-article' else 'Bottleneck' in pdftext
        pages=int(re.search(r'^Pages:\s+(\d+)',subprocess.check_output(['pdfinfo',str(PAPER/(name+'.pdf'))],text=True),re.M).group(1))
        output[name]={'pages':pages,'sha256':digest(PAPER/(name+'.pdf'))}
    record={'passed':True,'revision':'TVC content revision, 2026-10-22','format':'existing Springer single-column class retained',
        'author_metadata':'left for user, as requested','original_scientific_sources_unchanged':True,
        'new_control_predictions':2789,'new_untouched_reference_predictions':600,
        'total_answers_independently_rescored':39079,'equations_mathematically_unchanged':13,
        'main_sections':5,'experimental_subsections':5,'main_tables':5,'main_figures':5,
        'supplementary_tables':11,'references_all_cited':len(references),'abstract_words':len(abstract.split()),
        'pdfs':output,'portable_cpu_audit':audit,
        'does_not_claim_uniform_superiority_or_guaranteed_acceptance':True}
    (REV/'FINAL_VERIFICATION.json').write_text(json.dumps(record,indent=2)+'\n')
    (PAPER/'reproducibility/publication_verification.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()
