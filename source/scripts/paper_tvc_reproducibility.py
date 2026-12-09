#!/usr/bin/env python3
"""Package exact saved answers, portable CPU rescoring, source, and adapter weights."""
import csv
import hashlib
import json
from pathlib import Path
import shutil

from scripts.paper_multibench_evaluate import cases, weights, HISTORY, OUT as ORIGINAL
from maa.research_runtime import ResearchRun

ROOT=Path('/home/MAA')
REV=ROOT/'reports/tvc_revision_20261022'
BUNDLE=REV/'reproducibility_bundle'


def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def put(source,name):
    destination=BUNDLE/name
    destination.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,destination)


def main():
    assert read(REV/'additional_comparisons.json')['status']=='complete'
    BUNDLE.mkdir(parents=True,exist_ok=True)
    rows={}
    for p in [ORIGINAL/'verified_predictions.csv',REV/'additional_verified_predictions.csv']:
        with p.open(newline='') as f:
            for row in csv.DictReader(f):
                key=(row['model'],row['condition_id'])
                if key in rows:
                    assert rows[key]['source_sha256']==row['source_sha256']
                    assert rows[key]['answer']==row['answer'] and abs(float(rows[key]['score'])-float(row['score']))<1e-12
                rows[key]=row
    assert len(rows)==37879
    for i,row in enumerate(rows.values()):
        source=Path(row['source_file'])
        assert digest(source)==row['source_sha256']
        name='predictions/'+row['model']+'/'+row['condition_id']+'.json'
        put(source,name)
        row['source_file']=name
        if i%10000==0:print('packaged predictions',i,flush=True)
    with (BUNDLE/'scores.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(next(iter(rows.values()))))
        writer.writeheader();writer.writerows(rows.values())
    (BUNDLE/'manifests').mkdir(exist_ok=True)
    with (BUNDLE/'manifests/evaluation.jsonl').open('w') as f:
        for c in cases():
            relative=c['benchmark']+'/'+Path(c['image_path']).name
            c['original_execution_image_path']=c.pop('image_path')
            c['image_path']='data/'+relative
            f.write(json.dumps(c,ensure_ascii=False)+'\n')
    original_training=HISTORY/'v11_spatial_evidence_repair_s42'
    for name in ['manifest.json','protocol.json','targets_fixed.json']:
        put(original_training/name,'manifests/training_'+name)
    for p in (original_training/'training_targets').glob('*.json'):put(p,'training_targets/'+p.name)
    for source,name in [
        (ORIGINAL/'summary.json','analysis/original_summary.json'),
        (REV/'additional_comparisons.json','analysis/additional_comparisons.json'),
        (ORIGINAL/'asset_manifest.json','provenance/restoration_assets.json'),
        (ORIGINAL/'component_provenance.json','provenance/shared_components.json'),
        (ORIGINAL/'input_pixel_audit.json','provenance/input_pixel_audit.json'),
        (ORIGINAL/'EXPERIMENT_PROTOCOL.md','protocols/original_experiment.md'),
        (ORIGINAL/'ANALYSIS_ADDENDUM.md','protocols/original_analysis_addendum.md'),
        (ORIGINAL/'QUESTION_TYPE_ANALYSIS_REGISTRATION.json','protocols/question_type_registration.json'),
        (REV/'matched_control/protocol.json','protocols/matched_control.json'),
        (REV/'matched_control/training.json','training/matched_control.json'),
        (REV/'matched_control/gradient_audit.json','training/gradient_audit.json'),
        (REV/'unadapted_reference/protocol.json','protocols/unadapted_reference.json'),
        (REV/'unadapted_reference/native_token_parity.json','provenance/unadapted_native_parity.json'),
        (REV/'reference_audit.json','provenance/reference_audit.json'),
        (REV/'parameter_audit.json','provenance/parameter_audit.json'),
        (REV/'plot_environment.json','provenance/revision_plot_environment.json'),
        (ROOT/'scripts/paper_tvc_portable_audit.py','audit_scores.py'),
        (ROOT/'llava/eval/m4c_evaluator.py','scoring/m4c_evaluator.py'),
        (ROOT/'eval/VLMEvalKit/vlmeval/utils/matching_util.py','scoring/matching_util.py'),
        (ROOT/'reports/experiments_section_20261022/artifact_environment.json','provenance/original_environment.json')]:
        put(source,name)
    for p in (ORIGINAL/'protocols').glob('*.json'):put(p,'protocols/primary/'+p.name)
    for p in (ORIGINAL/'efficiency').glob('*.json'):put(p,'efficiency/'+p.name)
    for p in (ORIGINAL/'gqa').glob('*.json'):
        if p.name in ['manifest.json','data_protocol.json','image_sources.json','data_only_status.json','candidate_selection.json']:
            put(p,'manifests/gqa/'+p.name)
    for name in ['confirmation_manifest.json','data_protocol.json','data_sources.json','train_protocol.json','weights_fixed.json']:
        p=HISTORY/'v16_task_supervision_confirmation'/name
        if p.exists():put(p,'manifests/textvqa/'+name)
    put(HISTORY/'v14_rbench_paper_s42/manifest.json','manifests/rbench/manifest.json')
    earlier=HISTORY/'v13_local_repair_val_confirmation_s42'
    put(HISTORY/'official_textvqa_val_confirmation_s42/manifest.json','manifests/earlier_textvqa.json')
    put(earlier/'summary.json','analysis/earlier_textvqa_summary.json')
    put(earlier/'protocol.json','protocols/earlier_textvqa.json')
    for arm,label in [('maa_trained','frozen'),('coarse_no_cross','full_s42')]:
        for p in (earlier/'evaluation'/arm).glob('*.json'):put(p,'earlier_predictions/'+label+'/'+p.name)
    # Preserve exact original source implementations and notices; no large datasets or base models.
    for directory in ['maa','llava']:
        for p in (ROOT/directory).rglob('*.py'):
            if '__pycache__' not in p.parts:put(p,'source/'+str(p.relative_to(ROOT)))
    for p in (ROOT/'scripts').glob('*.py'):
        if p.name.startswith(('paper_','research_v16_','research_v17_')) or p.name in [
            'research_spatial_evidence_repair.py','research_textvqa_probe.py','research_task_anchor.py',
            'research_v15_train_controls.py','research_v15_evaluate_controls.py','research_v15_ref_control.py']:
            put(p,'source/scripts/'+p.name)
    for name in ['research_env.sh','maa_env.sh']:
        put(ROOT/'scripts'/name,'source/scripts/'+name)
    for p in (ROOT/'configs').glob('*.json'):put(p,'source/configs/'+p.name)
    for p in [ROOT/'LICENSE',ROOT/'eval/VLMEvalKit/LICENSE']:
        if p.exists():put(p,'source/notices/'+('LLaVA-LICENSE' if p.parent==ROOT else 'VLMEvalKit-LICENSE'))
    run=ResearchRun()
    put(run.config_path,'provenance/original_execution_config.json')
    weight_files={**weights(),'bottleneck_s42':REV/'matched_control/bottleneck_s42_final.pt',
        'shared_visual_adapter':ROOT/'runs/maa_full_4090/seed42/best_adapter.pth'}
    weight_manifest={}
    for name,p in weight_files.items():
        destination='weights/'+name+'.pt'
        put(p,destination)
        weight_manifest[name]={'file':destination,'sha256':digest(p),'bytes':p.stat().st_size}
    (BUNDLE/'provenance/adapter_weights.json').write_text(json.dumps(weight_manifest,indent=2)+'\n')
    (BUNDLE/'requirements-audit.txt').write_text('numpy>=1.26\ntqdm>=4.66\n')
    (BUNDLE/'README.md').write_text('''# Online Resource 2: experimental reproducibility archive

This archive contains 37,879 distinct saved answers on the 2,789 registered evaluation conditions, plus 1,200 saved answers from the earlier TextVQA cohort, all reference annotations needed to rescore them, exact source/protocol records, shared and residual adapter weights, and numerical summaries. It contains no inference ensemble: the primary proposed result is the arithmetic mean of separately evaluated seeds 42, 43, and 44. The additional matched bottleneck has one seed (42).

## Portable saved-answer audit

Install the two small CPU dependencies with `python -m pip install -r requirements-audit.txt`, then run `python audit_scores.py` from this directory. The audit needs no GPU, model, network access, or original absolute paths. It verifies file hashes, independently rescores every saved answer, reproduces original and additional metric cells, image-group bootstrap intervals, the 12 primary sign-permutation tests and Holm correction, and the additional paired comparisons. Its output is `AUDIT_RESULT.json`.

## Inputs and full model execution

`manifests/evaluation.jsonl` lists every question, reference, corruption recipe, generation seed, image hash, and portable image alias. TextVQA images/annotations come from https://textvqa.org/dataset/ and https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip ; GQA images come from https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip ; the R-Bench release is linked at https://github.com/Q-Future/R-Bench . Download images and the original base VLM/CLIP/restoration weights from their original distributions. Asset hashes and fixed source revisions are in `provenance/` and `protocols/`. These large third-party inputs are not bundled.

`weights/` contains the fixed inherited visual adapter, the three complete residual modules, the feature/loss/structural controls, and the new bottleneck. Physical parameter counts and the separate prior visual-adaptation cost are stated in the manuscript. `training_targets/` preserves the fixed training answer tokens. The source snapshot retains original copyright notices and method attribution.

The GPU research drivers in `source/` are exact execution snapshots from the original `/home/MAA` layout and reference historical report/configuration paths. They are provenance and implementation records, not a turnkey installer: full re-execution requires configuring those data/model/report paths and the original environment. Use the manifests and hashes to check relocated inputs; the portable CPU audit above is independent of those historical paths. Historical code/source keys retain their original names to preserve hashes.

## Scope

TextVQA and R-Bench were observed during development. The additional architectural control was fixed after the previous results were known and is exploratory. The primary family remains four restorers times three corrupted/Dis tasks; the new controls are not silently added to, or used to redefine, that family. Subsets are not full official leaderboard evaluations. All positive, zero, and negative results are retained.
''')
    checksums={str(p.relative_to(BUNDLE)):digest(p) for p in BUNDLE.rglob('*') if p.is_file() and p.name not in ['checksums.json','AUDIT_RESULT.json']}
    (BUNDLE/'checksums.json').write_text(json.dumps(checksums,indent=2)+'\n')
    print(json.dumps({'status':'packaged','saved_answers':len(rows),'checksummed_files':len(checksums),
        'bytes':sum(p.stat().st_size for p in BUNDLE.rglob('*') if p.is_file())},indent=2))


if __name__=='__main__':main()
