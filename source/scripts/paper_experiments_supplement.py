#!/usr/bin/env python3
"""Frozen-checkpoint interventions and missing R-Bench baseline; no history edits.

Inference interventions are sensitivity diagnostics, not retrained ablations.
All new records, including the call ledger, live under the workspace.
"""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from llava.eval.m4c_evaluator import TextVQAAccuracyEvaluator
from llava.mm_utils import get_anyres_image_grid_shape
from maa.generation import extract_generated_tokens
from maa.research_data import corrupt
from maa.research_inference import visual_override
from maa.research_runtime import atomic_json, deterministic, digest_file, now
from maa.rbench_protocol import score_response, load_matcher
from maa.spatial_evidence_repair import global_correspondence
from maa.task_anchor import without_maa
from maa.token_repair import anyres_patch_layout
from scripts.research_rbench_paper import Study as NativeStudy
from scripts.research_spatial_evidence_repair import native_clip_layout

ROOT = Path('/home/MAA')
HISTORY = ROOT/'reports/maa_token_repair/20261017T091504Z_prototype_s42'
OUT = ROOT/'reports/experiments_section_20261022'


class Supplement(NativeStudy):
    def __init__(self):
        OUT.mkdir(exist_ok=True, parents=True)
        self.run = SimpleNamespace(config={'base_model_path': str(ROOT/'models/llava-v1.6-mistral-7b')})
        self.paths = {
            'maa_trained': ROOT/'runs/maa_full_4090/seed42/best_adapter.pth',
            'maa_official': ROOT/'checkpoints/maa_official/maa.pth',
            'repair': Path(json.loads((HISTORY/'v16_task_supervision_confirmation/weights_fixed.json').read_text())['weights']['coarse_s42']['path'])}
        manifest = HISTORY/'v16_task_supervision_confirmation/confirmation_manifest.json'
        rbench = HISTORY/'v14_rbench_paper_s42/manifest.json'
        self.text = json.loads(manifest.read_text())
        self.cases = self.text['noisy']
        self.ref = [c for c in json.loads(rbench.read_text())['questions'] if c['dataset']=='R-Bench-Ref']
        unique = {c['group_id']: c for c in self.cases}
        groups = sorted(unique, key=lambda s: hashlib.sha256(('paper_q_donor_v1:'+s).encode()).hexdigest())
        donors = {g: unique[groups[(i+1) % len(groups)]] for i,g in enumerate(groups)}
        self.donors = donors
        self.protocol = {
            'created_utc': now(), 'seed':42,
            'text_manifest_sha256':digest_file(manifest), 'rbench_manifest_sha256':digest_file(rbench),
            'checkpoint_sha256':{k:digest_file(v) for k,v in self.paths.items()},
            'source_sha256':digest_file(__file__),
            'text_conditions':len(self.cases), 'text_groups':len(groups),
            'arms':['question_derangement','center_only_convolution'],
            'question_derangement':'hash-ordered cyclic donor from another image group; only residual-module question replaced; original LLM prompt retained',
            'center_only_convolution':'zero eight off-center spatial weights, retain learned center, bias and all other branches',
            'donors':{g:c['condition_id'] for g,c in donors.items()},
            'text_decode':{'do_sample':False,'max_new_tokens':32,'num_beams':1,'no_external_OCR':True},
            'suffix':'\nAnswer the question using a single word or short phrase.',
            'baseline_ref_conditions':len(self.ref),
            'rbench_decode':{'temperature':0.2,'max_new_tokens':1024,'num_beams':1,'seed':'unchanged per-question manifest seed'},
            'scoring':'original TextVQA evaluator and original R-Bench local matcher',
            'interpretation':'post hoc fixed-checkpoint sensitivity; no retraining, tuning, checkpoint or test-sample selection',
            'max_calls':2100,'max_seconds':10800,'paid_API_calls':0}
        p=OUT/'supplement_protocol.json'
        if p.exists():
            old=json.loads(p.read_text())
            assert {k:v for k,v in old.items() if k!='created_utc'}=={k:v for k,v in self.protocol.items() if k!='created_utc'}
            self.protocol=old
        else: atomic_json(p,self.protocol)
        self.version=hashlib.sha256(json.dumps(self.protocol,sort_keys=True).encode()).hexdigest()
        self.started=time.monotonic()
        self.scorer=TextVQAAccuracyEvaluator()
        self.matcher=load_matcher()
        self.ledger=OUT/'generation_calls.jsonl'
        self.calls=len(self.ledger.read_text().splitlines()) if self.ledger.exists() else 0

    def event(self, stage, **details):
        record={'utc':now(),'stage':stage,**details}
        atomic_json(OUT/'supplement_status.json',record)
        print(json.dumps(record),flush=True)

    def reserve(self, arm, c):
        assert self.calls < self.protocol['max_calls']
        assert time.monotonic()-self.started < self.protocol['max_seconds']
        with self.ledger.open('a') as stream:
            stream.write(json.dumps({'utc':now(),'arm':arm,'condition_id':c['condition_id'],'version':self.version})+'\n')
        self.calls+=1

    @torch.inference_mode()
    def answer(self, inputs, arm, c, features=None, mcq=False):
        self.reserve(arm,c)
        if mcq:
            seed=c['generation_seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        kwargs={'do_sample':True,'temperature':.2} if mcq else {'do_sample':False,'temperature':None,'top_p':None}
        with without_maa(self.model) if arm=='vlm_base' else nullcontext():
            with visual_override(self.model,features=features) if features is not None else nullcontext():
                out=self.model.generate(inputs['ids'],images=inputs['pixels'],image_sizes=inputs['image_sizes'],
                    attention_mask=torch.ones_like(inputs['ids']),num_beams=1,max_new_tokens=1024 if mcq else 32,
                    use_cache=True,pad_token_id=self.engine.tokenizer.eos_token_id,**kwargs)
        tokens=extract_generated_tokens(out,inputs['ids'])
        return {'answer':self.engine.tokenizer.batch_decode(tokens,skip_special_tokens=True)[0].strip(),
                'token_ids':tokens[0].tolist(),'generated_tokens':tokens.shape[-1]}

    def question(self, text):
        ids=self.engine.tokenizer.encode(text,add_special_tokens=False)
        return self.model.get_input_embeddings()(torch.tensor(ids,device='cuda')).float().mean(0)

    @torch.inference_mode()
    def text_experiment(self):
        self.select('maa_trained')
        spatial=self.module.spatial.weight.detach().clone()
        center=spatial.clone();center.zero_();center[:,:,1,1]=spatial[:,:,1,1]
        parity=[]
        for i,c in enumerate(self.cases):
            paths={a:OUT/'predictions'/a/(c['condition_id']+'.json') for a in self.protocol['arms']}
            if all(p.exists() for p in paths.values()) and i>=4:continue
            with Image.open(c['image_path']) as im:im=corrupt(im.convert('RGB'),c['corruption'])
            assert hashlib.sha256(im.tobytes()).hexdigest()==c['corrupted_rgb_sha256']
            inputs=self.engine.inputs(im,c['question']+self.protocol['suffix'])
            pixels=inputs['pixels']
            pixels=torch.cat(pixels) if isinstance(pixels,list) else pixels.flatten(0,1) if pixels.ndim==5 else pixels
            f=self.model.get_vision_tower()(pixels)
            _,valid=anyres_patch_layout(im.size,self.model.config,len(f),'cuda')
            grid=get_anyres_image_grid_shape(im.size,self.model.config.image_grid_pinpoints,336)
            coords,_=global_correspondence(im.size,grid,device='cuda')
            q=self.question(c['question'])
            if i<4:
                self.module.spatial.weight.copy_(spatial)
                with torch.autocast('cuda',dtype=torch.bfloat16):value=self.module(f,q,valid,coords,use_cross_view=False)
                result=self.answer(inputs,'parity_full',c,native_clip_layout(value))
                expected=json.loads((HISTORY/'v16_task_supervision_confirmation/confirmation_evaluation/coarse_s42'/(c['condition_id']+'.json')).read_text())
                assert result['token_ids']==expected['result']['token_ids'],c['condition_id']
                parity.append(c['condition_id'])
            for arm,path in paths.items():
                if path.exists():
                    assert json.loads(path.read_text())['version']==self.version
                    continue
                self.module.spatial.weight.copy_(center if arm=='center_only_convolution' else spatial)
                actual_q=self.question(self.donors[c['group_id']]['question']) if arm=='question_derangement' else q
                with torch.autocast('cuda',dtype=torch.bfloat16):value=self.module(f,actual_q,valid,coords,use_cross_view=False)
                result=self.answer(inputs,arm,c,native_clip_layout(value))
                score=self.scorer._compute_answer_scores(c['answers']).get(self.scorer.answer_processor(result['answer']),0.)
                atomic_json(path,{'version':self.version,'arm':arm,'condition_id':c['condition_id'],'group_id':c['group_id'],
                    'question_donor':self.donors[c['group_id']]['condition_id'] if arm=='question_derangement' else None,
                    'result':result,'score':score,'labels_used_for_inference':False})
            if i%20==0:self.event('text_interventions',completed=i+1,total=len(self.cases),calls=self.calls)
        self.module.spatial.weight.copy_(spatial)
        atomic_json(OUT/'native_parity.json',{'passed':True,'condition_ids':parity,'comparison':'full checkpoint exact generated token equality with V16'})

    @torch.inference_mode()
    def rbench_baseline(self):
        self.select('maa_trained')
        for i,c in enumerate(self.ref):
            path=OUT/'predictions/vlm_base_ref'/(c['condition_id']+'.json')
            if path.exists():
                assert json.loads(path.read_text())['version']==self.version
                continue
            inputs=self.inputs(c)
            result=self.answer(inputs,'vlm_base',c,mcq=True)
            score=score_response(result['answer'],c['options'],c['gold'],self.matcher)
            atomic_json(path,{'version':self.version,'arm':'vlm_base','condition_id':c['condition_id'],
                'group_id':c['group_id'],'generation_seed':c['generation_seed'],'result':result,**score})
            if i%20==0:self.event('rbench_base_ref',completed=i+1,total=len(self.ref),calls=self.calls)

    def main(self):
        self.load();self.text_experiment();self.rbench_baseline()
        self.event('completed',calls=self.calls,seconds=time.monotonic()-self.started,
                   historical_checkpoints_unchanged=all(digest_file(v)==self.protocol['checkpoint_sha256'][k] for k,v in self.paths.items()))


if __name__=='__main__':
    study=Supplement()
    try:study.main()
    except BaseException as error:
        study.event('failed',error=repr(error));raise
