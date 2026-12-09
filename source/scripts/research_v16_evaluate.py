#!/usr/bin/env python3
"""Fixed-weight repeated-seed MCQ and unopened TextVQA confirmation."""
from contextlib import nullcontext
import hashlib
import json
import random
import subprocess
import time

import numpy as np
from PIL import Image
import torch

from llava.eval.m4c_evaluator import TextVQAAccuracyEvaluator
from llava.mm_utils import get_anyres_image_grid_shape
from maa.generation import extract_generated_tokens
from maa.rbench_protocol import score_response
from maa.research_data import corrupt
from maa.research_inference import visual_override
from maa.research_runtime import ROOT,atomic_json,digest_file,now
from maa.task_anchor import without_maa
from maa.v16_runtime import PhaseRun,freeze,NAME
from scripts.research_rbench_paper import Study as OriginalBenchmark

NEW=['coarse_s43','coarse_s44','feature_only_s42']
TEXT_MODELS=['vlm_base','maa_official','maa_trained','coarse_s42']+NEW


class Study(OriginalBenchmark):
    def __init__(self):
        super().__init__();self.old_reports=self.reports;self.rbench_cases=self.cases
        self.run=PhaseRun();self.reports=self.run.phase_reports;self.storage=self.run.phase_storage
        fixed=self.reports/'weights_fixed.json';self.weights=json.loads(fixed.read_text())['weights']
        assert all(digest_file(v['path'])==v['sha256'] for v in self.weights.values())
        data=self.reports/'confirmation_manifest.json';self.text=json.loads(data.read_text())
        assert len(self.text['groups'])==400 and self.text['model_calls_at_preparation']==0
        self.text_cases=[('noisy',c) for c in self.text['noisy']]+[('clean',c) for c in self.text['clean']]
        self.scorer=TextVQAAccuracyEvaluator()
        self.protocol,self.version=freeze(self.run,'evaluation',{
            'weights_fixed_sha256':digest_file(fixed),'confirmation_manifest_sha256':digest_file(data),
            'data_protocol_sha256':digest_file(self.reports/'data_protocol.json'),
            'RBench_V14_protocol_sha256':digest_file(self.old_reports/'protocol.json'),
            'models_on_RBench':NEW,'models_on_new_TextVQA':TEXT_MODELS,
            'RBench_decode':'unchanged V14 per-question hash seed, temp0.2,max1024,num_beams1',
            'TextVQA_decode':'native greedy,max32,num_beams1; original ten-answer soft scoring; no OCR context',
            'TextVQA_suffix':'\nAnswer the question using a single word or short phrase.',
            'primary_confirmation':'mean of the three fixed candidate seeds vs own MAA on new noisy TextVQA',
            'matched_task_control':'candidate seed42 vs feature-only seed42, same coarse anchor/identity',
            'base_MAA_training_seed_variation_tested':False,
            'new_confirmation_selected_before_predictions':True,'RBench_previously_observed':True,
            'formal_generation_calls':11367,'maximum_phase_calls':12000,'paid_API_calls':0},
            ['scripts/research_v16_evaluate.py','scripts/research_v16_summarize.py','maa/v16_runtime.py',
             'scripts/research_rbench_paper.py','maa/research_inference.py','maa/research_data.py',
             'maa/rbench_protocol.py','maa/spatial_evidence_repair.py','llava/eval/m4c_evaluator.py'])
        self.counter=self.storage/'evaluation_attempt_counter.json'
        self.calls=json.loads(self.counter.read_text())['calls'] if self.counter.exists() else 0

    def event(self,stage,**details):
        self.run.event('V16_'+stage,study_id=NAME,evaluation_version=self.version,new_generation_attempts=self.calls,**details)

    def check(self):
        self.run.resource_check();assert time.monotonic()-self.started<43200
        assert self.calls<12000

    def select(self,name):
        super().select(name)
        if name in self.weights:
            state=torch.load(self.weights[name]['path'],map_location='cpu',weights_only=True)
            self.module.load_state_dict(state['module'],strict=True);self.module.eval()

    def text_inputs(self,c):
        with Image.open(c['image_path']) as image:image=image.convert('RGB')
        if c['corruption']['name']!='clean':image=corrupt(image,c['corruption'])
        expected=c.get('corrupted_rgb_sha256') or c['rgb_sha256']
        assert hashlib.sha256(image.tobytes()).hexdigest()==expected
        return self.engine.inputs(image,c['question']+self.protocol['TextVQA_suffix'])

    @torch.inference_mode()
    def generate_case(self,name,c,inputs,features=None,mcq=False):
        self.check();self.run.reserve_generation({'study_id':NAME,'model':name,'kind':'RBench' if mcq else 'TextVQA',
            'condition_id':c['condition_id'],'max_new_tokens':1024 if mcq else 32})
        self.calls+=1;atomic_json(self.counter,{'utc':now(),'calls':self.calls,'limit':12000})
        if mcq:
            seed=c['generation_seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        kwargs={'do_sample':True,'temperature':.2} if mcq else {'do_sample':False,'temperature':None,'top_p':None}
        with without_maa(self.model) if name=='vlm_base' else nullcontext():
            with visual_override(self.model,features=features) if features is not None else nullcontext():
                out=self.model.generate(inputs['ids'],images=inputs['pixels'],image_sizes=inputs['image_sizes'],
                    attention_mask=torch.ones_like(inputs['ids']),num_beams=1,max_new_tokens=1024 if mcq else 32,
                    use_cache=True,pad_token_id=self.engine.tokenizer.eos_token_id,**kwargs)
        tokens=extract_generated_tokens(out,inputs['ids'])
        return {'answer':self.engine.tokenizer.batch_decode(tokens,skip_special_tokens=True)[0].strip(),
                'token_ids':tokens[0].tolist(),'generated_tokens':tokens.shape[-1],
                'at_length_limit':tokens.shape[-1]>=(1024 if mcq else 32)}

    def smoke(self):
        path=self.reports/'inference_native_parity.json'
        if path.exists():assert json.loads(path.read_text())['status']=='passed';return
        self.select('coarse_s42');checks=[];chosen={}
        for c in self.rbench_cases:
            if c['dataset']!='R-Bench-Dis':continue
            g=get_anyres_image_grid_shape(c['signature']['size'],self.model.config.image_grid_pinpoints,336)
            chosen.setdefault(1+g[0]*g[1],c)
        for views,c in sorted(chosen.items()):
            inputs=self.inputs(c);features,_=self.repaired(c,inputs,zero=True)
            actual=self.generate_case('coarse_s42',c,inputs,features,mcq=True)
            expected=json.loads((self.old_reports/'evaluation/maa_trained'/(c['condition_id']+'.json')).read_text())
            assert actual['token_ids']==expected['result']['token_ids']
            checks.append({'dataset':'RBench','views':views,'zero_residual_tokens_equal':True})
        chosen={}
        for c in self.text['clean']:
            g=get_anyres_image_grid_shape(c['signature']['size'] if 'signature' in c else self.text_size(c),self.model.config.image_grid_pinpoints,336)
            chosen.setdefault(1+g[0]*g[1],c)
        for views,c in sorted(chosen.items()):
            inputs=self.text_inputs(c);features,_=self.repaired(c,inputs,zero=True)
            native=self.generate_case('maa_trained',c,inputs)
            replay=self.generate_case('coarse_s42',c,inputs,features)
            assert native['token_ids']==replay['token_ids']
            checks.append({'dataset':'new_TextVQA','views':views,'zero_residual_tokens_equal':True})
        atomic_json(path,{'utc':now(),'status':'passed','checks':checks,'weights_changed':False})
        self.event('inference_P1',status='passed_native_parity')

    def text_size(self,c):
        with Image.open(c['image_path']) as image:return image.size

    @torch.inference_mode()
    def evaluate_model(self,name,mcq):
        self.select(name);self.model.eval();directory=self.reports/('rbench_evaluation' if mcq else 'confirmation_evaluation')/name
        directory.mkdir(parents=True,exist_ok=True)
        cases=[(c['dataset'],c) for c in self.rbench_cases] if mcq else self.text_cases
        torch.cuda.reset_peak_memory_stats()
        for i,(role,c) in enumerate(cases):
            path=directory/(c['condition_id']+'.json')
            if path.exists():assert json.loads(path.read_text())['version_id']==self.version;continue
            inputs=self.inputs(c) if mcq else self.text_inputs(c)
            torch.cuda.synchronize();started=time.perf_counter();features=None
            if name in self.weights:features,_=self.repaired(c,inputs)
            result=self.generate_case(name,c,inputs,features,mcq=mcq)
            torch.cuda.synchronize();seconds=time.perf_counter()-started
            score=score_response(result['answer'],c['options'],c['gold'],self.matcher) if mcq else {
                'score':self.scorer._compute_answer_scores(c['answers']).get(self.scorer.answer_processor(result['answer']),0.)}
            atomic_json(path,{'version_id':self.version,'model':name,'role':role,'condition_id':c['condition_id'],
                'condition':c,'result':result,**score,'seconds_excluding_preprocessing':seconds,
                'gold_clean_or_external_OCR_used_by_model':False})
            if i%16==0 or i+1==len(cases):self.event('evaluate',benchmark='RBench' if mcq else 'new_TextVQA',
                model=name,role=role,completed=i+1,total=len(cases))
        atomic_json(self.reports/((name+'_rbench_resources.json') if mcq else (name+'_confirmation_resources.json')),
            {'utc':now(),'peak_allocated_bytes':torch.cuda.max_memory_allocated()})

    def main(self):
        self.load();self.smoke()
        for name in NEW:self.evaluate_model(name,mcq=True)
        for name in TEXT_MODELS:self.evaluate_model(name,mcq=False)
        total=sum(len(list((self.reports/k).glob('*/*.json'))) for k in ['rbench_evaluation','confirmation_evaluation'])
        assert total==11367
        subprocess.run(['/root/autodl-tmp/maa_full_4090/envs/maa_eval/bin/python',
            str(ROOT/'scripts/research_v16_summarize.py')],cwd=ROOT,check=True)
        self.event('evaluation_complete',status='completed',formal_answers=total)


if __name__=='__main__':Study().main()
