#!/usr/bin/env python3
"""Evaluate both fixed local controls with the unchanged V14 MCQ protocol."""
import json
import random
import sys
import time

import numpy as np
import torch

from maa.generation import extract_generated_tokens
from maa.rbench_protocol import paired_stats,score_response
from maa.research_inference import visual_override
from maa.research_runtime import ROOT,atomic_json,digest_file,now
from maa.v15_runtime import freeze,NAME
from scripts.research_v15_ref_control import Study as RefStudy


ARMS=['local_no_anchor','local_full_anchor']


class Study(RefStudy):
    def __init__(self):
        super().__init__()
        fixed=json.loads((self.reports/'controls_fixed.json').read_text())
        assert all(digest_file(self.storage/(a+'_final.pt'))==fixed['checkpoint_sha256'][a] for a in ARMS)
        self.protocol,self.version=freeze(self.run,'evaluation',{
            'control_weights_fixed_sha256':digest_file(self.reports/'controls_fixed.json'),
            'V14_protocol_sha256':digest_file(self.old_reports/'protocol.json'),
            'ref_control_protocol_sha256':digest_file(self.reports/'ref_control_protocol.json'),
            'arms':ARMS,'n_per_arm':989,'same_V14_question_seeds':True,
            'predefined_inference_replay_cases':6,'primary_mechanism_comparisons':'existing coarse vs local_no_anchor and local_full_anchor on Dis',
            'inferential_note':'supplementary analysis after observed RBench; no independent-test claim',
            'paid_API_calls':0},['scripts/research_v15_evaluate_controls.py','scripts/research_v15_ref_control.py',
                'scripts/research_rbench_paper.py','maa/v15_runtime.py','maa/rbench_protocol.py','maa/spatial_evidence_repair.py'])
        self.budget=self.storage/'control_evaluation_attempt_counter.json'
        self.calls=json.loads(self.budget.read_text())['calls'] if self.budget.exists() else 0

    def event(self,stage,**details):
        self.run.event('V15_control_'+stage,study_id=NAME,evaluation_version=self.version,**details)

    def check(self):
        self.run.resource_check();assert time.monotonic()-self.started<21600
        assert self.calls<2100

    def select(self,name):
        super().select(name)
        if name in ARMS:
            state=torch.load(self.storage/(name+'_final.pt'),map_location='cpu',weights_only=True)
            self.module.load_state_dict(state['module'],strict=True);self.module.eval()

    @torch.inference_mode()
    def generate(self,c,inputs,features=None,raw=False):
        assert features is not None and not raw
        self.check();self.run.reserve_generation({'study_id':NAME,'phase':'control_evaluation','condition_id':c['condition_id']})
        self.calls+=1;atomic_json(self.budget,{'utc':now(),'calls':self.calls,'limit':2100})
        seed=c['generation_seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        with visual_override(self.model,features=features):
            output=self.model.generate(inputs['ids'],images=inputs['pixels'],image_sizes=inputs['image_sizes'],
                attention_mask=torch.ones_like(inputs['ids']),do_sample=True,temperature=.2,num_beams=1,
                max_new_tokens=1024,use_cache=True,pad_token_id=self.engine.tokenizer.eos_token_id)
        tokens=extract_generated_tokens(output,inputs['ids'])
        return {'answer':self.engine.tokenizer.batch_decode(tokens,skip_special_tokens=True)[0].strip(),
                'token_ids':tokens[0].tolist(),'generated_tokens':tokens.shape[-1],'at_length_limit':tokens.shape[-1]>=1024}

    def replay(self):
        path=self.reports/'control_native_replay.json'
        if path.exists():assert json.loads(path.read_text())['status']=='passed';return
        from llava.mm_utils import get_anyres_image_grid_shape
        chosen={}
        for c in self.cases:
            if c['dataset']!='R-Bench-Dis':continue
            g=get_anyres_image_grid_shape(c['signature']['size'],self.model.config.image_grid_pinpoints,336)
            chosen.setdefault(1+g[0]*g[1],c)
        checks=[]
        for arm in ARMS:
            self.select(arm)
            for views,c in sorted(chosen.items()):
                inputs=self.inputs(c);features,_=self.repaired(c,inputs,zero=True)
                actual=self.generate(c,inputs,features)
                expected=json.loads((self.old_reports/'evaluation/maa_trained'/(c['condition_id']+'.json')).read_text())
                assert actual['token_ids']==expected['result']['token_ids']
                checks.append({'arm':arm,'views':views,'zero_output_tokens_equal':True})
        atomic_json(path,{'utc':now(),'status':'passed','checks':checks})

    @torch.inference_mode()
    def evaluate(self,arm):
        self.select(arm);directory=self.reports/'evaluation'/arm;directory.mkdir(parents=True,exist_ok=True)
        torch.cuda.reset_peak_memory_stats()
        for i,c in enumerate(self.cases):
            path=directory/(c['condition_id']+'.json')
            if path.exists():assert json.loads(path.read_text())['version_id']==self.version;continue
            inputs=self.inputs(c);torch.cuda.synchronize();started=time.perf_counter()
            features,_=self.repaired(c,inputs);result=self.generate(c,inputs,features)
            torch.cuda.synchronize();seconds=time.perf_counter()-started
            score=score_response(result['answer'],c['options'],c['gold'],self.matcher)
            atomic_json(path,{'version_id':self.version,'model':arm,'dataset':c['dataset'],'condition_id':c['condition_id'],
                'index':c['index'],'question':c['question'],'options':c['options'],'gold':c['gold'],
                'result':result,**score,'generation_seed':c['generation_seed'],
                'generation_seconds_excluding_input_preprocessing':seconds,'gold_or_clean_image_used_by_model':False})
            if i%10==0 or i+1==len(self.cases):self.event('evaluate',model=arm,dataset=c['dataset'],completed=i+1,total=len(self.cases))
        atomic_json(self.reports/(arm+'_resources.json'),{'peak_allocated_bytes':torch.cuda.max_memory_allocated()})

    def summary(self):
        metrics={};comparisons={};text='# V15：同结构局部锚定消融\n\n'
        text+='所有新控制均为固定最终权重，使用原 V14 问题、提示、逐题种子与免费评分。R-Bench 已观察过，此处是补充实验。\n\n'
        for dataset in ['R-Bench-Dis','R-Bench-Ref']:
            cases=[c for c in self.cases if c['dataset']==dataset]
            models=['maa_official','maa_trained','local_repair']+ARMS
            values={}
            for model in models:
                origin=self.reports if model in ARMS or (model=='maa_trained' and dataset=='R-Bench-Ref') else self.old_reports
                rows=[json.loads((origin/'evaluation'/model/(c['condition_id']+'.json')).read_text()) for c in cases]
                values[model]=[r['correct'] for r in rows]
            metrics[dataset]={a:{'correct':sum(v),'total':len(v),'accuracy':sum(v)/len(v)} for a,v in values.items()}
            comparisons[dataset]={a:paired_stats(cases,values['local_repair'],v) for a,v in values.items() if a!='local_repair'}
            text+=f'## {dataset}\n\n| 方法 | 正确率 |\n| --- | ---: |\n'
            for a,m in metrics[dataset].items():text+=f"| {a} | {m['correct']}/{m['total']} = {100*m['accuracy']:.2f}% |\n"
            text+='\n'
            for a in ARMS:
                stat=comparisons[dataset][a];lo,hi=stat['image_group_95_interval_pp']
                text+=f"- 原粗尺度候选相对 {a}：{stat['gain_pp']:+.2f} pp，95%区间 [{lo:+.2f}, {hi:+.2f}]。\n"
            text+='\n'
        positive=all(comparisons['R-Bench-Dis'][a]['two_primary_comparisons_97_5_interval_pp'][0]>0 for a in ARMS)
        result={'utc':now(),'status':'completed','metrics':metrics,'coarse_candidate_comparisons':comparisons,
            'both_Dis_anchor_controls_simultaneous_intervals_positive':positive,
            'multiple_training_seeds_completed':False,'new_independent_test_completed':False,
            'publication_readiness':'not established; causal result and replication must be assessed',
            'phase_budget':json.loads((self.storage/'generation_budget.json').read_text()),'paid_API_calls':0}
        atomic_json(self.reports/'summary.json',result)
        text+='只有单个训练种子；置信区间、消融结果和独立任务均应完整保留，不将最高分控制替换为原候选。\n'
        (self.reports/'FINAL_REPORT.md').write_text(text)
        self.event('complete',status='completed_local_anchor_controls',report=str(self.reports/'FINAL_REPORT.md'))

    def main(self):
        self.load();self.replay()
        for arm in ARMS:self.evaluate(arm)
        self.summary()


if __name__=='__main__':Study().main()
