#!/usr/bin/env python3
"""Training-only OCR degradation probe using fixed existing checkpoints."""
from collections import defaultdict
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from llava.eval.m4c_evaluator import TextVQAAccuracyEvaluator
from maa.checkpoint import load_maa_adapter_state
from maa.modeling import inject_maa_adapters
from maa.research_data import corrupt
from maa.research_inference import ResearchInference
from maa.research_runtime import ResearchRun, ROOT, atomic_json, deterministic, digest_file, now
from maa.task_anchor import without_maa
from maa.token_repair import TokenRepair


NAME='v10_textvqa_probe_s42'
ARMS=['maa_trained','maa_official','vlm_base','raw_repair_one','raw_repair_five','maa_repair_five']


def intervals(cases, differences):
    groups=defaultdict(list)
    for c,d in zip(cases,differences):groups[c['group_id']].append(d)
    sums=np.array([sum(v) for v in groups.values()]);counts=np.array([len(v) for v in groups.values()])
    draws=np.random.default_rng(42).integers(0,len(groups),(5000,len(groups)))
    values=100*sums[draws].sum(1)/counts[draws].sum(1)
    return np.quantile(values,[.025,.975]).tolist()


class Probe:
    def __init__(self):
        self.run=ResearchRun();self.reports=self.run.reports/NAME;self.storage=self.run.run/NAME
        self.storage.mkdir(exist_ok=True)
        data=self.reports/'manifest.json';self.manifest=json.loads(data.read_text())
        self.paths={'maa_trained':ROOT/'runs/maa_full_4090/seed42/best_adapter.pth',
                    'maa_official':ROOT/'checkpoints/maa_official/maa.pth',
                    'repair_one':self.run.run/'refiner_checkpoint.pt',
                    'repair_five':self.run.run/'duration_ablation/best_checkpoint.pt'}
        self.protocol={'utc':now(),'study_id':NAME,'exploratory_official_train_only':True,
                       'manifest_sha256':digest_file(data),'arms':ARMS,
                       'plan_sha256':digest_file(ROOT/'MAA_文字证据退化_可行性验证方案_v10.md'),
                       'checkpoint_sha256':{k:digest_file(v) for k,v in self.paths.items()},
                       'generation_limit':2400,'process_seconds':14400,'additional_storage_bytes':2*1024**3,
                       'decode':{'do_sample':False,'num_beams':1,'max_new_tokens':32},
                       'suffix':'\nAnswer the question using a single word or short phrase.',
                       'repair_action':{'strength':1.,'fraction':1.},
                       'metric':'unchanged repository TextVQAAccuracyEvaluator / EvalAIAnswerProcessor, ten human answers',
                       'sources':{n:digest_file(ROOT/n) for n in ['scripts/research_textvqa_probe.py',
                            'llava/eval/m4c_evaluator.py','maa/research_inference.py','maa/research_data.py',
                            'maa/task_anchor.py','maa/token_repair.py','maa/modeling.py','maa/checkpoint.py']}}
        pp=self.reports/'protocol.json'
        if pp.exists():
            old=json.loads(pp.read_text())
            assert {k:v for k,v in old.items() if k!='utc'}=={k:v for k,v in self.protocol.items() if k!='utc'}
            self.protocol=old
        else:
            atomic_json(pp,self.protocol)
            for name in self.protocol['sources']:
                out=self.reports/'source_snapshot'/name;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes((ROOT/name).read_bytes())
        self.version=hashlib.sha256(json.dumps(self.protocol,sort_keys=True).encode()).hexdigest()
        self.started=time.monotonic();self.budget=self.storage/'budget.json'
        self.calls=json.loads(self.budget.read_text())['calls'] if self.budget.exists() else 0
        self.cases=[('noisy',c,False) for c in self.manifest['noisy']]+[('clean',c,True) for c in self.manifest['clean']]
        self.scorer=TextVQAAccuracyEvaluator()

    def event(self,stage,**details):
        self.run.event('V10_'+stage,study_id=NAME,new_generation_attempts=self.calls,**details)

    def check(self):
        self.run.resource_check()
        assert self.calls<2400 and time.monotonic()-self.started<14400
        assert sum(p.stat().st_size for p in self.storage.rglob('*') if p.is_file())<2*1024**3

    def load(self):
        deterministic(42);self.event('load')
        self.engine=ResearchInference(self.run.config['base_model_path'])
        inject_maa_adapters(self.engine.model.get_vision_tower())
        self.engine.model.get_vision_tower().to(device='cuda',dtype=torch.float16)
        self.variant=None;self.select('maa_trained')
        self.repair={}
        for label in ('repair_one','repair_five'):
            module=TokenRepair().cuda().eval().requires_grad_(False)
            state=torch.load(self.paths[label],map_location='cpu',weights_only=True)
            module.load_state_dict(state['R_D'],strict=True);self.repair[label]=module

    def select(self,label):
        target='maa_official' if label=='maa_official' else 'maa_trained'
        if target!=self.variant:
            missing,unexpected=load_maa_adapter_state(self.engine.model,str(self.paths[target]),map_location='cpu',strict=False)
            assert not unexpected and not any('.maa_adapter.' in k for k in missing)
            self.engine.model.requires_grad_(False).eval();self.variant=target

    def inputs(self,c,clean=False):
        with Image.open(c['image_path']) as image:image=image.convert('RGB')
        if not clean:image=corrupt(image,c['corruption'])
        key='rgb_sha256' if clean else 'corrupted_rgb_sha256'
        assert hashlib.sha256(image.tobytes()).hexdigest()==c[key]
        return self.engine.inputs(image,c['question']+self.protocol['suffix'])

    def generate(self,inputs,**kwargs):
        self.check();self.calls+=1;atomic_json(self.budget,{'utc':now(),'calls':self.calls,'limit':2400})
        return self.engine.generate(inputs,**kwargs)

    @torch.inference_mode()
    def smoke(self):
        pp=self.reports/'zero_override_parity.json'
        if pp.exists():assert json.loads(pp.read_text())['status']=='passed';return
        c=self.manifest['clean'][0];inputs=self.inputs(c,True);self.select('maa_trained');checks=[]
        pixels=inputs['pixels']
        pixels=torch.cat(pixels) if isinstance(pixels,list) else pixels.flatten(0,1) if pixels.ndim==5 else pixels
        for raw in (False,True):
            with without_maa(self.engine.model) if raw else nullcontext():
                expected=self.generate(inputs,native=True)
                features=self.engine.model.get_vision_tower()(pixels)
                actual=self.generate(inputs,features=features)
            assert actual['token_ids']==expected['token_ids'],'Zero repair override changed native greedy tokens'
            checks.append({'variant':'vlm_base' if raw else 'maa_trained','views':len(features),'exact_tokens':True})
        atomic_json(pp,{'status':'passed','checks':checks})

    @torch.inference_mode()
    def evaluate(self,arm):
        self.select(arm);directory=self.reports/'evaluation'/arm;directory.mkdir(parents=True,exist_ok=True)
        raw=arm in ('vlm_base','raw_repair_one','raw_repair_five')
        repair='repair_one' if arm=='raw_repair_one' else 'repair_five' if arm in ('raw_repair_five','maa_repair_five') else None
        for i,(role,c,clean) in enumerate(self.cases):
            out=directory/(c['condition_id']+'.json')
            if out.exists():
                assert json.loads(out.read_text())['version_id']==self.version
                continue
            inputs=self.inputs(c,clean)
            with without_maa(self.engine.model) if raw else nullcontext():
                if repair is None:
                    result=self.generate(inputs,native=True)
                else:
                    pixels=inputs['pixels']
                    pixels=torch.cat(pixels) if isinstance(pixels,list) else pixels.flatten(0,1) if pixels.ndim==5 else pixels
                    features=self.engine.model.get_vision_tower()(pixels)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        delta,_,_=self.repair[repair](features.float())
                    selected=features+delta.to(features.dtype)
                    result=self.generate(inputs,features=selected)
            scores=self.scorer._compute_answer_scores(c['answers'])
            normalized=self.scorer.answer_processor(result['answer']);score=scores.get(normalized,0.)
            atomic_json(out,{'version_id':self.version,'arm':arm,'role':role,'condition':c,
                        'result':result,'normalized_prediction':normalized,'score':score,
                        'gold_or_clean_inputs_used':False})
            if i%16==0 or i+1==len(self.cases):self.event('evaluate',arm=arm,role=role,completed=i+1,total=len(self.cases))

    def summarize(self):
        tables={};strata={};capacity={}
        for role in ('noisy','clean'):
            cases=[c for r,c,cl in self.cases if r==role]
            rows={a:[json.loads((self.reports/'evaluation'/a/(c['condition_id']+'.json')).read_text()) for c in cases] for a in ARMS}
            scores={a:[r['score'] for r in rr] for a,rr in rows.items()}
            tables[role]={}
            for arm,values in scores.items():
                comparisons={}
                for base in ('maa_trained','maa_official','vlm_base'):
                    delta=[a-b for a,b in zip(values,scores[base])]
                    comparisons[base]={'gain_pp':100*float(np.mean(delta)),'image_group_95_interval_pp':intervals(cases,delta)}
                tables[role][arm]={'total':len(values),'score_sum':sum(values),'accuracy':float(np.mean(values)),
                                  'paired_comparisons':comparisons}
            if role=='noisy':
                for name in ('gaussian_noise','gaussian_blur','jpeg','brightness'):
                    for severity in (1,2,3):
                        index=[i for i,c in enumerate(cases) if c['corruption']['name']==name and c['corruption']['severity']==severity]
                        strata[name+'_'+str(severity)]={'n':len(index),'accuracy':{a:float(np.mean([v[i] for i in index])) for a,v in scores.items()}}
                for arm in ('maa_trained','maa_official','vlm_base'):
                    by_q={r['condition']['question_id']:r['score'] for r in
                          [json.loads((self.reports/'evaluation'/arm/(c['condition_id']+'.json')).read_text()) for c in self.manifest['clean']]}
                    clean_scores=[by_q[c['question_id']] for c in cases]
                    gap=[a-b for a,b in zip(clean_scores,scores[arm])]
                    oracle=[max(a,b)-b for a,b in zip(clean_scores,scores[arm])]
                    capacity[arm]={'clean_minus_noisy_pp':100*float(np.mean(gap)),
                                   'clean_minus_noisy_95_interval_pp':intervals(cases,gap),
                                   'truth_dependent_clean_answer_choice_oracle_gain_pp':100*float(np.mean(oracle)),
                                   'oracle_is_deployable':False}
        summary={'status':'completed_training_split_feasibility_only','tables':tables,'capacity':capacity,
                 'strata':strata,'generation_attempts':self.calls,'SCI_established':False,
                 'not_official_validation_or_test':True,'all_arms_reported':True}
        atomic_json(self.reports/'summary.json',summary)
        text='# 文字证据退化：训练划分探索结果\n\n128 个独立图像组，256 条退化、128 条干净条件。TextVQA 原有 soft accuracy，不与 GQA exact match 混比。\n\n'
        text+='| 方法 | 退化分数 | 相对我们 MAA | 95% 区间 | 干净分数 |\n| --- | ---: | ---: | ---: | ---: |\n'
        for arm in ARMS:
            m=tables['noisy'][arm];comp=m['paired_comparisons']['maa_trained'];lo,hi=comp['image_group_95_interval_pp']
            text+=f"| {arm} | {100*m['accuracy']:.2f}% | {comp['gain_pp']:+.2f} pp | [{lo:+.2f}, {hi:+.2f}] | {100*tables['clean'][arm]['accuracy']:.2f}% |\n"
        text+='\n此批使用官方训练划分，不能充当独立确认；基础模型的历史预训练重叠未知。全部固定方法和退化分层见 summary.json。后续训练必须排除此批图像组。\n'
        (self.reports/'EXPLORATORY_REPORT.md').write_text(text)
        self.event('complete',status='completed_training_split_feasibility_only',report=str(self.reports/'EXPLORATORY_REPORT.md'))

    def main(self):
        self.load();self.smoke()
        for arm in ARMS:self.evaluate(arm)
        self.summarize()


if __name__=='__main__':
    import sys
    study=Probe()
    if '--freeze-only' in sys.argv:print(json.dumps({'version_id':study.version,'status':'frozen_before_predictions'}))
    else:study.main()
