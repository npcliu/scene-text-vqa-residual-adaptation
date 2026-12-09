#!/usr/bin/env python3
"""Fill only the missing own-MAA Ref cell; keep V14 files unchanged."""
import json
import random
import sys
import time

import numpy as np
import torch

from maa.generation import extract_generated_tokens
from maa.research_runtime import atomic_json,digest_file,now
from maa.rbench_protocol import paired_stats
from maa.v15_runtime import PhaseRun,freeze,NAME
from scripts.research_rbench_paper import Study as V14Study


class Study(V14Study):
    def __init__(self):
        super().__init__()
        self.old_reports=self.reports;self.run=PhaseRun()
        self.reports=self.run.phase_reports;self.storage=self.run.phase_storage
        self.protocol,self.version=freeze(self.run,'ref_control',{
            'purpose':'complete missing own-MAA Ref baseline; no new weights',
            'V14_protocol_sha256':digest_file(self.old_reports/'protocol.json'),
            'manifest_sha256':digest_file(self.old_reports/'manifest.json'),
            'checkpoint_sha256':{k:digest_file(v) for k,v in self.paths.items()},
            'decode':'unchanged V14 hash-derived question seed, temp0.2/max1024',
            'formal_cases':494,'native_replay_cases':3,'local_exact_matching':True,'paid_API_calls':0},
            ['scripts/research_v15_ref_control.py','maa/v15_runtime.py','scripts/research_rbench_paper.py',
             'maa/research_inference.py','maa/rbench_protocol.py'])
        self.budget=self.storage/'ref_attempt_counter.json'
        self.calls=json.loads(self.budget.read_text())['calls'] if self.budget.exists() else 0

    def event(self,stage,**details):
        self.run.event('V15_ref_'+stage,study_id=NAME,study_version=self.version,**details)

    def check(self):
        self.run.resource_check();assert time.monotonic()-self.started<21600
        assert self.calls<520

    def cases_for(self,name):
        assert name=='maa_trained'
        return [c for c in self.cases if c['dataset']=='R-Bench-Ref']

    @torch.inference_mode()
    def generate(self,c,inputs,features=None,raw=False):
        assert features is None and not raw
        self.check();self.run.reserve_generation({'study_id':NAME,'phase':'ref_control','condition_id':c['condition_id']})
        self.calls+=1;atomic_json(self.budget,{'calls':self.calls,'limit':520,'utc':now()})
        seed=c['generation_seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        output=self.model.generate(inputs['ids'],images=inputs['pixels'],image_sizes=inputs['image_sizes'],
            attention_mask=torch.ones_like(inputs['ids']),do_sample=True,temperature=.2,num_beams=1,
            max_new_tokens=1024,use_cache=True,pad_token_id=self.engine.tokenizer.eos_token_id)
        tokens=extract_generated_tokens(output,inputs['ids'])
        return {'answer':self.engine.tokenizer.batch_decode(tokens,skip_special_tokens=True)[0].strip(),
                'token_ids':tokens[0].tolist(),'generated_tokens':tokens.shape[-1],
                'at_length_limit':tokens.shape[-1]>=1024}

    def replay(self):
        path=self.reports/'ref_native_replay.json'
        if path.exists():assert json.loads(path.read_text())['status']=='passed';return
        from llava.mm_utils import get_anyres_image_grid_shape
        chosen={}
        for c in self.cases:
            if c['dataset']!='R-Bench-Dis':continue
            grid=get_anyres_image_grid_shape(c['signature']['size'],self.model.config.image_grid_pinpoints,336)
            chosen.setdefault(1+grid[0]*grid[1],c)
        checks=[]
        for views,c in sorted(chosen.items()):
            expected=json.loads((self.old_reports/'evaluation/maa_trained'/(c['condition_id']+'.json')).read_text())
            actual=self.generate(c,self.inputs(c))
            assert actual['token_ids']==expected['result']['token_ids'],'Original own-MAA path changed'
            checks.append({'views':views,'condition_id':c['condition_id'],'token_ids_equal':True})
        assert len(checks)==3
        atomic_json(path,{'utc':now(),'status':'passed','checks':checks})

    def summary(self):
        cases=self.cases_for('maa_trained');rows={}
        for name in ['maa_trained','maa_official','local_repair']:
            origin=self.reports if name=='maa_trained' else self.old_reports
            rows[name]=[json.loads((origin/'evaluation'/name/(c['condition_id']+'.json')).read_text()) for c in cases]
        values={a:[r['correct'] for r in v] for a,v in rows.items()}
        result={'utc':now(),'status':'completed','metrics':{a:{'correct':sum(v),'total':len(v),'accuracy':sum(v)/len(v)} for a,v in values.items()},
            'repair_vs_own_MAA':paired_stats(cases,values['local_repair'],values['maa_trained']),
            'own_MAA_vs_author':paired_stats(cases,values['maa_trained'],values['maa_official']),
            'generation_calls':self.calls,'paid_API_calls':0,'V14_files_modified':False}
        atomic_json(self.reports/'ref_control_summary.json',result)
        text='# Ref 关键对照补齐\n\n| 方法 | 本地正确率 |\n| --- | ---: |\n'
        for name,m in result['metrics'].items():text+=f"| {name} | {m['correct']}/{m['total']} = {100*m['accuracy']:.2f}% |\n"
        st=result['repair_vs_own_MAA'];lo,hi=st['image_group_95_interval_pp']
        text+=f"\n新增修复器相对自己 MAA：{st['gain_pp']:+.2f} pp，图像组95%区间 [{lo:+.2f}, {hi:+.2f}] pp。这是已有 R-Bench 结果后的补充对照，不是新的未见确认。\n"
        (self.reports/'REF_CONTROL_REPORT.md').write_text(text)
        self.event('complete',status='completed_ref_control',result=result)

    def main(self):
        self.load();self.replay();self.evaluate('maa_trained');self.summary()


if __name__=='__main__':
    study=Study()
    if '--freeze-only' in sys.argv:print(json.dumps({'status':'frozen','version':study.version}))
    else:study.main()
