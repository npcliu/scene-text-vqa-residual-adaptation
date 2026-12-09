#!/usr/bin/env python3
"""Fill the previously unmeasured GQA cells for the untouched base VLM."""
import hashlib
import json
from pathlib import Path
import time

from llava.eval.m4c_evaluator import TextVQAAccuracyEvaluator
from maa.rbench_protocol import load_matcher
from maa.research_inference import ResearchInference
from maa.research_runtime import atomic_json, deterministic, digest_file
from scripts.paper_multibench_evaluate import Evaluation, cases, read, HISTORY, OUT as ORIGINAL

ROOT=Path('/home/MAA')
OUT=ROOT/'reports/tvc_revision_20261022/unadapted_reference'


class UntouchedEvaluation(Evaluation):
    def __init__(self):
        OUT.mkdir(parents=True,exist_ok=True)
        self.method='unadapted_base'
        self.started=time.monotonic()
        self.all=cases()
        self.selected=[c for c in self.all if c['benchmark']=='GQA']
        self.directory=OUT/'predictions'
        self.ledger=OUT/'generation_calls.jsonl'
        self.calls=len(self.ledger.read_text().splitlines()) if self.ledger.exists() else 0
        self.protocol={'method':self.method,'gqa_manifest_sha256':digest_file(ORIGINAL/'gqa/manifest.json'),
            'source_sha256':digest_file(__file__),'backbone':'original liuhaotian/llava-v1.6-mistral-7b; no visual adaptation',
            'decoding':'identical to frozen shared-checkpoint evaluation','conditions':600,'max_calls':604,
            'selection':'all registered GQA conditions; no tuning','prior_other_method_results_observed':True}
        p=OUT/'protocol.json'
        if p.exists():assert read(p)==self.protocol
        else:atomic_json(p,self.protocol)
        self.version=hashlib.sha256(json.dumps(self.protocol,sort_keys=True).encode()).hexdigest()
        self.scorer=TextVQAAccuracyEvaluator()
        self.matcher=load_matcher()
        self.restorer=None
        self.weights={}

    def event(self,stage,**details):
        value={'method':self.method,'stage':stage,'calls':self.calls,**details}
        atomic_json(OUT/'status.json',value)
        print(json.dumps(value),flush=True)

    def load(self):
        deterministic(42)
        self.engine=ResearchInference(ROOT/'models/llava-v1.6-mistral-7b')
        self.model=self.engine.model.eval().requires_grad_(False)
        assert not any('maa_adapter' in n for n,_ in self.model.named_parameters())

    def parity(self):
        rows=[]
        for c in [c for c in self.all if c['benchmark']=='TextVQA' and c['role']=='noisy'][:2]:
            previous=read(HISTORY/'v16_task_supervision_confirmation/confirmation_evaluation/vlm_base'/(c['condition_id']+'.json'))
            actual=self.generate(c,self.engine.inputs(self.image(c),c['model_text']))
            assert previous['result']['token_ids']==actual['token_ids']
            rows.append(c['condition_id'])
        atomic_json(OUT/'native_token_parity.json',{'passed':True,'conditions':rows,'original_visual_checkpoint_unchanged':True})

    def main(self):
        self.load()
        self.parity()
        self.evaluate()
        self.event('completed',conditions=600)


if __name__=='__main__':
    study=UntouchedEvaluation()
    try:study.main()
    except BaseException as e:study.event('failed',error=repr(e));raise
