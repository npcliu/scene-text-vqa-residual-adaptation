#!/usr/bin/env python3
"""One isolated process per method; shared frozen VLM and complete manifests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
from PIL import Image
import torch

from llava.eval.m4c_evaluator import TextVQAAccuracyEvaluator
from llava.mm_utils import get_anyres_image_grid_shape
from maa.checkpoint import load_maa_adapter_state
from maa.generation import extract_generated_tokens
from maa.modeling import inject_maa_adapters
from maa.rbench_protocol import load_matcher,score_response
from maa.research_data import corrupt,score_gqa
from maa.research_inference import ResearchInference,visual_override
from maa.research_runtime import atomic_json,deterministic,digest_file,now
from maa.spatial_evidence_repair import SpatialEvidenceRepair,global_correspondence
from maa.token_repair import anyres_patch_layout
from scripts.paper_design_ablation import Experiment as DesignControl
from scripts.paper_restoration_models import Restorer,METHODS
from scripts.research_spatial_evidence_repair import native_clip_layout

ROOT=Path('/home/MAA');OUT=ROOT/'reports/independent_multibench_20261022'
HISTORY=ROOT/'reports/maa_token_repair/20261017T091504Z_prototype_s42'
DESIGN=ROOT/'reports/method_design_experiments_20261022'
SUFFIX='\nAnswer the question using a single word or short phrase.'
ALL_METHODS=METHODS+['frozen','ours_s42','ours_s43','ours_s44','question_independent','pointwise_spatial',
                     'feature_only','no_anchor','token_anchor']


def read(p):return json.loads(Path(p).read_text())


def cases():
    text=read(HISTORY/'v16_task_supervision_confirmation/confirmation_manifest.json')
    gqa=read(OUT/'gqa/manifest.json');rb=read(HISTORY/'v14_rbench_paper_s42/manifest.json')
    result=[]
    for benchmark,manifest in [('TextVQA',text),('GQA',gqa)]:
        for role in ['noisy','clean']:
            result.extend(dict(c,benchmark=benchmark,role=role,model_text=c['question']+SUFFIX) for c in manifest[role])
    result.extend(dict(c,benchmark='RBench',role='noisy' if c['dataset']=='R-Bench-Dis' else 'clean') for c in rb['questions'])
    assert len(result)==2789
    assert len({c['condition_id'] for c in result})==len(result)
    assert all(Path(c['condition_id']).name==c['condition_id'] for c in result)
    return result


def weights():
    original=read(HISTORY/'v16_task_supervision_confirmation/weights_fixed.json')['weights']
    result={f'ours_s{s}':Path(original[f'coarse_s{s}']['path']) for s in [42,43,44]}
    result['feature_only']=Path(original['feature_only_s42']['path'])
    anchors=read(HISTORY/'v17_paper_supplement/evaluation_protocol.json')['weights']
    result.update({'no_anchor':Path(anchors['local_no_anchor']['path']),
                   'token_anchor':Path(anchors['local_full_anchor']['path'])})
    result.update({a:DESIGN/(a+'_final.pt') for a in ['question_independent','pointwise_spatial']})
    return result


class Evaluation:
    def __init__(self,method):
        os.environ.pop('VERBOSE',None)
        self.method=method;self.started=time.monotonic();self.all=cases()
        self.selected=self.all if method in METHODS else [c for c in self.all if c['benchmark']=='GQA']
        self.encoder=ROOT/'runs/maa_full_4090/seed42/best_adapter.pth'
        self.weights=weights();self.directory=OUT/'predictions'/method
        self.ledger=OUT/'generation_calls'/f'{method}.jsonl';self.ledger.parent.mkdir(parents=True,exist_ok=True)
        self.calls=len(self.ledger.read_text().splitlines()) if self.ledger.exists() else 0
        self.protocol={'method':method,'text_manifest_sha256':digest_file(HISTORY/'v16_task_supervision_confirmation/confirmation_manifest.json'),
            'gqa_manifest_sha256':digest_file(OUT/'gqa/manifest.json'),
            'rbench_manifest_sha256':digest_file(HISTORY/'v14_rbench_paper_s42/manifest.json'),
            'encoder_checkpoint_sha256':digest_file(self.encoder),
            'restoration_assets_sha256':digest_file(OUT/'asset_manifest.json'),
            'component_provenance_sha256':digest_file(OUT/'component_provenance.json'),
            'method_checkpoint_sha256':digest_file(self.weights[method]) if method in self.weights else None,
            'evaluation_source_sha256':digest_file(__file__),
            'restoration_wrapper_sha256':digest_file(ROOT/'scripts/paper_restoration_models.py'),
            'registered_protocol_sha256':digest_file(OUT/'EXPERIMENT_PROTOCOL.md'),
            'decode':'Text/GQA greedy max32; RBench original per-question seed temp.2 max1024; batch1',
            'selected_cases':len(self.selected),'max_calls':len(self.selected)+350,'paid_API_calls':0,
            'checkpoint_selection':'fixed before predictions; all selected cases retained'}
        p=OUT/'protocols'/f'{method}.json'
        if p.exists():assert read(p)==self.protocol
        else:atomic_json(p,self.protocol)
        self.version=hashlib.sha256(json.dumps(self.protocol,sort_keys=True).encode()).hexdigest()
        self.scorer=TextVQAAccuracyEvaluator();self.matcher=load_matcher();self.restorer=None

    def event(self,stage,**details):
        value={'utc':now(),'method':self.method,'stage':stage,'calls':self.calls,**details}
        atomic_json(OUT/f'{self.method}_status.json',value);print(json.dumps(value),flush=True)

    def load(self):
        self.event('loading');deterministic(42)
        self.engine=ResearchInference(ROOT/'models/llava-v1.6-mistral-7b');self.model=self.engine.model
        inject_maa_adapters(self.model.get_vision_tower());self.model.get_vision_tower().to(device='cuda',dtype=torch.float16)
        missing,unexpected=load_maa_adapter_state(self.model,str(self.encoder),map_location='cpu',strict=False)
        assert not unexpected and not any('.maa_adapter.' in k for k in missing)
        self.model.eval().requires_grad_(False)
        if self.method in self.weights:
            self.module=SpatialEvidenceRepair().cuda().eval().requires_grad_(False)
            self.center_mask=torch.zeros_like(self.module.spatial.weight);self.center_mask[:,:,1,1]=1
            state=torch.load(self.weights[self.method],map_location='cpu',weights_only=True)
            self.module.load_state_dict(state['module'],strict=True)
            self.constant_q=state.get('constant_question',torch.zeros(4096)).cuda()
        if self.method in METHODS:
            self.restorer=Restorer(self.method,'cuda')
            atomic_json(OUT/'model_details'/f'{self.method}.json',{'parameters':self.restorer.parameters,
                'weights':str(self.restorer.path),'weights_sha256':digest_file(self.restorer.path),
                'text_parameters':self.restorer.text_parameters,'strict_weight_loading':True,
                'fixed_instruction_embeddings_precomputed':self.method=='instructir',
                'normalization':'official ImageNet input/output' if self.method=='ram' else 'RGB0to1',
                'source_revision':subprocess.check_output(['git','-C',str(self.restorer.source_dir),'rev-parse','HEAD'],text=True).strip()})
        self.event('loaded',cases=len(self.selected))

    def image(self,c):
        with Image.open(c['image_path']) as im:im=im.convert('RGB')
        if c['benchmark']!='RBench' and c['corruption']['name']!='clean':im=corrupt(im,c['corruption'])
        expected=(c.get('signature',{}).get('rgb_sha256') if c['benchmark']=='RBench'
                  else c.get('corrupted_rgb_sha256',c.get('rgb_sha256')))
        assert hashlib.sha256(im.tobytes()).hexdigest()==expected
        return im

    def restored(self,c,im):
        if self.restorer is None:return im,None
        base=OUT/'restored_images'/self.method/c['condition_id'];p=base.with_suffix(base.suffix+'.png')
        meta=base.with_suffix(base.suffix+'.json')
        if p.exists() and meta.exists():
            record=read(meta);assert record['version']==self.version
            with Image.open(p) as restored:restored=restored.convert('RGB')
            assert hashlib.sha256(restored.tobytes()).hexdigest()==record['rgb_sha256']
            return restored,record
        start=time.perf_counter();kind=c.get('corruption',{}).get('name','unknown')
        restored=self.restorer(im,kind)
        assert restored.size==im.size
        torch.cuda.synchronize();record={'version':self.version,'rgb_sha256':hashlib.sha256(restored.tobytes()).hexdigest(),
            'seconds':time.perf_counter()-start,'size':restored.size,'kind':kind}
        p.parent.mkdir(parents=True,exist_ok=True);restored.save(p,compress_level=1);atomic_json(meta,record)
        return restored,record

    @torch.inference_mode()
    def visual(self,c,inputs):
        pixels=inputs['pixels'];pixels=torch.cat(pixels) if isinstance(pixels,list) else pixels.flatten(0,1) if pixels.ndim==5 else pixels
        features=self.model.get_vision_tower()(pixels)
        _,valid=anyres_patch_layout(inputs['image'].size,self.model.config,len(features),'cuda')
        grid=get_anyres_image_grid_shape(inputs['image'].size,self.model.config.image_grid_pinpoints,336)
        coordinates,_=global_correspondence(inputs['image'].size,grid,device='cuda')
        ids=self.engine.tokenizer.encode(c['question'],add_special_tokens=False)
        q=self.model.get_input_embeddings()(torch.tensor(ids,device='cuda')).float().mean(0)
        f={'features':features,'valid':valid,'coordinates':coordinates,'question':q}
        arm=self.method if self.method in ['question_independent','pointwise_spatial'] else 'full'
        value=DesignControl.repaired(self,f,arm)
        assert value.shape==features.shape and torch.equal(value[~valid],features.float()[~valid])
        relative=(value-features.float())[valid].square().mean().sqrt()/features.float()[valid].square().mean().sqrt()
        return native_clip_layout(value),{'views':len(features),'patches_per_view':features.shape[1],
            'relative_feature_change':relative.item(),'invalid_positions_unchanged':True,'feature_shape_preserved':True}

    def reserve(self,c,kind):
        assert self.calls<self.protocol['max_calls'] and time.monotonic()-self.started<36000
        with self.ledger.open('a') as f:f.write(json.dumps({'utc':now(),'condition_id':c['condition_id'],'kind':kind,'version':self.version})+'\n')
        self.calls+=1

    @torch.inference_mode()
    def parity(self):
        if self.method not in ['frozen','ours_s42']:return
        path=OUT/'parity'/f'{self.method}.json'
        if path.exists():assert read(path)['passed'];return
        checks=[]
        for c in [c for c in self.all if c['benchmark']=='TextVQA' and c['role']=='noisy'][:2]:
            im=self.image(c);inputs=self.engine.inputs(im,c['model_text'])
            features,_=self.visual(c,inputs) if self.method=='ours_s42' else (None,None)
            actual=self.generate(c,inputs,features)
            name='coarse_s42' if self.method=='ours_s42' else 'maa_trained'
            expected=read(HISTORY/'v16_task_supervision_confirmation/confirmation_evaluation'/name/(c['condition_id']+'.json'))
            assert actual['token_ids']==expected['result']['token_ids']
            checks.append(c['condition_id'])
        atomic_json(path,{'passed':True,'checks':checks,'criterion':'exact generated-token equality with prior fixed-checkpoint predictions'})

    @torch.inference_mode()
    def generate(self,c,inputs,features=None,fixed_length=False):
        from contextlib import nullcontext
        self.reserve(c,'efficiency' if fixed_length else 'accuracy')
        mcq=c['benchmark']=='RBench'
        if mcq:
            seed=c['generation_seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        kwargs={'do_sample':True,'temperature':.2} if mcq and not fixed_length else {'do_sample':False,'temperature':None,'top_p':None}
        if fixed_length:kwargs['min_new_tokens']=16
        with visual_override(self.model,features=features) if features is not None else nullcontext():
            output=self.model.generate(inputs['ids'],images=inputs['pixels'],image_sizes=inputs['image_sizes'],
                attention_mask=torch.ones_like(inputs['ids']),num_beams=1,max_new_tokens=16 if fixed_length else 1024 if mcq else 32,
                use_cache=True,pad_token_id=self.engine.tokenizer.eos_token_id,**kwargs)
        tokens=extract_generated_tokens(output,inputs['ids'])
        return {'answer':self.engine.tokenizer.batch_decode(tokens,skip_special_tokens=True)[0].strip(),
            'token_ids':tokens[0].tolist(),'generated_tokens':tokens.shape[-1]}

    @torch.inference_mode()
    def evaluate(self):
        for i,c in enumerate(self.selected):
            p=self.directory/(c['condition_id']+'.json')
            if p.exists():assert read(p)['version']==self.version;continue
            im=self.image(c);restored,rmeta=self.restored(c,im)
            inputs=self.engine.inputs(restored,c['model_text']);features=None;layout=None
            if self.method in self.weights:features,layout=self.visual(c,inputs)
            result=self.generate(c,inputs,features)
            if c['benchmark']=='TextVQA':score=self.scorer._compute_answer_scores(c['answers']).get(self.scorer.answer_processor(result['answer']),0.)
            elif c['benchmark']=='GQA':score=score_gqa(result['answer'],c['answer'])
            else:score=score_response(result['answer'],c['options'],c['gold'],self.matcher)['correct']
            atomic_json(p,{'version':self.version,'method':self.method,'benchmark':c['benchmark'],'role':c['role'],
                'condition_id':c['condition_id'],'group_id':c['group_id'],'result':result,'score':float(score),
                'restoration':rmeta,'layout':layout,'gold_or_reference_used_for_inference':False})
            if i%20==0 or i+1==len(self.selected):self.event('evaluation',completed=i+1,total=len(self.selected))
        self.event('accuracy_completed',conditions=len(self.selected))

    @torch.inference_mode()
    def efficiency(self):
        if self.method not in METHODS+['frozen','ours_s42']:return
        original=read(HISTORY/'v17_paper_supplement/efficiency_protocol.json')['conditions']
        mapping={c['condition_id']:c for c in self.all};rows=[]
        for case in original:
            c=mapping[case['condition_id']];im=self.image(c)
            for repeat in range(8):
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                restored=self.restorer(im,c.get('corruption',{}).get('name','unknown')) if self.restorer else im
                inputs=self.engine.inputs(restored,c['model_text'])
                features,_=self.visual(c,inputs) if self.method in self.weights else (None,None)
                result=self.generate(c,inputs,features,fixed_length=True)
                torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
                assert result['generated_tokens']==16
                if repeat>=3:rows.append({'condition_id':c['condition_id'],'views':case['views'],'repeat':repeat-3,
                    'pipeline_ms':elapsed,'peak_allocated_MiB':torch.cuda.max_memory_allocated()/1024**2})
        atomic_json(OUT/'efficiency'/f'{self.method}.json',{'method':self.method,'rows':rows,'batch_size':1,
            'output_tokens':16,'pipeline_includes_restoration_and_preprocessing':True,
            'frozen_backbone_parameters':sum(p.numel() for p in self.model.parameters()),
            'added_parameters':self.restorer.parameters if self.restorer else 466752 if self.method=='ours_s42' else 0})

    def main(self):
        self.load();self.parity();self.evaluate();self.efficiency()
        assert digest_file(self.encoder)==self.protocol['encoder_checkpoint_sha256']
        self.event('completed',conditions=len(self.selected),seconds=time.monotonic()-self.started)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--method',choices=ALL_METHODS,required=True);a=parser.parse_args()
    run=Evaluation(a.method)
    try:run.main()
    except BaseException as e:run.event('failed',error=repr(e));raise
