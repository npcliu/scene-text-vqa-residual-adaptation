#!/usr/bin/env python3
"""Retrained controls for question-specific conditioning and spatial context.

Reuses the frozen training split, targets, initialization and 256-update budget.
All new writes are in /home/MAA; existing research records remain untouched.
"""
from collections import OrderedDict,defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F

from llava.eval.m4c_evaluator import TextVQAAccuracyEvaluator
from llava.mm_utils import get_anyres_image_grid_shape
from maa.generation import extract_generated_tokens
from maa.research_runtime import ResearchRun,atomic_json,deterministic,digest_file,now
from maa.research_inference import visual_override
from maa.resume_state import capture_rng,restore_rng
from maa.spatial_evidence_repair import pooled_feature_loss,global_correspondence
from maa.token_repair import anyres_patch_layout
from scripts.research_spatial_evidence_repair import Study as OriginalTraining,native_clip_layout,write_pt

ROOT=Path('/home/MAA')
HISTORY=ROOT/'reports/maa_token_repair/20261017T091504Z_prototype_s42'
OUT=ROOT/'reports/method_design_experiments_20261022'
ARMS=['question_independent','pointwise_spatial']


class Experiment:
    def __init__(self):
        OUT.mkdir(exist_ok=True,parents=True)
        self.old=OriginalTraining.__new__(OriginalTraining)
        self.old.run=ResearchRun()
        self.old.reports=HISTORY/'v11_spatial_evidence_repair_s42'
        self.old.storage=self.old.run.run/'v11_spatial_evidence_repair_s42'
        self.old.manifest=json.loads((self.old.reports/'manifest.json').read_text())
        self.old.protocol=json.loads((self.old.reports/'protocol.json').read_text())
        self.old.version=hashlib.sha256(json.dumps(self.old.protocol,sort_keys=True).encode()).hexdigest()
        self.old.train=self.old.manifest['fit_conditions']
        self.old.fit_clean={c['question_id']:c for c in self.old.manifest['fit_clean']}
        self.old.input_cache=OrderedDict();self.old.loaded_features=OrderedDict()
        self.old.checkpoint=ROOT/'runs/maa_full_4090/seed42/best_adapter.pth'
        self.old.event=self.event;self.old.check=self.check
        self.started=time.monotonic();self.calls=0
        self.ledger=OUT/'generation_calls.jsonl'
        if self.ledger.exists():self.calls=len(self.ledger.read_text().splitlines())
        manifest=HISTORY/'v16_task_supervision_confirmation/confirmation_manifest.json'
        self.text=json.loads(manifest.read_text())
        self.protocol={
            'created_utc':now(),'seed':42,'arms':ARMS,
            'architecture':'question-conditioned local residual, width64,466752 parameters',
            'question_independent':'replace every training/inference question vector by the mean of the 1024 training-question embeddings; keep the original LLM question',
            'pointwise_spatial':'multiply all off-center depthwise-convolution coefficients by zero in training and inference; retain center,bias,channel mixing and question conditioning',
            'shared_training':{'updates':256,'effective_batch':8,'optimizer':'AdamW','lr':1e-4,'weight_decay':.01,
                'warmup':16,'schedule':'cosine','grad_clip':1,'answer_weight':1,'anchor_weight':.1,'identity_weight':.1},
            'train_manifest_sha256':digest_file(self.old.reports/'manifest.json'),
            'targets_sha256':digest_file(self.old.reports/'targets_fixed.json'),
            'frozen_encoder_sha256':digest_file(self.old.checkpoint),
            'complete_method_sha256':digest_file(self.old.storage/'coarse_no_cross_final.pt'),
            'evaluation_manifest_sha256':digest_file(manifest),
            'evaluation':'800 corrupted +400 clean, original soft scorer, greedy,max32,no OCR',
            'selection':'fixed final update; both arms fixed before new predictions; no tuning or new test-set claim',
            'test_results_previously_observed':True,'max_generation_calls':2500,'max_seconds':18000,
            'source_sha256':digest_file(__file__),'paid_API_calls':0}
        p=OUT/'protocol.json'
        if p.exists():
            previous=json.loads(p.read_text())
            assert {k:v for k,v in previous.items() if k!='created_utc'}=={k:v for k,v in self.protocol.items() if k!='created_utc'}
            self.protocol=previous
        else:atomic_json(p,self.protocol)
        self.version=hashlib.sha256(json.dumps(self.protocol,sort_keys=True).encode()).hexdigest()
        for c in self.old.train+list(self.old.fit_clean.values()):assert self.old.feature_path(c).exists()
        target_index=json.loads((self.old.reports/'targets_fixed.json').read_text())['all_target_sha256']
        assert all(digest_file(self.old.reports/'training_targets'/p)==s for p,s in target_index.items())
        self.scorer=TextVQAAccuracyEvaluator()

    def event(self,stage,**details):
        row={'utc':now(),'stage':stage,**details}
        atomic_json(OUT/'status.json',row)
        with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)

    def check(self):
        assert time.monotonic()-self.started<self.protocol['max_seconds']

    def load(self):
        self.old.load();self.module=self.old.module;self.model=self.old.engine.model
        self.initial=copy.deepcopy(self.old.initial)
        questions=[]
        with torch.no_grad():
            for c in self.old.manifest['fit_groups']:
                ids=self.old.engine.tokenizer.encode(c['question'],add_special_tokens=False)
                q=self.model.get_input_embeddings()(torch.tensor(ids,device='cuda')).float().mean(0)
                questions.append(q)
            self.constant_q=torch.stack(questions).mean(0)
        self.center_mask=torch.zeros_like(self.module.spatial.weight)
        self.center_mask[:,:,1,1]=1
        atomic_json(OUT/'initialization.json',{'training_questions':len(questions),
            'question_mean_norm':self.constant_q.norm().item(),
            'question_mean_sha256':hashlib.sha256(self.constant_q.cpu().numpy().tobytes()).hexdigest(),
            'parameters':sum(p.numel() for p in self.module.parameters())})

    def repaired(self,f,arm):
        q=self.constant_q if arm=='question_independent' else f['question']
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if arm!='pointwise_spatial':
                return self.module(f['features'],q,f['valid'],f['coordinates'],use_cross_view=False)
            features=f['features'];views,tokens,width=features.shape;side=math.isqrt(tokens)
            hidden=self.module.local(self.module.norm(features.float()))
            hidden=hidden+self.module.global_support(self.module.norm(features.float()))
            hidden=F.gelu(hidden+self.module.question(q.float()).reshape(1,1,-1))
            grid=hidden.transpose(1,2).reshape(views,-1,side,side)
            spatial=F.conv2d(grid,self.module.spatial.weight*self.center_mask,
                self.module.spatial.bias,padding=1,groups=self.module.spatial.groups)
            hidden=hidden+self.module.mix(F.gelu(spatial.flatten(2).transpose(1,2)))
            delta=self.module.output(F.gelu(hidden))*f['valid'].unsqueeze(-1)
            return features.float()+delta

    def terms(self,c,arm):
        f=self.old.feature(c);fixed=self.repaired(f,arm)
        target=json.loads((self.old.reports/'training_targets'/(c['question_id']+'.json')).read_text())
        task,_=self.old.forward(c,fixed,target['tokens'])
        clean=self.old.feature(self.old.fit_clean[c['question_id']]);v=f['valid']
        with torch.no_grad():
            base_z=self.old.project(f['features']);clean_z=self.old.project(clean['features'])
            gap=(base_z-clean_z)[v].square().mean().clamp_min(.001)
        z=self.old.project(fixed);clean_fixed=self.repaired(clean,arm)
        anchor=pooled_feature_loss(z,clean_z,v,pool=2)/gap
        identity=(self.old.project(clean_fixed)-clean_z)[clean['valid']].square().mean()/gap
        return task+.1*anchor+.1*identity,{'CE':task.item(),'anchor':anchor.item(),'identity':identity.item()}

    def parity(self):
        deterministic(42);self.module.load_state_dict(self.initial);self.module.zero_grad(set_to_none=True)
        order=list(range(len(self.old.train)));random.Random(42).shuffle(order)
        scaler=torch.amp.GradScaler('cuda',init_scale=128)
        optimizer=torch.optim.AdamW(self.module.parameters(),lr=1e-4,weight_decay=.01,foreach=False)
        metrics=defaultdict(float)
        for i in order[:8]:
            loss,parts=self.terms(self.old.train[i],'full');scaler.scale(loss/8).backward()
            for k,v in parts.items():metrics[k]+=v/8
            metrics['loss']+=loss.item()/8
        scaler.unscale_(optimizer);norm=torch.nn.utils.clip_grad_norm_(self.module.parameters(),1,error_if_nonfinite=True)
        expected=json.loads((self.old.reports/'coarse_no_cross_training.json').read_text())['history'][0]
        for k,v in metrics.items():assert abs(v-expected[k])<1e-6,(k,v,expected[k])
        assert abs(norm.item()-expected['gradient_norm'])<1e-5
        assert all(p.grad is None for p in self.model.parameters())
        atomic_json(OUT/'training_parity.json',{'passed':True,'first_batch':dict(metrics),'gradient_norm':norm.item()})
        self.module.load_state_dict(self.initial);self.module.zero_grad(set_to_none=True)
        del optimizer,scaler,loss

    def fit(self,arm):
        final=OUT/(arm+'_final.pt')
        if final.exists():assert torch.load(final,map_location='cpu',weights_only=True)['version']==self.version;return
        deterministic(42);self.module.load_state_dict(self.initial);self.module.train()
        optimizer=torch.optim.AdamW(self.module.parameters(),lr=1e-4,weight_decay=.01,foreach=False)
        schedule=lambda step:(step+1)/16 if step<16 else .5*(1+math.cos(math.pi*(step-16)/240))
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)
        scaler=torch.amp.GradScaler('cuda',init_scale=128)
        order=list(range(len(self.old.train)));random.Random(42).shuffle(order)
        cursor=step=0;history=[];resume=OUT/(arm+'_resume.pt');started=time.monotonic()
        if resume.exists():
            d=torch.load(resume,map_location='cpu',weights_only=False);assert d['version']==self.version
            self.module.load_state_dict(d['module']);optimizer.load_state_dict(d['optimizer'])
            scheduler.load_state_dict(d['scheduler']);scaler.load_state_dict(d['scaler'])
            cursor=d['cursor'];step=d['step'];history=d['history'];restore_rng(d['rng'])
        while cursor<len(order):
            self.check();optimizer.zero_grad(set_to_none=True);batch=order[cursor:cursor+8];sums=defaultdict(float)
            for i in batch:
                loss,parts=self.terms(self.old.train[i],arm);assert torch.isfinite(loss)
                scaler.scale(loss/len(batch)).backward()
                for k,v in parts.items():sums[k]+=v/len(batch)
                sums['loss']+=loss.item()/len(batch)
            scaler.unscale_(optimizer);norm=torch.nn.utils.clip_grad_norm_(self.module.parameters(),1,error_if_nonfinite=True)
            assert all(p.grad is None for p in self.model.parameters())
            scale=scaler.get_scale();scaler.step(optimizer);scaler.update();assert scaler.get_scale()>=scale
            scheduler.step();cursor+=len(batch);step+=1
            history.append({'step':step,'examples':cursor,**dict(sums),'gradient_norm':norm.item(),'lr':optimizer.param_groups[0]['lr']})
            if step%8==0 or step==1:self.event('training',arm=arm,completed=step,total=256,seconds=time.monotonic()-started,**dict(sums))
            if step%16==0 or cursor==len(order):
                write_pt(resume,{'version':self.version,'module':self.module.state_dict(),'optimizer':optimizer.state_dict(),
                    'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'rng':capture_rng(),
                    'step':step,'cursor':cursor,'history':history})
        assert step==256 and cursor==2048
        write_pt(final,{'version':self.version,'arm':arm,'module':{k:v.cpu() for k,v in self.module.state_dict().items()},
            'constant_question':self.constant_q.cpu(),'steps':step})
        atomic_json(OUT/(arm+'_training.json'),{'version':self.version,'arm':arm,'updates':step,'examples':cursor,
            'seconds_this_invocation':time.monotonic()-started,'history':history,'sha256':digest_file(final)})
        optimizer.zero_grad(set_to_none=True);self.module.zero_grad(set_to_none=True)
        del optimizer,scheduler,scaler,loss

    def reserve(self,arm,c):
        self.check();assert self.calls<self.protocol['max_generation_calls']
        with self.ledger.open('a') as f:f.write(json.dumps({'utc':now(),'arm':arm,'condition_id':c['condition_id'],'version':self.version})+'\n')
        self.calls+=1

    @torch.inference_mode()
    def evaluate(self):
        engine=self.old.engine;self.model.gradient_checkpointing_disable();self.model.config.use_cache=True
        self.model.eval();self.module.eval()
        states={a:torch.load(OUT/(a+'_final.pt'),map_location='cpu',weights_only=True)['module'] for a in ARMS}
        checks=[]
        cases=[('noisy',c) for c in self.text['noisy']]+[('clean',c) for c in self.text['clean']]
        for i,(role,c) in enumerate(cases):
            paths={a:OUT/'predictions'/a/(c['condition_id']+'.json') for a in ARMS}
            if all(p.exists() for p in paths.values()):continue
            inputs=self.old.inputs(c);pixels=inputs['pixels']
            pixels=torch.cat(pixels) if isinstance(pixels,list) else pixels.flatten(0,1) if pixels.ndim==5 else pixels
            features=self.model.get_vision_tower()(pixels)
            _,valid=anyres_patch_layout(inputs['image'].size,self.model.config,len(features),'cuda')
            grid=get_anyres_image_grid_shape(inputs['image'].size,self.model.config.image_grid_pinpoints,336)
            coordinates,_=global_correspondence(inputs['image'].size,grid,device='cuda')
            ids=engine.tokenizer.encode(c['question'],add_special_tokens=False)
            q=self.model.get_input_embeddings()(torch.tensor(ids,device='cuda')).float().mean(0)
            f={'features':features,'valid':valid,'coordinates':coordinates,'question':q}
            for arm,p in paths.items():
                if p.exists():assert json.loads(p.read_text())['version']==self.version;continue
                self.module.load_state_dict(states[arm]);value=self.repaired(f,arm)
                assert value.shape==features.shape
                assert torch.equal(value[~valid],features.float()[~valid])
                self.reserve(arm,c)
                with visual_override(self.model,features=native_clip_layout(value)):
                    output=self.model.generate(inputs['ids'],images=inputs['pixels'],image_sizes=inputs['image_sizes'],
                        attention_mask=torch.ones_like(inputs['ids']),do_sample=False,temperature=None,top_p=None,num_beams=1,
                        max_new_tokens=32,use_cache=True,pad_token_id=engine.tokenizer.eos_token_id)
                tokens=extract_generated_tokens(output,inputs['ids'])
                answer=engine.tokenizer.batch_decode(tokens,skip_special_tokens=True)[0].strip()
                score=self.scorer._compute_answer_scores(c['answers']).get(self.scorer.answer_processor(answer),0.)
                atomic_json(p,{'version':self.version,'arm':arm,'role':role,'condition_id':c['condition_id'],
                    'group_id':c['group_id'],'result':{'answer':answer,'token_ids':tokens[0].tolist()},'score':score,
                    'feature_shape_preserved':True,'invalid_positions_unchanged':True})
            if i%20==0:self.event('evaluation',completed=i+1,total=len(cases),calls=self.calls)
        self.event('completed',calls=self.calls,encoder_unchanged=digest_file(self.old.checkpoint)==self.protocol['frozen_encoder_sha256'])

    def main(self):
        self.load();self.parity()
        for arm in ARMS:self.fit(arm)
        atomic_json(OUT/'weights_fixed.json',{'version':self.version,
            'weights':{a:digest_file(OUT/(a+'_final.pt')) for a in ARMS},'fixed_before_new_predictions':True})
        self.evaluate()


if __name__=='__main__':
    study=Experiment()
    try:study.main()
    except BaseException as e:study.event('failed',error=repr(e));raise
