#!/usr/bin/env python3
"""V11 matched task/anchor/cross-view experiment on training-only TextVQA."""
from collections import OrderedDict, defaultdict
from contextlib import nullcontext
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.tensorboard import SummaryWriter

from llava.eval.m4c_evaluator import TextVQAAccuracyEvaluator
from llava.mm_utils import get_anyres_image_grid_shape
from maa.checkpoint import load_maa_adapter_state
from maa.modeling import inject_maa_adapters
from maa.research_data import corrupt
from maa.research_inference import ResearchInference, visual_override
from maa.research_runtime import ResearchRun, ROOT, STORAGE, atomic_json, deterministic, digest_file, now
from maa.resume_state import capture_rng, restore_rng
from maa.semantic_evidence import selected_log_probs
from maa.spatial_evidence_repair import SpatialEvidenceRepair, global_correspondence, pooled_feature_loss
from maa.token_repair import anyres_patch_layout
from scripts.research_textvqa_probe import intervals


NAME='v11_spatial_evidence_repair_s42'
ARMS=['task_only','full_anchor','coarse_anchor','coarse_no_cross']


def rank(value):return hashlib.sha256(value.encode()).hexdigest()


def write_pt(path,value):
    temporary=path.with_suffix('.partial');torch.save(value,temporary);temporary.replace(path)


def native_clip_layout(features,dtype=torch.float16):
    """Restore native [:,1:] CLIP strides before the frozen fp16 Projector.

    Saving the CLS-excluded tensor compacts its per-view gap. With fp16 linear
    kernels that changes dispatch/rounding despite bit-identical input values.
    CopySlices preserves gradients through this layout-only operation.
    """
    views,tokens,width=features.shape
    storage=torch.empty((views,tokens+1,width),device=features.device,dtype=dtype)
    patches=storage[:,1:]
    patches.copy_(features.to(dtype=dtype))
    return patches


def make_manifest(run,reports):
    path=reports/'manifest.json'
    if path.exists():return json.loads(path.read_text())
    directory=Path(run.config['data_manifest_directory'])
    joint=json.loads((directory/'joint_image_groups.json').read_text())
    roles=json.loads((directory/'all_reference_group_roles.json').read_text())
    signatures={s['path']:s for s in joint['signatures']}
    probe=json.loads((run.reports/'v10_textvqa_probe_s42/manifest.json').read_text())
    excluded={g['group_id'] for g in probe['groups']}
    records=json.loads((STORAGE/'data/textvqa/TextVQA_0.5.1_train.json').read_text())['data']
    grouped=defaultdict(list)
    for q in records:
        image=ROOT/'data/maa-datasets/TextVQA/ref'/(q['image_id']+'.jpg')
        key=str(image);gid=joint['group_map'].get(key)
        if not image.exists() or roles.get(gid)!='train' or gid in excluded:continue
        grouped[gid].append(dict(image_id=q['image_id'],image_path=key,group_id=gid,
            question_id=str(q['question_id']),question=q['question'],answers=q['answers'],
            original_RGB_sha256=signatures[key]['rgb_sha256']))
    groups=[]
    for gid in sorted(grouped,key=lambda g:rank('v11_fit_group:'+g))[:1024]:
        groups.append(min(grouped[gid],key=lambda q:rank('v11_fit_question:'+q['question_id'])))
    assert len(groups)==1024 and not {c['group_id'] for c in groups}&excluded
    groups.sort(key=lambda c:rank('v11_condition_order:'+c['question_id']))
    clean=[];train=[]
    cells=[(n,s) for n in ('gaussian_noise','gaussian_blur','jpeg','brightness') for s in (1,2,3)]
    for i,q in enumerate(groups):
        clean.append(dict(q,condition_id='v11_'+q['question_id']+'_clean',corruption={'name':'clean'},
                          rgb_sha256=q['original_RGB_sha256']))
        for j in (0,1):
            name,severity=cells[(2*i+j)%len(cells)]
            recipe={'name':name,'severity':severity,'seed':int(rank('v11_noise:'+q['question_id']+':'+str(j))[:8],16)}
            train.append(dict(q,condition_id='v11_'+q['question_id']+'_'+str(j),corruption=recipe))
    manifest={'official_split':'train','fit_groups':groups,'fit_clean':clean,'fit_conditions':train,
              'probe_manifest_sha256':digest_file(run.reports/'v10_textvqa_probe_s42/manifest.json'),
              'evaluation_noisy':probe['noisy'],'evaluation_clean':probe['clean'],
              'fit_excludes_old_dev_featuretest_and_probe_groups':True,
              'old_group_roles_sha256':digest_file(directory/'all_reference_group_roles.json'),
              'old_joint_map_sha256':digest_file(directory/'joint_image_groups.json'),
              'official_train_annotation_sha256':digest_file(STORAGE/'data/textvqa/TextVQA_0.5.1_train.json')}
    atomic_json(path,manifest);return manifest


class Study:
    def __init__(self):
        self.run=ResearchRun();self.reports=self.run.reports/NAME;self.storage=self.run.run/NAME
        for path in (self.reports,self.storage):path.mkdir(exist_ok=True)
        self.manifest=make_manifest(self.run,self.reports);self.train=self.manifest['fit_conditions']
        self.checkpoint=ROOT/'runs/maa_full_4090/seed42/best_adapter.pth'
        self.protocol={'utc':now(),'study_id':NAME,'arms':ARMS,'primary_candidate':'coarse_anchor',
            'manifest_sha256':digest_file(self.reports/'manifest.json'),
            'MAA_sha256':digest_file(self.checkpoint),'parameters':466752,'seed':42,'epochs':1,
            'updates':256,'effective_batch':8,'optimizer':'AdamW lr1e-4 wd.01 foreach=False',
            'schedule':'16 linear warmup, cosine through update256','gradient_clip':1.,
            'anchor_coefficient':.1,'clean_identity_coefficient':.1,'coarse_pool':2,
            'checkpoint_selection':'fixed last update; never development',
            'maximum_generation_calls':3000,'storage_bytes':24*1024**3,'seconds':43200,
            'suffix':'\nAnswer the question using a single word or short phrase.',
            'plan_sha256':digest_file(ROOT/'MAA_跨视图证据修复与粗尺度锚定_实验方案_v11.md'),
            'sources':{n:digest_file(ROOT/n) for n in ['scripts/research_spatial_evidence_repair.py',
                'maa/spatial_evidence_repair.py','maa/research_inference.py','maa/research_data.py',
                'maa/token_repair.py','maa/modeling.py','maa/checkpoint.py','maa/semantic_evidence.py',
                'maa/resume_state.py','llava/mm_utils.py','llava/eval/m4c_evaluator.py',
                'scripts/research_textvqa_probe.py']}}
        pp=self.reports/'protocol.json'
        if pp.exists():
            previous=json.loads(pp.read_text())
            old_compare={k:v for k,v in previous.items() if k!='utc'}
            new_compare={k:v for k,v in self.protocol.items() if k!='utc'}
            if old_compare!=new_compare:
                # Registered, archived driver-only corrections may repair
                # execution/preflight without changing any scientific field.
                active=digest_file(Path(__file__))
                revisions=json.loads((self.reports/'technical_revisions.json').read_text())
                assert revisions[active]['kind']=='technical_fix'
                new_compare=copy.deepcopy(new_compare)
                new_compare['sources']['scripts/research_spatial_evidence_repair.py']=previous['sources']['scripts/research_spatial_evidence_repair.py']
                assert old_compare==new_compare,'Scientific V11 protocol changed'
            self.protocol=previous
        else:
            atomic_json(pp,self.protocol)
            for name in self.protocol['sources']:
                out=self.reports/'source_snapshot'/name;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes((ROOT/name).read_bytes())
            (self.reports/'plan.md').write_text((ROOT/'MAA_跨视图证据修复与粗尺度锚定_实验方案_v11.md').read_text())
        self.version=rank(json.dumps(self.protocol,sort_keys=True));self.started=time.monotonic()
        self.budget=self.storage/'budget.json';self.calls=json.loads(self.budget.read_text())['calls'] if self.budget.exists() else 0
        self.scorer=TextVQAAccuracyEvaluator();self.input_cache=OrderedDict();self.loaded_features=OrderedDict()
        self.fit_clean={c['question_id']:c for c in self.manifest['fit_clean']}

    def event(self,stage,**details):
        self.run.event('V11_'+stage,study_id=NAME,study_version=self.version,
            active_driver_sha256=digest_file(Path(__file__)),new_generation_attempts=self.calls,**details)

    def check(self):
        self.run.resource_check()
        assert time.monotonic()-self.started<43200,'V11 wall time reached'
        assert sum(p.stat().st_size for p in self.storage.rglob('*') if p.is_file())<24*1024**3,'V11 storage budget reached'

    def load(self):
        self.event('load');deterministic(42)
        self.engine=ResearchInference(self.run.config['base_model_path'])
        inject_maa_adapters(self.engine.model.get_vision_tower())
        self.engine.model.get_vision_tower().to(device='cuda',dtype=torch.float16)
        missing,unexpected=load_maa_adapter_state(self.engine.model,str(self.checkpoint),map_location='cpu',strict=False)
        assert not unexpected and not any('.maa_adapter.' in k for k in missing)
        self.engine.model.requires_grad_(False).eval()
        self.engine.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.engine.model.config.use_cache=False
        deterministic(42);self.module=SpatialEvidenceRepair().cuda()
        assert sum(p.numel() for p in self.module.parameters())==466752
        self.initial=copy.deepcopy(self.module.state_dict())

    def inputs(self,c):
        key=c['condition_id']
        if key not in self.input_cache:
            with Image.open(c['image_path']) as image:image=image.convert('RGB')
            if 'original_RGB_sha256' in c:
                assert hashlib.sha256(image.tobytes()).hexdigest()==c['original_RGB_sha256']
            if c['corruption']['name']!='clean':image=corrupt(image,c['corruption'])
            expected=c.get('rgb_sha256') or c.get('corrupted_rgb_sha256')
            if expected:assert hashlib.sha256(image.tobytes()).hexdigest()==expected
            self.input_cache[key]=self.engine.inputs(image,c['question']+self.protocol['suffix'])
            if len(self.input_cache)>4:self.input_cache.popitem(last=False)
        return self.input_cache[key]

    def feature_path(self,c):return self.storage/'features'/(c['condition_id']+'.pt')

    @torch.no_grad()
    def feature(self,c):
        key=c['condition_id'];path=self.feature_path(c)
        if key not in self.loaded_features:
            if path.exists():
                record=torch.load(path,map_location='cpu',weights_only=True)
                assert record['version_id']==self.version
            else:
                self.check();inputs=self.inputs(c);pixels=inputs['pixels']
                pixels=torch.cat(pixels) if isinstance(pixels,list) else pixels.flatten(0,1) if pixels.ndim==5 else pixels
                self.engine.model.eval();features=self.engine.model.get_vision_tower()(pixels)
                _,valid=anyres_patch_layout(inputs['image'].size,self.engine.model.config,len(features),'cuda')
                grid=get_anyres_image_grid_shape(inputs['image'].size,self.engine.model.config.image_grid_pinpoints,336)
                coordinates,support=global_correspondence(inputs['image'].size,grid,device='cuda')
                assert len(coordinates)==len(features)
                tokens=self.engine.tokenizer.encode(c['question'],add_special_tokens=False)
                q=self.engine.model.get_input_embeddings()(torch.tensor(tokens,device='cuda')).float().mean(0)
                record={'version_id':self.version,'features':features.cpu(),'valid':valid.cpu(),
                        'coordinates':coordinates.cpu(),'question':q.cpu(),
                        'image_RGB_sha256':hashlib.sha256(inputs['image'].tobytes()).hexdigest()}
                path.parent.mkdir(exist_ok=True);write_pt(path,record)
            self.loaded_features[key]=record
            if len(self.loaded_features)>8:self.loaded_features.popitem(last=False)
        else:self.loaded_features.move_to_end(key)
        return {k:v.cuda() if torch.is_tensor(v) else v for k,v in self.loaded_features[key].items()}

    def repaired(self,record,arm):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return self.module(record['features'],record['question'],record['valid'],record['coordinates'],
                               use_cross_view=arm!='coarse_no_cross')

    def project(self,features):
        projector=self.engine.model.get_model().mm_projector
        return projector(native_clip_layout(features,dtype=next(projector.parameters()).dtype)).float()

    def forward(self,c,features,tokens):
        inputs=self.inputs(c);ids=torch.cat([inputs['ids'],torch.tensor([tokens],device='cuda')],-1)
        self.engine.model.train(torch.is_grad_enabled() and features.requires_grad)
        with visual_override(self.engine.model,features=native_clip_layout(features)):
            out=self.engine.model(input_ids=ids,images=inputs['pixels'],image_sizes=inputs['image_sizes'],
                attention_mask=torch.ones_like(ids),use_cache=False,return_dict=True)
        logp,target=selected_log_probs(out.logits,tokens)
        return -logp.gather(-1,target[:,None]).mean(),out.logits[0,-len(tokens)-1:-1]

    @torch.inference_mode()
    def generate(self,c,features=None):
        self.check();assert self.calls<3000;self.calls+=1
        atomic_json(self.budget,{'utc':now(),'calls':self.calls,'limit':3000})
        self.engine.model.eval()
        return self.engine.generate(self.inputs(c),features=native_clip_layout(features) if features is not None else None,native=features is None)

    def most_agreed(self,c):
        scores=self.scorer._compute_answer_scores(c['answers']);highest=max(scores.values())
        return sorted(a for a,s in scores.items() if abs(s-highest)<1e-9),highest

    def smoke(self):
        pp=self.reports/'native_gradient_parity.json'
        if pp.exists():assert json.loads(pp.read_text())['status']=='passed';return
        chosen={}
        for c in self.train:
            f=self.feature(c)
            if len(f['features']) in (4,5):chosen.setdefault(len(f['features']),c)
            if set(chosen)=={4,5}:break
        assert set(chosen)=={4,5},'Native 4/5-view smoke cases unavailable'
        checks=[]
        for views,c in sorted(chosen.items()):
            self.module.load_state_dict(self.initial);f=self.feature(c)
            expected=self.generate(c)
            with torch.no_grad():fixed=self.repaired(f,'coarse_anchor')
            actual=self.generate(c,fixed);assert expected['token_ids']==actual['token_ids']
            answers,_=self.most_agreed(c);answer=answers[0]
            tokens=self.engine.tokenizer.encode(answer[:1].upper()+answer[1:]+' ',add_special_tokens=False)+[self.engine.tokenizer.eos_token_id]
            inputs=self.inputs(c);ids=torch.cat([inputs['ids'],torch.tensor([tokens],device='cuda')],-1)
            labels=torch.full_like(ids,-100);labels[:,-len(tokens):]=torch.tensor(tokens,device='cuda')
            self.engine.model.eval()
            with torch.no_grad():
                native=self.engine.model(input_ids=ids,images=inputs['pixels'],image_sizes=inputs['image_sizes'],
                    attention_mask=torch.ones_like(ids),labels=labels,use_cache=False,return_dict=True)
                loss,logits=self.forward(c,fixed,tokens)
                assert torch.equal(native.logits[0,-len(tokens)-1:-1],logits)
                assert abs(native.loss.item()-loss.item())<1e-5
            del native,loss,logits,fixed
            optimizer=torch.optim.AdamW(self.module.parameters(),lr=1e-4,foreach=False)
            scaler=torch.amp.GradScaler('cuda',init_scale=128)
            torch.cuda.reset_peak_memory_stats();fixed=self.repaired(f,'coarse_anchor')
            loss,_=self.forward(c,fixed,tokens);scaler.scale(loss).backward();scaler.unscale_(optimizer)
            norm=torch.nn.utils.clip_grad_norm_(self.module.parameters(),1,error_if_nonfinite=True)
            assert all(p.grad is None for p in self.engine.model.parameters())
            scaler.step(optimizer);scaler.update();assert self.module.output.weight.abs().max()>0
            with torch.no_grad():
                value=self.repaired(f,'coarse_anchor')
                assert torch.equal(value[~f['valid']],f['features'].float()[~f['valid']])
            checks.append({'views':views,'native_greedy_equal':True,'native_logits_equal':True,
                'native_CE_equal':True,'actual_update':True,'base_gradients_none':True,
                'gradient_norm':norm.item(),'peak_allocated_bytes':torch.cuda.max_memory_allocated()})
            self.module.zero_grad(set_to_none=True)
            del optimizer,scaler,loss,fixed,value
        self.module.load_state_dict(self.initial)
        atomic_json(pp,{'status':'passed','checks':checks,'smoke_updates_discarded':True})
        self.event('P1',checks=checks)

    @torch.no_grad()
    def prepare(self):
        existing=sum(p.stat().st_size for p in self.storage.rglob('*') if p.is_file())
        self.run.resource_check(max(0,24*1024**3-existing))
        for i,c in enumerate(self.manifest['fit_clean']+self.train):
            self.feature(c)
            if i%32==0 or i+1==3072:self.event('cache',completed=i+1,total=3072)
        labels=self.reports/'training_targets';labels.mkdir(exist_ok=True)
        for i,c in enumerate(self.manifest['fit_clean']):
            out=labels/(c['question_id']+'.json')
            if out.exists():assert json.loads(out.read_text())['version_id']==self.version;continue
            answers,highest=self.most_agreed(c);result=self.generate(c)
            score=self.scorer._compute_answer_scores(c['answers']).get(self.scorer.answer_processor(result['answer']),0.)
            choices=[]
            if score>=highest-1e-9 and not result['at_length_limit'] and result['token_ids'][-1]==self.engine.tokenizer.eos_token_id:
                tokens=result['token_ids']
            else:
                f=self.feature(c)
                for answer in answers:
                    for surface in sorted({answer,answer+' ',answer[:1].upper()+answer[1:],answer[:1].upper()+answer[1:]+' '}):
                        t=self.engine.tokenizer.encode(surface,add_special_tokens=False)+[self.engine.tokenizer.eos_token_id]
                        assert t and len(t)<=64
                        loss,_=self.forward(c,f['features'],t)
                        choices.append({'surface':surface,'tokens':t,'NLL':loss.item()})
                tokens=min(choices,key=lambda r:r['NLL'])['tokens']
            atomic_json(out,{'version_id':self.version,'question_id':c['question_id'],'clean_native':result,
                            'native_soft_score':score,'highest_human_soft_score':highest,'tokens':tokens,'choices':choices})
            if i%16==0 or i+1==1024:self.event('targets',completed=i+1,total=1024)
        atomic_json(self.reports/'targets_fixed.json',{'utc':now(),'training_questions':1024,'evaluation_used':False,
                    'all_target_sha256':{p.name:digest_file(p) for p in labels.glob('*.json')}})

    def terms(self,c,arm):
        f=self.feature(c);fixed=self.repaired(f,arm)
        target=json.loads((self.reports/'training_targets'/(c['question_id']+'.json')).read_text())
        assert target['version_id']==self.version
        task,_=self.forward(c,fixed,target['tokens']);anchor=task*0;identity=task*0
        if arm!='task_only':
            clean=self.feature(self.fit_clean[c['question_id']]);v=f['valid']
            with torch.no_grad():
                base_z=self.project(f['features']);clean_z=self.project(clean['features'])
                gap=(base_z-clean_z)[v].square().mean().clamp_min(.001)
            z=self.project(fixed);clean_fixed=self.repaired(clean,arm)
            if arm=='full_anchor':anchor=(z-clean_z)[v].square().mean()/gap
            else:anchor=pooled_feature_loss(z,clean_z,v,pool=2)/gap
            identity=(self.project(clean_fixed)-clean_z)[clean['valid']].square().mean()/gap
        return task+.1*anchor+.1*identity,{'CE':task.item(),'anchor':anchor.item(),'identity':identity.item()}

    @torch.no_grad()
    def probe_training_loss(self,arm):
        chosen=sorted(self.train,key=lambda c:rank('v11_fixed_probe:'+c['condition_id']))[:32]
        losses=[]
        for c in chosen:
            f=self.feature(c);fixed=self.repaired(f,arm)
            target=json.loads((self.reports/'training_targets'/(c['question_id']+'.json')).read_text())['tokens']
            loss,_=self.forward(c,fixed,target);losses.append(loss.item())
        return float(np.mean(losses))

    def fit(self,arm):
        final=self.storage/(arm+'_final.pt')
        if final.exists():
            state=torch.load(final,map_location='cpu',weights_only=True);assert state['version_id']==self.version;return
        deterministic(42);self.module.load_state_dict(self.initial);self.module.train()
        optimizer=torch.optim.AdamW(self.module.parameters(),lr=1e-4,weight_decay=.01,foreach=False)
        schedule=lambda step: (step+1)/16 if step<16 else .5*(1+math.cos(math.pi*(step-16)/(256-16)))
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)
        scaler=torch.amp.GradScaler('cuda',init_scale=128)
        order=list(range(len(self.train)));random.Random(42).shuffle(order);cursor=0;step=0;history=[]
        state_path=self.storage/(arm+'_resume.pt');started=time.monotonic()
        if state_path.exists():
            state=torch.load(state_path,map_location='cpu',weights_only=False);assert state['version_id']==self.version
            self.module.load_state_dict(state['module']);optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler']);scaler.load_state_dict(state['scaler'])
            cursor=state['cursor'];step=state['step'];history=state['history'];restore_rng(state['rng'])
            initial_loss=state['initial_probe_CE']
        else:initial_loss=self.probe_training_loss(arm)
        writer=SummaryWriter(str(STORAGE/'tensorboard'/self.run.run_id/'v11_spatial_evidence'/arm))
        torch.cuda.reset_peak_memory_stats()
        while cursor<len(order):
            self.check();optimizer.zero_grad(set_to_none=True);batch=order[cursor:cursor+8];sums=defaultdict(float)
            for index in batch:
                loss,metrics=self.terms(self.train[index],arm)
                assert torch.isfinite(loss),'Nonfinite V11 loss'
                scaler.scale(loss/len(batch)).backward()
                for k,value in metrics.items():sums[k]+=value/len(batch)
                sums['loss']+=loss.item()/len(batch)
            scaler.unscale_(optimizer)
            norm=torch.nn.utils.clip_grad_norm_(self.module.parameters(),1,error_if_nonfinite=True)
            assert all(p.grad is None for p in self.engine.model.parameters())
            previous_scale=scaler.get_scale();scaler.step(optimizer);scaler.update()
            assert scaler.get_scale()>=previous_scale,'Nonfinite gradient skipped fixed update'
            scheduler.step();cursor+=len(batch);step+=1
            row={'step':step,'examples':cursor,**dict(sums),'gradient_norm':norm.item(),'lr':optimizer.param_groups[0]['lr']}
            history.append(row)
            for k,value in row.items():
                if isinstance(value,(int,float)):writer.add_scalar('train/'+k,value,step)
            write_pt(state_path,{'version_id':self.version,'arm':arm,'module':self.module.state_dict(),
                'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),
                'cursor':cursor,'step':step,'history':history,'initial_probe_CE':initial_loss,'rng':capture_rng()})
            if step%8==0 or cursor==len(order):self.event('train',arm=arm,completed=step,total=256,**dict(sums))
        assert step==256 and cursor==2048
        final_loss=self.probe_training_loss(arm)
        write_pt(final,{'version_id':self.version,'arm':arm,'module':{k:v.cpu() for k,v in self.module.state_dict().items()},'step':step})
        atomic_json(self.reports/(arm+'_training.json'),{'status':'trained','updates':256,'examples':2048,
            'initial_fixed_train_probe_CE':initial_loss,'final_fixed_train_probe_CE':final_loss,
            'seconds_this_invocation':time.monotonic()-started,'history':history,'checkpoint_sha256':digest_file(final),
            'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'checkpoint_selection':'fixed final'})
        writer.close();optimizer.zero_grad(set_to_none=True);del optimizer,scheduler,scaler

    @torch.inference_mode()
    def evaluate(self,arm):
        state=torch.load(self.storage/(arm+'_final.pt'),map_location='cpu',weights_only=True)
        assert state['version_id']==self.version;self.module.load_state_dict(state['module']);self.module.eval()
        directory=self.reports/'evaluation'/arm;directory.mkdir(parents=True,exist_ok=True)
        cases=[('noisy',c) for c in self.manifest['evaluation_noisy']]+[('clean',c) for c in self.manifest['evaluation_clean']]
        for i,(role,c) in enumerate(cases):
            out=directory/(c['condition_id']+'.json')
            if out.exists():assert json.loads(out.read_text())['version_id']==self.version;continue
            f=self.feature(c);fixed=self.repaired(f,arm);result=self.generate(c,fixed)
            score=self.scorer._compute_answer_scores(c['answers']).get(self.scorer.answer_processor(result['answer']),0.)
            atomic_json(out,{'version_id':self.version,'role':role,'condition':c,'result':result,'score':score,
                        'gold_or_clean_inputs_used':False})
            if i%16==0 or i+1==len(cases):self.event('evaluate',arm=arm,role=role,completed=i+1,total=len(cases))

    def summarize(self):
        metrics={}
        for role,key in [('noisy','evaluation_noisy'),('clean','evaluation_clean')]:
            cases=self.manifest[key]
            scores={arm:[json.loads((self.reports/'evaluation'/arm/(c['condition_id']+'.json')).read_text())['score'] for c in cases] for arm in ARMS}
            for arm in ['maa_trained','maa_official','vlm_base','raw_repair_one','raw_repair_five','maa_repair_five']:
                scores[arm]=[json.loads((self.run.reports/'v10_textvqa_probe_s42/evaluation'/arm/(c['condition_id']+'.json')).read_text())['score'] for c in cases]
            metrics[role]={}
            for arm,values in scores.items():
                delta=[a-b for a,b in zip(values,scores['maa_trained'])]
                metrics[role][arm]={'total':len(values),'accuracy':float(np.mean(values)),
                    'gain_over_MAA_pp':100*float(np.mean(delta)),'image_group_95_interval_pp':intervals(cases,delta)}
            comparisons={}
            for control,values in scores.items():
                delta=[a-b for a,b in zip(scores['coarse_anchor'],values)]
                comparisons[control]={'gain_pp':100*float(np.mean(delta)),'image_group_95_interval_pp':intervals(cases,delta)}
            metrics[role]['main_candidate_comparisons']=comparisons
        summary={'status':'completed_exploratory_only','primary_candidate':'coarse_anchor','metrics':metrics,
                 'SCI_established':False,'new_generation_attempts':self.calls,
                 'strict_over_3pp_over_MAA':metrics['noisy']['coarse_anchor']['gain_over_MAA_pp']>3,
                 'all_arms_reported':True,'independent_confirmation_still_required':True}
        atomic_json(self.reports/'summary.json',summary)
        text='# V11 跨视图修复：探索结果\n\n此批是已观察过的训练划分探测集，不是独立确认。\n\n| 方法 | 退化分数 | 相对我们 MAA | 95% 区间 | 干净分数 |\n| --- | ---: | ---: | ---: | ---: |\n'
        for arm,m in metrics['noisy'].items():
            if arm=='main_candidate_comparisons':continue
            lo,hi=m['image_group_95_interval_pp']
            text+=f"| {arm} | {100*m['accuracy']:.2f}% | {m['gain_over_MAA_pp']:+.2f} pp | [{lo:+.2f}, {hi:+.2f}] | {100*metrics['clean'][arm]['accuracy']:.2f}% |\n"
        text+='\n粗尺度候选对所有同监督控制的配对差保留在 summary.json；固定训练 probe 只检验学习，不是泛化证据。单次正结果不保证 SCI 接收。\n'
        (self.reports/'EXPLORATORY_REPORT.md').write_text(text)
        self.event('complete',status='completed_exploratory_only',report=str(self.reports/'EXPLORATORY_REPORT.md'))

    def main(self):
        assert json.loads((self.run.reports/'v10_textvqa_probe_s42/summary.json').read_text())['status']=='completed_training_split_feasibility_only'
        self.load();self.smoke();self.prepare()
        for arm in ARMS:self.fit(arm)
        atomic_json(self.reports/'all_weights_fixed.json',{'utc':now(),'checkpoint_sha256':{a:digest_file(self.storage/(a+'_final.pt')) for a in ARMS}})
        for arm in ARMS:self.evaluate(arm)
        self.summarize()


if __name__=='__main__':
    import sys
    study=Study()
    if '--freeze-only' in sys.argv:print(json.dumps({'status':'frozen_before_training','version_id':study.version}))
    else:study.main()
