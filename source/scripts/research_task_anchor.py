#!/usr/bin/env python3
"""V5: matched post-Connector adapters on the actual frozen trained MAA."""
from collections import Counter, OrderedDict, defaultdict
from contextlib import nullcontext
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import time
import traceback

from PIL import Image
import torch
from torch.utils.tensorboard import SummaryWriter

from maa.checkpoint import load_maa_adapter_state
from maa.modeling import inject_maa_adapters
from maa.research_data import corrupt, score_gqa
from maa.research_inference import ResearchInference
from maa.research_runtime import ResearchRun, ROOT, atomic_json, deterministic, digest_file, now, STORAGE
from maa.semantic_evidence import selected_log_probs
from maa.task_anchor import TaskAnchorMLP, anchor_weights, feature_terms, projected_override, without_maa
from maa.token_repair import anyres_patch_layout
from scripts.research_label_utility import image_group_interval


ARMS = ['mse_only','ce_only','fixed_hybrid','fixed_hybrid_id','dual_anchor']
BASELINES = ['maa_trained','maa_official','vlm_base']


def rank(value): return hashlib.sha256(value.encode()).hexdigest()


def write_pt(path, value):
    temporary=path.with_suffix('.partial');torch.save(value,temporary);temporary.replace(path)


def make_manifest(run, reports):
    path=reports/'manifest.json'
    if path.exists(): return json.loads(path.read_text())
    v4=json.loads((run.reports/'v4_semantic_evidence_pilot_s42/manifest.json').read_text())
    v3=json.loads((run.reports/'v3_paired_repair_pilot_s42/manifest.json').read_text())
    original_groups=[json.loads(s) for s in (Path(run.config['data_manifest_directory'])/'qa_groups.jsonl').open()]
    old_qids={q['question_id'] for g in original_groups for q in g['questions']}
    excluded={c['group_id'] for c in v3['train']} | {p[s]['group_id'] for p in v4['internal_pairs'] for s in ['first','second']}
    candidates=set(v4['internal_groups'])-excluded
    questions=json.loads((run.reports/'v4_semantic_evidence_feasibility/training_questions.json').read_text())
    by_group=defaultdict(list)
    for q in questions:
        if q['group_id'] in candidates and q['question_id'] not in old_qids:by_group[q['group_id']].append(q)
    chosen=[];confirm=[]
    for gid in sorted(candidates,key=lambda g:rank('v5_confirm_group:'+g)):
        eligible=sorted(by_group[gid],key=lambda q:rank('v5_confirm_question:'+q['question_id']))
        if len(eligible)<2:continue
        chosen.append(gid)
        for q in eligible[:2]:
            for index in [0,1]:
                corruption={'name':['gaussian_noise','gaussian_blur','jpeg','brightness'][(int(rank(q['question_id'])[:8],16)+index)%4],
                            'severity':index+1,'seed':int(rank('v5_corruption:'+q['question_id']+':'+str(index))[:8],16)}
                confirm.append(dict(q,role='v5_confirmation_only',condition_id='v5_confirm_'+q['question_id']+'_'+str(index),corruption=corruption))
        if len(chosen)==60:break
    assert len(chosen)==60 and len(confirm)==240
    train=[dict(c,role='v5_fit') for c in v4['train_conditions']]
    development=v4['development']
    assert not {c['group_id'] for c in train}&set(chosen)
    assert len(train)==2048 and len({c['question_id'] for c in train})==1024
    manifest={'train':train,'development':development,'confirmation':confirm,'confirmation_groups':chosen,
              'new_confirmation_groups_available':len(candidates),
              'groups_with_two_unseen_QA_available':sum(len(by_group[g])>=2 for g in candidates),
              'confirmation_size_adjustment_before_any_outputs':'62 groups have >=2 questions outside old two-question lists; predeclare 60 complete groups instead of padding/reusing historical questions',
              'excluded_prior_V3_fit_and_V4_internal_groups':sorted(excluded),
              'confirmation_prior_selected_QA_ids_excluded':True,'source_V4_manifest_sha256':digest_file(run.reports/'v4_semantic_evidence_pilot_s42/manifest.json'),
              'role_change':'Same V4 fit images now train a new post-Connector adapter on frozen trained MAA; new confirmation images are disjoint',
              'calibration_pilot_test_feature_test_RBench_used':False}
    atomic_json(path,manifest);return manifest


class Study:
    def __init__(self):
        self.run=ResearchRun();self.name='v5_task_anchor_s42'
        self.reports=self.run.reports/self.name;self.storage=self.run.run/self.name
        for p in [self.reports,self.storage]:p.mkdir(exist_ok=True)
        self.manifest=make_manifest(self.run,self.reports)
        self.train=self.manifest['train']
        self.paths={'maa_trained':ROOT/'runs/maa_full_4090/seed42/best_adapter.pth',
                    'maa_official':ROOT/'checkpoints/maa_official/maa.pth'}
        self.signatures={k:digest_file(p) for k,p in self.paths.items()}
        assert self.signatures['maa_trained']=='d7a2b7bdea46e068ad88cbaf4c9e08be83c9451de2545324d9615276285617ae'
        self.protocol={'study_id':self.name,'version':1,'seed':42,'primary_baseline':'maa_trained',
            'baseline_signatures':self.signatures,'native_model_index_sha256':digest_file(Path(self.run.config['base_model_path'])/'model.safetensors.index.json'),
            'manifest_sha256':digest_file(self.reports/'manifest.json'),
            'plan_sha256':digest_file(ROOT/'MAA_任务引导双锚残差修复_实验方案_v5.md'),
            'sources':{str(p.relative_to(ROOT)):digest_file(p) for p in [Path(__file__),ROOT/'maa/task_anchor.py',ROOT/'maa/research_inference.py',ROOT/'maa/research_data.py',ROOT/'maa/modeling.py',ROOT/'maa/checkpoint.py',ROOT/'maa/semantic_evidence.py']},
            'architecture':'Frozen trained MAA plus post-Connector LayerNorm4096/Linear4096->64/GELU/Linear64->4096 zero residual; native retained patches only',
            'arms':ARMS,'optimizer':'AdamW','learning_rate':3e-4,'weight_decay':.01,'effective_batch':8,'epochs':1,'grad_scaler_init_scale':128,
            'normalization':'mean retained-patch MSE divided by stop_gradient(max(noisy-clean baseline projected MSE,0.001))',
            'losses':{'mse_only':'clean MSE','ce_only':'QA','fixed_hybrid':'QA+.1cleanMSE',
                      'fixed_hybrid_id':'QA+.1cleanMSE+.1identity','dual_anchor':'QA+.1(wc*cleanMSE+wb*baselineMSE)+.1identity'},
            'anchor_policy':'noisy correct -> wc0 wb1; noisy wrong & clean correct -> wc1 wb0; both wrong -> wc0 wb.1; fit only',
            'response_targets':'Frozen trained MAA correct clean native tokens; else minimum-NLL official-answer legal case/trailing-space form plus EOS; all arms share targets',
            'checkpoint_selection':'fixed last update; no outcome-dependent selection',
            'confirmation_opened':'only after every one of five fixed checkpoints exists; no retraining based on results',
            'generation_limit':11000,'global_generation_limit':50000,'per_arm_training_seconds':7200,
            'per_invocation_seconds':43200,'additional_storage_bytes':2*1024**3,'projected_RAM_LRU_records':16,
            'no_new_disk_feature_cache':True,'paired_clean_and_correctness_training_only':True,
            'deployment':'one native greedy generation, image and actual question only; no clean, answer, correctness or anchor selector inputs',
            'authorization':'参考这个思想针对本仓库想点子、设计实验并实际验证相对 baseline 是否提升'}
        p=self.reports/'protocol.json'
        if p.exists():
            frozen=json.loads(p.read_text())
            if frozen!=self.protocol:
                key='scripts/research_task_anchor.py'
                a=dict(frozen,sources={k:v for k,v in frozen['sources'].items() if k!=key})
                b=dict(self.protocol,sources={k:v for k,v in self.protocol['sources'].items() if k!=key})
                assert a==b,'Scientific protocol changed: create a new study/version'
                revisions=json.loads((self.reports/'technical_revisions.json').read_text())
                assert revisions[digest_file(Path(__file__))]['kind']=='technical_fix'
                self.protocol=frozen
        else:
            atomic_json(p,self.protocol)
            for source in self.protocol['sources']:
                out=self.reports/'source_snapshot'/source;out.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(ROOT/source,out)
            shutil.copy2(ROOT/'MAA_任务引导双锚残差修复_实验方案_v5.md',self.reports/'plan.md')
        self.version=hashlib.sha256(json.dumps(self.protocol,sort_keys=True).encode()).hexdigest()
        self.calls_path=self.storage/'budget.json';self.calls=json.loads(self.calls_path.read_text())['attempted_generations'] if self.calls_path.exists() else 0
        self.started=time.monotonic();self.projected_cache=OrderedDict();self.input_cache=OrderedDict();self.compute=Counter()

    def event(self,stage,status='running',**details):
        self.run.event('V5_'+stage,status,study_id=self.name,study_version=self.version,
                       active_driver_sha256=digest_file(Path(__file__)),new_generation_attempts=self.calls,**details)

    def check(self):
        self.run.resource_check()
        if time.monotonic()-self.started>43200:raise RuntimeError('V5 invocation wall-time budget reached')
        if sum(p.stat().st_size for p in self.storage.rglob('*') if p.is_file())>2*1024**3:raise RuntimeError('V5 extra storage budget reached')

    def load(self):
        self.event('prepare',substage='loading_native_7B_and_frozen_trained_MAA')
        self.engine=ResearchInference(self.run.config['base_model_path'])
        inject_maa_adapters(self.engine.model.get_vision_tower())
        self.engine.model.get_vision_tower().to(device='cuda',dtype=torch.float16).eval().requires_grad_(False)
        self.variant=None;self.set_variant('maa_trained')
        self.engine.model.requires_grad_(False)
        self.engine.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.engine.model.config.use_cache=False
        deterministic(42);self.adapter=TaskAnchorMLP().cuda()
        self.initial_path=self.storage/'initial_adapter.pt'
        if not self.initial_path.exists():write_pt(self.initial_path,self.adapter.state_dict())
        self.initial=torch.load(self.initial_path,map_location='cpu',weights_only=True)
        self.adapter.load_state_dict(self.initial)
        assert sum(p.numel() for p in self.adapter.parameters())==536640
        self.suffix='\nAnswer the question using a single word or short phrase.'

    def set_variant(self,label):
        target='maa_official' if label=='maa_official' else 'maa_trained'
        if self.variant!=target:
            missing,unexpected=load_maa_adapter_state(self.engine.model,str(self.paths[target]),map_location='cpu',strict=False)
            assert not unexpected and not any('.maa_adapter.' in k for k in missing)
            self.engine.model.requires_grad_(False);self.variant=target

    def inputs(self,c,clean=False):
        key=(c['image_id'],'clean' if clean else json.dumps(c['corruption'],sort_keys=True),c['question'])
        if key not in self.input_cache:
            image=Image.open(c['image_path']).convert('RGB')
            if not clean:image=corrupt(image,c['corruption'])
            self.input_cache[key]=self.engine.inputs(image,c['question']+self.suffix)
            if len(self.input_cache)>4:self.input_cache.popitem(last=False)
        return self.input_cache[key]

    @torch.no_grad()
    def features(self,c,clean=False,variant='maa_trained'):
        self.set_variant(variant)
        key=(variant,c['image_id'],'clean' if clean else json.dumps(c['corruption'],sort_keys=True))
        if key not in self.projected_cache:
            inputs=self.inputs(c,clean);pixels=inputs['pixels']
            pixels=torch.cat(pixels) if isinstance(pixels,list) else pixels.flatten(0,1) if pixels.ndim==5 else pixels
            self.engine.model.get_vision_tower().eval()
            with without_maa(self.engine.model) if variant=='vlm_base' else nullcontext():
                hidden=self.engine.model.get_vision_tower()(pixels)
            z=self.engine.model.get_model().mm_projector(hidden)
            _,valid=anyres_patch_layout(inputs['image'].size,self.engine.model.config,z.shape[0],'cuda')
            self.projected_cache[key]=(z.cpu(),valid.cpu())
            if len(self.projected_cache)>16:self.projected_cache.popitem(last=False)
            self.compute['vision_and_projector_encodes']+=1
        else:self.projected_cache.move_to_end(key)
        z,v=self.projected_cache[key]
        return z.cuda().float(),v.cuda()

    def forward(self,c,z,tokens,clean=False):
        inputs=self.inputs(c,clean);ids=torch.cat([inputs['ids'],torch.tensor([tokens],device='cuda')],-1)
        self.engine.model.train(torch.is_grad_enabled() and z.requires_grad)
        with projected_override(self.engine.model,z):
            output=self.engine.model(input_ids=ids,images=inputs['pixels'],image_sizes=inputs['image_sizes'],
                attention_mask=torch.ones_like(ids),use_cache=False,return_dict=True)
        probabilities,target=selected_log_probs(output.logits,tokens)
        loss=-probabilities.gather(-1,target[:,None]).mean()
        self.compute['LLM_forward_calls']+=1;self.compute['LLM_forward_positions']+=output.logits.shape[1]
        return loss,output.logits[0,-len(tokens)-1:-1]

    def generate(self,c,z=None,clean=False,variant='maa_trained'):
        self.check()
        if self.calls>=11000:raise RuntimeError('V5 generation budget reached')
        self.calls+=1;atomic_json(self.calls_path,{'attempted_generations':self.calls,'limit':11000,'utc':now()})
        self.set_variant(variant);self.engine.model.eval()
        with (without_maa(self.engine.model) if z is None and variant=='vlm_base' else nullcontext()):
            with projected_override(self.engine.model,z) if z is not None else nullcontext():
                return self.engine.generate(self.inputs(c,clean),native=True)

    def smoke(self):
        p=self.reports/'P1_smoke.json'
        if p.exists() and json.loads(p.read_text())['status']=='passed':return
        selected={}
        for c in self.train:
            z,v=self.features(c)
            if len(z) in (3,5) and len(z) not in selected:selected[len(z)]=c
            if len(selected)==2:break
        assert set(selected)=={3,5}
        report={'status':'running','primary_baseline_weight_sha256':self.signatures['maa_trained'],'parameters':536640,'cases':[]}
        for views,c in selected.items():
            self.adapter.load_state_dict(self.initial);z,v=self.features(c)
            native=self.generate(c)
            with torch.no_grad():fixed=self.adapter(z,v)
            patched=self.generate(c,fixed)
            assert native['token_ids']==patched['token_ids'],'Zero adapter changed native MAA generation'
            answer=c['answer'];tokens=self.engine.tokenizer.encode(answer[:1].upper()+answer[1:]+' ',add_special_tokens=False)+[self.engine.tokenizer.eos_token_id]
            inputs=self.inputs(c);ids=torch.cat([inputs['ids'],torch.tensor([tokens],device='cuda')],-1)
            labels=torch.full_like(ids,-100);labels[:,-len(tokens):]=torch.tensor(tokens,device='cuda')
            self.engine.model.eval()
            with torch.no_grad():
                native_output=self.engine.model(input_ids=ids,images=inputs['pixels'],image_sizes=inputs['image_sizes'],attention_mask=torch.ones_like(ids),labels=labels,use_cache=False,return_dict=True)
                loss,logits=self.forward(c,fixed,tokens)
                assert torch.equal(native_output.logits[0,-len(tokens)-1:-1],logits)
                assert abs(native_output.loss.item()-loss.item())<1e-5
            del native_output,loss,logits
            self.adapter.train();optimizer=torch.optim.AdamW(self.adapter.parameters(),lr=3e-4,foreach=False)
            scaler=torch.amp.GradScaler('cuda',init_scale=128)
            torch.cuda.reset_peak_memory_stats()
            with torch.autocast('cuda',dtype=torch.bfloat16):fixed=self.adapter(z,v)
            loss,_=self.forward(c,fixed,tokens);scaler.scale(loss).backward();scaler.unscale_(optimizer)
            norm=torch.nn.utils.clip_grad_norm_(self.adapter.parameters(),1,error_if_nonfinite=True)
            assert all(p.grad is None for p in self.engine.model.parameters())
            scaler.step(optimizer);scaler.update()
            assert self.adapter.up.weight.abs().max()>0
            assert torch.equal(self.adapter(z,v)[~v],z[~v])
            row={'views':views,'role':'fit','native_MAA_greedy_identity':True,'logit_max_difference':0.,
                 'native_answer_loss_parity':True,'actual_parameter_update':True,'frozen_MAA_and_LLM_gradients_none':True,
                 'gradient_norm':norm.item(),'maximum_gpu_allocated_bytes':torch.cuda.max_memory_allocated()}
            report['cases'].append(row);atomic_json(p,report);self.event('P1',substage='native_MAA_parity_and_update',**row)
            optimizer.zero_grad(set_to_none=True);del optimizer,scaler,loss,fixed
            gc.collect();torch.cuda.empty_cache()
        # Check continuity with the repository's saved deterministic MAA baseline.
        for c in self.manifest['development'][:2]:
            old=self.cached_baseline('maa_trained',c)
            actual=self.generate(c)
            assert old['token_ids']==actual['token_ids'],'Frozen trained MAA differs from prior deterministic baseline'
        report.update(status='passed',prior_MAA_baseline_two_case_token_identity=True,technical_updated_weights_discarded=True)
        atomic_json(p,report);self.adapter.load_state_dict(self.initial);self.event('P1','passed',report=str(p))

    def cached_baseline(self,label,c):
        tag={'maa_trained':'trained','maa_official':'official','vlm_base':'base'}[label]
        p=self.run.run/'G0_baselines'/(tag+'_'+c['condition_id']+'.json')
        if not p.exists():return None
        row=json.loads(p.read_text());assert row['condition']==c
        if label!='vlm_base':assert row['weight_signature']==self.signatures[label]
        assert row['protocol']['inference_code_sha256']==digest_file(ROOT/'maa/research_inference.py')
        assert row['protocol']['scoring_code_sha256']==digest_file(ROOT/'maa/research_data.py')
        return row['result']

    def prepare(self):
        clean_dir=self.reports/'clean_training';clean_dir.mkdir(exist_ok=True)
        noisy_dir=self.reports/'training_labels';noisy_dir.mkdir(exist_ok=True)
        unique={c['question_id']:c for c in self.train}
        for i,(qid,c) in enumerate(unique.items()):
            p=clean_dir/(qid+'.json')
            if p.exists():continue
            z,v=self.features(c,clean=True);result=self.generate(c,z,clean=True)
            correct=score_gqa(result['answer'],c['answer']);choices=[]
            if correct:tokens=result['token_ids']
            else:
                a=c['answer']
                with torch.no_grad():
                    for surface in dict.fromkeys([a,a[:1].upper()+a[1:],a+' ',a[:1].upper()+a[1:]+' ']):
                        t=self.engine.tokenizer.encode(surface,add_special_tokens=False)+[self.engine.tokenizer.eos_token_id]
                        loss,_=self.forward(c,z,t,clean=True);choices.append({'surface':surface,'tokens':t,'loss':loss.item()})
                tokens=min(choices,key=lambda s:s['loss'])['tokens']
            atomic_json(p,{'question_id':qid,'correct':correct,'result':result,'tokens':tokens,'choices':choices,'version_id':self.version,'role':'fit'})
            if i%16==0 or i+1==len(unique):self.event('prepare',substage='frozen_MAA_clean_training_responses',completed=i+1,total=len(unique))
        for i,c in enumerate(self.train):
            p=noisy_dir/(c['condition_id']+'.json')
            if p.exists():continue
            z,v=self.features(c);result=self.generate(c,z);b=score_gqa(result['answer'],c['answer'])
            clean=json.loads((clean_dir/(c['question_id']+'.json')).read_text());wc,wb=anchor_weights(b,clean['correct'])
            atomic_json(p,{'condition_id':c['condition_id'],'base_result':result,'base_correct':b,'clean_correct':clean['correct'],
                          'clean_weight':wc,'base_weight':wb,'tokens':clean['tokens'],'version_id':self.version,'role':'fit'})
            if i%16==0 or i+1==len(self.train):self.event('prepare',substage='training_only_MAA_anchor_labels',completed=i+1,total=len(self.train))
        counts=Counter()
        for c in self.train:
            r=json.loads((noisy_dir/(c['condition_id']+'.json')).read_text());counts[f"noisy{r['base_correct']}_clean{r['clean_correct']}"]+=1
        atomic_json(self.reports/'training_anchor_summary.json',{'conditions':len(self.train),'categories':dict(counts),'training_only':True})

    def train_arm(self,arm):
        summary=self.reports/(arm+'_training.json');checkpoint=self.storage/(arm+'.pt')
        if summary.exists():return
        self.adapter.load_state_dict(self.initial);self.adapter.train()
        optimizer=torch.optim.AdamW(self.adapter.parameters(),lr=3e-4,weight_decay=.01,foreach=False)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=256)
        scaler=torch.amp.GradScaler('cuda',init_scale=128,growth_interval=1000)
        order=list(range(len(self.train)));random.Random(4200).shuffle(order)
        cursor=step=0;elapsed_before=0.;prior_compute=Counter();maximum=0
        if checkpoint.exists():
            state=torch.load(checkpoint,map_location='cpu',weights_only=False);assert state['version_id']==self.version and state['arm']==arm
            self.adapter.load_state_dict(state['adapter']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);scaler.load_state_dict(state['scaler'])
            cursor,step,elapsed_before=state['cursor'],state['step'],state['elapsed_seconds'];prior_compute.update(state['compute']);maximum=state['maximum_gpu_allocated_bytes']
        initial_compute=self.compute.copy();started=time.monotonic();elapsed=elapsed_before;arm_compute=prior_compute.copy()
        writer=SummaryWriter(str(STORAGE/'tensorboard'/self.run.run_id/self.name/arm),purge_step=step+1)
        while cursor<len(order):
            self.check();elapsed=elapsed_before+time.monotonic()-started
            if elapsed>7200:raise RuntimeError('V5 arm cumulative training time limit reached')
            optimizer.zero_grad(set_to_none=True);group=order[cursor:cursor+8];totals=defaultdict(float)
            torch.cuda.reset_peak_memory_stats()
            for index in group:
                c=self.train[index];r=json.loads((self.reports/'training_labels'/(c['condition_id']+'.json')).read_text());assert r['version_id']==self.version
                z,v=self.features(c);zc,vc=self.features(c,clean=True);assert torch.equal(v,vc)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    fixed=self.adapter(z,v)
                    clean_fixed=self.adapter(zc,v) if arm in ['fixed_hybrid_id','dual_anchor'] else None
                rec,base,identity,gap=feature_terms(fixed,clean_fixed,z,zc,v)
                task=rec.detach()*0
                if arm!='mse_only':task,_=self.forward(c,fixed,r['tokens'])
                if arm=='mse_only':loss=rec
                elif arm=='ce_only':loss=task
                elif arm=='fixed_hybrid':loss=task+.1*rec
                elif arm=='fixed_hybrid_id':loss=task+.1*rec+.1*identity
                else:loss=task+.1*(r['clean_weight']*rec+r['base_weight']*base)+.1*identity
                assert torch.isfinite(loss)
                scaler.scale(loss/len(group)).backward();self.compute['backward_calls']+=1
                if arm!='mse_only':self.compute['LLM_backward_calls']+=1
                values={'loss':loss,'QA':task,'clean_anchor':rec,'base_anchor':base,'identity':identity,'gap':gap,
                        'residual_L2':(fixed-z)[v].norm()/z[v].norm().clamp_min(1e-8)}
                for k,value in values.items():totals[k]+=value.item()/len(group)
                del fixed,clean_fixed,task,loss,rec,base,identity,z,zc
            scaler.unscale_(optimizer);norm=torch.nn.utils.clip_grad_norm_(self.adapter.parameters(),1,error_if_nonfinite=True)
            assert norm>0 and all(p.grad is None for p in self.engine.model.parameters())
            previous_scale=scaler.get_scale();scaler.step(optimizer);scaler.update();assert scaler.get_scale()>=previous_scale,'Nonfinite gradient skipped an update'
            assert all(torch.isfinite(p).all() for p in self.adapter.parameters())
            scheduler.step();cursor+=len(group);step+=1
            maximum=max(maximum,torch.cuda.max_memory_allocated());elapsed=elapsed_before+time.monotonic()-started
            arm_compute=prior_compute+(self.compute-initial_compute)
            write_pt(checkpoint,{'adapter':self.adapter.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
                    'scaler':scaler.state_dict(),'cursor':cursor,'step':step,'elapsed_seconds':elapsed,'maximum_gpu_allocated_bytes':maximum,
                    'compute':dict(arm_compute),'version_id':self.version,'arm':arm})
            totals.update(step=step,cursor=cursor,grad_norm=norm.item(),lr=optimizer.param_groups[0]['lr'])
            with (self.reports/(arm+'_metrics.jsonl')).open('a') as f:f.write(json.dumps(dict(totals))+'\n')
            for k,value in totals.items():writer.add_scalar('train/'+k,value,step)
            writer.flush();self.event('train',arm=arm,completed=cursor,total=len(order),optimizer_step=step,loss=totals['loss'],gpu_peak_allocated_bytes=maximum)
        writer.close();optimizer.zero_grad(set_to_none=True)
        atomic_json(summary,{'status':'trained','arm':arm,'conditions':len(self.train),'optimizer_steps':step,'epochs':1,
            'elapsed_training_seconds':elapsed,'maximum_gpu_allocated_bytes':maximum,'compute':dict(arm_compute),
            'checkpoint_sha256':digest_file(checkpoint),'frozen_MAA_weights_updated':False,'last_checkpoint_not_selected_by_accuracy':True})
        del optimizer,scheduler,scaler;gc.collect();torch.cuda.empty_cache()

    @staticmethod
    def cases(conditions,prefix):
        unique={c['question_id']:c for c in conditions}
        return [(prefix,c,False) for c in conditions]+[(prefix+'_clean',dict(c,condition_id=c['question_id']+'_clean'),True) for c in unique.values()]

    def evaluate(self,label,cases):
        directory=self.reports/'evaluation'/label;directory.mkdir(exist_ok=True,parents=True)
        if label in ARMS:
            state=torch.load(self.storage/(label+'.pt'),map_location='cpu',weights_only=False);assert state['version_id']==self.version
            self.adapter.load_state_dict(state['adapter']);self.adapter.eval()
        for i,(role,c,clean) in enumerate(cases):
            p=directory/(c['condition_id']+'.json')
            if p.exists():continue
            result=self.cached_baseline(label,c) if label in BASELINES and role=='development' else None
            if result is None:
                z,v=self.features(c,clean=clean,variant=label if label in BASELINES else 'maa_trained')
                if label in ARMS:
                    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):z=self.adapter(z,v)
                result=self.generate(c,z,clean=clean,variant=label if label in BASELINES else 'maa_trained')
            atomic_json(p,{'role':role,'condition':c,'result':result,'correct':score_gqa(result['answer'],c['answer']),
                          'version_id':self.version,'deployment_inputs':'image_and_actual_question_only'})
            if i%16==0 or i+1==len(cases):self.event('evaluate',substage=role,model=label,completed=i+1,total=len(cases))
        # Repeat five fixed development cases for each trained adapter.
        if label in ARMS and cases[0][0]=='development':
            p=self.reports/(label+'_determinism.json')
            if not p.exists():
                for _,c,_ in cases[:5]:
                    z,v=self.features(c)
                    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):z=self.adapter(z,v)
                    repeated=self.generate(c,z);old=json.loads((directory/(c['condition_id']+'.json')).read_text())
                    assert repeated['token_ids']==old['result']['token_ids']
                atomic_json(p,{'fixed_development_repeats':5,'all_token_identical':True})
        return directory

    def summarize(self,confirmation=False):
        selected=self.cases(self.manifest['development'],'development')
        if confirmation:selected+=self.cases(self.manifest['confirmation'],'confirmation')
        roles=['development','development_clean']+(['confirmation','confirmation_clean'] if confirmation else [])
        metrics={}
        for role in roles:
            cases=[c for r,c,cl in selected if r==role]
            rows={label:[json.loads((self.reports/'evaluation'/label/(c['condition_id']+'.json')).read_text()) for c in cases] for label in BASELINES+ARMS}
            base=[r['correct'] for r in rows['maa_trained']];metrics[role]={}
            for label,values in rows.items():
                correct=[r['correct'] for r in values];delta=[a-b for a,b in zip(correct,base)]
                wc=sum(a and not b for a,b in zip(correct,base));cw=sum(b and not a for a,b in zip(correct,base))
                metrics[role][label]={'correct':sum(correct),'total':len(cases),'accuracy':sum(correct)/len(cases),
                    'gain_over_trained_MAA_pp':100*sum(delta)/len(cases),'gain_95_image_group_bootstrap':[100*v for v in image_group_interval(cases,delta)],
                    'rescues':wc,'harms':cw,'harm_rate_among_MAA_correct':cw/max(1,sum(base))}
        comparisons={}
        for role in ['development']+(['confirmation'] if confirmation else []):
            cases=[c for r,c,cl in selected if r==role]
            candidate=[json.loads((self.reports/'evaluation/dual_anchor'/(c['condition_id']+'.json')).read_text())['correct'] for c in cases]
            comparisons[role]={}
            for baseline in ['maa_trained','maa_official','vlm_base','fixed_hybrid_id','ce_only']:
                b=[json.loads((self.reports/'evaluation'/baseline/(c['condition_id']+'.json')).read_text())['correct'] for c in cases]
                delta=[a-x for a,x in zip(candidate,b)]
                comparisons[role][baseline]={'gain_pp':100*sum(delta)/len(cases),'paired_95_image_group_bootstrap':[100*v for v in image_group_interval(cases,delta)]}
        noise_specific={}
        for role in ['development']+(['confirmation'] if confirmation else []):
            noise_specific[role]={a:metrics[role][a]['gain_over_trained_MAA_pp']-metrics[role+'_clean'][a]['gain_over_trained_MAA_pp'] for a in ARMS}
        report={'status':'completed_exploratory_study' if confirmation else 'development_complete_confirmation_sealed',
            'primary_baseline':'maa_trained','main_candidate_predeclared':'dual_anchor','metrics':metrics,'candidate_comparisons':comparisons,
            'extra_corruption_gain_minus_clean_gain_pp':noise_specific,'new_generation_attempts':self.calls,
            'SCI_publication_established':False,'single_seed_only':True,'old_development_repeatedly_explored':True,
            'formal_external_confirmation_and_multiple_seeds_not_done':True}
        if confirmation:
            main=comparisons['confirmation']['maa_trained'];control=comparisons['confirmation']['fixed_hybrid_id']
            report.update(confirmation_point_gain_over_MAA_observed=main['gain_pp']>0,
                confirmation_gain_over_MAA_95_excludes_zero=main['paired_95_image_group_bootstrap'][0]>0,
                over_3_pp_over_MAA_observed=main['gain_pp']>3,over_fixed_hybrid_id_observed=control['gain_pp']>0,
                interpretation='Report all results; point gains with intervals including zero are insufficient confirmation; no automatic scaling or hyperparameter sweep')
        atomic_json(self.reports/('summary.json' if confirmation else 'development_summary.json'),report)
        return report

    def main(self):
        if (self.reports/'summary.json').exists():return
        self.load();self.smoke();self.prepare()
        development=self.cases(self.manifest['development'],'development')
        for label in BASELINES:self.evaluate(label,development)
        for arm in ARMS:
            self.train_arm(arm);self.evaluate(arm,development)
        self.summarize(False)
        assert all((self.reports/(a+'_training.json')).exists() for a in ARMS)
        confirmation=self.cases(self.manifest['confirmation'],'confirmation')
        atomic_json(self.reports/'confirmation_opened.json',{'time_utc':now(),'all_checkpoints_fixed':True,
            'checkpoint_sha256':{a:digest_file(self.storage/(a+'.pt')) for a in ARMS},'no_outcome_based_retraining':True})
        for label in BASELINES+ARMS:self.evaluate(label,confirmation)
        report=self.summarize(True)
        self.event('complete','completed_exploratory_study',report=str(self.reports/'summary.json'),
                   confirmation_gain_over_MAA_pp=report['candidate_comparisons']['confirmation']['maa_trained']['gain_pp'],SCI_publication_established=False)


if __name__=='__main__':
    try:Study().main()
    except Exception as error:
        ResearchRun().event('V5_error','technical_error',error=repr(error),traceback=traceback.format_exc())
        raise
