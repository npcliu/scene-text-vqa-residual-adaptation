#!/usr/bin/env python3
"""Same local network and identity loss; vary only feature anchor."""
from collections import defaultdict
import copy
import hashlib
import json
import math
import random
import sys
import time

import torch
from torch.utils.tensorboard import SummaryWriter

from maa.research_runtime import ROOT,STORAGE,atomic_json,deterministic,digest_file,now
from maa.resume_state import capture_rng,restore_rng
from maa.spatial_evidence_repair import pooled_feature_loss
from maa.v15_runtime import PhaseRun,freeze,NAME
from scripts.research_spatial_evidence_repair import Study as HistoricalStudy,rank,write_pt


ARMS=['local_no_anchor','local_full_anchor']


def anchor_term(repaired,clean,valid,gap,arm):
    if arm=='local_no_anchor':return repaired.sum()*0
    if arm=='local_full_anchor':return (repaired-clean)[valid].square().mean()/gap
    if arm=='local_coarse_anchor':return pooled_feature_loss(repaired,clean,valid,pool=2)/gap
    raise ValueError(arm)


class Study:
    def __init__(self):
        self.run=PhaseRun();self.reports=self.run.phase_reports;self.storage=self.run.phase_storage
        self.old=HistoricalStudy();self.train=self.old.train;self.started=time.monotonic()
        self.protocol,self.version=freeze(self.run,'training',{
            'arms':ARMS,'shared_architecture':'SpatialEvidenceRepair, use_cross_view=False',
            'shared_identity_coefficient':.1,'anchor_coefficients':{'local_no_anchor':0.,'local_full_anchor':.1,'existing_local_coarse_anchor':.1},
            'seed':42,'updates':256,'effective_batch':8,'optimizer':'AdamW1e-4,wd0.01,foreach=False',
            'schedule':'16 linear warmup, cosine through256','gradient_clip':1.,
            'manifest_sha256':digest_file(self.old.reports/'manifest.json'),
            'fixed_training_targets_sha256':digest_file(self.old.reports/'targets_fixed.json'),
            'historical_protocol_sha256':digest_file(self.old.reports/'protocol.json'),
            'old_coarse_checkpoint_sha256':digest_file(self.old.storage/'coarse_no_cross_final.pt'),
            'cached_feature_version':self.old.version,'new_teacher_generations':0,
            'checkpoint_selection':'fixed final; no RBench-driven model selection','per_process_seconds':21600},
            ['scripts/research_v15_train_controls.py','maa/v15_runtime.py',
             'scripts/research_spatial_evidence_repair.py','maa/spatial_evidence_repair.py',
             'maa/research_inference.py','maa/semantic_evidence.py','maa/resume_state.py'])
        for c in self.train+list(self.old.fit_clean.values()):
            assert self.old.feature_path(c).exists(),'V11 cache must exist; no new teacher extraction planned'
        targets=json.loads((self.old.reports/'targets_fixed.json').read_text())['all_target_sha256']
        assert all(digest_file(self.old.reports/'training_targets'/p)==sha for p,sha in targets.items())

    def event(self,stage,**details):
        self.run.event('V15_'+stage,study_id=NAME,training_version=self.version,**details)

    def check(self):
        self.run.resource_check();assert time.monotonic()-self.started<21600,'V15 training wall budget reached'
        assert sum(p.stat().st_size for p in self.storage.rglob('*') if p.is_file())<2*1024**3

    def load(self):
        self.old.event=lambda stage,**details:self.event('train_'+stage,**details)
        self.old.check=self.check
        self.old.load();self.module=self.old.module;self.initial=copy.deepcopy(self.old.initial)

    def repaired(self,record):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return self.module(record['features'],record['question'],record['valid'],record['coordinates'],use_cross_view=False)

    def terms(self,c,arm):
        f=self.old.feature(c);fixed=self.repaired(f)
        target=json.loads((self.old.reports/'training_targets'/(c['question_id']+'.json')).read_text())
        assert target['version_id']==self.old.version
        task,_=self.old.forward(c,fixed,target['tokens'])
        clean=self.old.feature(self.old.fit_clean[c['question_id']]);v=f['valid']
        with torch.no_grad():
            base_z=self.old.project(f['features']);clean_z=self.old.project(clean['features'])
            gap=(base_z-clean_z)[v].square().mean().clamp_min(.001)
        z=self.old.project(fixed);clean_fixed=self.repaired(clean)
        anchor=anchor_term(z,clean_z,v,gap,arm)
        identity=(self.old.project(clean_fixed)-clean_z)[clean['valid']].square().mean()/gap
        return task+.1*anchor+.1*identity,{'CE':task.item(),'anchor':anchor.item(),'identity':identity.item()}

    def replay(self):
        path=self.reports/'training_native_replay.json'
        if path.exists():assert json.loads(path.read_text())['status']=='passed';return
        deterministic(42);self.module.load_state_dict(self.initial);self.module.train();self.module.zero_grad(set_to_none=True)
        order=list(range(len(self.train)));random.Random(42).shuffle(order)
        scaler=torch.amp.GradScaler('cuda',init_scale=128)
        optimizer=torch.optim.AdamW(self.module.parameters(),lr=1e-4,weight_decay=.01,foreach=False)
        sums=defaultdict(float)
        for i in order[:8]:
            loss,metrics=self.terms(self.train[i],'local_coarse_anchor');scaler.scale(loss/8).backward()
            for k,v in metrics.items():sums[k]+=v/8
            sums['loss']+=loss.item()/8
        scaler.unscale_(optimizer)
        norm=torch.nn.utils.clip_grad_norm_(self.module.parameters(),1,error_if_nonfinite=True)
        expected=json.loads((self.old.reports/'coarse_no_cross_training.json').read_text())['history'][0]
        for key,value in sums.items():assert abs(value-expected[key])<1e-6,(key,value,expected[key])
        assert abs(norm.item()-expected['gradient_norm'])<1e-5
        assert all(p.grad is None for p in self.old.engine.model.parameters())
        atomic_json(path,{'utc':now(),'status':'passed','first_batch':dict(sums),'gradient_norm':norm.item(),
            'historical_first_batch':expected,'frozen_base_gradients_none':True,'smoke_gradients_discarded':True})
        self.module.load_state_dict(self.initial);self.module.zero_grad(set_to_none=True)
        del optimizer,scaler,loss
        self.event('training_P1',status='passed_native_training_replay')

    @torch.no_grad()
    def probe(self):
        losses=[]
        for c in sorted(self.train,key=lambda c:rank('v11_fixed_probe:'+c['condition_id']))[:32]:
            f=self.old.feature(c);target=json.loads((self.old.reports/'training_targets'/(c['question_id']+'.json')).read_text())['tokens']
            loss,_=self.old.forward(c,self.repaired(f),target);losses.append(loss.item())
        return sum(losses)/len(losses)

    def fit(self,arm):
        final=self.storage/(arm+'_final.pt')
        if final.exists():
            state=torch.load(final,map_location='cpu',weights_only=True);assert state['version_id']==self.version;return
        deterministic(42);self.module.load_state_dict(self.initial);self.module.train()
        optimizer=torch.optim.AdamW(self.module.parameters(),lr=1e-4,weight_decay=.01,foreach=False)
        schedule=lambda step:(step+1)/16 if step<16 else .5*(1+math.cos(math.pi*(step-16)/240))
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)
        scaler=torch.amp.GradScaler('cuda',init_scale=128)
        order=list(range(len(self.train)));random.Random(42).shuffle(order)
        cursor=0;step=0;history=[];resume=self.storage/(arm+'_resume.pt');started=time.monotonic()
        if resume.exists():
            state=torch.load(resume,map_location='cpu',weights_only=False);assert state['version_id']==self.version
            self.module.load_state_dict(state['module']);optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler']);scaler.load_state_dict(state['scaler'])
            cursor=state['cursor'];step=state['step'];history=state['history'];restore_rng(state['rng']);initial_loss=state['initial_probe_CE']
        else:initial_loss=self.probe()
        writer=SummaryWriter(str(STORAGE/'tensorboard'/self.run.run_id/'v15_local_anchor_controls'/arm))
        torch.cuda.reset_peak_memory_stats()
        while cursor<len(order):
            self.check();optimizer.zero_grad(set_to_none=True);batch=order[cursor:cursor+8];sums=defaultdict(float)
            for index in batch:
                loss,metrics=self.terms(self.train[index],arm);assert torch.isfinite(loss)
                scaler.scale(loss/len(batch)).backward()
                for k,value in metrics.items():sums[k]+=value/len(batch)
                sums['loss']+=loss.item()/len(batch)
            scaler.unscale_(optimizer);norm=torch.nn.utils.clip_grad_norm_(self.module.parameters(),1,error_if_nonfinite=True)
            assert all(p.grad is None for p in self.old.engine.model.parameters())
            previous=scaler.get_scale();scaler.step(optimizer);scaler.update();assert scaler.get_scale()>=previous
            scheduler.step();cursor+=len(batch);step+=1
            row={'step':step,'examples':cursor,**dict(sums),'gradient_norm':norm.item(),'lr':optimizer.param_groups[0]['lr']};history.append(row)
            for key,value in row.items():writer.add_scalar('train/'+key,value,step)
            write_pt(resume,{'version_id':self.version,'arm':arm,'module':self.module.state_dict(),
                'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),
                'cursor':cursor,'step':step,'history':history,'initial_probe_CE':initial_loss,'rng':capture_rng()})
            if step%8==0 or step==1:self.event('train',arm=arm,completed=step,total=256,**dict(sums))
        assert step==256 and cursor==2048
        final_loss=self.probe()
        write_pt(final,{'version_id':self.version,'arm':arm,'module':{k:v.cpu() for k,v in self.module.state_dict().items()},'step':step})
        atomic_json(self.reports/(arm+'_training.json'),{'status':'trained','updates':step,'examples':cursor,
            'initial_probe_CE':initial_loss,'final_probe_CE':final_loss,'seconds_this_invocation':time.monotonic()-started,
            'history':history,'checkpoint_sha256':digest_file(final),'peak_allocated_bytes':torch.cuda.max_memory_allocated()})
        writer.close();optimizer.zero_grad(set_to_none=True);del optimizer,scheduler,scaler

    def main(self):
        self.load();self.replay()
        for arm in ARMS:self.fit(arm)
        path=self.reports/'controls_fixed.json'
        weights={a:digest_file(self.storage/(a+'_final.pt')) for a in ARMS}
        if path.exists():assert json.loads(path.read_text())['checkpoint_sha256']==weights
        else:atomic_json(path,{'utc':now(),'training_version':self.version,'checkpoint_sha256':weights,'fixed_before_new_control_predictions':True})
        self.event('training_complete',status='completed_training_controls',weights=weights)


if __name__=='__main__':
    study=Study()
    if '--freeze-only' in sys.argv:print(json.dumps({'status':'frozen','version':study.version}))
    else:study.main()
