#!/usr/bin/env python3
"""Repeat the fixed candidate and isolate removal of answer supervision."""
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
from maa.spatial_evidence_repair import SpatialEvidenceRepair,pooled_feature_loss
from maa.v16_runtime import PhaseRun,freeze,NAME
from scripts.research_spatial_evidence_repair import Study as HistoricalStudy,write_pt
from scripts.research_v15_train_controls import Study as PriorTraining

ARMS={'coarse_s43':43,'coarse_s44':44,'feature_only_s42':42}


def state_digest(state):
    h=hashlib.sha256()
    for key,tensor in sorted(state.items()):h.update(key.encode());h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class Study(PriorTraining):
    def __init__(self):
        self.run=PhaseRun();self.reports=self.run.phase_reports;self.storage=self.run.phase_storage
        self.old=HistoricalStudy();self.train=self.old.train;self.started=time.monotonic()
        self.protocol,self.version=freeze(self.run,'training',{
            'arms':ARMS,'architecture':'same local residual, use_cross_view=False,466752 parameters',
            'answer_CE':{'coarse_s43':1.,'coarse_s44':1.,'feature_only_s42':0.},
            'shared_coarse_anchor':.1,'shared_identity':.1,'coarse_pool':2,
            'updates':256,'effective_batch':8,'optimizer':'AdamW1e-4/wd.01/foreach=False',
            'schedule':'16-step linear warmup and cosine','clip_grad':1.,
            'seed_changes_initialization_and_example_order':True,
            'manifest_sha256':digest_file(self.old.reports/'manifest.json'),
            'targets_sha256':digest_file(self.old.reports/'targets_fixed.json'),
            'cached_feature_version':self.old.version,'new_teacher_generations':0,
            'candidate_s42_sha256':digest_file(self.old.storage/'coarse_no_cross_final.pt'),
            'selection':'fixed final; no benchmark-based checkpoint selection'},
            ['scripts/research_v16_train.py','maa/v16_runtime.py','scripts/research_v15_train_controls.py',
             'scripts/research_spatial_evidence_repair.py','maa/spatial_evidence_repair.py',
             'maa/research_inference.py','maa/resume_state.py'])
        for c in self.train+list(self.old.fit_clean.values()):assert self.old.feature_path(c).exists()
        targets=json.loads((self.old.reports/'targets_fixed.json').read_text())['all_target_sha256']
        assert all(digest_file(self.old.reports/'training_targets'/p)==sha for p,sha in targets.items())

    def event(self,stage,**details):
        self.run.event('V16_'+stage,study_id=NAME,training_version=self.version,**details)

    def check(self):
        self.run.resource_check();assert time.monotonic()-self.started<43200,'V16 training wall limit'
        assert sum(p.stat().st_size for p in self.storage.rglob('*') if p.is_file())<2*1024**3

    def load(self):
        super().load();self.initials={}
        for seed in [42,43,44]:
            deterministic(seed);module=SpatialEvidenceRepair();self.initials[seed]=copy.deepcopy(module.state_dict());del module
        assert all(torch.equal(v.cpu(),self.initials[42][k]) for k,v in self.initial.items())
        atomic_json(self.reports/'initializations.json',{'utc':now(),'seed42_matches_historical_initialization':True,
            'state_sha256':{str(s):state_digest(v) for s,v in self.initials.items()}})
        self.module.load_state_dict(self.initial);deterministic(42)

    def terms(self,c,arm):
        if arm!='feature_only_s42':return super().terms(c,'local_coarse_anchor')
        f=self.old.feature(c);fixed=self.repaired(f)
        clean=self.old.feature(self.old.fit_clean[c['question_id']]);v=f['valid']
        with torch.no_grad():
            clean_z=self.old.project(clean['features']);base_z=self.old.project(f['features'])
            gap=(base_z-clean_z)[v].square().mean().clamp_min(.001)
        z=self.old.project(fixed);anchor=pooled_feature_loss(z,clean_z,v,pool=2)/gap
        clean_fixed=self.repaired(clean)
        identity=(self.old.project(clean_fixed)-clean_z)[clean['valid']].square().mean()/gap
        return .1*anchor+.1*identity,{'CE':0.,'anchor':anchor.item(),'identity':identity.item()}

    def fit(self,arm):
        seed=ARMS[arm];final=self.storage/(arm+'_final.pt')
        if final.exists():
            state=torch.load(final,map_location='cpu',weights_only=True);assert state['version_id']==self.version;return
        deterministic(seed);self.module.load_state_dict(self.initials[seed]);self.module.train()
        optimizer=torch.optim.AdamW(self.module.parameters(),lr=1e-4,weight_decay=.01,foreach=False)
        schedule=lambda step:(step+1)/16 if step<16 else .5*(1+math.cos(math.pi*(step-16)/240))
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,schedule);scaler=torch.amp.GradScaler('cuda',init_scale=128)
        order=list(range(len(self.train)));random.Random(seed).shuffle(order)
        cursor=0;step=0;history=[];resume=self.storage/(arm+'_resume.pt');started=time.monotonic()
        if resume.exists():
            state=torch.load(resume,map_location='cpu',weights_only=False);assert state['version_id']==self.version
            self.module.load_state_dict(state['module']);optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler']);scaler.load_state_dict(state['scaler'])
            cursor=state['cursor'];step=state['step'];history=state['history'];restore_rng(state['rng']);initial_loss=state['initial_probe_CE']
        else:initial_loss=self.probe()
        writer=SummaryWriter(str(STORAGE/'tensorboard'/self.run.run_id/'v16_task_supervision'/arm))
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
            scale=scaler.get_scale();scaler.step(optimizer);scaler.update();assert scaler.get_scale()>=scale
            scheduler.step();cursor+=len(batch);step+=1
            row={'step':step,'examples':cursor,**dict(sums),'gradient_norm':norm.item(),'lr':optimizer.param_groups[0]['lr']};history.append(row)
            for key,value in row.items():writer.add_scalar('train/'+key,value,step)
            write_pt(resume,{'version_id':self.version,'arm':arm,'seed':seed,'module':self.module.state_dict(),
                'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),
                'cursor':cursor,'step':step,'history':history,'initial_probe_CE':initial_loss,'rng':capture_rng()})
            if step%8==0 or step==1:self.event('train',arm=arm,seed=seed,completed=step,total=256,**dict(sums))
        assert step==256 and cursor==2048
        final_loss=self.probe()
        write_pt(final,{'version_id':self.version,'arm':arm,'seed':seed,'module':{k:v.cpu() for k,v in self.module.state_dict().items()},'step':step})
        atomic_json(self.reports/(arm+'_training.json'),{'status':'trained','seed':seed,'updates':step,'examples':cursor,
            'initial_probe_CE':initial_loss,'final_probe_CE':final_loss,'CE_probe_is_diagnostic_only':arm=='feature_only_s42',
            'seconds_this_invocation':time.monotonic()-started,'history':history,'checkpoint_sha256':digest_file(final),
            'peak_allocated_bytes':torch.cuda.max_memory_allocated()})
        writer.close();optimizer.zero_grad(set_to_none=True);del optimizer,scheduler,scaler

    def main(self):
        self.load();self.replay()
        for arm in ARMS:self.fit(arm)
        weights={a:{'path':str(self.storage/(a+'_final.pt')),'sha256':digest_file(self.storage/(a+'_final.pt'))} for a in ARMS}
        old=self.old.storage/'coarse_no_cross_final.pt'
        weights['coarse_s42']={'path':str(old),'sha256':digest_file(old)}
        path=self.reports/'weights_fixed.json'
        if path.exists():assert json.loads(path.read_text())['weights']==weights
        else:atomic_json(path,{'utc':now(),'training_version':self.version,'weights':weights,'fixed_before_predictions':True})
        self.event('training_complete',status='completed_fixed_training',models=list(weights))


if __name__=='__main__':
    study=Study()
    if '--freeze-only' in sys.argv:print(json.dumps({'status':'frozen','version':study.version}))
    else:study.main()
