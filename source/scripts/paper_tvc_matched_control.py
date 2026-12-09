#!/usr/bin/env python3
"""Prospectively fixed, parameter-matched task-supervised bottleneck control.

Historical training/evaluation sources and their protocols are read-only inputs.
This is an architectural control, not a reproduction of Houlsby et al.'s NLP task.
"""
from collections import OrderedDict, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

from maa.research_runtime import ResearchRun, atomic_json, deterministic, digest_file, now
from maa.resume_state import capture_rng, restore_rng
from maa.spatial_evidence_repair import pooled_feature_loss
from scripts.research_spatial_evidence_repair import Study, native_clip_layout, write_pt
from scripts.paper_multibench_evaluate import Evaluation, cases, read
from llava.eval.m4c_evaluator import TextVQAAccuracyEvaluator
from maa.rbench_protocol import load_matcher

ROOT = Path('/home/MAA')
OUT = ROOT/'reports/tvc_revision_20261022/matched_control'
HISTORY = ROOT/'reports/maa_token_repair/20261017T091504Z_prototype_s42'
ORIGINAL = ROOT/'reports/independent_multibench_20261022'


class Bottleneck(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(1024)
        self.down = nn.Linear(1024, 226)
        self.up = nn.Linear(226, 1024)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, features, valid):
        hidden = F.gelu(self.down(self.norm(features.float())))
        return features.float() + self.up(hidden)*valid.unsqueeze(-1)


class MatchedStudy:
    def __init__(self):
        OUT.mkdir(parents=True, exist_ok=True)
        self.started = time.monotonic()
        self.old = Study.__new__(Study)
        self.old.run = ResearchRun()
        self.old.reports = HISTORY/'v11_spatial_evidence_repair_s42'
        self.old.storage = self.old.run.run/'v11_spatial_evidence_repair_s42'
        self.old.manifest = read(self.old.reports/'manifest.json')
        self.old.protocol = read(self.old.reports/'protocol.json')
        self.old.version = hashlib.sha256(json.dumps(self.old.protocol, sort_keys=True).encode()).hexdigest()
        self.old.train = self.old.manifest['fit_conditions']
        self.old.fit_clean = {c['question_id']: c for c in self.old.manifest['fit_clean']}
        self.old.input_cache = OrderedDict()
        self.old.loaded_features = OrderedDict()
        self.old.checkpoint = ROOT/'runs/maa_full_4090/seed42/best_adapter.pth'
        self.old.event = self.event
        self.old.check = self.check
        self.protocol = {
            'created_utc': now(), 'kind': 'additional architectural control', 'seed': 42,
            'architecture': 'LayerNorm1024, Linear1024to226, GELU, Linear226to1024, masked residual',
            'parameters': 466146, 'proposed_parameters': 466752,
            'same_training_examples_targets_and_corruptions': True,
            'training_manifest_sha256': digest_file(self.old.reports/'manifest.json'),
            'targets_sha256': digest_file(self.old.reports/'targets_fixed.json'),
            'encoder_sha256': digest_file(self.old.checkpoint),
            'optimizer': 'AdamW lr1e-4 wd0.01 foreachFalse', 'batch': 8, 'updates': 256,
            'warmup': 16, 'schedule': 'cosine', 'gradient_clip': 1,
            'answer_weight': 1, 'anchor_weight': .1, 'identity_weight': .1,
            'anchor_pool': 2, 'zero_initial_output': True,
            'checkpoint_selection': 'final update; no tuning, early stopping, or architecture search',
            'evaluation_conditions': 2789, 'evaluation_manifests_sha256': {
                'text': digest_file(HISTORY/'v16_task_supervision_confirmation/confirmation_manifest.json'),
                'gqa': digest_file(ORIGINAL/'gqa/manifest.json'),
                'rbench': digest_file(HISTORY/'v14_rbench_paper_s42/manifest.json')},
            'same_inference_and_scorers_as': digest_file(ROOT/'scripts/paper_multibench_evaluate.py'),
            'source_sha256': digest_file(__file__),
            'prior_results_observed': True,
            'interpretation': 'single-seed exploratory matched comparison; no confirmatory superiority test',
            'max_generation_calls': 2840, 'max_seconds_per_invocation': 18000, 'paid_api_calls': 0}
        p = OUT/'protocol.json'
        if p.exists():
            previous = read(p)
            assert {k:v for k,v in previous.items() if k!='created_utc'} == {k:v for k,v in self.protocol.items() if k!='created_utc'}
            self.protocol = previous
        else:
            atomic_json(p, self.protocol)
        self.version = hashlib.sha256(json.dumps(self.protocol, sort_keys=True).encode()).hexdigest()
        for c in self.old.train + list(self.old.fit_clean.values()):
            assert self.old.feature_path(c).exists(), 'No new feature caches are permitted'
        target_index = read(self.old.reports/'targets_fixed.json')['all_target_sha256']
        assert all(digest_file(self.old.reports/'training_targets'/p)==v for p,v in target_index.items())

    def event(self, stage, **details):
        row = {'utc': now(), 'stage': stage, **details}
        atomic_json(OUT/'status.json', row)
        with (OUT/'events.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        print(json.dumps(row), flush=True)

    def check(self):
        assert time.monotonic()-self.started < 18000

    def repaired(self, f):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return self.module(f['features'], f['valid'])

    def terms(self, c):
        f = self.old.feature(c)
        fixed = self.repaired(f)
        target = read(self.old.reports/'training_targets'/(c['question_id']+'.json'))
        task, _ = self.old.forward(c, fixed, target['tokens'])
        clean = self.old.feature(self.old.fit_clean[c['question_id']])
        with torch.no_grad():
            base_z = self.old.project(f['features'])
            clean_z = self.old.project(clean['features'])
            gap = (base_z-clean_z)[f['valid']].square().mean().clamp_min(.001)
        anchor = pooled_feature_loss(self.old.project(fixed), clean_z, f['valid'], pool=2)/gap
        identity = (self.old.project(self.repaired(clean))-clean_z)[clean['valid']].square().mean()/gap
        return task, anchor, identity

    def gradient_audit(self):
        c = self.old.train[0]
        f = self.old.feature(c)
        assert torch.equal(self.repaired(f), f['features'].float())
        initial = copy.deepcopy(self.module.state_dict())
        # Identity has zero derivative at its exact minimum; perturb solely for this audit.
        with torch.no_grad():
            self.module.up.weight.fill_(1e-4)
        terms = self.terms(c)
        rows = []
        for i, (name, term) in enumerate(zip(('answer','anchor','identity'), terms)):
            self.module.zero_grad(set_to_none=True)
            term.backward(retain_graph=i<2)
            norm = math.sqrt(sum(p.grad.float().square().sum().item() for p in self.module.parameters() if p.grad is not None))
            assert math.isfinite(norm) and norm > 0
            assert all(p.grad is None for p in self.old.engine.model.parameters())
            rows.append({'loss': name, 'value': term.item(), 'module_gradient_norm': norm})
        self.module.load_state_dict(initial)
        self.module.zero_grad(set_to_none=True)
        atomic_json(OUT/'gradient_audit.json', {'passed': True, 'zero_initial_feature_parity': True,
            'separate_loss_gradients': rows, 'all_backbone_gradients_absent': True,
            'audit_perturbation_restored_before_training': True})

    def fit(self):
        final = OUT/'bottleneck_s42_final.pt'
        if final.exists():
            assert torch.load(final, map_location='cpu', weights_only=True)['version']==self.version
            return
        deterministic(42)
        optimizer = torch.optim.AdamW(self.module.parameters(), lr=1e-4, weight_decay=.01, foreach=False)
        schedule = lambda step: (step+1)/16 if step<16 else .5*(1+math.cos(math.pi*(step-16)/240))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        scaler = torch.amp.GradScaler('cuda', init_scale=128)
        order = list(range(len(self.old.train)))
        random.Random(42).shuffle(order)
        cursor = step = 0
        history = []
        resume = OUT/'resume.pt'
        start = time.monotonic()
        if resume.exists():
            d = torch.load(resume, map_location='cpu', weights_only=False)
            assert d['version']==self.version
            self.module.load_state_dict(d['module'])
            optimizer.load_state_dict(d['optimizer'])
            scheduler.load_state_dict(d['scheduler'])
            scaler.load_state_dict(d['scaler'])
            cursor, step, history = d['cursor'], d['step'], d['history']
            restore_rng(d['rng'])
        while cursor < len(order):
            self.check()
            optimizer.zero_grad(set_to_none=True)
            batch = order[cursor:cursor+8]
            sums = defaultdict(float)
            for i in batch:
                terms = self.terms(self.old.train[i])
                loss = terms[0] + .1*terms[1] + .1*terms[2]
                assert torch.isfinite(loss)
                scaler.scale(loss/len(batch)).backward()
                for k,v in zip(('CE','anchor','identity'),terms):
                    sums[k] += v.item()/len(batch)
                sums['loss'] += loss.item()/len(batch)
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(self.module.parameters(), 1, error_if_nonfinite=True)
            assert all(p.grad is None for p in self.old.engine.model.parameters())
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            assert scaler.get_scale() >= scale
            scheduler.step()
            cursor += len(batch)
            step += 1
            history.append({'step': step, 'examples': cursor, **dict(sums), 'gradient_norm': norm.item()})
            if step%8==0 or step==1:
                self.event('training', completed=step, total=256, seconds=time.monotonic()-start, **dict(sums))
            if step%16==0 or cursor==len(order):
                write_pt(resume, {'version': self.version, 'module': self.module.state_dict(),
                    'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                    'scaler': scaler.state_dict(), 'rng': capture_rng(),
                    'cursor': cursor, 'step': step, 'history': history})
        assert step==256 and cursor==2048
        write_pt(final, {'version': self.version, 'module': {k:v.cpu() for k,v in self.module.state_dict().items()}, 'steps': step})
        atomic_json(OUT/'training.json', {'version': self.version, 'updates': step,
            'examples': cursor, 'history': history, 'seconds': time.monotonic()-start, 'sha256': digest_file(final)})
        optimizer.zero_grad(set_to_none=True)

    def main(self):
        self.old.load()
        deterministic(42)
        self.module = Bottleneck().cuda()
        assert sum(p.numel() for p in self.module.parameters())==466146
        if not (OUT/'bottleneck_s42_final.pt').exists():
            self.gradient_audit()
        self.fit()
        self.old.engine.model.gradient_checkpointing_disable()
        self.old.engine.model.config.use_cache=True
        self.old.engine.model.eval()
        self.module.load_state_dict(torch.load(OUT/'bottleneck_s42_final.pt',map_location='cpu',weights_only=True)['module'])
        self.module.eval().requires_grad_(False)
        evaluate = MatchedEvaluation(self)
        evaluate.evaluate()
        self.event('completed', conditions=len(evaluate.selected), checkpoint_unchanged=digest_file(self.old.checkpoint)==self.protocol['encoder_sha256'])


class MatchedEvaluation(Evaluation):
    def __init__(self, study):
        self.study = study
        self.method = 'bottleneck_s42'
        self.all = self.selected = cases()
        self.engine = study.old.engine
        self.model = self.engine.model
        self.module = study.module
        self.version = study.version
        self.started = time.monotonic()
        self.directory = OUT/'predictions'
        self.ledger = OUT/'generation_calls.jsonl'
        self.calls = len(self.ledger.read_text().splitlines()) if self.ledger.exists() else 0
        self.protocol = {'max_calls':2840}
        self.weights = {self.method:OUT/'bottleneck_s42_final.pt'}
        self.restorer = None
        self.scorer = TextVQAAccuracyEvaluator()
        self.matcher = load_matcher()

    def event(self, stage, **details):
        self.study.event(stage, **details)

    @torch.inference_mode()
    def visual(self, c, inputs):
        from maa.token_repair import anyres_patch_layout
        pixels = inputs['pixels']
        pixels = torch.cat(pixels) if isinstance(pixels,list) else pixels.flatten(0,1) if pixels.ndim==5 else pixels
        features = self.model.get_vision_tower()(pixels)
        _, valid = anyres_patch_layout(inputs['image'].size,self.model.config,len(features),'cuda')
        value = self.study.repaired({'features':features,'valid':valid})
        assert value.shape==features.shape and torch.equal(value[~valid],features.float()[~valid])
        return native_clip_layout(value), {'feature_shape_preserved':True,'invalid_positions_unchanged':True}


if __name__=='__main__':
    experiment = MatchedStudy()
    try:
        experiment.main()
    except BaseException as e:
        experiment.event('failed', error=repr(e))
        raise
