#!/usr/bin/env python3
"""Supplement already fixed local loss controls on the observed V16 sample."""
import json
import time

import torch

from llava.eval.m4c_evaluator import TextVQAAccuracyEvaluator
from maa.generation import extract_generated_tokens
from maa.research_inference import visual_override
from maa.research_runtime import atomic_json, digest_file, now
from maa.v17_runtime import ARMS, NAME, PhaseRun, freeze
from scripts.research_rbench_paper import Study as NativeStudy
from scripts.research_v16_evaluate import Study as TextStudy


class Study(TextStudy):
    def __init__(self):
        NativeStudy.__init__(self)
        self.old_reports = self.reports
        self.run = PhaseRun()
        self.reports = self.run.phase_reports
        self.storage = self.run.phase_storage
        self.v16 = self.run.reports / 'v16_task_supervision_confirmation'
        v15 = self.run.reports / 'v15_local_anchor_controls_s42'
        fixed = json.loads((v15 / 'controls_fixed.json').read_text())
        self.weights = {a: {'path': str(self.run.run / 'v15_local_anchor_controls_s42' / (a + '_final.pt')),
                           'sha256': fixed['checkpoint_sha256'][a]} for a in ARMS}
        for value in self.weights.values():
            assert digest_file(value['path']) == value['sha256']
        manifest = self.v16 / 'confirmation_manifest.json'
        self.text = json.loads(manifest.read_text())
        self.text_cases = [('noisy', c) for c in self.text['noisy']] + [('clean', c) for c in self.text['clean']]
        assert len(self.text_cases) == 1200
        self.scorer = TextVQAAccuracyEvaluator()
        self.protocol, self.version = freeze(self.run, 'evaluation', {
            'weights': self.weights, 'manifest_sha256': digest_file(manifest),
            'V16_evaluation_protocol_sha256': digest_file(self.v16 / 'evaluation_protocol.json'),
            'V16_results_observed_before_supplement': True, 'independent_confirmation_claim': False,
            'models': ARMS, 'fixed_final_weights_only': True, 'formal_predictions': 2400,
            'TextVQA_suffix': '\nAnswer the question using a single word or short phrase.',
            'decode': 'unchanged V16 greedy,max32,num_beams1,no OCR context', 'paid_API_calls': 0},
            ['scripts/research_v17_evaluate.py', 'maa/v17_runtime.py', 'scripts/research_v16_evaluate.py',
             'scripts/research_rbench_paper.py', 'maa/research_inference.py', 'maa/spatial_evidence_repair.py',
             'maa/research_data.py', 'scripts/research_spatial_evidence_repair.py', 'llava/eval/m4c_evaluator.py'])
        self.counter = self.storage / 'evaluation_attempt_counter.json'
        self.calls = json.loads(self.counter.read_text())['calls'] if self.counter.exists() else 0

    def event(self, stage, **details):
        self.run.event('V17_' + stage, study_id=NAME, evaluation_version=self.version, **details)

    def check(self):
        self.run.resource_check()
        assert time.monotonic() - self.started < 21600
        assert self.calls < 2500

    @torch.inference_mode()
    def generate_case(self, name, c, inputs, features=None, mcq=False):
        assert not mcq and features is not None
        self.check()
        self.run.reserve_generation({'model': name, 'kind': 'TextVQA', 'condition_id': c['condition_id'], 'max_new_tokens': 32})
        self.calls += 1
        atomic_json(self.counter, {'utc': now(), 'calls': self.calls, 'limit': 2500})
        with visual_override(self.model, features=features):
            out = self.model.generate(inputs['ids'], images=inputs['pixels'], image_sizes=inputs['image_sizes'],
                attention_mask=torch.ones_like(inputs['ids']), do_sample=False, temperature=None, top_p=None,
                num_beams=1, max_new_tokens=32, use_cache=True, pad_token_id=self.engine.tokenizer.eos_token_id)
        tokens = extract_generated_tokens(out, inputs['ids'])
        return {'answer': self.engine.tokenizer.batch_decode(tokens, skip_special_tokens=True)[0].strip(),
                'token_ids': tokens[0].tolist(), 'generated_tokens': tokens.shape[-1], 'at_length_limit': tokens.shape[-1] >= 32}

    @torch.inference_mode()
    def replay(self):
        path = self.reports / 'native_parity.json'
        if path.exists():
            assert json.loads(path.read_text())['status'] == 'passed'
            return
        from llava.mm_utils import get_anyres_image_grid_shape
        chosen = {}
        for c in self.text['clean']:
            grid = get_anyres_image_grid_shape(self.text_size(c), self.model.config.image_grid_pinpoints, 336)
            chosen.setdefault(1 + grid[0] * grid[1], c)
        checks = []
        for arm in ARMS:
            self.select(arm)
            for views, c in sorted(chosen.items()):
                inputs = self.text_inputs(c)
                features, _ = self.repaired(c, inputs, zero=True)
                actual = self.generate_case(arm, c, inputs, features)
                expected = json.loads((self.v16 / 'confirmation_evaluation/maa_trained' / (c['condition_id'] + '.json')).read_text())
                assert actual['token_ids'] == expected['result']['token_ids'], (arm, views)
                checks.append({'arm': arm, 'views': views, 'tokens_equal': True})
        atomic_json(path, {'utc': now(), 'status': 'passed', 'checks': checks})

    def main(self):
        path = self.reports / 'evaluation_status.json'
        try:
            self.load()
            self.replay()
            for arm in ARMS:
                self.evaluate_model(arm, mcq=False)
            actual = sum(len(list((self.reports / 'confirmation_evaluation' / a).glob('*.json'))) for a in ARMS)
            assert actual == 2400
            self.run.verify_history()
            atomic_json(path, {'utc': now(), 'status': 'completed', 'formal_predictions': actual,
                              'version_id': self.version, 'new_generation_attempts': self.calls})
            self.event('anchor_evaluation_complete', status='completed', formal_predictions=actual)
        except BaseException as error:
            atomic_json(path, {'utc': now(), 'status': 'failed', 'error': repr(error)})
            self.event('anchor_evaluation', status='failed', error=repr(error))
            raise


if __name__ == '__main__':
    Study().main()
