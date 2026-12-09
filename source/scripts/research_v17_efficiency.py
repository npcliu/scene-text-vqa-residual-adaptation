#!/usr/bin/env python3
"""Isolated resident models, matched inputs, fixed-length decoder workload."""
import argparse
import json
import time

import numpy as np
import torch

from llava.mm_utils import get_anyres_image_grid_shape
from maa.checkpoint import load_maa_adapter_state
from maa.generation import extract_generated_tokens
from maa.modeling import inject_maa_adapters
from maa.research_inference import ResearchInference, visual_override
from maa.research_runtime import ROOT, atomic_json, deterministic, digest_file, now
from maa.spatial_evidence_repair import SpatialEvidenceRepair, global_correspondence
from maa.token_repair import anyres_patch_layout
from maa.v17_runtime import NAME, freeze
from scripts.research_v17_evaluate import Study

MODES = ['vlm_base', 'maa_trained', 'coarse_s42']


class Benchmark(Study):
    def load_mode(self, mode):
        deterministic(42)
        self.engine = ResearchInference(self.run.config['base_model_path'])
        self.model = self.engine.model
        if mode != 'vlm_base':
            inject_maa_adapters(self.model.get_vision_tower())
            self.model.get_vision_tower().to(device='cuda', dtype=torch.float16)
            missing, unexpected = load_maa_adapter_state(self.model, str(self.paths['maa_trained']), map_location='cpu', strict=False)
            assert not unexpected and not any('.maa_adapter.' in k for k in missing)
        self.model.eval().requires_grad_(False)
        if mode == 'coarse_s42':
            self.module = SpatialEvidenceRepair().cuda().eval().requires_grad_(False)
            state = torch.load(self.paths['repair'], map_location='cpu', weights_only=True)
            self.module.load_state_dict(state['module'], strict=True)

    def workload(self):
        import hashlib
        chosen = {}
        for c in sorted(self.text['clean'], key=lambda c: hashlib.sha256(('v17_efficiency:' + c['group_id']).encode()).hexdigest()):
            grid = get_anyres_image_grid_shape(self.text_size(c), self.model.config.image_grid_pinpoints, 336)
            views = 1 + grid[0] * grid[1]
            if len(chosen.setdefault(views, [])) < 3:
                chosen[views].append(c)
        assert all(len(c) == 3 for c in chosen.values())
        return [(views, c) for views in sorted(chosen) for c in chosen[views]]

    @torch.inference_mode()
    def generate_fixed(self, mode, c, inputs):
        features = None
        if mode == 'coarse_s42':
            features, _ = self.repaired(c, inputs)
        from contextlib import nullcontext
        with visual_override(self.model, features=features) if features is not None else nullcontext():
            output = self.model.generate(inputs['ids'], images=inputs['pixels'], image_sizes=inputs['image_sizes'],
                attention_mask=torch.ones_like(inputs['ids']), do_sample=False, temperature=None, top_p=None,
                num_beams=1, min_new_tokens=16, max_new_tokens=16, use_cache=True,
                pad_token_id=self.engine.tokenizer.eos_token_id)
        tokens = extract_generated_tokens(output, inputs['ids'])
        assert tokens.shape[-1] == 16

    @torch.inference_mode()
    def module_only(self, inputs):
        pixels = inputs['pixels']
        pixels = torch.cat(pixels) if isinstance(pixels, list) else pixels.flatten(0, 1) if pixels.ndim == 5 else pixels
        features = self.model.get_vision_tower()(pixels)
        _, valid = anyres_patch_layout(inputs['image'].size, self.model.config, len(features), 'cuda')
        grid = get_anyres_image_grid_shape(inputs['image'].size, self.model.config.image_grid_pinpoints, 336)
        coords, _ = global_correspondence(inputs['image'].size, grid, device='cuda')
        # Match the inference question vector (exclude the answer-format suffix).
        question = self.current_case['question']
        ids = self.engine.tokenizer.encode(question, add_special_tokens=False)
        q = self.model.get_input_embeddings()(torch.tensor(ids, device='cuda')).float().mean(0)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for _ in range(20):
                self.module(features, q, valid, coords, use_cross_view=False)
            pairs = []
            for _ in range(100):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                self.module(features, q, valid, coords, use_cross_view=False)
                end.record()
                pairs.append((start, end))
        torch.cuda.synchronize()
        return [start.elapsed_time(end) for start, end in pairs]

    @torch.inference_mode()
    def main_mode(self, mode):
        output = self.reports / ('efficiency_' + mode + '.json')
        if output.exists():
            assert json.loads(output.read_text())['status'] == 'completed'
            return
        self.load_mode(mode)
        cases = self.workload()
        fields = {'models': MODES, 'manifest_sha256': digest_file(self.v16 / 'confirmation_manifest.json'),
            'weights': {'maa_trained': digest_file(self.paths['maa_trained']), 'coarse_s42': digest_file(self.paths['repair'])},
            'conditions': [{'views': v, 'condition_id': c['condition_id']} for v, c in cases],
            'order_fixed_before_timings': True, 'warmups_per_case': 3, 'timed_repeats': 5,
            'min_new_tokens': 16, 'max_new_tokens': 16, 'batch_size': 1,
            'isolated_process_per_variant': True, 'input_preprocessing_excluded_from_decoder_wall_time': True,
            'module_only_warmups': 20, 'module_only_repeats': 100,
            'no_accuracy_claim_from_forced_length_outputs': True}
        _, version = freeze(self.run, 'efficiency', fields,
            ['scripts/research_v17_efficiency.py', 'scripts/research_v17_evaluate.py', 'maa/v17_runtime.py',
             'maa/research_inference.py', 'maa/spatial_evidence_repair.py', 'scripts/research_rbench_paper.py'])
        rows = []
        model_params = sum(p.numel() for p in self.model.parameters())
        maa_params = sum(p.numel() for name, p in self.model.named_parameters() if '.maa_adapter.' in name)
        module_params = sum(p.numel() for p in self.module.parameters()) if mode == 'coarse_s42' else 0
        for views, c in cases:
            self.current_case = c
            torch.cuda.synchronize()
            before = time.perf_counter()
            inputs = self.text_inputs(c)
            torch.cuda.synchronize()
            pre_ms = 1000 * (time.perf_counter() - before)
            for _ in range(3):
                self.check()
                self.run.reserve_generation({'kind': 'efficiency_fixed16_warmup', 'model': mode, 'condition_id': c['condition_id']})
                self.generate_fixed(mode, c, inputs)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            baseline_alloc = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(5):
                self.check()
                self.run.reserve_generation({'kind': 'efficiency_fixed16_timed', 'model': mode, 'condition_id': c['condition_id']})
                torch.cuda.synchronize()
                before = time.perf_counter()
                self.generate_fixed(mode, c, inputs)
                torch.cuda.synchronize()
                times.append(1000 * (time.perf_counter() - before))
            row = {'condition_id': c['condition_id'], 'views': views, 'input_text_tokens': inputs['ids'].shape[-1],
                'preprocessing_single_observation_ms': pre_ms, 'timed_repeats_ms': times,
                'median_ms': float(np.median(times)), 'output_tokens_each_repeat': 16,
                'baseline_allocated_bytes': baseline_alloc, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                'peak_reserved_bytes': torch.cuda.max_memory_reserved()}
            if mode == 'coarse_s42':
                row['residual_module_only_cuda_ms'] = self.module_only(inputs)
            rows.append(row)
            atomic_json(self.reports / ('efficiency_' + mode + '_partial.json'), {'utc': now(), 'rows': rows, 'version': version})
            self.run.event('V17_efficiency', study_id=NAME, model=mode, completed=len(rows), total=len(cases))
        self.run.verify_history()
        atomic_json(output, {'utc': now(), 'status': 'completed', 'model': mode, 'version': version,
            'device': torch.cuda.get_device_name(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
            'model_parameters_including_MAA': model_params, 'MAA_parameters': maa_params,
            'new_module_parameters': module_params, 'total_parameters': model_params + module_params, 'rows': rows,
            'one_run_environment_only': True, 'module_precision': 'float32 weights, bfloat16 autocast' if module_params else None,
            'vision_precision': str(next(self.model.get_vision_tower().parameters()).dtype),
            'note': 'Independent processes; actual deployed parameters only. fixed16 is a controlled workload, not natural-answer latency. Disk accounting and log writes are outside timed intervals. Includes one vision encode, the visual projector, language-model prefill and 16-token decoding; local variant also includes residual inference and its question embedding.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=MODES, required=True)
    args = parser.parse_args()
    Benchmark().main_mode(args.model)
