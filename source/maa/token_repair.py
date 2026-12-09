"""Residual patch repair at LLaVA's actual selected CLIP layer, before projection."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn


def position_2d(side, width, device, dtype):
    if width % 4:
        raise ValueError('Position width must be divisible by four')
    y, x = torch.meshgrid(torch.arange(side, device=device), torch.arange(side, device=device), indexing='ij')
    scale = 1 / (10000 ** (torch.arange(width // 4, device=device).float() / (width // 4)))
    x, y = x.flatten().float()[:, None] * scale, y.flatten().float()[:, None] * scale
    return torch.cat([x.sin(), x.cos(), y.sin(), y.cos()], -1).to(dtype)


class TokenRepair(nn.Module):
    def __init__(self, input_dim=1024, hidden_dim=256, blocks=2, heads=8):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.input = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(hidden_dim, heads, hidden_dim * 4, dropout=0,
                                       activation='gelu', batch_first=True, norm_first=True)
            for _ in range(blocks)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.output = nn.Linear(hidden_dim, input_dim)
        self.damage_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features):
        n = features.shape[-2]
        side = math.isqrt(n)
        if side * side != n:
            raise ValueError('Repair expects complete square views before anyres merge')
        hidden = self.input(features)
        hidden = hidden + position_2d(side, self.hidden_dim, hidden.device, hidden.dtype)
        for block in self.blocks:
            hidden = block(hidden)
        hidden = self.norm(hidden)
        return self.output(hidden), self.damage_head(hidden).squeeze(-1), hidden


class FrozenVisualInterface(nn.Module):
    """Only pretrained CLIP and Projector; parity is a required runtime gate."""
    def __init__(self, model_path, dtype=torch.float16):
        super().__init__()
        from transformers import CLIPVisionModel, CLIPImageProcessor, CLIPVisionConfig
        from safetensors import safe_open
        from maa.image_processing import explicit_rgb_layout
        from maa.modeling_visiononly import load_pretrained_projector
        base = Path(model_path)
        self.config = SimpleNamespace(**json.loads((base / 'config.json').read_text()))
        clip_config = CLIPVisionConfig.from_pretrained(base.parent / 'clip-vit-large-patch14-336', local_files_only=True)
        self.clip = CLIPVisionModel(clip_config).to(dtype=dtype)
        # LLaVA unfreezes CLIP during its own training and includes 391 visual
        # tensors in its checkpoint. Upstream OpenAI weights are a different
        # encoder. Load the *actual native inference encoder* strictly.
        weight_map = json.loads((base / 'model.safetensors.index.json').read_text())['weight_map']
        prefix = 'model.vision_tower.vision_tower.'
        mapping = {k: shard for k, shard in weight_map.items() if k.startswith(prefix)}
        if not mapping:
            raise RuntimeError('Native LLaVA visual weights are absent; cannot substitute upstream CLIP')
        state = {}
        for shard in sorted(set(mapping.values())):
            with safe_open(str(base / shard), framework='pt', device='cpu') as tensors:
                for key, location in mapping.items():
                    if location == shard:
                        state[key.removeprefix(prefix)] = tensors.get_tensor(key)
        self.clip.load_state_dict(state, strict=True)
        for key, value in self.clip.state_dict().items():
            assert torch.equal(value, state[key].to(dtype)), key
        self.visual_weight_origin = 'native_llava_checkpoint'
        self.projector = load_pretrained_projector(base, self.config).to(dtype=dtype)
        self.processor = explicit_rgb_layout(CLIPImageProcessor.from_pretrained(
            base.parent / 'clip-vit-large-patch14-336', local_files_only=True))
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def encode(self, pixels):
        parameter = next(self.clip.parameters())
        pixels = pixels.to(device=parameter.device, dtype=parameter.dtype)
        return self.clip(pixels, output_hidden_states=True).hidden_states[self.config.mm_vision_select_layer][:, 1:]

    def project(self, features):
        # Frozen parameters still propagate the student input gradient.
        parameter = next(self.projector.parameters())
        return self.projector(features.to(device=parameter.device, dtype=parameter.dtype))


def anyres_patch_layout(image_size, config, view_count, device='cpu'):
    """Original spatial_unpad ordering, with -1 for image-newline positions.

    Returns the indices into flattened, *pre-merge* view tokens and a mask of
    retained patches. Uses the native unpad implementation, including rounding.
    """
    from llava.mm_utils import get_anyres_image_grid_shape
    from llava.model.llava_arch import unpad_image
    side = 24
    count = side * side
    indices = torch.arange(view_count * count, device=device).view(view_count, count)
    merge = getattr(config, 'mm_patch_merge_type', 'flat')
    if merge == 'flat':
        ordered = indices.flatten()
    elif merge.startswith('spatial'):
        if view_count == 1:
            ordered = indices[0]
            if 'unpad' in merge:
                ordered = torch.cat([ordered, ordered.new_tensor([-1])])
        else:
            grid_w, grid_h = get_anyres_image_grid_shape(image_size, config.image_grid_pinpoints, 336)
            if grid_w * grid_h + 1 != view_count:
                raise ValueError('Native anyres grid and view count disagree')
            local = indices[1:].view(grid_h, grid_w, side, side, 1)
            if 'unpad' in merge:
                local = local.permute(4, 0, 2, 1, 3).contiguous().flatten(1, 2).flatten(2, 3)
                local = unpad_image(local, image_size)
                local = torch.cat([local, local.new_full((*local.shape[:-1], 1), -1)], dim=-1)
                local = local.flatten(1, 2).transpose(0, 1).squeeze(-1)
            else:
                local = local.permute(0, 2, 1, 3, 4).contiguous().flatten()
            ordered = torch.cat([indices[0], local])
    else:
        raise ValueError(f'Unsupported native merge: {merge}')
    valid = torch.zeros(view_count * count, dtype=torch.bool, device=device)
    valid[ordered[ordered >= 0]] = True
    return ordered, valid.view(view_count, count)


def action_features(features, delta, damage_scores, valid, action):
    """Stable global ranking of retained patches, never ground-truth damage."""
    strength, fraction = float(action['strength']), float(action['fraction'])
    if strength == 0 or fraction == 0:
        return features  # Bit-exact identity; no arithmetic or projection changes.
    if features.shape != delta.shape or valid.shape != features.shape[:-1]:
        raise ValueError('Action/valid-patch shapes disagree')
    mask = valid.flatten().clone()
    if fraction < 1:
        candidates = mask.nonzero().flatten()
        scores = damage_scores.flatten()[candidates].float()
        chosen = candidates[torch.argsort(scores, descending=True, stable=True)[:math.ceil(len(candidates) * fraction)]]
        mask.zero_()
        mask[chosen] = True
    return features + strength * mask.view(*valid.shape, 1).to(features.dtype) * delta.to(features.dtype)
