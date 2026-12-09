"""Post-Connector residual refinement with training-only reference selection."""
from contextlib import contextmanager
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F


class TaskAnchorMLP(nn.Module):
    def __init__(self, width=4096, hidden=64):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.down = nn.Linear(width, hidden)
        self.up = nn.Linear(hidden, width)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, features, valid):
        delta = self.up(F.gelu(self.down(self.norm(features.float()))))
        return features.float() + delta.float() * valid.unsqueeze(-1)


def anchor_weights(noisy_correct, clean_correct):
    if noisy_correct: return 0., 1.
    if clean_correct: return 1., 0.
    return 0., .1


def feature_terms(repaired, clean_repaired, noisy, clean, valid):
    # Relative paired-gap normalization; never estimated from evaluation data.
    gap = (noisy.float()-clean.float())[valid].square().mean().detach().clamp_min(.001)
    clean_loss = (repaired-clean)[valid].square().mean()/gap
    base_loss = (repaired-noisy)[valid].square().mean()/gap
    identity = (clean_repaired-clean)[valid].square().mean()/gap if clean_repaired is not None else gap*0
    return clean_loss, base_loss, identity, gap


@contextmanager
def projected_override(model, projected):
    """Replace pre-merge Connector output, preserving native anyres/newlines."""
    original = model.encode_images
    def encode(this, pixels):
        return projected.to(dtype=this.get_input_embeddings().weight.dtype)
    model.encode_images = MethodType(encode, model)
    try:
        yield
    finally:
        model.encode_images = original


@contextmanager
def without_maa(model):
    layers = model.get_vision_tower().vision_tower.vision_model.encoder.layers
    forwards = [layer.forward for layer in layers]
    try:
        for layer in layers: layer.forward = layer._maa_original_forward
        yield
    finally:
        for layer, forward in zip(layers, forwards): layer.forward = forward
