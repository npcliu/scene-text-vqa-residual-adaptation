"""Small, reversible LoRA and answer-margin objectives for the V4 study."""
from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.nn import functional as F


class EvidenceLoRA(nn.Module):
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / rank
        self.enabled = True

    def forward(self, x):
        original = self.base(x)
        if not self.enabled:
            return original
        # fp32 master weights; native frozen layers retain their original dtype.
        with torch.autocast(x.device.type, enabled=False):
            change = F.linear(F.linear(x.float(), self.A), self.B) * self.scale
        return original + change.to(original.dtype)


def install_lora(model, rank=8, alpha=16, layers=8):
    model.requires_grad_(False)
    installed = {}
    for index, layer in enumerate(model.get_model().layers[:layers]):
        for name in ('q_proj', 'v_proj'):
            base = getattr(layer.self_attn, name)
            if isinstance(base, EvidenceLoRA):
                raise RuntimeError('LoRA is already installed')
            module = EvidenceLoRA(base, rank=rank, alpha=alpha)
            setattr(layer.self_attn, name, module)
            installed[f'{index}.{name}'] = module
    return installed


@contextmanager
def lora_disabled(modules):
    values = {name: module.enabled for name, module in modules.items()}
    try:
        for module in modules.values():
            module.enabled = False
        yield
    finally:
        for name, module in modules.items():
            module.enabled = values[name]


def lora_state(modules):
    return {name: {'A': m.A.detach().cpu().clone(), 'B': m.B.detach().cpu().clone()} for name, m in modules.items()}


def load_lora(modules, state):
    if set(modules) != set(state):
        raise ValueError('LoRA module keys differ')
    with torch.no_grad():
        for name, module in modules.items():
            module.A.copy_(state[name]['A'])
            module.B.copy_(state[name]['B'])


def selected_log_probs(logits, response):
    """Full-vocabulary, correctly shifted scores of answer+EOS only.

    Multimodal expansion changes the prefix length. The last n+1 positions
    always contain the predictors for the n response tokens, then final EOS.
    """
    target = torch.as_tensor(response, device=logits.device, dtype=torch.long)
    positions = logits[0, -len(response)-1:-1].float()
    if len(positions) != len(target):
        raise ValueError('Response/predictor positions disagree')
    return positions.log_softmax(-1), target


def margin_objective(margin, orientation, reference=None, reliable=False, tau=.5):
    semantic = F.softplus(tau - orientation * margin)
    noise = F.huber_loss(margin, torch.as_tensor(reference, device=margin.device, dtype=margin.dtype), delta=1.) if reliable else margin * 0
    return semantic, noise


def score_derivatives(positive_score, negative_score, orientation, reference, reliable):
    """Exact scalar chain-rule coefficients for sequential branch replay."""
    positive = torch.tensor(float(positive_score), dtype=torch.float64, requires_grad=True)
    negative = torch.tensor(float(negative_score), dtype=torch.float64, requires_grad=True)
    semantic, noise = margin_objective(positive - negative, orientation, reference, reliable)
    objective = .1 * semantic + .1 * noise
    a, b = torch.autograd.grad(objective, (positive, negative))
    return float(a), float(b), float(semantic.detach()), float(noise.detach())
