"""Question-conditioned repair and training-only paired-question interventions.

Gradient scores are first-order proposals. Actual answer interventions, not
these scores, determine whether a teacher proposal helps or harms a question.
"""
import math

import torch
from torch import nn

from maa.token_repair import TokenRepair, position_2d


def positive_budget_mask(scores, valid, fraction=.25):
    """Select positive scores only; exclude all discarded native patches."""
    positions = valid.flatten().nonzero().flatten()
    values = scores.flatten()[positions].float()
    ranked = torch.argsort(values, descending=True, stable=True)
    chosen = ranked[:math.ceil(len(positions)*fraction)]
    chosen = positions[chosen[values[chosen] > 0]]
    mask = torch.zeros_like(valid).flatten()
    mask[chosen] = True
    return mask.view_as(valid)


def proposed_masks(gradient, other_gradient, clean_difference, valid, fraction=.25):
    gain = -(gradient.float()*clean_difference.float()).sum(-1)
    cost = (other_gradient.float()*clean_difference.float()).sum(-1).clamp_min(0)
    return {
        'gain': positive_budget_mask(gain,valid,fraction),
        'paired': positive_budget_mask(gain-cost,valid,fraction),
    }, gain, cost


def text_position(n, width, device, dtype):
    frequency=1/(10000**(torch.arange(width//2,device=device).float()/(width//2)))
    value=torch.arange(n,device=device).float()[:,None]*frequency
    return torch.cat([value.sin(),value.cos()],-1).to(dtype)


class QuestionRepair(nn.Module):
    def __init__(self, width=256, fraction=.25):
        super().__init__()
        self.backbone=TokenRepair(hidden_dim=width)
        self.question=nn.TransformerEncoderLayer(width,8,width*4,dropout=0,
                            activation='gelu',batch_first=True,norm_first=True)
        self.question_norm=nn.LayerNorm(width)
        self.cross=nn.MultiheadAttention(width,8,dropout=0,batch_first=True)
        self.context_norm=nn.Identity()
        self.gate=nn.Linear(width,1)
        nn.init.zeros_(self.cross.out_proj.weight)
        nn.init.zeros_(self.cross.out_proj.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias,math.log(.2/.8))
        self.fraction=fraction

    def forward(self, features, question, valid):
        # One actual image, possibly several native anyres views; all view
        # tokens share the same question. No clean feature/answer input.
        n=features.shape[-2]
        side=math.isqrt(n)
        if side*side!=n: raise ValueError('Complete native pre-merge views required')
        h=self.backbone.input(features)
        h=h+position_2d(side,h.shape[-1],h.device,h.dtype)
        for block in self.backbone.blocks: h=block(h)
        h=self.backbone.norm(h)
        q=nn.functional.layer_norm(question,(question.shape[-1],))
        q=q+text_position(len(question),question.shape[-1],question.device,question.dtype)
        q=self.question_norm(self.question(q.unsqueeze(0)))
        context,_=self.cross(h,q.expand(len(h),-1,-1),q.expand(len(h),-1,-1),need_weights=False)
        contextual=self.context_norm(h+context)
        delta=self.backbone.output(contextual)
        logits=self.gate(contextual).squeeze(-1).float()
        gate=logits.sigmoid()*valid.float()
        scale=(self.fraction*valid.sum()/(gate.sum()+1e-6)).clamp(max=1)
        gate=gate*scale
        corrected=features.float()+gate.unsqueeze(-1)*delta.float()
        return corrected,gate,logits
