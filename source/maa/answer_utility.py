"""Question-conditioned answer utility without a preliminary LLM forward pass."""
import math
import torch
from torch import nn


class AnswerUtility(nn.Module):
    def __init__(self, frozen_embeddings, mode='utility', hidden=256):
        super().__init__()
        self.mode = mode
        self.word_embeddings = nn.Embedding.from_pretrained(frozen_embeddings, freeze=True)
        self.text_projection = nn.Linear(frozen_embeddings.shape[1], hidden)
        self.text_encoder = nn.TransformerEncoderLayer(hidden, 8, hidden * 4, batch_first=True,
                                                      norm_first=True, activation='gelu', dropout=0)
        self.visual_pool = nn.MultiheadAttention(hidden, 8, dropout=0, batch_first=True)
        self.action_embedding = nn.Embedding(8, 8)
        self.head = nn.Sequential(nn.Linear(hidden * 2 + 8 + 8 + 2, hidden), nn.GELU(),
                                  nn.Linear(hidden, 1 if mode in ('direct_action', 'regression') else 3))
        self.register_buffer('descriptors', torch.tensor([[0, 0], [1, .25], [1, .5], [1, 1],
                                                           [.25, .5], [.25, 1], [.5, .5], [.5, 1]]))

    def forward(self, question_ids, question_mask, low_features, visual_mask, damage, delta_rms):
        text = self.text_projection(self.word_embeddings(question_ids).float())
        length, width = text.shape[1:]
        positions = torch.arange(length, device=text.device).float()[:, None]
        frequencies = torch.exp(-math.log(10000) * torch.arange(0, width, 2, device=text.device).float() / width)
        pe = torch.zeros(length, width, device=text.device)
        pe[:, 0::2] = torch.sin(positions * frequencies)
        pe[:, 1::2] = torch.cos(positions * frequencies)
        text = self.text_encoder(text + pe.to(text.dtype), src_key_padding_mask=~question_mask)
        question = (text * question_mask.unsqueeze(-1)).sum(1) / question_mask.sum(1, keepdim=True).clamp_min(1)
        if self.mode == 'image_only':
            question = torch.zeros_like(question)
        visual, _ = self.visual_pool(question[:, None], low_features.float(), low_features.float(),
                                     key_padding_mask=~visual_mask, need_weights=False)
        visual = visual[:, 0]
        stats = []
        for values in (damage, delta_rms):
            mean = (values * visual_mask).sum(1) / visual_mask.sum(1)
            var = ((values - mean[:, None]).square() * visual_mask).sum(1) / visual_mask.sum(1)
            stats.extend([mean, var.sqrt(), values.masked_fill(~visual_mask, -torch.inf).max(1).values,
                          values.masked_fill(~visual_mask, torch.inf).min(1).values])
        stats = torch.stack(stats, -1)
        if self.mode == 'question_only':
            visual = torch.zeros_like(visual)
            stats = torch.zeros_like(stats)
        combined = torch.cat([question, visual, stats], -1)
        ids = torch.arange(0 if self.mode == 'direct_action' else 1, 8, device=combined.device)
        # Direct action classification includes identity; other heads predict
        # seven nonidentity actions and use known zero utility for identity.
        descriptions = torch.cat([self.action_embedding(ids), self.descriptors[ids]], -1)
        value = self.head(torch.cat([combined[:, None].expand(-1, len(ids), -1),
                                    descriptions[None].expand(len(combined), -1, -1)], -1))
        return value.squeeze(-1) if value.shape[-1] == 1 else value


def utility_decision(logits, mode='utility', kappa=2, threshold=0):
    if mode == 'direct_action':
        selected = logits.argmax(-1)
        # Confidence isn't used for the formal utility-policy risk claim.
        return selected, logits.softmax(-1).max(-1).values
    if mode == 'regression':
        gains = logits
    else:
        probabilities = logits.float().softmax(-1)
        gains = probabilities[..., 1] - kappa * probabilities[..., 2]
    maximum, index = gains.max(-1)
    return torch.where(maximum > threshold, index + 1, torch.zeros_like(index)), maximum
