"""Small frozen-state logit corrections and explicit reference-margin constraints."""
from contextlib import contextmanager
from types import MethodType

import torch


def encode_hidden(h,state):
    value=(h.double()-state['mean'].double())@state['basis'].double()
    value=value/state['scale'].double()
    return torch.cat([value,torch.ones((*value.shape[:-1],1),device=value.device,dtype=value.dtype)],-1)


def reference_slack(B,phi,base,ref_index,outside_max,required):
    logits=base+phi@B.T
    reference=logits.gather(1,ref_index[:,None])
    gaps=reference-logits-required[:,None]
    gaps.scatter_(1,ref_index[:,None],1e9)
    return torch.cat([gaps,reference-outside_max[:,None]-required[:,None]],1)


@torch.no_grad()
def enforce_margins(B,phi,base,ref_index,outside_max,required,iterations=16):
    if len(phi)==0:return {'projection_steps':0,'ray_scale':1.,'minimum_slack':None}
    steps=0
    for _ in range(iterations):
        slack=reference_slack(B,phi,base,ref_index,outside_max,required)
        worst=slack.argmin();i=int(worst//slack.shape[1]);j=int(worst%slack.shape[1])
        violation=-slack[i,j].item()
        if violation<=1e-9:break
        feature=phi[i];r=int(ref_index[i]);denominator=feature.square().sum()*(2 if j<B.shape[0] else 1)
        change=violation/denominator.clamp_min(1e-12)
        B[r].add_(change*feature)
        if j<B.shape[0]:B[j].sub_(change*feature)
        steps+=1
    slack=reference_slack(B,phi,base,ref_index,outside_max,required)
    scale=1.
    if slack.min() < -1e-9:
        zero=reference_slack(torch.zeros_like(B),phi,base,ref_index,outside_max,required)
        assert zero.min()>=-1e-8,'Zero correction must be feasible'
        bad=slack<0
        scale=min(1.,float((zero[bad]/(zero[bad]-slack[bad]).clamp_min(1e-12)).min()))*.9999
        B.mul_(max(0.,scale))
        slack=reference_slack(B,phi,base,ref_index,outside_max,required)
    assert slack.min()>=-1e-7,'Hard reference margin was violated'
    return {'projection_steps':steps,'ray_scale':scale,'minimum_slack':slack.min().item()}


@contextmanager
def corrected_head(model,state):
    original=model.lm_head.forward
    device=model.get_input_embeddings().weight.device
    local={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in state.items()}
    ids=local['vocab_ids'];guard=local['guard_ids'];B=local['B']
    def forward(this,h):
        logits=original(h)
        last=logits[:,-1].float()
        top=last.topk(2,dim=-1)
        active=~torch.isin(top.indices[:,0],guard)
        active&=(top.values[:,0]-top.values[:,1])>=.05
        if not active.any():return logits
        features=encode_hidden(h[:,-1],local)
        change=(features@B.T).float()*active[:,None]
        # Generation consumes only the last position. All earlier positions and
        # internal representations remain the original frozen computation.
        result=logits.float()
        result[:,-1,ids]=last[:,ids]+change
        return result
    model.lm_head.forward=MethodType(forward,model.lm_head)
    try:yield
    finally:model.lm_head.forward=original
