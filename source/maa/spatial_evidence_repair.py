"""Experimental native-grid repair; no additional image or LLM input is created.

This module is not a trained or validated improvement. Its geometry follows
the repository's original process_anyres_image and resize_and_pad_image.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def native_padding(image_size, target_size):
    """Exact integer resize/paste geometry of native resize_and_pad_image."""
    w,h=image_size;tw,th=target_size
    if tw/w < th/h:
        nw,nh=tw,min(math.ceil(h*tw/w),th)
    else:
        nw,nh=min(math.ceil(w*th/h),tw),th
    return nw,nh,(tw-nw)//2,(th-nh)//2


def global_correspondence(image_size, grid, side=24, crop_pixels=336, *, device=None):
    """Local patch centers -> normalized coordinates in the square global view.

    The first view is the original image directly resized to a square. Local
    views instead come from a padded, aspect-preserving mosaic in row order.
    Coordinates outside original image support are marked explicitly.
    """
    gw,gh=grid
    nw,nh,px,py=native_padding(image_size,(gw*crop_pixels,gh*crop_pixels))
    center=(torch.arange(side,device=device,dtype=torch.float32)+.5)*(crop_pixels/side)
    yy,xx=torch.meshgrid(center,center,indexing='ij')
    global_y,global_x=torch.meshgrid((torch.arange(side,device=device)+.5)/side,
                                   (torch.arange(side,device=device)+.5)/side,indexing='ij')
    maps=[torch.stack([2*global_x-1,2*global_y-1],-1)]
    valid=[torch.ones((side,side),device=device,dtype=torch.bool)]
    for y in range(gh):
        for x in range(gw):
            u=(xx+x*crop_pixels-px)/nw;v=(yy+y*crop_pixels-py)/nh
            maps.append(torch.stack([2*u-1,2*v-1],-1))
            valid.append((u>=0)&(u<=1)&(v>=0)&(v<=1))
    return torch.stack(maps),torch.stack(valid)


def align_global(features, coordinates):
    """Bilinear sampling only; same token count, patch order and channel count."""
    views,tokens,channels=features.shape;side=math.isqrt(tokens)
    assert side*side==tokens and coordinates.shape==(views,side,side,2)
    global_map=features[0].float().T.reshape(1,channels,side,side)
    value=F.grid_sample(global_map.expand(views,-1,-1,-1),coordinates.float(),
                        mode='bilinear',padding_mode='border',align_corners=False)
    return value.flatten(2).transpose(1,2)


class SpatialEvidenceRepair(nn.Module):
    """Question-conditioned local residual with optional aligned global support."""
    def __init__(self,width=1024,question_width=4096,hidden=64):
        super().__init__()
        self.norm=nn.LayerNorm(width)
        self.local=nn.Linear(width,hidden)
        self.global_support=nn.Linear(width,hidden)
        self.question=nn.Linear(question_width,hidden,bias=False)
        self.spatial=nn.Conv2d(hidden,hidden,3,padding=1,groups=hidden)
        self.mix=nn.Linear(hidden,hidden)
        self.output=nn.Linear(hidden,width)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self,features,question,valid,coordinates,use_cross_view=True):
        views,tokens,width=features.shape;side=math.isqrt(tokens)
        assert side*side==tokens and valid.shape==features.shape[:-1]
        hidden=self.local(self.norm(features.float()))
        support=align_global(features,coordinates) if use_cross_view else features.float()
        # The matched no-cross-view control retains identical parameters.
        hidden=hidden+self.global_support(self.norm(support))
        q=self.question(question.float()).reshape(1,1,-1)
        hidden=F.gelu(hidden+q)
        spatial=self.spatial(hidden.transpose(1,2).reshape(views,-1,side,side))
        hidden=hidden+self.mix(F.gelu(spatial.flatten(2).transpose(1,2)))
        delta=self.output(F.gelu(hidden))*valid.unsqueeze(-1)
        return features.float()+delta


def pooled_feature_loss(repaired,reference,valid,pool=2):
    """Coarse feature anchor with exact valid-support weighted averaging."""
    assert repaired.shape==reference.shape and valid.shape==repaired.shape[:-1]
    views,tokens,channels=repaired.shape;side=math.isqrt(tokens)
    assert side*side==tokens and side%pool==0
    mask=valid.float().reshape(views,1,side,side)
    denominator=F.avg_pool2d(mask,pool)
    def average(x):
        x=x.float().transpose(1,2).reshape(views,channels,side,side)
        return F.avg_pool2d(x*mask,pool)/denominator.clamp_min(1e-8)
    difference=(average(repaired)-average(reference)).square().mean(1)
    weight=denominator[:,0]
    return (difference*weight).sum()/weight.sum().clamp_min(1)
