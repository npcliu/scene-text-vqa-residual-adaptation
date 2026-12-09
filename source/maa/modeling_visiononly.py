"""Original visual components without allocating the unused language model.

This is an engineering alternative, not the default training entry. It requires
the real feature/loss/gradient parity gate before use for full training.
"""
import copy
import json
import logging
from pathlib import Path
from types import MethodType, SimpleNamespace

from safetensors import safe_open
import torch
from torch import nn

from llava.model.multimodal_encoder.clip_encoder import CLIPVisionTower
from llava.model.multimodal_projector.builder import build_vision_projector
from .modeling import inject_maa_adapters, maa_vision_tower_forward

LOGGER=logging.getLogger(__name__)


class VisionOnlyMAAModel(nn.Module):
    """Use the same student key namespace as the original LLaVA model."""
    def __init__(self,config,student,projector):
        super().__init__()
        self.model=nn.Module()
        self.model.config=config
        self.model.vision_tower=student
        self.model.mm_projector=projector
        self.config=config

    def get_model(self):return self.model

    def get_vision_tower(self):return self.model.vision_tower


def load_pretrained_projector(base,config):
    base=Path(base)
    index=json.loads((base/'model.safetensors.index.json').read_text())['weight_map']
    mapping={key:shard for key,shard in index.items() if key.startswith('model.mm_projector.')}
    if not mapping:raise RuntimeError('Original LLaVA MM Projector is missing from the weight index')
    state={}
    for shard in sorted(set(mapping.values())):
        with safe_open(str(base/shard),framework='pt',device='cpu') as tensors:
            for key,location in mapping.items():
                if location==shard:state[key.removeprefix('model.mm_projector.')]=tensors.get_tensor(key)
    dtypes={tensor.dtype for tensor in state.values()}
    if len(dtypes)!=1:raise RuntimeError('Unexpected mixed projector parameter dtypes')
    # Creating then strictly loading the projector must not shift Adapter/D RNG.
    with torch.random.fork_rng(devices=[]):
        projector=build_vision_projector(config).to(dtype=next(iter(dtypes)))
    result=projector.load_state_dict(state,strict=True)
    if result.missing_keys or result.unexpected_keys:raise RuntimeError('Projector load was not strict')
    for name,tensor in projector.state_dict().items():
        if not torch.equal(tensor,state[name]):raise RuntimeError('Projector tensor mismatch: '+name)
    projector.requires_grad_(False)
    LOGGER.info('Strict pretrained projector load: %s',
                {key:{'shape':list(value.shape),'dtype':str(value.dtype)} for key,value in state.items()})
    return projector


def prepare_maa_visiononly_model(model_name_or_path,kernel_size=3,trainable=True,with_teacher=True):
    base=Path(model_name_or_path)
    if not (base/'config.json').is_file():raise ValueError('Use the verified local LLaVA model directory')
    config=SimpleNamespace(**json.loads((base/'config.json').read_text()))
    vision_name=config.mm_vision_tower
    local_clip=base.parent/'clip-vit-large-patch14-336'
    if local_clip.is_dir():vision_name=str(local_clip)
    student=CLIPVisionTower(vision_name,config)
    if len(student.vision_tower.vision_model.encoder.layers)!=24:
        raise RuntimeError('Expected all 24 CLIP ViT-L/14-336 encoder layers')
    teacher=None
    if with_teacher:
        teacher=copy.deepcopy(student)
        teacher.maa_forward=MethodType(maa_vision_tower_forward,teacher)
        teacher.requires_grad_(False)
        teacher.eval()
    student.requires_grad_(False)
    inject_maa_adapters(student,kernel_size=kernel_size)
    projector=load_pretrained_projector(base,config)
    model=VisionOnlyMAAModel(config,student,projector)
    for name,param in model.named_parameters():param.requires_grad=trainable and '.maa_adapter.' in name
    if teacher is not None and any('maa_adapter' in name for name,_ in teacher.named_parameters()):
        raise RuntimeError('Teacher unexpectedly contains Adapter parameters')
    return model,None,student.image_processor,teacher
