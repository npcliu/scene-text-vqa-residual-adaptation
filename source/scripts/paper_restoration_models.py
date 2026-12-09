"""Faithful, inference-only wrappers for four 2024--2025 restoration papers."""
import importlib.util
import hashlib
import json
from pathlib import Path
import sys
import types

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT=Path('/home/MAA/external/independent_benchmarks_20261022')
sys.path.append(str(ROOT/'deps'))
METHODS=['instructir','ram','adair','moce_ir_s']


def source_module(name,path,registry_adapter=False):
    if registry_adapter:
        module=types.ModuleType(name);module.__file__=str(path)
        source=path.read_text().replace('from ram.utils.registry import ARCH_REGISTRY','')
        source=source.replace('@ARCH_REGISTRY.register()','')
        exec(compile(source,str(path),'exec'),module.__dict__)
        return module
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def state_dict(path):
    # These exact files are author-published checkpoints, with recorded hashes.
    value=torch.load(path,map_location='cpu',weights_only=False)
    if 'params_ema' in value:return value['params_ema']
    if 'params' in value:return value['params']
    value=value.get('state_dict',value)
    if any(k.startswith('net.') for k in value):
        value={k[4:]:v for k,v in value.items() if k.startswith('net.')}
    if value and all(k.startswith('module.') for k in value):value={k[7:]:v for k,v in value.items()}
    return value


class Restorer:
    def __init__(self,name,device='cuda'):
        assert name in METHODS
        self.name=name;self.device=torch.device(device);self.mean=None;self.embeddings={}
        self.text_parameters=0
        if name=='ram':
            repo=ROOT/'RAM-source'
            module=source_module('_paper_ram',repo/'ram/archs/promptir_arch.py',registry_adapter=True)
            self.model=module.PromptIR(decoder=True)
            self.path=ROOT/'weights/ram_promptir_finetune.pth'
            self.mean=torch.tensor([.485,.456,.406],device=device).view(1,3,1,1)
            self.std=torch.tensor([.229,.224,.225],device=device).view(1,3,1,1)
        elif name=='adair':
            repo=ROOT/'AdaIR-source';module=source_module('_paper_adair',repo/'net/model.py')
            self.model=module.AdaIR();self.path=ROOT/'weights/adair5d.ckpt'
        elif name=='moce_ir_s':
            repo=ROOT/'MoCE-IR-source';module=source_module('_paper_moce',repo/'src/net/moce_ir.py')
            self.model=module.MoCEIR(dim=32,num_blocks=[4,6,6,8],num_dec_blocks=[2,4,4],levels=4,
                heads=[1,2,4,8],num_refinement_blocks=4,topk=1,num_experts=4,rank=2,
                with_complexity=False,depth_type='constant',stage_depth=[1,1,1],rank_type='spread',complexity_scale='max')
            self.path=ROOT/'weights/moce_ir_s_aio5.ckpt'
        else:
            repo=ROOT/'InstructIR-source';sys.path.insert(0,str(repo))
            module=source_module('_paper_instructir',repo/'models/instructir.py')
            text_module=source_module('_paper_instructir_text',repo/'text/models.py')
            self.model=module.create_model(input_channels=3,width=32,enc_blks=[2,2,4,8],middle_blk_num=4,
                dec_blks=[2,2,2,2],txtdim=256)
            self.path=repo/'models/im_instructir-7d.pt'
            lm=text_module.LanguageModel(model=str(ROOT/'TaylorAI/bge-micro-v2')).eval()
            head=text_module.LMHead(embedding_dim=384,hidden_dim=256,num_classes=7).eval()
            head.load_state_dict(state_dict(repo/'models/lm_instructir-7d.pt'),strict=True)
            prompts=json.loads((repo/'text/sample_prompts.json').read_text())
            self.prompts={'gaussian_noise':prompts['denoising'][1],'gaussian_blur':prompts['deblurring'][0],
                'brightness':prompts['lol'][1],'jpeg':'Please remove the compression artifacts.',
                'clean':prompts['ambiguous'][0],'unknown':prompts['ambiguous'][0]}
            with torch.inference_mode():
                for key,prompt in self.prompts.items():self.embeddings[key]=head(lm(prompt))[0].to(device)
            self.text_parameters=sum(p.numel() for p in lm.parameters())+sum(p.numel() for p in head.parameters())
            del lm,head
        self.source_dir=repo
        self.model.load_state_dict(state_dict(self.path),strict=True)
        self.model=self.model.to(self.device).eval().requires_grad_(False)
        self.parameters=sum(p.numel() for p in self.model.parameters())+self.text_parameters

    @torch.inference_mode()
    def forward_tile(self,x,kind):
        h,w=x.shape[-2:];ph=(-h)%16;pw=(-w)%16
        if ph or pw:x=F.pad(x,(0,pw,0,ph),mode='reflect' if h>ph and w>pw else 'replicate')
        if self.mean is not None:
            y=self.model((x-self.mean)/self.std)*self.std+self.mean
        elif self.name=='instructir':
            y=self.model(x,self.embeddings.get(kind,self.embeddings['unknown']))
        else:y=self.model(x)
        if isinstance(y,(list,tuple)):y=y[0]
        return y[:,:,:h,:w]

    @torch.inference_mode()
    def __call__(self,image,kind='unknown'):
        # The released MoCE router adds noise even in eval mode. Preserve that
        # algorithm and fix one sample's seed, rather than removing the noise.
        raw=np.asarray(image.convert('RGB'))
        seed=int.from_bytes(hashlib.sha256(raw.tobytes()).digest()[:4],'big')^42
        devices=[self.device.index or 0] if self.device.type=='cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            return self._restore(image,kind)

    @torch.inference_mode()
    def _restore(self,image,kind='unknown'):
        raw=np.asarray(image.convert('RGB')).copy()
        x=torch.from_numpy(raw).permute(2,0,1).unsqueeze(0).to(self.device,dtype=torch.float32)/255
        h,w=x.shape[-2:];tile=512;overlap=64
        if max(h,w)<=tile:y=self.forward_tile(x,kind)
        else:
            def starts(length):
                result=list(range(0,max(length-tile,0)+1,tile-overlap))
                last=max(length-tile,0)
                if result[-1]!=last:result.append(last)
                return result
            y=torch.zeros_like(x);weight=torch.zeros_like(x[:,:1])
            for top in starts(h):
                for left in starts(w):
                    patch=x[:,:,top:top+tile,left:left+tile]
                    value=self.forward_tile(patch,kind);hh,ww=value.shape[-2:]
                    y[:,:,top:top+hh,left:left+ww]+=value
                    weight[:,:,top:top+hh,left:left+ww]+=1
            y/=weight
        assert y.shape==x.shape and torch.isfinite(y).all()
        pixels=y[0].clamp(0,1).permute(1,2,0).cpu().numpy()
        return Image.fromarray(np.rint(pixels*255).astype(np.uint8))


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--method',choices=METHODS,required=True)
    parser.add_argument('--device',default='cpu');args=parser.parse_args()
    torch.set_num_threads(2)
    model=Restorer(args.method,args.device)
    rng=np.random.default_rng(42);im=Image.fromarray(rng.integers(0,256,(64,80,3),dtype=np.uint8))
    a=model(im,'gaussian_noise');b=model(im,'gaussian_noise')
    assert a.size==im.size and np.array_equal(np.asarray(a),np.asarray(b))
    print(json.dumps({'method':args.method,'strict_checkpoint_load':True,'deterministic_CPU_output':True,
        'output_size':a.size,'parameters':model.parameters,'pixel_min':int(np.asarray(a).min()),
        'pixel_max':int(np.asarray(a).max()),'weights':str(model.path)}),flush=True)


if __name__=='__main__':main()
