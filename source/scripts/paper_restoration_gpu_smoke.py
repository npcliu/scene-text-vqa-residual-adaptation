#!/usr/bin/env python3
"""Check CUDA backend support and repeated RGB outputs for a restorer."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from maa.research_runtime import deterministic,atomic_json,now
from scripts.paper_restoration_models import Restorer

parser=argparse.ArgumentParser();parser.add_argument('--method',required=True);args=parser.parse_args()
deterministic(42)
restorer=Restorer(args.method,'cuda')
pixels=np.random.default_rng(42).integers(0,256,(64,80,3),dtype=np.uint8)
im=Image.fromarray(pixels);a=restorer(im,'gaussian_noise');b=restorer(im,'gaussian_noise')
assert a.size==im.size and np.array_equal(np.asarray(a),np.asarray(b))
value={'utc':now(),'method':args.method,'CUDA_inference_passed':True,
    'deterministic_algorithms_enabled':torch.are_deterministic_algorithms_enabled(),
    'repeated_RGB_hashes_identical':True,'output_rgb_sha256':hashlib.sha256(a.tobytes()).hexdigest(),
    'input_size':list(im.size),'parameters':restorer.parameters,'torch_version':torch.__version__,
    'device':torch.cuda.get_device_name(),'purpose':'small backend reproducibility check; not an accuracy experiment'}
atomic_json(Path('/home/MAA/reports/independent_multibench_20261022/GPU_SMOKE')/(args.method+'.json'),value)
print(json.dumps(value),flush=True)
