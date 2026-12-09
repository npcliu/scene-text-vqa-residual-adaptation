"""Pinned local R-Bench scoring and paired statistics, with no API calls."""
import ast
import copy
import hashlib
import logging
import math
import os
from pathlib import Path
import string

import numpy as np


MATCHER=Path('/home/MAA/eval/VLMEvalKit/vlmeval/utils/matching_util.py')


def load_matcher(path=MATCHER):
    # Execute only the three original, pure matching functions. This avoids
    # importing the evaluator's pandas/API stack into the training environment.
    tree=ast.parse(Path(path).read_text())
    selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and
              n.name in {'can_infer_option','can_infer_text','can_infer'}]
    assert len(selected)==3
    namespace={'os':os,'string':string,'cp':copy,'get_logger':logging.getLogger}
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(path),'exec'),namespace)
    return namespace['can_infer']


def score_response(answer,choices,gold,matcher):
    inferred=matcher(answer,copy.deepcopy(choices)) or 'Z'
    return {'option':inferred,'correct':int(inferred==gold),'unresolved':inferred=='Z'}


def question_seed(dataset,index):
    return int(hashlib.sha256(('v14_rng_s42:'+dataset+':'+str(index)).encode()).hexdigest()[:8],16)


def paired_stats(cases,values,baseline):
    groups={}
    for c,a,b in zip(cases,values,baseline):groups.setdefault(c['group_id'],[]).append(a-b)
    sums=np.array([sum(v) for v in groups.values()]);counts=np.array([len(v) for v in groups.values()])
    draws=np.random.default_rng(42).integers(0,len(groups),(5000,len(groups)))
    gains=100*sums[draws].sum(1)/counts[draws].sum(1)
    wins=sum(a>b for a,b in zip(values,baseline));losses=sum(a<b for a,b in zip(values,baseline));n=wins+losses
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.
    return {'gain_pp':100*sum(a-b for a,b in zip(values,baseline))/len(values),
            'image_group_95_interval_pp':np.quantile(gains,[.025,.975]).tolist(),
            'two_primary_comparisons_97_5_interval_pp':np.quantile(gains,[.0125,.9875]).tolist(),
            'rescues':wins,'harms':losses,'mcnemar_exact_two_sided_p':p}
