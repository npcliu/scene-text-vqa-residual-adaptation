#!/usr/bin/env python3
"""Prepare answer-independent GPU restorations while design controls run.

Uses exactly the registered evaluation wrapper and cache version. Stops before
the queued downstream evaluation so that timed measurements run in isolation.
"""
import gc
import json
from pathlib import Path
import time

import torch
from maa.research_runtime import atomic_json,now,deterministic
from scripts.paper_multibench_evaluate import Evaluation,OUT,DESIGN
from scripts.paper_restoration_models import METHODS,Restorer


def event(stage,**details):
    d={'utc':now(),'stage':stage,**details}
    atomic_json(OUT/'restoration_cache_status.json',d);print(json.dumps(d),flush=True)


def main():
    deterministic(42)
    for method in METHODS:
        if json.loads((DESIGN/'status.json').read_text())['stage'] in ['completed','failed']:
            event('stopped_before_downstream_evaluation');return
        run=Evaluation(method)
        run.restorer=Restorer(method,'cuda');event('caching',method=method,completed=0,total=len(run.selected))
        for i,c in enumerate(run.selected):
            state=json.loads((DESIGN/'status.json').read_text())
            if state['stage'] in ['completed','failed']:
                event('stopped_before_downstream_evaluation',method=method,completed=i);return
            im=run.image(c);run.restored(c,im)
            if i%20==0:event('caching',method=method,completed=i+1,total=len(run.selected),
                peak_allocated_MiB=torch.cuda.max_memory_allocated()/1024**2)
        del run;gc.collect();torch.cuda.empty_cache()
    event('completed')


if __name__=='__main__':
    try:main()
    except BaseException as e:event('failed',error=repr(e));raise
