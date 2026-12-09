#!/usr/bin/env python3
"""Run the registered comparisons after the existing design-control GPU job."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from maa.research_runtime import atomic_json,now,digest_file

ROOT=Path('/home/MAA');OUT=ROOT/'reports/independent_multibench_20261022'
DESIGN=ROOT/'reports/method_design_experiments_20261022'
ORDER=['frozen','ours_s42','ours_s43','ours_s44','question_independent','pointwise_spatial',
       'feature_only','no_anchor','token_anchor','instructir','ram','adair','moce_ir_s']


def event(stage,**details):
    value={'utc':now(),'stage':stage,**details};atomic_json(OUT/'queue_status.json',value)
    print(json.dumps(value),flush=True)


def main():
    started=time.monotonic();OUT.mkdir(exist_ok=True,parents=True)
    event('waiting_for_design_controls',order=ORDER)
    while True:
        state=json.loads((DESIGN/'status.json').read_text())
        if state['stage']=='failed':raise RuntimeError('Design-control job failed: '+str(state))
        if state['stage']=='completed':break
        if time.monotonic()-started>21600:raise RuntimeError('Design controls exceeded the queue wait limit')
        time.sleep(20)
    # The other process has finished its GPU work; give process teardown time.
    time.sleep(3)
    for method in ORDER:
        status=OUT/(method+'_status.json')
        if status.exists() and json.loads(status.read_text())['stage']=='completed':continue
        event('running_method',method=method,order=ORDER)
        with (OUT/(method+'.log')).open('a') as log:
            subprocess.run([sys.executable,'-u',str(ROOT/'scripts/paper_multibench_evaluate.py'),'--method',method],
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=36000)
    event('predictions_completed',order=ORDER)
    with (OUT/'summary.log').open('a') as log:
        subprocess.run([sys.executable,'-u',str(ROOT/'scripts/paper_multibench_summarize.py')],
            cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=3600)
    event('completed',seconds=time.monotonic()-started)


if __name__=='__main__':
    try:main()
    except BaseException as e:event('failed',error=repr(e));raise
