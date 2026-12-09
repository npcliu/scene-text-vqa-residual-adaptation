#!/usr/bin/env python3
"""Read-only progress monitor for the already authorized benchmark queue."""
from datetime import datetime,timezone
import json
from pathlib import Path
import time

OUT=Path('/home/MAA/reports/independent_multibench_20261022')
while True:
    q=json.loads((OUT/'queue_status.json').read_text());method=q.get('method');state={}
    p=OUT/(str(method)+'_status.json')
    if p.exists():state=json.loads(p.read_text())
    done=[p.name.replace('_status.json','') for p in OUT.glob('*_status.json')
          if p.name not in ['queue_status.json','restoration_cache_status.json'] and json.loads(p.read_text()).get('stage')=='completed']
    print(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),'queue':q['stage'],'method':method,
        'progress':{k:state[k] for k in ['stage','completed','total','conditions','calls','error'] if k in state},
        'completed_methods':done}),flush=True)
    if q['stage'] in ['completed','failed']:break
    time.sleep(45)
