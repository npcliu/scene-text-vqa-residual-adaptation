"""Explicitly authorized V15 phase accounting; historical budgets stay closed."""
import fcntl
import hashlib
import json
from pathlib import Path

from maa.research_runtime import ResearchRun, ROOT, atomic_json, digest_file, now


NAME='v15_local_anchor_controls_s42'
PLAN='MAA_局部锚定对照与机制验证_执行方案_v15.md'


class PhaseRun(ResearchRun):
    def __init__(self):
        super().__init__()
        self.phase_reports=self.reports/NAME;self.phase_storage=self.run/NAME
        self.phase_reports.mkdir(exist_ok=True);self.phase_storage.mkdir(exist_ok=True)
        path=self.phase_reports/'authorization_and_budget.json'
        if not path.exists():
            old=self.run/'generation_budget.json'
            atomic_json(path,{'utc':now(),'user_authorization':'按你的建议进行下一步吧，我要发SCI！',
                'plan_sha256':digest_file(ROOT/PLAN),'new_phase_limit':2600,
                'historical_budget_sha256':digest_file(old),
                'historical_budget':json.loads(old.read_text()),
                'historical_ledger_preserved':True,'paid_API_calls':0})
        approval=json.loads(path.read_text())
        assert approval['plan_sha256']==digest_file(ROOT/PLAN)
        assert digest_file(self.run/'generation_budget.json')==approval['historical_budget_sha256']

    def reserve_generation(self,metadata):
        with (self.phase_storage/'generation.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            path=self.phase_storage/'generation_budget.json'
            budget=json.loads(path.read_text()) if path.exists() else {'attempted_calls':0,'limit':2600}
            assert budget['limit']==2600
            if budget['attempted_calls']>=2600:raise RuntimeError('V15 phase budget reached')
            budget['attempted_calls']+=1;budget['last_attempt_utc']=now()
            atomic_json(path,budget)
            with (self.phase_storage/'generation_attempts.jsonl').open('a') as stream:
                stream.write(json.dumps({'attempt':budget['attempted_calls'],'utc':now(),**metadata})+'\n')
            return budget['attempted_calls']


def freeze(run,label,fields,sources):
    directory=run.phase_reports;path=directory/(label+'_protocol.json')
    record={'study_id':NAME,'utc':now(),**fields,'plan_sha256':digest_file(ROOT/PLAN),
            'sources':{p:digest_file(ROOT/p) for p in sources}}
    if path.exists():
        previous=json.loads(path.read_text())
        assert {k:v for k,v in previous.items() if k!='utc'}=={k:v for k,v in record.items() if k!='utc'},'Frozen V15 protocol changed'
        record=previous
    else:
        atomic_json(path,record)
        for p in sources:
            target=directory/'source_snapshot'/label/p;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes((ROOT/p).read_bytes())
    return record,hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()
