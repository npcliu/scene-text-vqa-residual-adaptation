"""Prospectively bounded research phase; preserve both previous ledgers."""
import fcntl
import hashlib
import json
from pathlib import Path

from maa.research_runtime import ResearchRun,ROOT,atomic_json,digest_file,now

NAME='v16_task_supervision_confirmation'
PLAN='MAA_任务监督局部适配_重复与独立确认_v16.md'


class PhaseRun(ResearchRun):
    def __init__(self):
        super().__init__();self.phase_reports=self.reports/NAME;self.phase_storage=self.run/NAME
        self.phase_reports.mkdir(exist_ok=True);self.phase_storage.mkdir(exist_ok=True)
        ledgers=[self.run/'generation_budget.json',self.run/'v15_local_anchor_controls_s42/generation_budget.json']
        path=self.phase_reports/'authorization_and_budget.json'
        if not path.exists():
            atomic_json(path,{'utc':now(),'user_authorization':'先把主要思路和实验整好，先不用考虑挑期刊；围绕已有超过作者的结果继续完善',
                'plan_sha256':digest_file(ROOT/PLAN),'new_phase_limit':12000,'paid_API_calls':0,
                'historical_ledgers':{str(p):{'sha256':digest_file(p),'value':json.loads(p.read_text())} for p in ledgers}})
        approval=json.loads(path.read_text());assert approval['plan_sha256']==digest_file(ROOT/PLAN)
        assert all(digest_file(Path(p))==v['sha256'] for p,v in approval['historical_ledgers'].items())

    def reserve_generation(self,metadata):
        with (self.phase_storage/'generation.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);path=self.phase_storage/'generation_budget.json'
            b=json.loads(path.read_text()) if path.exists() else {'attempted_calls':0,'limit':12000}
            assert b['limit']==12000
            if b['attempted_calls']>=12000:raise RuntimeError('V16 generation allowance reached')
            b['attempted_calls']+=1;b['last_attempt_utc']=now();atomic_json(path,b)
            with (self.phase_storage/'generation_attempts.jsonl').open('a') as stream:
                stream.write(json.dumps({'attempt':b['attempted_calls'],'utc':now(),**metadata})+'\n')
            return b['attempted_calls']


def freeze(run,label,fields,sources):
    path=run.phase_reports/(label+'_protocol.json')
    value={'utc':now(),'study_id':NAME,'plan_sha256':digest_file(ROOT/PLAN),**fields,
           'sources':{p:digest_file(ROOT/p) for p in sources}}
    if path.exists():
        old=json.loads(path.read_text())
        assert {k:v for k,v in old.items() if k!='utc'}=={k:v for k,v in value.items() if k!='utc'},'Frozen V16 protocol changed'
        value=old
    else:
        atomic_json(path,value)
        for p in sources:
            target=run.phase_reports/'source_snapshot'/label/p;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/p).read_bytes())
    return value,hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
