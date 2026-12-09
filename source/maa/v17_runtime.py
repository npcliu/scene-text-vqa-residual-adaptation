"""Separate, bounded supplement; completed phases remain immutable."""
import fcntl
import hashlib
import json
from pathlib import Path

from maa.research_runtime import ResearchRun, ROOT, atomic_json, digest_file, now

NAME = 'v17_paper_supplement'
PLAN = 'MAA_论文补充实验_v17.md'
ARMS = ['local_no_anchor', 'local_full_anchor']


class PhaseRun(ResearchRun):
    def __init__(self):
        super().__init__()
        self.phase_reports = self.reports / NAME
        self.phase_storage = self.run / NAME
        self.phase_reports.mkdir(exist_ok=True)
        self.phase_storage.mkdir(exist_ok=True)
        path = self.phase_reports / 'authorization_and_budget.json'
        if not path.exists():
            ledgers = [self.run / 'generation_budget.json'] + [self.run / a / 'generation_budget.json' for a in
                ['v15_local_anchor_controls_s42', 'v16_task_supervision_confirmation']]
            atomic_json(path, {'utc': now(), 'user_authorization': '那你好好补一补吧，我希望补完你给我说可以开始写论文了',
                'plan_sha256': digest_file(ROOT / PLAN), 'limit': 3400, 'paid_API_calls': 0,
                'historical_ledgers': {str(p): digest_file(p) for p in ledgers}})
        self.authorization = json.loads(path.read_text())
        assert self.authorization['plan_sha256'] == digest_file(ROOT / PLAN)
        self.verify_history()

    def verify_history(self):
        for path, sha in self.authorization['historical_ledgers'].items():
            assert digest_file(Path(path)) == sha, path

    def reserve_generation(self, metadata):
        with (self.phase_storage / 'generation.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.phase_storage / 'generation_budget.json'
            b = json.loads(path.read_text()) if path.exists() else {'attempted_calls': 0, 'limit': 3400}
            assert b['limit'] == 3400 and b['attempted_calls'] < b['limit']
            b['attempted_calls'] += 1
            b['last_attempt_utc'] = now()
            atomic_json(path, b)
            with (self.phase_storage / 'generation_attempts.jsonl').open('a') as stream:
                stream.write(json.dumps({**metadata, 'study_id': NAME, 'attempt': b['attempted_calls'], 'utc': now()}) + '\n')
            return b['attempted_calls']


def freeze(run, label, fields, sources):
    path = run.phase_reports / (label + '_protocol.json')
    value = {'utc': now(), 'study_id': NAME, 'plan_sha256': digest_file(ROOT / PLAN), **fields,
             'sources': {p: digest_file(ROOT / p) for p in sources}}
    if path.exists():
        previous = json.loads(path.read_text())
        assert {k: v for k, v in previous.items() if k != 'utc'} == {k: v for k, v in value.items() if k != 'utc'}, label
        value = previous
    else:
        atomic_json(path, value)
        for p in sources:
            target = run.phase_reports / 'source_snapshot' / label / p
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / p).read_bytes())
    return value, hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
