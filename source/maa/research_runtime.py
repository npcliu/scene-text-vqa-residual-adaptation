"""Atomic research provenance and live status, isolated from the completed run."""
from __future__ import annotations

import datetime as dt
import hashlib
import fcntl
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time

ROOT = Path('/home/MAA')
STORAGE = Path('/root/autodl-tmp/maa_answer_utility_repair')
LATEST = ROOT / 'reports/maa_token_repair/latest_run.json'


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest_file(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(16 * 1024**2), b''):
            result.update(block)
    return result.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def capture(command):
    return subprocess.check_output(command, cwd=ROOT, text=True).strip()


def deterministic(seed=42):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


class ResearchRun:
    def __init__(self, run_id=None):
        if run_id is None:
            run_id = json.loads(LATEST.read_text())['run_id']
        self.run_id = run_id
        self.reports = ROOT / 'reports/maa_token_repair' / run_id
        self.logs = ROOT / 'logs/maa_token_repair' / run_id
        self.run = STORAGE / 'runs' / run_id
        self.config_path = self.run / 'execution_config.json'
        self.config = json.loads(self.config_path.read_text())

    def resource_check(self, requested_bytes=0):
        free = shutil.disk_usage(STORAGE).free
        reserve = self.config['resource_limits']['minimum_remaining_free_GiB'] * 1024**3
        if free - requested_bytes < reserve:
            raise RuntimeError(f'Disk expansion required: free={free}, requested={requested_bytes}, reserve={reserve}')
        return free

    def event(self, stage, status='running', **details):
        timestamp = now()
        record = {'time_utc': timestamp,
                  'time_beijing': dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
                  'run_id': self.run_id, 'stage': stage, 'status': status,
                  'pid': os.getpid(), 'free_bytes': shutil.disk_usage(STORAGE).free,
                  **details}
        with (self.reports / 'stage_events.jsonl').open('a') as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        atomic_json(self.reports / 'live_status.json', record)
        if stage in [s['id'] for s in self.config['stages']]:
            self.config = json.loads(self.config_path.read_text())
            # Each stage runs sequentially. Never infer later stages have passed.
            for item in self.config['stages']:
                if item['id'] == stage:
                    item.update(status=status, last_update_utc=timestamp)
                    if 'exit_code' in details:
                        item['exit_code'] = details['exit_code']
            atomic_json(self.config_path, self.config)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        return record

    def reserve_generation(self, metadata):
        """Charge every actual attempted LLM call, including retries and smoke."""
        with (self.run / 'generation_budget.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.run / 'generation_budget.json'
            budget = json.loads(path.read_text()) if path.exists() else {'attempted_calls': 0, 'limit': 50000}
            if budget['attempted_calls'] >= budget['limit']:
                raise RuntimeError('Prototype generation budget exhausted; report current evidence')
            budget['attempted_calls'] += 1
            budget['last_attempt_utc'] = now()
            atomic_json(path, budget)
            with (self.run / 'generation_attempts.jsonl').open('a') as stream:
                stream.write(json.dumps({'attempt': budget['attempted_calls'], 'utc': now(), **metadata}) + '\n')
            return budget['attempted_calls']

    def require(self, stage):
        state = json.loads(self.config_path.read_text())
        item = next(s for s in state['stages'] if s['id'] == stage)
        if item['status'] != 'passed':
            raise RuntimeError(f'{stage} prerequisite has not passed: {item}')

    def source_snapshot(self, label):
        target = self.reports / 'environment_and_source' / label
        target.mkdir(parents=True, exist_ok=True)
        paths = []
        for folder in ('maa', 'llava', 'scripts', 'configs', 'tests'):
            paths.extend(p for p in (ROOT / folder).rglob('*')
                         if p.is_file() and p.suffix in ('.py', '.sh', '.json', '.toml')
                         and '__pycache__' not in p.parts)
        paths.append(ROOT / 'pyproject.toml')
        manifest = {}
        for path in sorted(set(paths)):
            relative = path.relative_to(ROOT)
            output = target / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, output)
            manifest[str(relative)] = digest_file(path)
        atomic_json(target / 'sha256.json', manifest)
        return digest_file(target / 'sha256.json')


def initialize():
    if LATEST.exists():
        raise RuntimeError('A research run already exists; inspect latest_run.json and resume explicitly.')
    run_id = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_prototype_s42'
    config = json.loads((ROOT / 'configs/maa_answer_utility_repair_execution_v1.json').read_text())
    config.update(status='executing', plan_only=False, user_approval_received=True,
                  approval_utc=now(), approval_text='按着这个方案开始一步步执行吧，记住我的最终目标是能发SCI论文',
                  run_id=run_id)
    config['workflow']['new_experiments_started'] = True
    config['paths'].update(reports=str(ROOT / 'reports/maa_token_repair' / run_id),
                           logs=str(ROOT / 'logs/maa_token_repair' / run_id),
                           create_at_execution_only=False)
    for folder in ('envs', 'data', 'feature_cache', 'utility_labels', 'tmp', 'runs/' + run_id):
        (STORAGE / folder).mkdir(parents=True, exist_ok=True)
    reports = Path(config['paths']['reports'])
    logs = Path(config['paths']['logs'])
    reports.mkdir(parents=True)
    logs.mkdir(parents=True)
    atomic_json(STORAGE / 'runs' / run_id / 'execution_config.json', config)
    atomic_json(LATEST, {'run_id': run_id, 'reports': str(reports), 'logs': str(logs),
                        'run': str(STORAGE / 'runs' / run_id)})
    snapshot = reports / 'plan_and_config_snapshot'
    snapshot.mkdir()
    for name in ('MAA_Token修复与收益控制_实施方案.md', 'MAA_SCI选题评估与可实现方案.md'):
        shutil.copy2(ROOT / name, snapshot / name)
    shutil.copy2(STORAGE / 'runs' / run_id / 'execution_config.json', snapshot / 'approved_execution_config.json')
    run = ResearchRun(run_id)
    provenance = {'base_commit': capture(['git', 'rev-parse', 'HEAD']),
                  'starting_branch': capture(['git', 'branch', '--show-current']),
                  'working_tree': capture(['git', 'status', '--porcelain']),
                  'approval': config['approval_text'], 'run_id': run_id, 'started_utc': now()}
    atomic_json(reports / 'R0_initial_provenance.json', provenance)
    (reports / 'environment_and_source').mkdir()
    (reports / 'environment_and_source' / 'initial_tracked_changes.diff').write_text(capture(['git', 'diff']))
    run.source_snapshot('initial')
    atomic_json(ROOT / 'configs/maa_answer_utility_repair_execution_v1.json', config)
    run.event('R0', substage='initializing_isolated_environment', exit_code=None)
    (reports / 'live_outputs.md').write_text('# Token 修复研究：真实输出\n\n尚未开始新问答推理。实际输出将在接口验收和 R3 后写入。\n')
    (ROOT / 'reports/maa_token_repair/README.md').write_text(
        '# Token 修复研究\n\n最新运行：`' + run_id + '`\n\n'
        + f'- [实时状态]({run_id}/live_status.json)\n'
        + f'- [阶段事件]({run_id}/stage_events.jsonl)\n'
        + f'- [真实输出]({run_id}/live_outputs.md)\n'
        + '\nR0–R9 是新的论文研究；旧 MAA P0–P8 的结果保留原目录。\n')
    return run
