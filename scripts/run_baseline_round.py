#!/usr/bin/env python3
"""Finite unattended baseline sweep with isolated failures and durable status."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = 'checkpoints/defense/reference_vctk_v0p2_seed42_20260918_best.pt'


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def plan():
    jobs = [{'name': f'attack{a:g}_rec{r:g}'.replace('.', 'p'), 'attack': a, 'rec': r, 'margin': 0.0}
            for a in [2.5, 1.0, 5.0, 10.0] for r in [1.0, 0.5, 2.0]]
    jobs.append({'name': 'side_identity_margin', 'attack': 2.5, 'rec': 1.0, 'margin': 1.0})
    return jobs


def guard_data():
    def speakers(name):
        with (ROOT / 'data/splits/vctk' / name).open() as stream:
            return {r['speaker_id'] for r in csv.DictReader(stream)}
    from build_aggregation_session_pool import VAL_SPEAKERS, TEST_SPEAKERS
    train, val, test = [speakers(f'{s}.csv') for s in ('train', 'val', 'test')]
    if train & (set(VAL_SPEAKERS) | set(TEST_SPEAKERS)) or val & set(TEST_SPEAKERS):
        raise ValueError('Training/validation overlaps held-out evaluation speakers')
    if train & val or train & test or val & test:
        raise ValueError('Preparation splits overlap')
    return {'train': sorted(train), 'validation': sorted(val), 'test': sorted(test)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--round', default='baseline_20261202_r1')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    jobs = plan()
    if args.plan_only:
        print(json.dumps(jobs, indent=2))
        return
    import fcntl
    lock = (ROOT / 'artifacts/logs/baseline_round.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.chdir(ROOT)
    out = ROOT / 'artifacts/experiments' / args.round
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / 'state.json'
    env = {**os.environ, 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
           'OPENBLAS_NUM_THREADS': '4', 'PYTHONUNBUFFERED': '1'}
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        'round': args.round, 'status': 'starting', 'jobs': {}, 'started': time.time()}

    def command(label, argv, timeout=7200):
        remaining = 24 * 3600 - (time.time() - state['started'])
        if remaining <= 0:
            raise TimeoutError('24-hour runtime budget exhausted')
        timeout = min(timeout, remaining)
        state.update(active=label, updated=time.time())
        save(state_path, state)
        print(f'RUN {label}', flush=True)
        with (out / f'{label}.log').open('a') as log:
            log.write(json.dumps(argv) + '\n')
            log.flush()
            process = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            try:
                code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                code = 124
        if code:
            raise RuntimeError(f'{label} exited {code}; see {label}.log')

    def bundle():
        destination = ROOT / 'artifacts/bundles' / f'{args.round}.tar.gz'
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(str(destination) + '.tmp', 'w:gz') as archive:
            archive.add(out, arcname=str(out.relative_to(ROOT)))
            for directory, pattern in [('checkpoints/defense', f'{args.round}_*.pt'),
                                       ('artifacts/tables', f'train_{args.round}_*')]:
                for path in (ROOT / directory).glob(pattern):
                    archive.add(path, arcname=str(path.relative_to(ROOT)))
        Path(str(destination) + '.tmp').replace(destination)
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        destination.with_suffix('.sha256').write_text(digest + '  ' + destination.name + '\n')

    try:
        status = ROOT / 'artifacts/logs/baseline_round_prepare.status'
        while not status.exists():
            state['status'] = 'waiting_for_data'
            save(state_path, state)
            if time.time() - state['started'] > 7200:
                raise TimeoutError('Preparation exceeded 2 hours')
            time.sleep(20)
        if status.read_text().strip() != '0':
            raise RuntimeError('Data preparation failed')
        save(out / 'data_guard.json', guard_data())
        import yaml
        config = yaml.safe_load((ROOT / 'configs/train_realistic_sweep.yaml').read_text())
        config['model']['alpha'] = 0.24
        config['train']['max_steps'] = 600
        save(out / 'config.json', config)
        frozen = {'jobs': jobs, 'steps': 600, 'alpha': 0.24, 'test_evaluation': False,
                  'runtime_cap_hours': 24, 'checkpoint': REFERENCE,
                  'sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in
                     [REFERENCE, 'scripts/run_train.py', 'scripts/run_baseline_round.py',
                      'scripts/eval_baseline_candidates.py', 'scripts/baseline_round_diagnostic.py',
                      'data/splits/vctk/train.csv', 'data/splits/vctk/val.csv',
                      'data/splits/vctk/session_pool_v3_train.csv', 'data/splits/vctk/session_pool_v3_val.csv']}}
        if (out / 'plan.json').exists() and json.loads((out / 'plan.json').read_text()) != frozen:
            raise ValueError('Plan or sources changed; use a new round name')
        save(out / 'plan.json', frozen)
        for relative in frozen['sha256']:
            snapshot = out / 'inputs' / relative
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, snapshot)
        if not (out / 'gradient.json').exists():
            command('gradient_check', [sys.executable, 'scripts/baseline_round_diagnostic.py', '--output', str(out / 'gradient.json')])
        state['status'] = 'training'
        for job in jobs:
            if state['jobs'].get(job['name'], {}).get('status') == 'complete':
                continue
            if time.time() - state['started'] > 24 * 3600:
                raise TimeoutError('Round exceeded 24-hour cap')
            record = {'status': 'running', 'started': time.time()}
            state['jobs'][job['name']] = record
            try:
                for attempt in [1, 2]:
                    run = f'{args.round}_{job["name"]}_try{attempt}'
                    checkpoint = ROOT / 'checkpoints/defense' / f'{run}_best.pt'
                    argv = [sys.executable, 'scripts/run_train.py', '--config', str(out / 'config.json'),
                        '--run_name', run, '--init_checkpoint', REFERENCE, '--max_steps', '600',
                        '--alpha', '0.24', '--w_kagg', str(job['attack']), '--w_rec', str(job['rec']),
                        '--identity_margin_weight', str(job['margin']), '--train_objective', 'selfconsistency_hard16_margin',
                        '--session_pool_train_csv', 'data/splits/vctk/session_pool_v3_train.csv',
                        '--val_session_pool_csv', 'data/splits/vctk/session_pool_v3_val.csv',
                        '--att_selection_source', 'tele_defended', '--val_proxy_selection_source', 'tele_defended',
                        '--best_metric', 'val_k16_proxy', '--att_candidate_windows', '48', '--att_tau', '0.85',
                        '--att_margin_mode', 'hinge']
                    try:
                        if not checkpoint.exists():
                            command(run, argv)
                        command(run + '_verify', [sys.executable, 'scripts/check_training_run.py', '--run_name', run, '--steps', '600'])
                        record.update(status='complete', checkpoint=str(checkpoint), run=run)
                        break
                    except Exception as exc:
                        record[f'attempt{attempt}_error'] = str(exc)
                        if attempt == 2:
                            raise
            except Exception as exc:
                record.update(status='failed', error=str(exc))
            record['finished'] = time.time()
            save(state_path, state)
            bundle()
        state['status'] = 'validation_evaluation'
        save(state_path, state)
        command('validation_candidates', [sys.executable, 'scripts/eval_baseline_candidates.py', '--round_dir', str(out)], timeout=14400)
        state['status'] = 'complete' if all(x['status'] == 'complete' for x in state['jobs'].values()) else 'complete_with_failures'
        state.update(active=None, finished=time.time())
        save(state_path, state)
        bundle()
    except Exception as exc:
        state.update(status='blocked', error=str(exc), updated=time.time())
        save(state_path, state)
        bundle()
        raise
    print(state['status'], flush=True)


if __name__ == '__main__':
    main()
