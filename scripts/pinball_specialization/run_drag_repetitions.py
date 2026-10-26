#!/usr/bin/env python3
"""Queue existing Hydra experiments; never issue hardware commands here.

The manifest defines retained runs and queued fresh seeds. All physical work
and the 15-episode limit belong to the existing FlowGames entrypoint.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import pyarrow as pa
import pyarrow.parquet as pq
import psutil

ROOT = Path(__file__).resolve().parents[2]
PAPER_SCRIPTS = ROOT.parent / 'paper-art-of-piv/scripts'
SITE = ROOT / 'results/pinball_specialization/site'
OLD = ROOT / 'results/experiments/drag_control/pinball_dis_art_drag_increase_20261026_seed0'
BATCH = ROOT / 'results/pinball_specialization/drag/maximization_repetitions_20261026'
PYTHON = ROOT / '.venv/bin/python'
CASE = 'tunings'
STATUS_NAME = 'drag-repetitions.json'


def atomic_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def command(seed, run, case=None):
    return [str(PYTHON), '-m', 'experiments.drag_control.setup_v1.run',
            '+experiment=pinball_drag_max', f'art_case={case or CASE}',
            'agent.max_episodes=15', f'agent.dreamer_overrides.seed={seed}',
            f'hydra.run.dir={run}']


def retained_episodes(data):
    return [e for e in data.get('episodes', []) if e['complete'] and 0 <= e['episode'] < 15]


def publish(state):
    state['updated_unix'] = time.time()
    atomic_json(BATCH / 'manifest.json', state)
    atomic_json(SITE / STATUS_NAME, state)
    rows = []
    for run in state['repetitions']:
        for e in run.get('episodes', []):
            rows.append(dict(seed=run['seed'], run_id=run['run_id'], **e))
    if rows:
        tmp = BATCH / 'episodes.tmp.parquet'
        pq.write_table(pa.Table.from_pylist(rows), tmp)
        tmp.replace(BATCH / 'episodes.parquet')


def stop_services(services):
    for process in services:
        if process.poll() is None:
            process.terminate()
    for process in services:
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def snapshot_site(run_id):
    target = SITE / 'drag-history' / run_id
    target.mkdir(parents=True, exist_ok=True)
    for pattern in ('drag-*.json', 'drag-*.png', 'drag-training.html'):
        for source in SITE.glob(pattern):
            shutil.copy2(source, target / source.name)
    shutil.copy2(target / 'drag-training.html', target / 'index.html')
    return f'drag-history/{run_id}/index.html'


def start_services(run):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    definitions = [('watch_pinball_drag.py', [])] if CASE == 'no_flow' else [
        ('archive_pinball_media.py', []),
        ('watch_pinball_drag.py', []),
        ('preview_pinball_inputs.py', ['--reference', str(PAPER_SCRIPTS.parent / 'data/fluidic_pinball/training_illustrations/images.parquet')]),
    ]
    processes = []
    for script, extra in definitions:
        with (run / f'{Path(script).stem}.log').open('w') as log:
            processes.append(subprocess.Popen(
                ['nice', '-n', '10', str(PYTHON), str(PAPER_SCRIPTS / script),
                 '--run', str(run), '--site', str(SITE), *extra],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT))
    return processes


def configure_no_flow_dashboard(run):
    """Label absent vision explicitly and suppress stale image/archive panels."""
    page = SITE / 'drag-training.html'
    html = page.read_text()
    html = html.replace('</style>', '</style><style>#estimator-input,#media-archive,#previews{display:none!important}</style>'
        '<section><h2>No-flow feedback comparison</h2><p>The controller observes torque, motor RPMs, previous actions and the phase clock. '
        'Camera acquisition and flow estimation are disabled for this run.</p>'
        '<p><a href="drag-feedback-comparison.html">Compare with the completed flow-feedback runs</a></p></section>', 1)
    html = html.replace('updateArchive();setInterval(updateArchive,5000);', '')
    html = html.replace('updateInputs();setInterval(updateInputs,5000);', '')
    page.write_text(html)
    for name in ('drag-inputs.json', 'drag-media-archive.json'):
        atomic_json(SITE / name, dict(run_id=run.name, disabled=True,
                    reason='No-flow feedback experiment: vision process disabled.', frames=[]))


def await_drain(run, timeout=90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        live = read_json(SITE / 'drag-live.json')
        archive = read_json(SITE / 'drag-media-archive.json')
        size = (run / 'goggles/log.jsonl').stat().st_size
        archive_done = CASE == 'no_flow' or (archive.get('run_id') == run.name and archive.get('source_offset') == size)
        if (live.get('run_id') == run.name and live.get('updater', {}).get('log_bytes_read') == size and archive_done):
            return live
        time.sleep(2)
    raise RuntimeError('Observers did not drain final logs; queue stopped for inspection')


def launch(state, entry):
    for candidate in psutil.process_iter(['pid', 'cmdline']):
        if 'experiments.drag_control.setup_v1.run' in (candidate.info['cmdline'] or []):
            raise RuntimeError(f"An experiment is already running: PID {candidate.pid}")
    run = Path(entry['directory'])
    run.mkdir(parents=True, exist_ok=False)
    for name in ['local.yaml', 'can_benchmark.json']:
        shutil.copy2(OLD / name, run / name)
    if CASE != 'no_flow':
        selector = 'pinball_roi_art' if CASE == 'regions' else 'pinball_dis_art'
        shutil.copy2(ROOT / f'src/experiments/drag_control/shared/configs/flow_estimators/{selector}.yaml', run / 'selector.yaml')
    (run / 'source_commit.txt').write_bytes(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT))
    (run / 'source.patch').write_bytes(subprocess.check_output(['git', 'diff'], cwd=ROOT))
    protocol = read_json(OLD / 'protocol.json')
    protocol.update(planned_complete_episodes_total=15, repetition=entry['seed'] + 1,
                    started_unix=time.time(), training_initialization=f"Fresh DreamerV3 seed {entry['seed']}; art_case={CASE}",
                    feedback_case=CASE, flow_feedback=CASE != 'no_flow',
                    budget='15 episodes x 1800 control steps = 27000 steps; 15 nominal interaction minutes at 30Hz',
                    cohort=str(BATCH), excluded_time='startup, settling, and baseline collection')
    atomic_json(run / 'protocol.json', protocol)
    env = dict(os.environ, FLOWGAMES_SIM='false', FLOWGAMES_USE_WANDB='false', WANDB_MODE='disabled',
               FLOWGAMES_LOCAL_CONFIG=str(run / 'local.yaml'), GOGGLES_SOCKET=f"/tmp/pinball_{CASE}_rep{entry['seed']}.sock",
               CUDA_VISIBLE_DEVICES='0,2', XLA_PYTHON_CLIENT_PREALLOCATE='false', PYTHONUNBUFFERED='1',
               PYTHONPATH=str(ROOT / 'results/pinball_specialization/art_training/flowgym-pr70/src'))
    cmd = command(entry['seed'], run)
    atomic_json(run / 'launch.json', dict(argv=cmd, environment={k: v for k, v in env.items() if k.startswith(('FLOWGAMES_', 'GOGGLES_', 'CUDA_', 'XLA_'))}))
    services = []
    with (run / 'run.log').open('w') as log:
        process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    entry.update(state='running', pid=process.pid, started_unix=time.time())
    publish(state)
    print(f"Started repetition {entry['seed'] + 1}: PID {process.pid}, {run}", flush=True)
    try:
        deadline = time.monotonic() + 180
        while not (run / 'goggles/log.jsonl').exists():
            if process.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError('Experiment failed to initialize local logging')
            time.sleep(.25)
        services = start_services(run)
        dashboard_configured = False
        while process.poll() is None:
            if any(p.poll() is not None for p in services):
                raise RuntimeError('An observer exited; stopping to protect recording integrity')
            if time.time() - entry['started_unix'] > 3 * 3600:
                raise RuntimeError('Three-hour run watchdog exceeded')
            data = read_json(SITE / 'drag-live.json')
            if data.get('run_id') == run.name:
                if CASE == 'no_flow' and not dashboard_configured:
                    configure_no_flow_dashboard(run)
                    dashboard_configured = True
                entry['episodes'] = retained_episodes(data)
                entry['completed_episodes'] = len(entry['episodes'])
                entry['phase'] = data.get('phase')
                publish(state)
            time.sleep(5)
        if process.returncode != 0:
            raise RuntimeError(f'Experiment exit code {process.returncode}')
        data = await_drain(run)
        episodes = retained_episodes(data)
        if len(episodes) != 15 or len(data['episodes']) != 15:
            raise RuntimeError(f"Expected exactly 15 complete episodes; observed {len(episodes)} complete / {len(data['episodes'])} total")
        entry.update(state='complete', episodes=episodes, completed_episodes=15, finished_unix=time.time())
        atomic_json(run / 'checkpoint_status.json', dict(complete=True, status='complete', completed_control_episodes=15,
                    planned_control_episodes=15, stopped_unix=time.time()))
        stop_services(services)
        entry['history_url'] = snapshot_site(run.name)
        publish(state)
    except BaseException as exc:
        entry.update(state='interrupted', error=str(exc), finished_unix=time.time())
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=180)
            except subprocess.TimeoutExpired:
                entry['error'] += '; native teardown still running; no further run will be launched'
        if services:
            try:
                await_drain(run, timeout=30)
            except Exception:
                pass
            stop_services(services)
        publish(state)
        raise


def main():
    global CASE, BATCH, STATUS_NAME
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--case', choices=['tunings', 'regions', 'no_flow'], default='tunings')
    parser.add_argument('--batch', type=Path, default=BATCH)
    args = parser.parse_args()
    CASE, BATCH = args.case, args.batch.resolve()
    STATUS_NAME = {'tunings': 'drag-repetitions.json', 'regions': 'drag-roi-repetitions.json',
                   'no_flow': 'drag-no-flow-repetitions.json'}[CASE]
    state = read_json(BATCH / 'manifest.json')
    if [r['seed'] for r in state['repetitions']] != [0, 1, 2]:
        raise ValueError('Expected exactly three repetitions, seeds 0, 1, 2')
    if state.get('feedback_case', 'tunings') != CASE:
        raise ValueError('Manifest and requested feedback case disagree')
    pending = [entry for entry in state['repetitions'] if entry['state'] == 'queued']
    for entry in state['repetitions']:
        if entry not in pending and (entry['state'] not in ('complete', 'complete_prefix') or len(entry['episodes']) != 15):
            raise ValueError('Only complete retained runs or queued fresh seeds are accepted')
    if args.dry_run:
        for entry in pending:
            print(json.dumps(command(entry['seed'], Path(entry['directory']))))
        return
    if state.get('supervisor_started_unix'):
        raise RuntimeError('Batch was already started; inspect before any explicit restart')
    if state.get('after_batch'):
        previous = read_json(Path(state['after_batch']) / 'manifest.json')
        if previous.get('state') != 'complete':
            raise RuntimeError('The preceding batch has not completed')
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    state.update(state='running', supervisor_pid=os.getpid(), supervisor_started_unix=time.time())
    publish(state)
    try:
        for entry in pending:
            launch(state, entry)
        state['state'] = 'complete'
    except BaseException:
        state['state'] = 'interrupted'
        raise
    finally:
        publish(state)


if __name__ == '__main__':
    main()
