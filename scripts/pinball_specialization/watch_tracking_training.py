"""Build training curves from completed Parquet shards and native Dreamer logs.

Read-only with respect to the run, hardware, recorder, and policy. Output is
written to a separate dashboard directory and static-site JSON.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from experiments.drag_control.setup_v1.flow_tracking import FlowTrackingTask

OBSERVATION_KEYS = [
    'agent0/reward', 'agent0/vision.flow_reference_0',
    *[f'agent0/motors.speed_{i}' for i in range(5)],
    *[f'agent0/agent.previous_action_{i}' for i in range(3)],
]
COMMAND_KEYS = [f'agent0/motors.commanded_speed_{i}' for i in range(3)]
LEARNER_KEYS = [
    'train/loss/rew', 'train/loss/value', 'train/loss/policy',
    'train/loss/vision_flow', 'train/loss/dyn', 'train/loss/rep',
    'train/loss/vision_flow_reference',
    'fps/env', 'fps/policy', 'fps/train', 'replay/replay_ratio',
    'train/loss', 'train/n_updates', 'rollout/exploration_rate',
    'time/reset_training_seconds',
]


class JsonTail:
    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.pending = b''

    def read(self):
        if not self.path.exists():
            return []
        with self.path.open('rb') as handle:
            handle.seek(self.offset)
            data = handle.read(4 * 1024 * 1024)
            self.offset = handle.tell()
        lines = (self.pending + data).split(b'\n')
        self.pending = lines.pop()
        return [json.loads(line) for line in lines if line]


def summarize(observations, native_scores, steps, error_scale, task=None):
    """Match rewards and targets on their exact observation timestamp."""
    groups = defaultdict(list)
    for (episode, elapsed), values in observations.items():
        if 'agent0/reward' in values and (task is not None or 'agent0/vision.flow_reference_0' in values):
            groups[episode].append((elapsed, values))
    output = []
    for episode, samples in sorted(groups.items()):
        samples.sort(key=lambda item: item[0])
        rewards = np.array([s['agent0/reward'] for _, s in samples])
        targets = np.array([task.target(t) if task is not None else s['agent0/vision.flow_reference_0'] for t, s in samples])
        errors = -error_scale * rewards
        count = len(samples)
        if count > steps:
            raise ValueError(f'Episode {episode}: {count} observations exceed {steps}')
        native = native_scores[episode] if episode < len(native_scores) else None
        complete = count == steps and native is not None
        left = targets < 0
        still = targets == 0
        command_means = []
        motor_means = []
        for prefix, width, target in [('agent0/agent.previous_action_', 3, command_means),
                                      ('agent0/motors.speed_', 5, motor_means)]:
            for i in range(width):
                values = [s[prefix + str(i)] for _, s in samples if prefix + str(i) in s]
                target.append(float(np.mean(values)) if values else None)
        span = samples[-1][0] - samples[0][0]
        output.append(dict(
            episode=episode + 1, state='complete' if complete else 'partial',
            observations=count, target_observations=steps,
            elapsed_first_s=samples[0][0], elapsed_last_s=samples[-1][0],
            control_hz=(count - 1) / span if span > 0 else None,
            mean_reward=float(rewards.mean()), logged_reward_sum=float(rewards.sum()),
            native_return=float(native['episode/score']) if native else None,
            native_logger_step=int(native['step']) if native else None,
            mean_epe=float(errors.mean()),
            uniform_epe=float(errors[left].mean()) if left.any() else None,
            split_epe=float(errors[still].mean()) if still.any() else None,
            uniform_samples=int(left.sum()), split_samples=int(still.sum()),
            mean_commands=command_means, mean_motor_rpm=motor_means,
        ))
    return output


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, allow_nan=False, separators=(',', ':')))
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--site', type=Path, required=True)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    run, site = args.run.resolve(), args.site.resolve()
    config = yaml.safe_load((run / '.hydra/config.yaml').read_text())
    steps = int(config['max_steps_per_episode'])
    cap = int(config['agent']['max_episodes'])
    algorithm = str(config['agent']['type'])
    task = (FlowTrackingTask.from_config(config['flow_tracking'])
            if config['flow_tracking'].get('observation_mode') == 'normalized_error_only' else None)
    scale = abs(float(config['flow_tracking']['targets'][1]) - float(config['flow_tracking']['targets'][0]))
    output = run / 'dashboard_training'
    output.mkdir(exist_ok=True)
    seen = set()
    observations = defaultdict(dict)
    commands = defaultdict(dict)
    dirty_command_episodes = set()
    (site / 'flow-commands').mkdir(exist_ok=True)
    (output / 'commands').mkdir(exist_ok=True)
    scores, learner = [], defaultdict(list)
    score_tail = JsonTail(run / 'logs/scores.jsonl')
    learner_tail = JsonTail(run / ('logs/progress.json' if algorithm == 'qrdqn' else 'logs/metrics.jsonl'))
    started = time.monotonic()
    cpu_start = time.process_time()
    while True:
        begin = time.monotonic()
        # Files are written by the recorder. Retry any incomplete final file;
        # never modify, truncate, or rewrite the recorder's shards.
        files = sorted((run / 'tracking_parquet').glob('metrics_*.parquet'))
        for path in files:
            if path.name in seen:
                continue
            try:
                table = pq.read_table(path, filters=[('name', 'in', OBSERVATION_KEYS + COMMAND_KEYS)])
            except (pa.ArrowInvalid, OSError):
                continue
            for row in table.to_pylist():
                key = (row['episode'], row['elapsed_s'])
                if row['name'] in COMMAND_KEYS:
                    commands[key][row['name']] = row['value']
                    dirty_command_episodes.add(row['episode'])
                else:
                    observations[key][row['name']] = row['value']
            seen.add(path.name)
        scores.extend(r for r in score_tail.read() if 'episode/score' in r)
        for record in learner_tail.read():
            for key in LEARNER_KEYS:
                value = record.get(key)
                if isinstance(value, (int, float)) and math.isfinite(value):
                    learner[key].append([int(record.get('step',record.get('time/total_timesteps',0))), float(value)])
        rows = summarize(observations, scores, steps, scale, task=task)
        for ep in sorted(dirty_command_episodes):
            points = [[t, *[float(config['cylinder_max_rpm']) * values[k] for k in COMMAND_KEYS]]
                      for (e,t),values in sorted(commands.items())
                      if e == ep and all(k in values for k in COMMAND_KEYS)]
            payload = dict(run_id=run.name, episode=ep+1, motor_ids=config['cylinders']['cylinder_ids'],
                           units='RPM', commands=points, updated_unix=time.time())
            atomic_json(site / f'flow-commands/episode-{ep+1}.json', payload)
            if points:
                pq.write_table(pa.Table.from_pylist([dict(elapsed_s=p[0],motor3_rpm=p[1],motor4_rpm=p[2],motor5_rpm=p[3]) for p in points]),
                               output / f'commands/episode-{ep+1}.parquet', compression='zstd')
        dirty_command_episodes.clear()
        if rows:
            temp = output / 'episodes.tmp'
            pq.write_table(pa.Table.from_pylist(rows), temp, compression='zstd')
            temp.replace(output / 'episodes.parquet')
        finished = [r for r in rows if r['state'] == 'complete']
        best = min(finished, key=lambda r: r['mean_epe']) if finished else None
        recent = finished[-5:]
        live_path = site / 'flow-tracking-live.json'
        live = json.loads(live_path.read_text()) if live_path.exists() else {}
        if live.get('run_id') != run.name:
            live = {}
        payload = dict(
            run_id=run.name, algorithm=algorithm, updated_unix=time.time(), episodes=rows,
            completed_episodes=len(finished), max_episodes=cap,
            current_phase=live.get('phase', 'unknown'),
            best_episode=best['episode'] if best else None,
            best_mean_epe=best['mean_epe'] if best else None,
            last5_mean_epe=float(np.mean([r['mean_epe'] for r in recent])) if recent else None,
            last5_count=len(recent), native_scores_received=len(scores),
            learner={k: v[::max(1, len(v) // 600)] + ([v[-1]] if len(v)>1 else []) for k, v in learner.items()},
            learner_latest={k: dict(step=v[-1][0], value=v[-1][1]) for k, v in learner.items() if v},
            scope='Episode EPE uses physical-unit rewards at controller observations. Phase labels use the logged target, or observation time for the error-only policy. Native returns include wrapper terminal bookkeeping.',
            updater=dict(shards_read=len(seen), work_ms=1000 * (time.monotonic() - begin),
                cpu_pct=100 * (time.process_time() - cpu_start) / max(time.monotonic() - started, .001)),
        )
        atomic_json(site / 'flow-tracking-training.json', payload)
        atomic_json(output / 'summary.json', payload)
        if args.once:
            print(json.dumps({k: payload[k] for k in ['run_id', 'completed_episodes', 'best_mean_epe', 'updater']}))
            return
        time.sleep(max(.25, 3 - (time.monotonic() - begin)))


if __name__ == '__main__':
    main()
