"""Incremental local-log monitor and Parquet export; no hardware/GPU access."""
import argparse
from collections import defaultdict, deque
import json
from pathlib import Path
import re
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from experiments.drag_control.setup_v1.flow_tracking import FlowTrackingTask

TIMINGS = {
    'timing/agent0_cycle_time_s': 'Controller cycle',
    'timing/filter_bank/dt_pub_agent.previous_action_s': 'Control pacing interval',
    'timing/vision/dt_pub_flow_s': 'Flow publication interval',
    'timing/motors/dt_pub_feedback_s': 'Motor feedback interval',
    'timing/vision/flow_compute_time_s': 'ART call (asynchronous)',
    'timing/vision/flow_to_CPU_time_s': 'ART transfer / synchronization',
    'timing/vision/reference_flow_compute_and_transfer_s': 'ART reward field transfer',
    'timing/vision/reference_flow_publish_and_log_s': 'Reward field publication / logging',
    'timing/vision/images_to_GPU_time_s': 'Image upload',
    'timing/agent0_get_obs_s': 'Environment observation request',
}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--site',type=Path,required=True)
    args=parser.parse_args()
    run=args.run.resolve();site=args.site.resolve();source=run/'goggles/log.jsonl'
    config=yaml.safe_load((run/'.hydra/config.yaml').read_text())
    task=FlowTrackingTask.from_config(config['flow_tracking'])
    output=run/'tracking_parquet';output.mkdir(exist_ok=True)
    offset=0;pending=b'';line_number=0;shard=0;buffer=[];frames=deque(maxlen=1800)
    timings=defaultdict(lambda:deque(maxlen=600));episodes=defaultdict(lambda:dict(samples=0,abs_error=0.,reward=0.,negative_count=0,negative_error=0.,positive_count=0,positive_error=0.))
    latest={};latest_field=None;current={};phase='startup';started=time.time();last_publish=0.;last_frame_unix=None
    metric_rows=[];metric_shard=0;errors=[];last_metrics={};source_inode=None

    def flush():
        nonlocal buffer,shard,metric_rows,metric_shard
        if buffer:
            pq.write_table(pa.Table.from_pylist(buffer),output/f'fields_{shard:06d}.parquet',compression='zstd');buffer=[];shard+=1
        if metric_rows:
            pq.write_table(pa.Table.from_pylist(metric_rows),output/f'metrics_{metric_shard:06d}.parquet',compression='zstd');metric_rows=[];metric_shard+=1

    while True:
        if source.exists():
            stat=source.stat()
            if source_inode is not None and (stat.st_ino!=source_inode or stat.st_size<offset):
                raise RuntimeError('Local log was replaced or truncated')
            source_inode=stat.st_ino
            with source.open('rb') as handle:
                handle.seek(offset);chunk=handle.read(8*1024*1024);offset=handle.tell()
            lines=(pending+chunk).split(b'\n');pending=lines.pop()
            for raw in lines:
                line_number+=1
                if not raw:continue
                event=json.loads(raw);scope=event.get('scope','');kind=event.get('kind');payload=event.get('payload')
                match=re.search(r'\.episode(\d+)\.',scope);episode=int(match[1]) if match else None
                if kind=='log' and scope.endswith('.environment'):
                    message=str(payload)
                    if re.search(r'EPISODE \d+ START',message):phase='control'
                    elif re.search(r'EPISODE \d+ PREP',message):phase='reset wait'
                    elif 'SHUTDOWN' in message:phase='shutdown'
                if kind=='log' and event.get('level',0)>=40:
                    errors.append(str(payload)[-500:]);errors=errors[-8:]
                if kind=='vector_field' and 'vision/reference_flow/episode' in event.get('extra.name',''):
                    current[episode]=dict(episode=episode,source_row=line_number,relative_path=payload)
                if kind!='metric' or not isinstance(payload,dict):continue
                elapsed=event.get('extra.custom_step',{}).get('time')
                for key,value in payload.items():
                    if not isinstance(value,(int,float)):continue
                    if key in TIMINGS and episode is not None:
                        timings[key].append(float(value)*1000)
                    if episode is not None and (key.startswith('vision/reference/') or key in TIMINGS or key.startswith(('agent0/','measurements/motors.','measurements/torque.'))):
                        metric_rows.append(dict(source_row=line_number,episode=episode,scope=scope,elapsed_s=elapsed,name=key,value=float(value)))
                    if key.startswith('agent0/'):
                        last_metrics[key]=float(value)
                    if key.startswith('vision/reference/') and episode in current:
                        name=key.removeprefix('vision/reference/');current[episode][name]=float(value)
                        if name=='reward':
                            record=current.pop(episode)
                            required={'elapsed_s','pair_sequence','target','measured','error','normalized_error','reward'}
                            if not required.issubset(record):
                                errors.append('Incomplete reference diagnostics');continue
                            path=(run/'goggles'/record['relative_path']).resolve()
                            if not path.is_relative_to(run/'goggles'):raise ValueError('Escaping media path')
                            field=np.asarray(np.load(path,allow_pickle=False)).squeeze()
                            if field.shape!=(16,16,2) or not np.isfinite(field).all():raise ValueError('Invalid reference field')
                            measured=float(field[...,0].mean())
                            if abs(measured-record['measured'])>1e-5:raise ValueError('Raw field differs from logged property')
                            target_field=task.target_field(record['elapsed_s'])
                            epe=float(np.linalg.norm(field-target_field,axis=-1).mean())
                            if abs(epe-record['error'])>1e-5:raise ValueError('Raw field differs from logged EPE')
                            record.update(u=field[...,0].ravel().tolist(),v=field[...,1].ravel().tolist())
                            latest_field=dict(episode=episode,elapsed_s=record['elapsed_s'],
                                u=record['u'],v=record['v'],
                                target_u=target_field[...,0].ravel().tolist(),
                                target_v=target_field[...,1].ravel().tolist())
                            buffer.append(record)
                            small={k:v for k,v in record.items() if k not in ('u','v')};frames.append(small);latest=small;last_frame_unix=time.time()
                            stats=episodes[episode];stats['samples']+=1;stats['abs_error']+=abs(record['error']);stats['reward']+=record['reward']
                            sign='negative' if record['target']<0 else 'positive';stats[sign+'_count']+=1;stats[sign+'_error']+=abs(record['error'])
            if len(buffer)>=64 or len(metric_rows)>=20000:flush()
        now=time.time()
        if now-last_publish>=3:
            flush()
            summaries=[]
            for ep,s in sorted(episodes.items()):
                summaries.append(dict(episode=ep+1,samples=s['samples'],mean_absolute_error=s['abs_error']/s['samples'],mean_reward=s['reward']/s['samples'],
                    negative_mae=s['negative_error']/s['negative_count'] if s['negative_count'] else None,
                    positive_mae=s['positive_error']/s['positive_count'] if s['positive_count'] else None))
            timing=[dict(name=TIMINGS[k],samples=len(v),median_ms=float(np.median(v)),p95_ms=float(np.percentile(v,95))) for k,v in timings.items() if v]
            points=list(frames);points=points[::max(1,len(points)//450)]
            status=dict(run_id=run.name,updated_unix=now,phase=phase,latest=latest,last_frame_unix=last_frame_unix,episodes=summaries,timings=timing,frames=points,
                source_offset=offset,source_bytes=source.stat().st_size if source.exists() else 0,errors=errors[-8:],policy_metrics=last_metrics,
                latest_field=latest_field,protocol=config['flow_tracking'],
                upper_episode_limit=200,started_unix=started,parquet=str(output),fields_saved=sum(v['samples'] for v in episodes.values()))
            tmp=site/'flow-tracking-live.tmp';tmp.write_text(json.dumps(status,separators=(',',':'),allow_nan=False));tmp.replace(site/'flow-tracking-live.json')
            (run/'tracking_status.json').write_text(json.dumps(status,indent=2)+'\n')
            last_publish=now
        # Catch up without sleeping when the log has grown beyond this chunk.
        if not source.exists() or offset>=source.stat().st_size:time.sleep(.5)


if __name__=='__main__':main()
