"""Export the existing 30 Hz ART choices without touching the running experiment."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import time

import pyarrow as pa
import pyarrow.parquet as pq


def atomic(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,separators=(',',':')));tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True,type=Path);p.add_argument('--site',required=True,type=Path);args=p.parse_args()
    run=args.run.resolve();site=args.site.resolve();out=run/'dashboard_selection';out.mkdir(exist_ok=True)
    assets=site/'flow-selection';assets.mkdir(exist_ok=True)
    episodes=defaultdict(list);pending=[];dirty=set();row=0;shard=0;last=0
    with (run/'goggles/log.jsonl').open('rb') as f:
        while True:
            start=f.tell();raw=f.readline()
            if not raw or not raw.endswith(b'\n'):
                f.seek(start);raw=None
            else:
                row+=1
                if b'vision/estimator_choice' in raw:
                    e=json.loads(raw);v=e.get('payload',{}).get('vision/estimator_choice')
                    m=re.search(r'\.episode(\d+)\.',e.get('scope',''));t=e.get('extra.custom_step',{}).get('time')
                    if m and t is not None and v in (0,1):
                        ep=int(m[1])+1;episodes[ep].append([float(t),int(v)]);dirty.add(ep)
                        pending.append(dict(source_row=row,episode=ep,elapsed_s=float(t),choice=int(v)))
            now=time.monotonic()
            if now-last>=3:
                if pending:
                    pq.write_table(pa.Table.from_pylist(pending),out/f'choices_{shard:06d}.parquet',compression='zstd');pending=[];shard+=1
                for ep in dirty:
                    atomic(assets/f'episode-{ep}.json',dict(run_id=run.name,episode=ep,points=episodes[ep],updated_unix=time.time()))
                dirty.clear()
                summaries=[]
                for ep,points in sorted(episodes.items()):
                    choices=[p[1] for p in points]
                    summaries.append(dict(episode=ep,samples=len(points),a_fraction=choices.count(0)/len(points),switches=sum(a!=b for a,b in zip(choices,choices[1:])),last_time=points[-1][0]))
                atomic(site/'flow-tracking-selection.json',dict(run_id=run.name,updated_unix=time.time(),episodes=summaries,source_offset=f.tell(),source_bytes=(run/'goggles/log.jsonl').stat().st_size,source='Online vision/estimator_choice metric before temporal flow averaging; 0 = DIS A, 1 = DIS B.'))
                last=now
            if raw is None:time.sleep(.5)


if __name__=='__main__':main()
