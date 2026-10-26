"""Validate PR-70 manifests and their independently recorded source clips."""
from __future__ import annotations
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np
from art_collection import SESSION, plan, atomic_json


def main():
    records=plan()
    summary=dict(session=str(SESSION),recordings=len(records),cases={},
                 protocol='https://github.com/fbanelli/flowgym/pull/70',
                 propellers_rpm={'8':-200,'20':200},camera_frames_per_recording=3600,
                 capture_seconds=60,settle_seconds=30,
                 preserved_frames='sensor_raw and camera-corrected uint8 PNGs; pairs.csv references corrected frames',
                 geometry='camera-corrected 896x1028 -> offline crop/cap/stretch 720x768; no blur',
                 pair_interval_us=2500)
    for case,classes in (('dis',2),('roi',3)):
        with (SESSION/case/'pairs.csv').open() as f:rows=list(csv.DictReader(f))
        assert set(rows[0])=={'frame1','frame2','label','split'}
        counts=Counter((r['split'],int(r['label'])) for r in rows)
        per_record=defaultdict(list)
        all_frame_paths=set()
        for row in rows:
            assert 0<=int(row['label'])<classes and row['split'] in ('train','val')
            a,b=(Path(row[k]) for k in ('frame1','frame2'))
            assert a.parent==b.parent
            per_record[a.parts[1]].append(row)
            for frame in (a,b):
                assert frame not in all_frame_paths, 'Frame reused across pairs/splits'
                all_frame_paths.add(frame)
                assert (SESSION/case/frame).is_file()
        recording_summaries=[]
        for record in [r for r in records if r['case']==case]:
            folder=SESSION/case/'recordings'/record['record_id']
            metadata=json.loads((folder/'recording.json').read_text())
            assigned=per_record.pop(record['record_id'])
            assert len(assigned)==metadata['pair_count']
            assert {r['split'] for r in assigned}=={record['split']}
            assert {int(r['label']) for r in assigned}=={record['label']}
            assert len(list((folder/'sensor_raw').glob('*.png')))==3600
            assert len(list((folder/'frames').glob('*.png')))==3600
            for index in (0,1,900,1800,2700,3599):
                for sub,key in (('sensor_raw','raw_pixels_sha256'),('frames','corrected_pixels_sha256')):
                    frame=cv2.imread(str(folder/sub/f'frame{index:06d}.png'),cv2.IMREAD_UNCHANGED)
                    assert frame.shape==(896,1028) and frame.dtype==np.uint8
                    assert hashlib.sha256(frame.tobytes()).hexdigest()==metadata['frames'][index][key]
            recording_summaries.append(dict(recording=record['record_id'],split=record['split'],label=record['label'],
                                           pair_count=metadata['pair_count'],duration_seconds=metadata['duration_seconds'],
                                           particle_supported_fraction=metadata['particle_supported_fraction'],
                                           first_host_unix=metadata['first_host_unix'],last_host_unix=metadata['last_host_unix'],
                                           short_start_block_parity=metadata['phase_checks'][0]['short_start_block_parity']))
        assert not per_record
        for label in range(classes):
            assert len([r for r in recording_summaries if r['label']==label and r['split']=='train'])==3
            assert len([r for r in recording_summaries if r['label']==label and r['split']=='val'])==1
        summary['cases'][case]=dict(train_pairs=sum(counts['train',i] for i in range(classes)),
                                    validation_pairs=sum(counts['val',i] for i in range(classes)),
                                    per_class={str(i):dict(train=counts['train',i],val=counts['val',i]) for i in range(classes)},
                                    recordings=recording_summaries,
                                    manifest_sha256=hashlib.sha256((SESSION/case/'pairs.csv').read_bytes()).hexdigest())
    ordered=summary['cases']['dis']['recordings'][:6]+summary['cases']['roi']['recordings'][:9]+summary['cases']['dis']['recordings'][6:]+summary['cases']['roi']['recordings'][9:]
    assert len(ordered)==20
    assert all(a['last_host_unix']<b['first_host_unix'] for a,b in zip(ordered,ordered[1:])), 'Recording order mismatch'
    summary['approved_order_verified']=True
    atomic_json(SESSION/'collection_audit.json',summary)
    print(json.dumps({case:{k:v for k,v in data.items() if k!='recordings'} for case,data in summary['cases'].items()},indent=2))


if __name__=='__main__':main()
