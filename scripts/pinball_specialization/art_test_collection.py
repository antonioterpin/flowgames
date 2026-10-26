"""Acquire the explicitly requested later test session, isolated from model selection."""
import json,os,signal,subprocess,time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import art_collection as base

original=base.SESSION
stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
test=original/f'test_session_{stamp}'
test.mkdir();(test/'logs').mkdir()
for name in ('camera_config.json','deployment_preprocessing.yaml','frozen_experiment.json'):
    (test/name).write_bytes((original/name).read_bytes())
assert json.loads((base.OUT/'camera_config.json').read_text())==json.loads((original/'camera_config.json').read_text())
assert (base.OUT/'preprocessing.yaml').read_bytes()==(original/'frozen_preprocessing.yaml').read_bytes()
base.SESSION=test
records=[]
for case in ('dis','roi'):
    for label,(regime,rpm) in enumerate(base.REGIMES[case]):
        trial=f'art_test_{stamp}_{case}'
        records.append(dict(case=case,split='test',repeat=1,label=label,regime=regime,cylinders_rpm=rpm,trial=trial,
            record_id=f'{case}_test01_{regime}',archive=str(base.OUT/'captures'/f'{trial}_{regime}.npz'),settle_seconds=30,
            frame_count=3600,requested_duration_seconds=60))
plan=dict(records=records,session=str(test),source_training_session=str(original),
    purpose='Independent test session for augmentation comparison; never use for training or checkpoint selection.',
    authorization='User requested additional collection now while training continues.',
    condition_note='Same frozen camera, optics and illumination configuration; no deliberate seeding or lighting intervention. Actual session interval will be reported.',
    propellers_rpm={'8':-200,'20':200})
base.atomic_json(test/'collection_plan.json',plan)
base.atomic_json(original/'additional_test_session.json',dict(path=str(test)))
status=dict(state='collecting',completed=0,total=5,session=str(test),started_utc=datetime.now(timezone.utc).isoformat())
statuspath=base.SITE/'art-test-collection.json'
base.atomic_json(statuspath,status)
env=dict(os.environ,FLOWGAMES_SIM='false',CUDA_VISIBLE_DEVICES='3',XLA_PYTHON_CLIENT_PREALLOCATE='false',PYTHONUNBUFFERED='1')
child=None

def interrupted(signum,frame):raise KeyboardInterrupt(f'signal {signum}')
for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,interrupted)
try:
    preview_pid=1863987
    command=Path(f'/proc/{preview_pid}/cmdline').read_bytes()
    assert b'scripts/pinball_specialization/live_preview.py' in command
    os.kill(preview_pid,signal.SIGTERM)
    for _ in range(100):
        proc=Path(f'/proc/{preview_pid}/stat')
        if not proc.exists() or proc.read_text().split()[2]=='Z':break
        time.sleep(.1)
    else:raise RuntimeError('Live preview did not release the camera')
    audits=[]
    with ThreadPoolExecutor(max_workers=1) as exporter:
        pending=[]
        for i,record in enumerate(records):
            status.update(current=record,updated_unix=time.time());base.atomic_json(statuspath,status)
            logfile=test/'logs'/f"{record['record_id']}.log"
            print('CAPTURE TEST',i+1,'/5',record['record_id'],flush=True)
            with logfile.open('w') as log:
                child=subprocess.Popen([str(base.PYTHON),'scripts/pinball_specialization/capture.py','--settle','30','--frames','3600','--uncompressed','--trial',record['trial'],'--regimes',record['regime']],cwd=base.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                while child.poll() is None:
                    for future in pending:
                        if future.done():future.result()
                    status['updated_unix']=time.time();base.atomic_json(statuspath,status);time.sleep(1)
                if child.returncode:raise RuntimeError(f'Capture failed: {logfile}')
                child=None
            audit=base.validate_record(record)
            base.atomic_json(test/'logs'/f"{record['record_id']}_audit.json",audit)
            pending.append(exporter.submit(base.export_record,record,audit))
            audits.append(dict(record=record,**audit));status['completed']=i+1
            print('VALIDATED TEST',record['record_id'],audit['pair_count'],'pairs',flush=True)
        status.update(state='exporting',current=None,updated_unix=time.time());base.atomic_json(statuspath,status)
        for future in pending:future.result()
    base.write_manifests(records)
    counts={case:sum(item['pair_count'] for item in audits if item['record']['case']==case) for case in base.REGIMES}
    training_audit=json.loads((original/'collection_audit.json').read_text())
    last_original=max(r['last_host_unix'] for c in training_audit['cases'].values() for r in c['recordings'])
    separation=min(a['first_host_unix'] for a in audits)-last_original
    base.atomic_json(test/'collection_audit.json',dict(records=audits,pairs_per_case=counts,seconds_after_original_collection=separation,protocol=plan))
    status.update(state='collected',completed=5,current=None,pairs_per_case=counts,seconds_after_original_collection=separation,updated_unix=time.time());base.atomic_json(statuspath,status)
    print('TEST COLLECTION COMPLETE',test,counts,flush=True)
except BaseException as exc:
    status.update(state='error',error=str(exc),updated_unix=time.time());base.atomic_json(statuspath,status)
    raise
finally:
    if child is not None and child.poll() is None:
        child.terminate()
        try:child.wait(timeout=15)
        except subprocess.TimeoutExpired:child.kill();child.wait()
    base.atomic_json(base.OUT/'cylinder_request.json',dict(cylinders_rpm=[0,0,0],trial='idle',deadline_unix=time.time()+1))
    with (test/'logs/restored_preview.log').open('a') as log:
        preview=subprocess.Popen([str(base.PYTHON),'scripts/pinball_specialization/live_preview.py'],cwd=base.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print('RESTORED LIVE PREVIEW',preview.pid,flush=True)
