"""Publish training progress without exposing verbose software logs."""
import json,re,time
from pathlib import Path
from art_collection import SESSION,SITE,atomic_json

repo=SESSION.parent/'flowgym-pr70'
while True:
    status=json.loads((SITE/'art-training.json').read_text())
    cases={}
    case_names=['dis','roi']
    if (SESSION/'roi/restart_status.json').exists():case_names.append('roi_seed1')
    if (SESSION/'roi/downsample_status.json').exists():case_names.append('roi_downsample')
    if (SESSION/'roi/low_lr_status.json').exists():case_names.append('roi_lr0001')
    for case in case_names:
        log=SESSION/'logs'/f'training_{case}.log'
        text=log.read_text(errors='replace') if log.exists() else ''
        steps=re.findall(r'Batch (\d+) finished',text)
        final=re.findall(r'Final validation \(step (\d+)\)',text)
        entry=dict(step=int(final[-1]) if final else int(steps[-1])+1 if steps else 0,total_steps=3000)
        checkpoints=[]
        experiment={'roi_seed1':'pinball_roi_labels_seed1','roi_downsample':'pinball_roi_labels_downsample','roi_lr0001':'pinball_roi_labels_lr0001'}.get(case,f'pinball_{case}_labels')
        for path in (repo/'experiments'/experiment).glob('runs/**/checkpoints/*/_CHECKPOINT_METADATA'):
            try:
                m=json.loads(path.read_text()).get('metrics') or {}
                fallback=path.parent/'metrics/metrics'
                if not m and fallback.exists():m=json.loads(fallback.read_text())
                if 'mean_error' in m:checkpoints.append((float(m['mean_error']),int(path.parent.name)))
            except (OSError,ValueError):pass
        if checkpoints:
            error,step=min(checkpoints)
            entry.update(best_validation_label_accuracy=1-error,best_step=step)
        cases[case]=entry
    atomic_json(SITE/'art-training-progress.json',dict(cases=cases,updated_unix=time.time()))
    extra_active=any((SESSION/'roi'/name).exists() and json.loads((SESSION/'roi'/name).read_text())['state']=='training' for name in ('downsample_status.json','low_lr_status.json'))
    if status['state'] in ('complete','error') and not extra_active:break
    time.sleep(5)
