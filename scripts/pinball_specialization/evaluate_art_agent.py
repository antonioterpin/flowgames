"""Score a trained ART selector once on every held-out recording pair.

Run with the isolated FlowGym PR-70 environment, from that repository.
The labels express expert preference, not ground-truth velocity accuracy.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import scipy.io
import yaml

from flowgym.make import make_estimator
from flowgym.utils import load_configuration

ROOT = Path(__file__).resolve().parents[2]
SESSION = ROOT / 'results/pinball_specialization/art_training/session_20261025T2358Z'
REPO = SESSION.parent / 'flowgym-pr70'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', choices=('dis', 'roi'), required=True)
    args = parser.parse_args()
    case = args.case
    exp = REPO / 'experiments' / f'pinball_{case}_labels'
    experiments=[(0,exp)]
    for filename in ('restart_status.json','downsample_status.json','low_lr_status.json'):
        restart_file=SESSION/case/filename
        if not restart_file.exists():continue
        print('Waiting for additional attempt:',filename,flush=True)
        while True:
            restart=json.loads(restart_file.read_text())
            if restart['state']=='complete':break
            if restart['state']=='error':raise RuntimeError(f'Additional attempt failed: {filename}')
            time.sleep(5)
        experiments.append((restart['seed'],Path(restart['experiment'])))
    checkpoints = []
    for seed,attempt in experiments:
        for metadata in attempt.glob('runs/**/checkpoints/*/_CHECKPOINT_METADATA'):
            info = json.loads(metadata.read_text())
            metrics = info.get('metrics') or {}
            legacy_metrics = metadata.parent / 'metrics/metrics'
            if not metrics and legacy_metrics.exists():
                metrics = json.loads(legacy_metrics.read_text())
            error = metrics.get('mean_error')
            if error is not None and np.isfinite(error):
                checkpoints.append((float(error),seed,int(metadata.parent.name),metadata.parent,attempt))
    if not checkpoints:
        raise RuntimeError('No validated checkpoint found; inspect training log.')
    validation_error, seed, step, checkpoint, exp = min(checkpoints, key=lambda item:item[:3])
    cfg = load_configuration(str(exp / 'models/router.yaml'))
    state, _, _, model = make_estimator(estimator_config=cfg, image_shape=(1,720,768),
                                       load_from=str(checkpoint), rng=jax.random.PRNGKey(0))
    score = jax.jit(lambda a,b: model.q_estimate(a,b,state))
    with (SESSION / case / 'pairs.csv').open() as f:
        all_rows = list(csv.DictReader(f))
    rows = [(i,row) for i,row in enumerate(all_rows) if row['split']=='val']
    classes = 2 if case=='dis' else 3
    confusion = np.zeros((classes,classes),dtype=np.int64)
    predictions = []
    batch_size = 16

    def load(item):
        index,row=item
        filename=f"{index:06d}_{Path(row['frame1']).stem}.mat"
        pair=scipy.io.loadmat(SESSION/case/'dataset/val'/filename,variable_names=['I0','I1'])
        a,b=pair['I0'],pair['I1']
        assert a.shape==b.shape==(720,768)
        return a,b

    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0,len(rows),batch_size):
            selected=rows[start:start+batch_size]
            pairs=list(pool.map(load,selected))
            a=np.stack([p[0] for p in pairs]);b=np.stack([p[1] for p in pairs])
            valid=len(selected)
            if valid<batch_size:
                a=np.pad(a,((0,batch_size-valid),(0,0),(0,0)))
                b=np.pad(b,((0,batch_size-valid),(0,0),(0,0)))
            logits=np.asarray(score(jnp.asarray(a),jnp.asarray(b)))[:valid]
            assert logits.shape==(valid,classes) and np.isfinite(logits).all()
            probabilities=np.asarray(jax.nn.softmax(jnp.asarray(logits),axis=-1))
            for (index,row),prediction,prob in zip(selected,np.argmax(logits,axis=-1),probabilities,strict=True):
                label=int(row['label']);prediction=int(prediction)
                confusion[label,prediction]+=1
                predictions.append(dict(csv_row=index,recording=Path(row['frame1']).parts[1],
                                        frame1=row['frame1'],frame2=row['frame2'],label=label,
                                        prediction=prediction,probabilities=prob.tolist()))
            if start % 320 == 0:
                print('EVALUATED',case,min(start+batch_size,len(rows)),'/',len(rows),flush=True)
    correct=int(np.trace(confusion));n=int(confusion.sum())
    assert n==len(rows)
    # Independently confirm that checkpoint selection scored the whole split.
    # Permit at most one decision at a floating-point tie between batch sizes.
    error_difference=abs(validation_error-(1-correct/n))
    if error_difference > 1/n + 1e-6:
        raise RuntimeError(f'Checkpoint validation disagrees with full replay: {validation_error} vs {1-correct/n}')
    by_recording={}
    for row in predictions:
        record=by_recording.setdefault(row['recording'],dict(label=row['label'],correct=0,total=0))
        record['correct']+=int(row['label']==row['prediction']);record['total']+=1
    for record in by_recording.values():record['accuracy']=record['correct']/record['total']
    a,b=load(rows[0]);a,b=jnp.asarray(a[None]),jnp.asarray(b[None])
    for _ in range(10):score(a,b).block_until_ready()
    timings=[]
    for _ in range(100):
        before=time.perf_counter_ns();score(a,b).block_until_ready()
        timings.append((time.perf_counter_ns()-before)/1e6)
    result=dict(case=case,checkpoint=str(checkpoint),checkpoint_step=step,selected_experiment=str(exp),selected_model_config=str(exp / "models/router.yaml"),
                selected_validation_label_error=validation_error,seed=seed,
                training_attempts=[dict(seed=s,experiment=str(e),steps=3000) for s,e in experiments],
                checkpoint_recheck_error_difference=error_difference,
                validation_pairs=n,correct=correct,accuracy=correct/n,
                confusion_matrix=confusion.tolist(),confusion_rows='expert label',
                confusion_columns='predicted library index',per_recording=by_recording,
                per_class_accuracy=(confusion.diagonal()/confusion.sum(axis=1)).tolist(),
                router_latency_ms=dict(median=float(np.median(timings)),p95=float(np.percentile(timings,95)),
                                       scope='Warmed batch-1 router only, resident native 720x768 input; excludes preprocessing, transfers, DIS.'),
                label_semantics='Frozen expert preference; not measured velocity EPE.',
                evaluation_scope='One held-out recording per class from the collection session. Used for checkpoint selection; no independent test session.',
                flowgym_pr='https://github.com/fbanelli/flowgym/pull/70',
                flowgym_head='5550b78fc3cf9434b67bd54d7f530cf3bf7a7ab9',
                local_patch=str(SESSION/'flowgym_local.patch'))
    (SESSION/case/'validation_results.json').write_text(json.dumps(result,indent=2)+'\n')
    (SESSION/case/'validation_predictions.json').write_text(json.dumps(predictions)+'\n')
    deployment=yaml.safe_load((SESSION/case/'deployment_template.yaml').read_text())
    deployment['load_from']=str(checkpoint)
    selected_cfg=yaml.safe_load((exp/'models/router.yaml').read_text())
    for key,value in selected_cfg['config'].items():deployment['config'][key]=value
    deployment['config']['require_cached_labels']=False
    deployment['study']['tags']['seed']=seed
    (SESSION/case/'trained_estimator.yaml').write_text(yaml.safe_dump(deployment,sort_keys=False))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
