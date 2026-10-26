"""User-approved ROI retry at learning rate 0.0001; otherwise the original recipe."""
import json,os,shutil,subprocess,time
from pathlib import Path
import yaml
from art_collection import ROOT,SESSION,atomic_json

repo=SESSION.parent/'flowgym-pr70'
base=repo/'experiments/pinball_roi_labels'
exp=repo/'experiments/pinball_roi_labels_lr0001'
statusfile=SESSION/'roi/low_lr_status.json'
assert not exp.exists(),'Do not overwrite an existing retry.'
for directory in ('datasets','models'):(exp/directory).mkdir(parents=True)
cache=SESSION/'roi/low_lr_cache';cache.mkdir()
for path in (SESSION/'roi/dataset/cache').glob('pinball-roi-expert-labels*'):
    if path.is_dir():shutil.copytree(path,cache/path.name)
    else:shutil.copy2(path,cache/path.name)
assert len(list(cache.iterdir()))==3
for name in ('exp.yaml','models/router.yaml','datasets/train.yaml','datasets/val.yaml'):
    cfg=yaml.safe_load((base/name).read_text())
    if name=='exp.yaml':cfg.update(seeds=[0],dataset=str(exp/'datasets/train.yaml'))
    elif name=='models/router.yaml':
        cfg['config']['optimizer_config']['hyperparams']['learning_rate']=0.0001
        cfg['study']['name']=exp.name;cfg['study']['tags'].update(seed=0,learning_rate_retry=True)
    elif name=='datasets/train.yaml':
        cfg['seed']=0;cfg['caching']['root_dir']=str(cache);cfg['validation']['dataset']=str(exp/'datasets/val.yaml')
    else:cfg['seed']=0
    (exp/name).write_text(yaml.safe_dump(cfg,sort_keys=False))
(exp/'README.md').write_text('# ROI lower-learning-rate retry\n\nUser-approved learning rate0.0001; native720x768 inputs, seed0, and all other settings unchanged. Original run retained.\n')
plan=dict(seed=0,experiment=str(exp),gpu=1,reason='User approved 0.0001 learning rate after both original native-input seeds had inactive convolutional features and zero gradients. Original native720x768 inputs, seed0, data, library, architecture and augmentation retained.',expected_steps=3000)
atomic_json(SESSION/'roi/low_lr_plan.json',plan)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',XLA_PYTHON_CLIENT_PREALLOCATE='false',PYTHONUNBUFFERED='1',
         GOGGLES_SOCKET='/tmp/goggles-pinball-roi-lr0001.sock',WANDB_MODE='offline',WANDB_DIR=str(SESSION/'roi'),JAX_COMPILATION_CACHE_DIR=str(SESSION/'jax_cache'))
with (SESSION/'logs/training_roi_lr0001.log').open('w') as log:
    p=subprocess.Popen(['uv','run','--extra','cuda12','--extra','wandb','python','experiments/run.py','--exp',exp.name],cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT)
    atomic_json(statusfile,dict(**plan,state='training',pid=p.pid,updated_unix=time.time()))
    print('ROI LR0001 STARTED',p.pid,flush=True)
    code=p.wait()
atomic_json(statusfile,dict(**plan,state='complete' if code==0 else 'error',returncode=code,updated_unix=time.time()))
print('ROI LR0001 FINISHED',code,flush=True)
raise SystemExit(code)
