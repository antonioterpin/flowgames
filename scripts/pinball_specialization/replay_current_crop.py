"""Refresh replay scores and matching latency for a user-selected crop."""
import json,os,subprocess,sys
from pathlib import Path
from common import OUT
root=OUT.parents[1];script=root/'scripts/pinball_specialization';python=str(root/'.venv/bin/python')
params=json.loads((OUT/'crop150_noblur_expanded2.json').read_text())['params']
timed=json.loads((OUT/'current_latency_expanded.json').read_text())['summary']
env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',XLA_PYTHON_CLIENT_PREALLOCATE='false',PYTHONUNBUFFERED='1')
steps=[('screen',[python,str(script/'particle_screen.py'),'--captures','crop150_steady2_positive,crop150_steady2_counter','--pairs','32','--candidates',','.join(params),'--output','crop720_scores']),('latency',[python,str(script/'latency_current.py'),'--scores','crop720_scores','--candidates',','.join(timed),'--output','crop720_latency'])]
for name,command in steps:
 print('START',name,flush=True)
 with (OUT/f'crop720_{name}.log').open('w') as log:subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 print('DONE',name,flush=True)
print('READY_TO_RENDER',flush=True)
