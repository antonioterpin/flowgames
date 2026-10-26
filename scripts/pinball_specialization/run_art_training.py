"""Build both PR-70 datasets, then train both frozen ART libraries in parallel."""
from __future__ import annotations
import json
import os
import re
import subprocess
import time
from pathlib import Path
from art_collection import ROOT, SESSION, SITE, atomic_json

REPO=SESSION.parent/'flowgym-pr70'
SCRIPTS=ROOT/'scripts/pinball_specialization'


def jobs(stage, commands):
    processes=[];handles=[]
    started=time.time()
    try:
        for gpu,(case,command) in enumerate(commands.items()):
            logpath=SESSION/'logs'/f'{stage}_{case}.log'
            handle=logpath.open('w');handles.append(handle)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),XLA_PYTHON_CLIENT_PREALLOCATE='false',
                     PYTHONUNBUFFERED='1',GOGGLES_SOCKET=f'/tmp/goggles-pinball-{stage}-{case}.sock',
                     WANDB_MODE='offline',WANDB_DIR=str(SESSION/case),
                     JAX_COMPILATION_CACHE_DIR=str(SESSION/'jax_cache'))
            p=subprocess.Popen(['uv','run','--extra','cuda12','--extra','wandb',*command],cwd=REPO,env=env,
                               stdout=handle,stderr=subprocess.STDOUT)
            processes.append((case,p,logpath,gpu))
            print(stage.upper(),case,'GPU',gpu,'PID',p.pid,'LOG',logpath,flush=True)
        while True:
            entries=[dict(case=case,pid=p.pid,gpu=gpu,state='running' if p.poll() is None else ('done' if p.returncode==0 else 'error'),log=str(logpath))
                     for case,p,logpath,gpu in processes]
            for entry in entries:
                entry['elapsed_seconds']=round(time.time()-started)
                if stage=='building':
                    folder=SESSION/entry['case']/'.dataset.build'
                    if not folder.exists():folder=SESSION/entry['case']/'dataset'
                    entry['pairs_written']=sum(1 for _ in folder.glob('*/*.mat'))
                elif stage=='training':
                    with Path(entry['log']).open('rb') as log:
                        log.seek(max(0,Path(entry['log']).stat().st_size-30000))
                        tail=log.read().decode(errors='replace')
                    steps=re.findall(r'(\d+)/3000',tail)
                    if steps:entry['steps']=int(steps[-1])
            atomic_json(SITE/'art-training.json',dict(state=stage,completed=20,total=20,current=None,jobs=entries,updated_unix=time.time(),session=str(SESSION)))
            for case,p,logpath,_ in processes:
                if p.returncode not in (None,0):raise RuntimeError(f'{stage} {case} failed: {logpath}')
            if all(p.poll() is not None for _,p,_,_ in processes):break
            time.sleep(5)
    finally:
        for _,p,_,_ in processes:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=20)
                except subprocess.TimeoutExpired:p.kill();p.wait()
        for handle in handles:handle.close()


def main():
    status=json.loads((SITE/'art-training.json').read_text())
    if status['state']!='collected' or status['completed']!=20:
        raise RuntimeError('All approved recordings and PNG exports must finish before building/training.')
    subprocess.run([str(ROOT/'.venv/bin/python'),str(SCRIPTS/'audit_art_collection.py')],cwd=ROOT,check=True)
    jobs('building',{case:['python','scripts/build_label_dataset.py','--labels',str(SESSION/case/'pairs.csv'),
                          '--library',f'experiments/pinball_{case}_labels/library.yaml','--out',str(SESSION/case/'dataset'),
                          '--preprocess',str(SESSION/'deployment_preprocessing.yaml'),'--workers','16'] for case in ('dis','roi')})
    jobs('checking datasets',{case:['python',str(SCRIPTS/'audit_art_dataset.py'),'--case',case] for case in ('dis','roi')})
    jobs('training',{case:['python','experiments/run.py','--exp',f'pinball_{case}_labels'] for case in ('dis','roi')})
    jobs('evaluating',{case:['python',str(SCRIPTS/'evaluate_art_agent.py'),'--case',case] for case in ('dis','roi')})
    results={case:json.loads((SESSION/case/'validation_results.json').read_text()) for case in ('dis','roi')}
    atomic_json(SESSION/'results.json',results)
    atomic_json(SITE/'art-training-results.json',results)
    atomic_json(SITE/'art-training.json',dict(state='complete',completed=20,total=20,current=None,updated_unix=time.time(),session=str(SESSION),results=results))
    print('BOTH AGENTS TRAINED AND VALIDATED',json.dumps({k:v['accuracy'] for k,v in results.items()}),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        atomic_json(SITE/'art-training.json',dict(state='error',completed=20,total=20,current=None,error=str(error),updated_unix=time.time()))
        raise
