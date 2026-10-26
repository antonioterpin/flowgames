"""Train the paired augmentation study on explicitly allocated spare GPUs."""
import json,os,shutil,subprocess,time,threading
from pathlib import Path
import yaml
from concurrent.futures import ThreadPoolExecutor,as_completed
from art_collection import ROOT,SESSION,SITE,atomic_json
R=SESSION.parent/'flowgym-pr70';A=SESSION/'dis_augmentation_ablation';base=R/'experiments/pinball_dis_labels';statusfile=SITE/'art-dis-ablation.json'
protocol=json.loads((A/'protocol.json').read_text())
jobs=json.loads(statusfile.read_text())['jobs']
lock=threading.Lock()
def publish():
    with lock:
        atomic_json(statusfile,dict(state='running' if any(j['state'] not in ('complete','error') for j in jobs) else 'complete',jobs=jobs,updated_unix=time.time(),protocol=protocol))
def alive(pid):
    p=Path(f'/proc/{pid}/stat')
    return p.exists() and p.read_text().split()[2]!='Z'
def run_job(job,gpu):
    if job['state']=='complete':return
    attached=job.get('pid') if job['state']=='training' and alive(job.get('pid',0)) else None
    job['gpu']=gpu;job['state']='training' if job['experiment']!='pinball_dis_labels' else 'waiting_for_test_build';publish()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),XLA_PYTHON_CLIENT_PREALLOCATE='false',PYTHONUNBUFFERED='1',GOGGLES_SOCKET=f'/tmp/goggles-dis-ablation-{gpu}.sock',WANDB_MODE='disabled',WANDB_DIR=str(A),JAX_COMPILATION_CACHE_DIR=str(SESSION/'jax_cache'))
    try:
        if job['experiment']!='pinball_dis_labels':
            logfile=SESSION/'logs'/f"ablation_{job['experiment']}_{time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())}.log";job['log']=str(logfile)
            if attached:
                print('ATTACHED TO EXISTING TRAINING',attached,job['experiment'],flush=True)
                while alive(attached):time.sleep(5)
                if 'Final validation (step 3000)' not in logfile.read_text(errors='replace'):
                    raise RuntimeError(f'Attached training did not finish: {logfile}')
            else:
                with logfile.open('w') as log:
                    p=subprocess.Popen(['uv','run','--no-sync','--extra','cuda12','--extra','wandb','python','experiments/run.py','--exp',job['experiment']],cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT);job['pid']=p.pid;publish();code=p.wait()
                if code:raise RuntimeError(f'Training exited {code}: {logfile}')
        while not (A/'dataset/test').exists():time.sleep(5)
        job['state']='evaluating';publish()
        with (SESSION/'logs'/f"ablation_eval_{job['experiment']}.log").open('w') as log:
            subprocess.run(['uv','run','--no-sync','--extra','cuda12','--extra','wandb','python',str(ROOT/'scripts/pinball_specialization/evaluate_dis_ablation_run.py'),'--experiment',job['experiment'],'--seed',str(job['seed']),'--variant',job['variant'],'--output',str(A/'completed_results')],cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        job['state']='complete';print('COMPLETE',job,flush=True)
    except Exception as exc:job.update(state='error',error=str(exc));print('ERROR',job,flush=True)
    publish()
# Claim jobs dynamically so newly available GPUs can join without duplicating work.
claimed=set()
def worker(gpu):
    while True:
        reserved=json.loads((A/'reserved_gpus.json').read_text()) if (A/'reserved_gpus.json').exists() else [1]
        has_attached=any(j['state']=='training' and j.get('gpu')==gpu and j['experiment'] not in claimed for j in jobs)
        if gpu in reserved and not has_attached:
            with lock:
                if all(j['state'] in ('complete','error') for j in jobs):return
            time.sleep(5);continue
        with lock:
            attached=[j for j in jobs if j['state']=='training' and j.get('gpu')==gpu and j['experiment'] not in claimed]
            queued=[j for j in jobs if j['state'] in ('queued','waiting_for_test_build','reuse_trained') and j['experiment'] not in claimed]
            candidates=attached or queued
            if not candidates:return
            job=candidates[0];claimed.add(job['experiment'])
        run_job(job,gpu)
active_gpus=tuple(int(gpu) for gpu in os.environ.get('PINBALL_ABLATION_GPUS','3').split(','))
if not active_gpus or any(gpu!=3 for gpu in active_gpus):raise RuntimeError('Only the allocated spare GPU3 is available during physical training')
with ThreadPoolExecutor(max_workers=len(active_gpus)) as pool:list(pool.map(worker,active_gpus))
atomic_json(A/'jobs.json',jobs);publish()
if any(j['state']=='error' for j in jobs):raise RuntimeError('Some ablation jobs failed; inspect dashboard and per-job logs.')
print('DIS ABLATION COMPLETE',flush=True)
