"""Read-only checkpoint imagination for the pinball dashboard, on a separate GPU.

No hardware, learner RPC, replay sampling, or training-process modifications.
The latent state is reconstructed from archived observations; it is not a tap
into the live actor's stochastic state. All prediction paths use saved weights.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pickle
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

SHAPES = {'agent_previous_action': (3,), 'motors_speed': (5,),
          'phase_clock': (2,), 'vision_flow': (512,), 'vision_flow_reference': (2,)}
TOPICS = {'agent_previous_action': 'agent.previous_action', 'motors_speed': 'motors.speed',
          'phase_clock': 'phase_clock', 'vision_flow_reference': 'vision.flow_reference'}
STATS = ('mean', 'min', 'max', 'std', 'median')


def read_episode(run: Path, steps: int):
    """Match flow payloads to the five statistics logged for each actual observation."""
    scalar_keys = ['agent0/reward', *['agent0/vision.flow_'+s for s in STATS]]
    scalar_keys += [f'agent0/{topic}_{i}' for key,topic in TOPICS.items() for i in range(SHAPES[key][0])]
    action_keys = [f'agent0/motors.commanded_speed_{i}' for i in range(3)]
    samples = {};commands = {};fields = {}
    for path in sorted((run/'tracking_parquet').glob('metrics_*.parquet'))[-80:]:
        for r in pq.read_table(path, filters=[('name','in',scalar_keys+action_keys)]).to_pylist():
            key=(r['episode'],r['elapsed_s'])
            dest=commands if r['name'] in action_keys else samples
            dest.setdefault(key,{})[r['name']]=r['value']
    for path in sorted((run/'tracking_parquet').glob('fields_*.parquet'))[-80:]:
        for r in pq.read_table(path).to_pylist():fields.setdefault(r['episode'],[]).append(r)
    for ep in sorted(fields,reverse=True):
        obsrows=sorted((t,v) for (e,t),v in samples.items() if e==ep and all(k in v for k in scalar_keys))
        if len(obsrows)!=steps:continue
        ff=sorted(fields[ep],key=lambda r:r['elapsed_s'])
        ft=np.array([r['elapsed_s'] for r in ff])
        fv=np.stack([np.stack((r['u'],r['v']),-1).reshape(-1) for r in ff])
        fs=np.stack([fv.mean(1),fv.min(1),fv.max(1),fv.std(1),np.median(fv,axis=1)],-1)
        matched=[];max_error=0.;ages=[]
        for t,v in obsrows:
            near=np.flatnonzero((ft<=t+.005)&(ft>=t-.25))
            if not len(near):break
            expected=np.array([v['agent0/vision.flow_'+s] for s in STATS])
            err=np.max(np.abs(fs[near]-expected),axis=1);best=int(np.argmin(err))
            if err[best]>2e-5:break
            matched.append(near[best]);max_error=max(max_error,float(err[best]));ages.append(t-ft[near[best]])
        if len(matched)!=steps:continue
        times=np.array([t for t,_ in obsrows])
        obs={key:np.array([[v[f'agent0/{topic}_{i}'] for i in range(SHAPES[key][0])] for _,v in obsrows],np.float32)[None] for key,topic in TOPICS.items()}
        obs['vision_flow']=fv[matched].astype(np.float32)[None]
        obs['is_first']=np.zeros((1,steps),bool);obs['is_first'][0,0]=True
        actions=sorted((t,[v[k] for k in action_keys]) for (e,t),v in commands.items() if e==ep and all(k in v for k in action_keys))
        at=np.array([t for t,_ in actions]);av=np.array([v for _,v in actions],np.float32)
        if not len(at):continue
        indices=np.searchsorted(at,times,side='left')-1
        prev=np.where((indices>=0)[:,None],av[np.maximum(indices,0)],0.)[None]
        rewards=np.array([v['agent0/reward'] for _,v in obsrows])
        return ep,obs,prev,times,rewards,dict(matched_observations=steps,max_flow_stats_error=max_error,max_field_age_s=max(ages))
    raise RuntimeError('Waiting for a complete episode with matching flow payloads and commands')


class Predictor:
    """Use the fork's encoder, RSSM, decoder, policy and reward heads unchanged."""
    def __init__(self, config, horizon):
        from experiments.shared.agents.dreamer.paths import ensure_importable
        ensure_importable()
        import elements
        import jax
        import jax.numpy as jnp
        import ninjax as nj
        import embodied.jax as ej
        from embodied.jax import nets as nn
        from dreamerv3 import rssm
        nn.COMPUTE_DTYPE=getattr(jnp,config['jax']['compute_dtype'])
        c=elements.Config(config).agent;self.horizon=horizon
        spaces={k:elements.Space(np.float32,s) for k,s in SHAPES.items()}
        acts={'motors_commanded_speed':elements.Space(np.float32,(3,),-1,1)}
        enc=rssm.Encoder(spaces,**c['enc']['simple'],name='enc')
        dyn=rssm.RSSM(acts,**c['dyn']['rssm'],name='dyn')
        dec=rssm.Decoder(spaces,**c['dec']['simple'],name='dec')
        pol=ej.MLPHead(acts,{k:c['policy_dist_cont'] for k in acts},**c['policy'],name='pol')
        rew=ej.MLPHead(elements.Space(np.float32,()),**c['rewhead'],name='rew')
        tensor=lambda x:jnp.concatenate([nn.cast(x['deter']),nn.cast(x['stoch'].reshape((*x['stoch'].shape[:-2],-1)))],-1)

        def infer(obs,prev,anchors):
            reset=obs['is_first'];B,T=reset.shape
            _,_,tokens=enc(enc.initial(B),obs,reset,training=False)
            _,entries,feat=dyn.observe(dyn.initial(B),tokens,{'motors_commanded_speed':prev},reset,training=False)
            starts=jax.tree.map(lambda x:x[0,anchors],entries)
            first=jax.tree.map(lambda x:x[0,anchors][:,None],feat)
            idx=anchors[:,None]+jnp.arange(1,horizon+1)[None]
            recorded={'motors_commanded_speed':prev[0,idx]}
            policy=lambda f:jax.tree.map(lambda d:d.sample(nj.seed()),pol(tensor(f),1))
            result={}
            for name,driver in [('recorded',recorded),('policy',policy)]:
                _,future,act=dyn.imagine(starts,driver,horizon,training=False)
                allfeat=jax.tree.map(lambda a,b:jnp.concatenate([a,b],1),first,future)
                _,_,recon=dec(dec.initial(len(anchors)),allfeat,jnp.zeros((len(anchors),horizon+1),bool),training=False)
                result[name]={k:recon[k].pred() for k in SHAPES}
                result[name]['reward']=rew(tensor(allfeat),2).pred()
                result[name]['actions']=act['motors_commanded_speed']
                # Compact latent diagnostic with shared feature axes, not a spatial map.
                result[name]['deter']=allfeat['deter'][...,:32]
            return result
        pure=nj.pure(infer)
        self.predict=jax.jit(lambda params,obs,prev,anchors,seed:pure(params,obs,prev,anchors,seed=seed,create=False)[1])

    def __call__(self,params,obs,prev,anchors,seed):
        import jax
        arrays=jax.device_put((params,obs,prev,np.array(anchors,np.int32),np.array([0,seed],np.uint32)))
        return jax.tree.map(lambda x:np.asarray(x,dtype=np.float32),jax.device_get(self.predict(*arrays)))


def atomic_json(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,separators=(',',':'),allow_nan=False));tmp.replace(path)


def generate(run, predictor, config, protocol, out):
    started=time.monotonic()
    folder=run/'logs/ckpt/agent';name=(folder/'latest').read_text().strip();path=folder/name/'agent.pkl'
    if not (path.parent/'done').exists():raise RuntimeError('Waiting for a completed checkpoint')
    data=pickle.loads(path.read_bytes())
    params={k:v for k,v in data['params'].items() if k.split('/')[0] in ('enc','dyn','dec','pol','rew')}
    ep,obs,prev,times,rewards,matching=read_episode(run,protocol['steps_per_episode'])
    anchors=[int(np.argmin(abs(times-t))) for t in (4.5,14.5,24.5)]
    H=predictor.horizon
    assert max(anchors)+H<len(times)
    seed=0;result=predictor(params,obs,prev,anchors,seed)
    from experiments.drag_control.setup_v1.flow_tracking import FlowTrackingTask
    task=FlowTrackingTask.from_config(yaml.safe_load((run/'.hydra/config.yaml').read_text())['flow_tracking'])
    examples=[];parquet=[]
    for i,a in enumerate(anchors):
        future_times=times[a]+np.arange(H+1)/protocol['control_hz']
        target=np.stack([task.target_field(float(t)) for t in future_times])
        actual=obs['vision_flow'][0,a:a+H+1].reshape(-1,16,16,2)
        ex=dict(anchor_seconds=float(times[a]),observed_flow=actual.tolist(),observed_reward=rewards[a:a+H+1].tolist(),observed_seconds=times[a:a+H+1].tolist(),target_flow=target.tolist(),times_seconds=future_times.tolist())
        for mode in ['recorded','policy']:
            r={k:v[i] for k,v in result[mode].items()}
            field=r.pop('vision_flow').reshape(-1,16,16,2)
            r['flow']=field
            r['field_reward']=-np.linalg.norm(field-target,axis=-1).mean((1,2))/2
            # Error is meaningful only for the recorded-action forecast.
            if mode=='recorded':r['forecast_epe']=np.linalg.norm(field-actual,axis=-1).mean((1,2))
            ex[mode]={k:v.tolist() for k,v in r.items()}
            for j in range(H+1):
                parquet.append(dict(checkpoint=name,episode=ep,anchor_seconds=float(times[a]),mode=mode,step=j,seconds=float(future_times[j]),flow=field[j].ravel().tolist(),observed_flow=actual[j].ravel().tolist(),predicted_reward=float(r['reward'][j]),field_reward=float(r['field_reward'][j]),latent_deter_first32=r['deter'][j].tolist()))
        examples.append(ex)
    value=dict(run_id=run.name,updated_unix=time.time(),checkpoint=name,checkpoint_counters=data['counters'],episode=ep+1,horizon_steps=H,horizon_seconds=H/protocol['control_hz'],control_hz=protocol['control_hz'],examples=examples,matching=matching,seed=seed,work_seconds=time.monotonic()-started,gpu=int(os.environ.get('CUDA_VISIBLE_DEVICES','3')),interval_seconds=60,source='Latents reconstructed from archived observations matched to flow statistics, using a saved checkpoint. Not the live actor latent or its exact training rollouts.')
    if not all(np.isfinite(v).all() for mode in result.values() for v in mode.values()):raise ValueError('Nonfinite imagination')
    out.mkdir(exist_ok=True)
    pq.write_table(pa.Table.from_pylist(parquet),out/f'{name}_episode{ep+1}.parquet',compression='zstd')
    atomic_json(out/'latest.json',value)
    return value


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True,type=Path);p.add_argument('--site',required=True,type=Path);p.add_argument('--once',action='store_true');args=p.parse_args()
    run=args.run.resolve();site=args.site.resolve();protocol=json.loads((run/'protocol.json').read_text());config=yaml.safe_load((run/'logs/config.yaml').read_text())
    predictor=Predictor(config,int(config['agent']['imag_length']))
    while True:
        start=time.monotonic()
        try:
            value=generate(run,predictor,config,protocol,run/'dashboard_imagination')
            atomic_json(site/'flow-tracking-imagination.json',value)
            print(json.dumps({k:value[k] for k in ['checkpoint','episode','work_seconds','matching']}),flush=True)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            if args.once:raise
            atomic_json(site/'flow-tracking-imagination-status.json',dict(run_id=run.name,error=str(exc),updated_unix=time.time()))
        if args.once:break
        time.sleep(max(1,60-(time.monotonic()-start)))


if __name__=='__main__':main()
