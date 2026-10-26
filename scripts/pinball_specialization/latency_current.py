"""Measure matched-budget candidates with warmed, randomized interleaving."""
import argparse,json,time
import numpy as np,jax.numpy as jnp
from common import OUT,SITE,CANDIDATES,make_dis,get_cache_dir,preprocessing_signature,save_json
p=argparse.ArgumentParser();p.add_argument('--scores',required=True);p.add_argument('--candidates',default='early_l1_p13s5i2,budget_p17s9i3,budget_p19s11i3,local_13,neighbor_p11s9i4,neighbor_p13s11i3,broad_15');p.add_argument('--output',default='current_latency');args=p.parse_args()
scores=json.loads((OUT/f'{args.scores}.json').read_text());CANDIDATES.update(scores['params']);names=args.candidates.split(',');models={n:make_dis(CANDIDATES[n]) for n in names};inputs=[]
for cap in ['crop150_steady2_positive','crop150_steady2_counter']:
 d=np.load(get_cache_dir('offline_cache')/f'{cap}_32.npz')
 for k in range(0,32,4):
  a,b=jnp.asarray(d[f'{k}_a']),jnp.asarray(d[f'{k}_b']);a.block_until_ready();b.block_until_ready();inputs.append((cap,k,a,b))
for name,m in models.items():
 for _ in range(30):m(inputs[0][2],inputs[0][3]).block_until_ready()
rows=[];rng=np.random.default_rng(20261025)
for block in range(8):
 for ix in rng.permutation(len(inputs)):
  cap,k,a,b=inputs[ix]
  for n in rng.permutation(names):
   for rep in range(3):
    t=time.perf_counter_ns();models[n](a,b).block_until_ready();elapsed=(time.perf_counter_ns()-t)/1e6;rows.append(dict(candidate=str(n),block=block,capture=cap,index=k,rep=rep,ms=elapsed))
 print('BLOCK',block,flush=True)
summary={n:dict(p50=float(np.percentile([r['ms'] for r in rows if r['candidate']==n],50)),p95=float(np.percentile([r['ms'] for r in rows if r['candidate']==n],95)),block_p95=[float(np.percentile([r['ms'] for r in rows if r['candidate']==n and r['block']==b],95)) for b in range(8)]) for n in names};result=dict(signature=preprocessing_signature(),summary=summary,params={n:CANDIDATES[n] for n in names},rows=rows,scope='Warmed randomized interleaving: 16 pairs, 8 blocks, 3 reps. Synchronize each call; resident float32 GPU inputs, zero initial flow. Estimator only; preprocessing, transfers, diagnostics excluded.');save_json(OUT/f'{args.output}.json',result);save_json(SITE/f'{args.output}.json',result);print(json.dumps(summary,indent=2),flush=True)
