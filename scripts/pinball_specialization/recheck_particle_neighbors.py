"""Interleaved latency check of fixed candidates under identical GPU conditions."""
import json,time
import numpy as np,jax.numpy as jnp
from common import OUT,CANDIDATES,make_dis,save_json,get_cache_dir,preprocessing_signature
CANDIDATES.update(json.loads((OUT/'particle_screen.json').read_text())['params'])
CANDIDATES.update(json.loads((OUT/'particle_neighbors.json').read_text())['params'])
names=['early_l1_p9s5i2','broad_p13s5i4','neighbor_p11s7i4','neighbor_p11s9i4','neighbor_p13s11i3','neighbor_p13s11i4','neighbor_p15s13i4','early_l1_p13s9i2']
models={n:make_dis(CANDIDATES[n]) for n in names};inputs=[]
for cap in ['fixed_return_positive','fixed_counter3_counter']:
 d=np.load(get_cache_dir('offline_cache')/f'{cap}_24.npz')
 for k in range(24):inputs.append((cap,k,jnp.asarray(d[f'{k}_a']),jnp.asarray(d[f'{k}_b'])))
for n,m in models.items():
 for _ in range(20):m(inputs[0][2],inputs[0][3]).block_until_ready()
rows=[];rng=np.random.default_rng(2026)
for block in range(10):
 for i in rng.permutation(len(inputs)):
  cap,k,a,b=inputs[i]
  for n in rng.permutation(names):
   for rep in range(3):
    t=time.perf_counter_ns();models[n](a,b).block_until_ready();elapsed=(time.perf_counter_ns()-t)/1e6
    rows.append(dict(candidate=str(n),block=block,capture=cap,index=k,rep=rep,ms=elapsed))
 print('BLOCK',block,{n:round(float(np.percentile([r['ms'] for r in rows if r['candidate']==n and r['block']==block],95)),4) for n in names},flush=True)
summary={n:dict(p50=float(np.percentile([r['ms'] for r in rows if r['candidate']==n],50)),p95=float(np.percentile([r['ms'] for r in rows if r['candidate']==n],95)),block_p95=[float(np.percentile([r['ms'] for r in rows if r['candidate']==n and r['block']==b],95)) for b in range(10)]) for n in names}
save_json(OUT/'particle_neighbor_budget_recheck.json',dict(method='Randomized interleaving on one GPU; 48 saved pairs, 10 blocks, 3 repetitions per pair per model per block, warmed synchronized estimator-only time; excludes preprocessing and transfers.',params={n:CANDIDATES[n] for n in names},summary=summary,rows=rows))
print('SUMMARY',summary,flush=True)
