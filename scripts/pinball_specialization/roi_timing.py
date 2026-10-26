"""Interleaved common-DIS ROI/full-crop timing, including a batched three-ROI baseline."""
import json,time
import numpy as np,jax,jax.numpy as jnp
from common import OUT,SITE,get_cache_dir,preprocessing_signature,CANDIDATES,make_dis,save_json
sig=preprocessing_signature();study=OUT/'roi_study'/sig;sel=json.loads((study/'frozen_selection_v2_before_validation.json').read_text());params=CANDIDATES['mid_13'];run=make_dis(params);batched=jax.jit(jax.vmap(run));inputs=[]
for cap in ['roi_validation2_positive','roi_validation2_counter','roi_validation2_reverse']:
 d=np.load(get_cache_dir('offline_cache')/f'{cap}_32.npz');a,b=d['0_a'],d['0_b'];rois=[q['region'] for q in sel['selected']];aa=np.stack([a[r['y']:r['y']+256,r['x']:r['x']+256] for r in rois]);bb=np.stack([b[r['y']:r['y']+256,r['x']:r['x']+256] for r in rois]);group=tuple(jnp.asarray(x) for x in [a,b,aa,bb]);[x.block_until_ready() for x in group];singles=tuple((group[2][i],group[3][i]) for i in range(3));[z.block_until_ready() for pair in singles for z in pair];inputs.append((*group,singles))
def invoke(mode,group,k):
 a,b,aa,bb,singles=group
 if mode=='full':return run(a,b).block_until_ready()
 if mode=='one_roi':return run(*singles[k%3]).block_until_ready()
 if mode=='three_batched':return batched(aa,bb).block_until_ready()
 if mode=='three_sequential':
  for i in range(3):run(*singles[i]).block_until_ready()
modes=['one_roi','three_batched','three_sequential','full'];rng=np.random.default_rng(253);rows=[]
for mode in modes:
 for k in range(25):invoke(mode,inputs[0],k)
for block in range(8):
 for k in range(40):
  group=inputs[k%3]
  for mode in rng.permutation(modes):
   tick=time.perf_counter_ns();invoke(mode,group,k);ms=(time.perf_counter_ns()-tick)/1e6;rows.append(dict(block=block,mode=str(mode),ms=ms))
summary={}
for mode in modes:
 times=[r['ms'] for r in rows if r['mode']==mode];blocks=[np.percentile([r['ms'] for r in rows if r['mode']==mode and r['block']==b],95) for b in range(8)];summary[mode]=dict(p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),worst_block_p95_ms=float(max(blocks)),n=len(times))
result=dict(signature=sig,created_unix=time.time(),model=dict(name='mid_13',**params),summary=summary,rows=rows,scope='Synchronized warmed GPU estimator-only calls. Input images already on GPU; common preprocessing, image transfers and any selector excluded. Three-batched baseline uses jitted vmap of identical DIS over all three ROIs. Full baseline uses the same DIS on 768×720. All domains use pre-extracted, device-ready image tensors; crop extraction is outside estimator timing for every mode. No deadline guarantee. GPU0; fixed propellers and live camera continue on separate hardware path.')
save_json(study/'gpu_timing_v2.json',result);save_json(SITE/'roi_timing.json',result);print(json.dumps(summary,indent=2),flush=True)
