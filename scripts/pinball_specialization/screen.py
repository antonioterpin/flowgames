"""Screen fixed DIS tunings on identical recorded pairs and measured latency."""
import argparse
import json
import time
import numpy as np
import cv2
import jax
import jax.numpy as jnp
from reference import reference
from common import OUT,SITE,CANDIDATES,make_dis,preprocess,residual,image_mask,coarse,save_json,short_pair_indices

p=argparse.ArgumentParser()
p.add_argument('--trial',default='initial')
p.add_argument('--pairs',type=int,default=8)
p.add_argument('--suffix',default='')
p.add_argument('--include',default='')
p.add_argument('--reference',action='store_true')
p.add_argument('--candidates',default=','.join(CANDIDATES))
a=p.parse_args()
inputs=[]
paths=sorted({path for pattern in a.trial.split(',') for path in (OUT/'captures').glob(f'{pattern}_*.npz')})
for path in paths:
    if a.include and path.stem not in a.include.split(','):continue
    data=np.load(path)
    frames=data['frames']; t=data['timestamps_ns']
    # Short illumination interval: verified even BlockID -> next odd BlockID.
    eligible,pairing=short_pair_indices(data)
    inds=eligible[np.linspace(0,len(eligible)-1,a.pairs,dtype=int)]
    prep_ms=[]
    for index in inds:
        tick=time.perf_counter(); first=preprocess(frames[index]);second=preprocess(frames[index+1]);prep_ms.append(1000*(time.perf_counter()-tick))
        ref=reference(first,second) if a.reference else None
        inputs.append(dict(regime=path.stem,index=int(index),reference=ref,a=first,b=second,
            ja=jnp.array(first),jb=jnp.array(second),mask=image_mask(first,second)))
    print('PREP',path.stem,'pair preprocess median ms',np.median(prep_ms),flush=True)
if not inputs: raise RuntimeError('No captures exist')
records=[]
for name in a.candidates.split(','):
    params=CANDIDATES[name]
    print('COMPILE',name,params,flush=True)
    estimator=make_dis(params)
    f=estimator(inputs[0]['ja'],inputs[0]['jb']);f.block_until_ready()
    for _ in range(4):estimator(inputs[0]['ja'],inputs[0]['jb']).block_until_ready()
    for item in inputs:
        durations=[]
        for _ in range(3):
            tick=time.perf_counter(); f=estimator(item['ja'],item['jb']);f.block_until_ready();durations.append((time.perf_counter()-tick)*1000)
        flow=np.asarray(f)
        metrics=residual(item['a'],item['b'],flow,item['mask'])
        row=dict(candidate=name,regime=item['regime'],index=item['index'],ms=float(np.median(durations)),ms_all=durations,
            median_displacement=float(np.median(np.linalg.norm(flow,axis=-1)[item['mask']])),**metrics)
        if item['reference'] is not None:
            xy,ref,quality=item['reference']
            row['reference_windows']=len(xy)
            row['reference_epe_full']=float(np.mean(np.linalg.norm(flow[xy[:,1],xy[:,0]]-ref,axis=-1)))
        for n in (16,64):
            cf=coarse(flow,n)
            up=cv2.resize(cf,(flow.shape[1],flow.shape[0]),interpolation=cv2.INTER_LINEAR)
            row[f'ncc_{n}']=residual(item['a'],item['b'],up,item['mask'])['ncc']
            if item['reference'] is not None:
                row[f'reference_epe_{n}']=float(np.mean(np.linalg.norm(up[xy[:,1],xy[:,0]]-ref,axis=-1)))
        records.append(row)
    save_json(OUT/f'screen_{a.trial}{a.suffix}.json',dict(working_shape=list(inputs[0]['a'].shape),params={n:CANDIDATES[n] for n in a.candidates.split(',')},records=records))
    rows=[r for r in records if r['candidate']==name]
    print('RESULT',name,'p95_ms',round(np.percentile([r['ms'] for r in rows],95),3),
        {r:round(np.mean([x['ncc'] for x in rows if x['regime']==r]),4) for r in sorted(set(x['regime'] for x in rows))},flush=True)
    del estimator
    jax.clear_caches()
