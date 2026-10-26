"""Frozen-pair held-out evaluation, including an independent particle tracker."""
import json
import time
import numpy as np
import cv2
import jax.numpy as jnp
from common import OUT,CANDIDATES,make_dis,preprocess,coarse,save_json,short_pair_indices
from reference import reference,particle_tracks

lock=json.loads((OUT/'fixed_validation_lock.json').read_text())
models={key:make_dis(CANDIDATES[lock[key]['name']]) for key in ['A','B']}
rows=[]
if (OUT/'fixed_validation_metrics.json').exists():
 previous=json.loads((OUT/'fixed_validation_metrics.json').read_text())
 if previous['protocol']==lock:rows=previous['rows']
completed={r['capture'] for r in rows}
paths=sorted(set((OUT/'captures').glob('validation_fast*.npz'))|set((OUT/'captures').glob('fixed_counter*.npz'))|set((OUT/'captures').glob('fixed_return*.npz')))
for path in paths:
 if path.stem in completed:continue
 d=np.load(path)
 assert d['command_rpm'][3:].tolist()==[-200,200], 'Inadmissible propeller commands'
 ids=d['block_ids'];eligible,pairing=short_pair_indices(d)
 indices=eligible[np.linspace(0,len(eligible)-1,24,dtype=int)]
 print('VALIDATE',path.stem,flush=True)
 for idx in indices:
  a=preprocess(d['frames'][idx]);b=preprocess(d['frames'][idx+1]);ja,jb=jnp.asarray(a),jnp.asarray(b);ja.block_until_ready();jb.block_until_ready()
  xy,ref,quality=reference(a,b);px,pt=particle_tracks(a,b)
  row=dict(pairing=pairing,capture=path.stem,index=int(idx),block_id=int(ids[idx]),t_seconds=float((d['timestamps_ns'][idx]-d['timestamps_ns'][indices[0]])/1e9),propeller_rpm=int(abs(d['command_rpm'][3])),reference_windows=len(xy),tracked_particles=len(px),reference_median_displacement=float(np.median(np.linalg.norm(ref,axis=-1))))
  for key,model in models.items():
   model(ja,jb).block_until_ready();times=[]
   for _ in range(10):
    tick=time.perf_counter();f=model(ja,jb);f.block_until_ready();times.append((time.perf_counter()-tick)*1000)
   flow=np.asarray(f);row[f'{key}_times_ms']=times
   for size in ['full',16,64]:
    pred=flow if size=='full' else cv2.resize(coarse(flow,size),(flow.shape[1],flow.shape[0]),interpolation=cv2.INTER_LINEAR)
    row[f'{key}_corr_{size}']=float(np.mean(np.linalg.norm(pred[xy[:,1],xy[:,0]]-ref,axis=-1)))
    sampled=cv2.remap(pred,px[:,0].astype('float32')[:,None],px[:,1].astype('float32')[:,None],cv2.INTER_LINEAR)[:,0]
    row[f'{key}_tracks_{size}']=float(np.mean(np.linalg.norm(sampled-pt,axis=-1)))
  rows.append(row)
 save_json(OUT/'fixed_validation_metrics.json',dict(protocol=lock,rows=rows))
 print('SUMMARY',path.stem,{m:[round(np.mean([r[f'{k}_{m}_16'] for r in rows if r['capture']==path.stem]),4) for k in ['A','B']] for m in ['corr','tracks']},flush=True)
print('VALIDATION COMPLETE',flush=True)
