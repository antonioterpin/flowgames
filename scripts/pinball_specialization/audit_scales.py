"""Offline exploratory search; never opens hardware or modifies current results."""
import argparse,json,time
from pathlib import Path
import cv2,numpy as np,jax,jax.numpy as jnp
from common import OUT,CANDIDATES,preprocess,short_pair_indices,make_dis,coarse,save_json,get_cache_dir,preprocessing_signature
from reference import reference,particle_tracks

NAMES='budget_p17s9i3,broad_15,local_13,local_15,local_19s7,single_broad,coarse_9,coarse_13,coarse_19,large_9,large_13,fine_7,fine_9,fine_13,mid_9,mid_13,budget_p11s7i3,budget_p13s7i3,budget_p15s7i3,budget_p17s9i6,budget_p19s11i3,budget_p19s11i6,local_19i3,local_23i3,budget_p23s13i3,budget_p27s15i3,broad_25,single_coarse,fine_7_2L'
p=argparse.ArgumentParser();p.add_argument('--candidates',default=NAMES);p.add_argument('--pairs',type=int,default=6);p.add_argument('--captures',default='');p.add_argument('--output',default='scale_audit');args=p.parse_args()
cache=get_cache_dir('offline_cache');cache.mkdir(exist_ok=True)
inputs=[];captures={};rejected={}
for path in sorted((OUT/'captures').glob('*.npz')):
 if args.captures and path.stem not in args.captures.split(','):continue
 if path.stem.startswith(('low_inlet','validation_slow')):continue
 cp=cache/f'{path.stem}_{args.pairs}.npz'
 if not cp.exists():
  d=np.load(path)
  if d['command_rpm'][3:].tolist()!=[-200,200]:continue
  try:eligible,pairing=short_pair_indices(d)
  except RuntimeError as e:rejected[path.stem]=str(e);continue
  inds=eligible[np.linspace(0,len(eligible)-1,args.pairs,dtype=int)]
  payload={};meta=dict(pairing=pairing,rpm=d['command_rpm'].tolist(),indices=inds.tolist())
  for k,idx in enumerate(inds):
   a,b=[preprocess(x) for x in d['frames'][idx:idx+2]];xy,ref,q=reference(a,b);px,pt=particle_tracks(a,b)
   for key,val in dict(a=a,b=b,xy=xy,ref=ref,px=px,pt=pt).items():payload[f'{k}_{key}']=val
  payload['meta']=np.array(json.dumps(meta));np.savez_compressed(cp,**payload)
 d=np.load(cp);meta=json.loads(str(d['meta']));captures[path.stem]=meta
 for k,idx in enumerate(meta['indices']):
  item={key:d[f'{k}_{key}'] for key in ('a','b','xy','ref','px','pt')};item.update(capture=path.stem,index=idx)
  item['ja']=jnp.asarray(item['a']);item['jb']=jnp.asarray(item['b']);inputs.append(item)
 print('PREP',path.stem,meta['rpm'],flush=True)
output=OUT/f'{args.output}.json';rows=[]
if output.exists():rows=json.loads(output.read_text())['rows']
done={r['candidate'] for r in rows}
for name in args.candidates.split(','):
 if name in done:continue
 print('COMPILE',name,flush=True);model=make_dis(CANDIDATES[name]);model(inputs[0]['ja'],inputs[0]['jb']).block_until_ready()
 for _ in range(5):model(inputs[0]['ja'],inputs[0]['jb']).block_until_ready()
 for item in inputs:
  durations=[]
  for _ in range(3):
   t=time.perf_counter();f=model(item['ja'],item['jb']);f.block_until_ready();durations.append(1000*(time.perf_counter()-t))
  flow=np.asarray(f);xy=item['xy'];px=item['px']
  row=dict(candidate=name,capture=item['capture'],index=item['index'],times_ms=durations,windows=len(xy),particles=len(px))
  for size in ('full',16,64):
   pred=flow if size=='full' else cv2.resize(coarse(flow,size),(flow.shape[1],flow.shape[0]),interpolation=cv2.INTER_LINEAR)
   row[f'corr_{size}']=float(np.mean(np.linalg.norm(pred[xy[:,1],xy[:,0]]-item['ref'],axis=-1)))
   sampled=cv2.remap(pred,px[:,0].astype('float32')[:,None],px[:,1].astype('float32')[:,None],cv2.INTER_LINEAR)[:,0]
   row[f'tracks_{size}']=float(np.mean(np.linalg.norm(sampled-item['pt'],axis=-1)))
  rows.append(row)
 save_json(output,dict(exploratory=True,created_unix=time.time(),captures=captures,rejected=rejected,params={n:CANDIDATES[n] for n in args.candidates.split(',')},pairs_per_capture=args.pairs,rows=rows))
 print('DONE',name,'p95',round(float(np.percentile([t for r in rows if r['candidate']==name for t in r['times_ms']],95)),3),flush=True)
 del model;jax.clear_caches()
print('COMPLETE',flush=True)
