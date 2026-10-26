"""Particle-only audit against expensive native-resolution OpenCV DIS estimates."""
import argparse,json,time
import cv2,numpy as np,jax.numpy as jnp
from common import OUT,SITE,CANDIDATES,make_dis,get_cache_dir,coarse,image_mask,save_json,preprocessing_signature
from shared_diagnostics import flow_pair_diagnostics,PROVENANCE
p=argparse.ArgumentParser();p.add_argument('--scores',default='crop150_noblur_screen');p.add_argument('--candidates',default='budget_p17s9i3,broad_15,early_l1_p13s5i2,local_13,coarse_13_i4');p.add_argument('--captures',required=True);p.add_argument('--pairs',type=int,default=32);p.add_argument('--samples',type=int,default=8);p.add_argument('--output',default='current_strong');args=p.parse_args()
info=json.loads((OUT/f'{args.scores}.json').read_text());CANDIDATES.update(info['params']);names=args.candidates.split(',');models={n:make_dis(CANDIDATES[n]) for n in names}
params={'R12':dict(patch=12,stride=3,iterations=64,refinement=20),'R12_more':dict(patch=12,stride=3,iterations=128,refinement=40),'R8':dict(patch=8,stride=2,iterations=128,refinement=40)};references={}
for name,ps in params.items():
 m=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);m.setFinestScale(0);m.setPatchSize(ps['patch']);m.setPatchStride(ps['stride']);m.setGradientDescentIterations(ps['iterations']);m.setVariationalRefinementIterations(ps['refinement']);m.setUseMeanNormalization(True);m.setUseSpatialPropagation(True);references[name]=m
cache=get_cache_dir('strong_cache');rows=[];output=OUT/f'{args.output}.json'
if output.exists():
 prior=json.loads(output.read_text());assert prior['signature']==preprocessing_signature();rows=prior['rows']
completed={(r['capture'],r['index']) for r in rows}
for cap in args.captures.split(','):
 d=np.load(get_cache_dir('offline_cache')/f'{cap}_{args.pairs}.npz');meta=json.loads(str(d['meta']))
 for k in np.linspace(0,args.pairs-1,args.samples,dtype=int):
  idx=meta['indices'][k]
  if (cap,idx) in completed:continue
  a,b=d[f'{k}_a'],d[f'{k}_b'];au,bu=np.uint8(a),np.uint8(b);mask=image_mask(a,b);flows={};times={};cp=cache/f'{cap}_{idx}_strong_v2.npz'
  if cp.exists():
   cached=np.load(cp);flows={n:cached[n] for n in references};back=cached['back'];times=json.loads(str(cached['times']))
  else:
   for n,m in references.items():
    t=time.perf_counter();flows[n]=m.calc(au,bu,None);times[n]=(time.perf_counter()-t)*1000
   back=references['R12'].calc(bu,au,None);np.savez_compressed(cp,**flows,back=back,times=np.array(json.dumps(times)))
  ja,jb=jnp.asarray(a),jnp.asarray(b)
  for n,m in models.items():flows[n]=np.asarray(m(ja,jb).block_until_ready())
  h,w=a.shape;yy,xx=np.mgrid[:h,:w].astype('float32');f=flows['R12'];qx=xx+f[...,0];qy=yy+f[...,1];back_warped=cv2.remap(back,qx,qy,cv2.INTER_LINEAR);fb=np.linalg.norm(f+back_warped,axis=-1);reliable=mask&(fb<.5)&(qx>=24)&(qx<w-24)&(qy>=24)&(qy<h-24)
  px,pt=d[f'{k}_px'],d[f'{k}_pt'];valid=cv2.remap(mask.astype('float32'),px[:,0,None].astype('float32'),px[:,1,None].astype('float32'),cv2.INTER_LINEAR)[:,0]>.99;px,pt=px[valid],pt[valid]
  row=dict(capture=cap,index=idx,reference_ms=times,counts={},epe={},tracks={},ncc={},physics={},reference_disagreement={},median_fb=float(np.median(fb[mask])))
  for size in ('full','64','16'):
   fs={n:(f if size=='full' else coarse(f,int(size))) for n,f in flows.items()};masks={key:(v if size=='full' else cv2.resize(v.astype('float32'),(int(size),int(size)),interpolation=cv2.INTER_LINEAR)>.99) for key,v in [('support',mask),('fb_support',reliable)]};row['counts'][size]={n:int(m.sum()) for n,m in masks.items()};row['epe'][size]={};row['tracks'][size]={};row['ncc'][size]={}
   for ref in references:
    row['epe'][size][ref]={n:{mk:float(np.linalg.norm(fs[n]-fs[ref],axis=-1)[m].mean()) if m.any() else None for mk,m in masks.items()} for n in names}
   row['reference_disagreement'][size]={n:float(np.linalg.norm(fs[n]-fs['R12'],axis=-1)[masks['support']].mean()) for n in references if n!='R12'}
   for n,g in fs.items():
    up=g if size=='full' else cv2.resize(g,(w,h),interpolation=cv2.INTER_LINEAR);sample=cv2.remap(up,px[:,0,None].astype('float32'),px[:,1,None].astype('float32'),cv2.INTER_LINEAR)[:,0];row['tracks'][size][n]=float(np.linalg.norm(sample-pt,axis=-1).mean()) if len(px) else None
    if size=='full':
     diag=flow_pair_diagnostics(a,b,g);v=diag['valid']&mask;row['ncc'][size][n]=float(diag['correlation'][v].mean()) if v.any() else None
  for n in ('R12','coarse_13_i4'):
   speed=np.linalg.norm(flows[n],axis=-1);row['physics'][n]=dict(median_speed=float(np.median(speed[mask])),p90_speed=float(np.percentile(speed[mask],90)))
  rows.append(row);result=dict(signature=preprocessing_signature(),updated_unix=time.time(),references=params,models={n:CANDIDATES[n] for n in names},shared_utility=PROVENANCE,method='Native-scale CPU OpenCV DIS with spatial propagation and variational refinement. EPE in source pixels/pair; identical bilinear sampling and same candidate-independent particle support. Additional FB-supported subset is common across candidates. No empty-region scoring, no ground truth. CPU reference uses uint8 quantization of the same inputs.',rows=rows);save_json(output,result);save_json(SITE/f'{args.output}.json',result)
  print(cap,idx,'EPE16 R12', {n:round(row['epe']['16']['R12'][n]['support'],3) for n in names},flush=True)
print('COMPLETE',flush=True)
