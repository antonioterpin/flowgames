"""Offline dense DIS pseudo-reference audit; all references are explicitly not GT."""
import argparse,json,time
import cv2,numpy as np,jax.numpy as jnp
from common import OUT,CANDIDATES,make_dis,preprocess,short_pair_indices,coarse,image_mask,save_json,get_cache_dir,preprocessing_signature
from reference import reference,particle_tracks
p=argparse.ArgumentParser();p.add_argument('--captures',default='fixed_return_positive,fixed_counter3_counter');p.add_argument('--pairs',type=int,default=24);p.add_argument('--models',default='A:budget_p17s9i3,B:broad_15');p.add_argument('--output',default='strong_dis_audit');args=p.parse_args()
REFS={'R12':dict(patch=12,stride=3,gradient_iterations=64,refinement_iterations=20),'R12_more':dict(patch=12,stride=3,gradient_iterations=128,refinement_iterations=40),'R8':dict(patch=8,stride=2,gradient_iterations=128,refinement_iterations=40)}
def model_cv(params):
 m=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);m.setFinestScale(0);m.setPatchSize(params['patch']);m.setPatchStride(params['stride']);m.setGradientDescentIterations(params['gradient_iterations']);m.setVariationalRefinementIterations(params['refinement_iterations']);m.setUseMeanNormalization(True);m.setUseSpatialPropagation(True)
 return m
refs={n:model_cv(p) for n,p in REFS.items()};names=dict(x.split(':') for x in args.models.split(','));models={k:make_dis(CANDIDATES[v]) for k,v in names.items()}
cache=get_cache_dir('strong_cache');cache.mkdir(exist_ok=True);output=OUT/f'{args.output}.json';rows=[];capture_meta={}
if output.exists():rows=json.loads(output.read_text())['rows']
completed={(r['capture'],r['index']) for r in rows}
def sparse_scores(flow,xy,ref,px,pt):
 scores={}
 for size in ('full',16,64):
  f=flow if size=='full' else cv2.resize(coarse(flow,size),(flow.shape[1],flow.shape[0]),interpolation=cv2.INTER_LINEAR)
  scores[f'corr_{size}']=float(np.mean(np.linalg.norm(f[xy[:,1],xy[:,0]]-ref,axis=-1)))
  sampled=cv2.remap(f,px[:,0].astype('float32')[:,None],px[:,1].astype('float32')[:,None],cv2.INTER_LINEAR)[:,0]
  scores[f'tracks_{size}']=float(np.mean(np.linalg.norm(sampled-pt,axis=-1)))
 return scores
for name in args.captures.split(','):
 d=np.load(OUT/'captures'/f'{name}.npz');assert d['command_rpm'][3:].tolist()==[-200,200]
 eligible,pairing=short_pair_indices(d);indices=eligible[np.linspace(0,len(eligible)-1,args.pairs,dtype=int)];capture_meta[name]=dict(pairing=pairing,command_rpm=d['command_rpm'].tolist())
 for idx in indices:
  if (name,int(idx)) in completed:continue
  a,b=[preprocess(x) for x in d['frames'][idx:idx+2]];au,bu=[np.uint8(np.clip(x,0,255)) for x in (a,b)]
  xy,ref,_=reference(a,b);px,pt=particle_tracks(a,b);flows={};times={};cp=cache/f'{name}_{idx}.npz'
  if cp.exists():
   cached=np.load(cp);flows={key:cached[key] for key in (*REFS,'R12_back')};times=json.loads(str(cached['times']))
  else:
   for key,m in refs.items():
    t=time.perf_counter();flows[key]=m.calc(au,bu,None);times[key]=(time.perf_counter()-t)*1000
   flows['R12_back']=refs['R12'].calc(bu,au,None)
   np.savez_compressed(cp,**flows,times=np.array(json.dumps(times)))
  for key,m in models.items():
   ja,jb=jnp.asarray(a),jnp.asarray(b);flows[key]=np.asarray(m(ja,jb).block_until_ready())
  h,w=a.shape;yy,xx=np.mgrid[:h,:w].astype('float32');f=flows['R12'];qx=xx+f[...,0];qy=yy+f[...,1]
  back=cv2.remap(flows['R12_back'],qx,qy,cv2.INTER_LINEAR);fb=np.linalg.norm(f+back,axis=-1)
  interior=(xx>=24)&(xx<w-24)&(yy>=24)&(yy<h-24)
  reliable=interior&image_mask(a,b)&(fb<.5)&(qx>=24)&(qx<w-24)&(qy>=24)&(qy<h-24)
  row=dict(capture=name,index=int(idx),reference_times_ms=times,reliable_fraction=float(reliable[interior].mean()),reference_median_fb=float(np.median(fb[interior])),epe={},reference_disagreement={},diagnostics={},physics={})
  for r in REFS:
   row['diagnostics'][r]=sparse_scores(flows[r],xy,ref,px,pt)
   row['epe'][r]={}
   for size in ('full',16,64):
    fr=flows[r] if size=='full' else coarse(flows[r],size)
    masks={'interior':interior,'reliable':reliable} if size=='full' else {k:cv2.resize(v.astype('float32'),(size,size),interpolation=cv2.INTER_LINEAR)>.99 for k,v in [('interior',interior),('reliable',reliable)]}
    row['epe'][r][str(size)]={}
    for key in models:
     fc=flows[key] if size=='full' else coarse(flows[key],size);e=np.linalg.norm(fc-fr,axis=-1)
     row['epe'][r][str(size)][key]={k:float(e[mask].mean()) for k,mask in masks.items()}
    if r!='R12':
     base=flows['R12'] if size=='full' else coarse(flows['R12'],size)
     row['reference_disagreement'][f'{r}_{size}']=float(np.linalg.norm(fr-base,axis=-1)[masks['interior']].mean())
   speed=np.linalg.norm(flows[r],axis=-1);smooth=cv2.GaussianBlur(flows[r],(0,0),3)
   gx=np.gradient(smooth,axis=1);gy=np.gradient(smooth,axis=0);grad=np.sqrt(np.sum(gx*gx+gy*gy,axis=-1));mask=reliable
   row['physics'][r]=dict(median_speed=float(np.median(speed[mask])),p90_speed=float(np.percentile(speed[mask],90)),rms_speed=float(np.sqrt(np.mean(speed[mask]**2))),median_gradient=float(np.median(grad[mask])),p90_gradient=float(np.percentile(grad[mask],90)))
   for sigma in (8,16,32):
    hp=flows[r]-cv2.GaussianBlur(flows[r],(0,0),sigma);row['physics'][r][f'highpass_rms_sigma{sigma}']=float(np.sqrt(np.mean(np.sum(hp[mask]**2,axis=-1))))
  for k in models:row['diagnostics'][k]=sparse_scores(flows[k],xy,ref,px,pt)
  rows.append(row);save_json(output,dict(updated_unix=time.time(),captures=capture_meta,models={k:dict(name=n,**CANDIDATES[n]) for k,n in names.items()},references=REFS,reference_common=dict(implementation='OpenCV DIS',finest_scale=0,use_mean_normalization=True,use_spatial_propagation=True,threads=1,variational_alpha=refs['R12'].getVariationalRefinementAlpha(),variational_delta=refs['R12'].getVariationalRefinementDelta(),variational_gamma=refs['R12'].getVariationalRefinementGamma()),method='EPE between identically bilinearly sampled candidate and reference fields, source pixels/pair. Interior excludes 24 px. Reliable subset additionally uses primary-reference forward/backward <0.5 px and fixed texture mask. No ground truth.',rows=rows))
  print('DONE',name,int(idx),'reliable',round(row['reliable_fraction'],3),'R12 full',[round(row['epe']['R12']['full'][k]['interior'],4) for k in models],flush=True)
print('COMPLETE',flush=True)
