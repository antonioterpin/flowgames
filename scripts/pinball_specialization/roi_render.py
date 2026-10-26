"""Estimate and visualize each fixed ROI independently with the same common DIS."""
import argparse,json,time
import cv2,numpy as np
from matplotlib import colormaps
from common import OUT,SITE,get_cache_dir,preprocessing_signature,coarse,image_mask,save_json,make_dis,CANDIDATES
p=argparse.ArgumentParser();p.add_argument('--captures',default='');p.add_argument('--kind',default='survey');p.add_argument('--expected-rois',default='');p.add_argument('--scope',choices=['roi','full'],default='roi');p.add_argument('--selection',default='frozen_selection_before_validation.json');p.add_argument('--jax-model',default='');p.add_argument('--same-support',action='store_true');p.add_argument('--samples',type=int,choices=[8,32],default=8);args=p.parse_args();sig=preprocessing_signature();study=OUT/'roi_study'/sig;selection=json.loads((study/args.selection).read_text());captures=args.captures.split(',') if args.captures else [r['capture'] for r in selection['selected']];cache=get_cache_dir('roi_local_cache');rois=[r['region'] for r in selection['selected']]
m=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);m.setFinestScale(0);m.setPatchSize(12);m.setPatchStride(3);m.setGradientDescentIterations(64);m.setVariationalRefinementIterations(20);m.setUseMeanNormalization(True);m.setUseSpatialPropagation(True)
records=[];plots=[];dt=.0025
if args.jax_model:
 import jax.numpy as jnp
 jm=make_dis(CANDIDATES[args.jax_model]);cache=get_cache_dir('roi_gpu_cache')/args.jax_model;cache.mkdir(exist_ok=True)
 compiled_shapes=set()
 def estimate_jax(a,b,path):
  if path.exists():
   v=np.load(path);return v['flow'],float(v['ms'])
  ja,jb=jnp.asarray(a),jnp.asarray(b);ja.block_until_ready();jb.block_until_ready()
  if a.shape not in compiled_shapes:
   for _ in range(5):jm(ja,jb).block_until_ready()
   compiled_shapes.add(a.shape)
  tick=time.perf_counter();v=jm(ja,jb);v.block_until_ready();ms=(time.perf_counter()-tick)*1000;f=np.asarray(v)
  np.savez_compressed(path,flow=f,ms=ms);return f,ms


def characterize(flow,mask):
 h,w=flow.shape[:2];yy,xx=np.mgrid[:h,:w].astype(float);xx=(xx.ravel()+.5)*256/w-128;yy=(yy.ravel()+.5)*256/h-128;X=np.column_stack([np.ones(h*w),xx,yy]);valid=mask.ravel();coef=np.linalg.lstsq(X[valid],flow.reshape(-1,2)[valid],rcond=None)[0];J=coef[1:].T;dev=J-np.eye(2)*np.trace(J)/2
 return dict(variation_px=float(256/np.sqrt(12)*np.linalg.norm(dev)),rotation_per_s=float(-(J[1,0]-J[0,1])/2/dt),shear_per_s=float(np.sqrt((J[0,0]-J[1,1])**2+(J[0,1]+J[1,0])**2)/dt),divergence_per_s=float(np.trace(J)/dt),bulk_dx=float(coef[0,0]),bulk_dy=float(coef[0,1]),points=int(valid.sum()))
for motor_index,cap in enumerate(captures):
 d=np.load(get_cache_dir('offline_cache')/f'{cap}_32.npz');meta=json.loads(str(d['meta']));raw=np.load(OUT/'captures'/f'{cap}.npz');timestamps=raw['timestamps_ns'];sample_k=np.linspace(0,31,args.samples,dtype=int);display_slots=[list(sample_k).index(k) for k in (0,13,31)];samples=[];base=f'roi_{sig}_{args.kind}_{cap}'
 first=d['0_a'];context=np.repeat(np.uint8(np.flipud(first))[...,None],3,axis=-1);colors=[(245,166,67),(85,214,237),(196,138,255)]
 for q,r in enumerate(rois):
  x,y=r['x'],r['display_y'];cv2.rectangle(context,(x,y),(x+256,y+256),colors[q],3);cv2.putText(context,f'R{q+1}',(x+8,y+27),cv2.FONT_HERSHEY_SIMPLEX,.8,colors[q],2)
 cv2.imwrite(str(SITE/f'{base}_context.jpg'),cv2.cvtColor(context,cv2.COLOR_RGB2BGR))
 for si,k in enumerate(sample_k):
  idx=meta['indices'][k];a,b=d[f'{k}_a'],d[f'{k}_b'];parent_mask=image_mask(a,b);sample=dict(index=idx,cache_index=int(k),time_s=float((timestamps[idx]-timestamps[0])/1e9),regions=[])
  if args.jax_model and args.scope=='full':parent_flow,parent_ms=estimate_jax(a,b,cache/f'{cap}_{idx}_full.npz')
  for ri,r in enumerate(rois):
   x,y=r['x'],r['y'];aa=a[y:y+256,x:x+256].copy();bb=b[y:y+256,x:x+256].copy();mask=image_mask(aa,bb);cp=cache/f'{cap}_{idx}_roi{ri+1}_x{x}y{y}.npz'
   if args.jax_model and args.scope=='full':
    f=parent_flow[y:y+256,x:x+256].copy();ms=parent_ms;mask=parent_mask[y:y+256,x:x+256]
   elif args.jax_model:
    f,ms=estimate_jax(aa,bb,cp)
   elif args.scope=='full':
    v=np.load(get_cache_dir('roi_common_cache')/f'{cap}_{idx}.npz');f=v['flow'][y:y+256,x:x+256].copy();ms=float(v['ms']);mask=parent_mask[y:y+256,x:x+256]
   elif cp.exists():v=np.load(cp);f=v['flow'];ms=float(v['ms'])
   else:
    t=time.perf_counter();f=m.calc(np.uint8(aa),np.uint8(bb),None);ms=(time.perf_counter()-t)*1000;np.savez_compressed(cp,flow=f,ms=ms)
   metrics={};grid_metrics={};fields={};masks={}
   for size in ('full','64','16'):
    g=f if size=='full' else coarse(f,int(size));valid=mask if size=='full' else cv2.resize(mask.astype('float32'),(int(size),int(size)))>.99;grid_metrics[size]=characterize(g,valid);metrics[size]=characterize(g if size=='full' else cv2.resize(g,(256,256),interpolation=cv2.INTER_LINEAR),mask) if args.same_support else grid_metrics[size];fields[size]=g;masks[size]=valid
   sample['regions'].append(dict(label=f'R{ri+1}',time_ms=ms,metrics=metrics,grid_sample_metrics=grid_metrics))
   if si in display_slots:
    frame_slot=display_slots.index(si);prefix=f'{base}_R{ri+1}_{frame_slot}';cv2.imwrite(str(SITE/f'{prefix}_raw.jpg'),np.uint8(np.flipud(aa)));plots.append(dict(prefix=prefix,fields=fields,masks=masks,bulk=np.array([metrics['full']['bulk_dx'],metrics['full']['bulk_dy']]),aa=aa,bb=bb));np.savez_compressed(SITE/f'{prefix}_fields.npz',**fields)
  samples.append(sample)
 summary={size:[{key:float(np.median([s['regions'][ri]['metrics'][size][key] for s in samples])) for key in samples[0]['regions'][ri]['metrics'][size]} for ri in range(3)] for size in ('full','64','16')}
 winners={size:[int(np.argmax([r['metrics'][size]['variation_px'] for r in s['regions']]))+1 for s in samples] for size in ('full','64','16')}
 records.append(dict(capture=cap,base=base,label=cap.rsplit('_',1)[-1],rpm=meta['rpm'],expected_roi=int(args.expected_rois.split(',')[motor_index]) if args.expected_rois else motor_index+1,summary=summary,winners=winners,samples=samples,times=[samples[i]['time_s'] for i in display_slots]))
 print('ROI',args.kind,cap,'variation native/64/16',[[round(q['variation_px'],3) for q in summary[size]] for size in ('full','64','16')],flush=True)
# Common fixed color ranges across ROIs, drives, resolutions, and validation.
limits=dict(speed=6.,perturbation=3.,vorticity=30.)
for item in plots:
 for size,f in item['fields'].items():
  valid=item['masks'][size];delta=f-item['bulk'];spacing=256/f.shape[0];curl=-(np.gradient(f[...,1],spacing,axis=1)-np.gradient(f[...,0],spacing,axis=0))/dt
  for quantity,array,cmap,lo,hi in [('speed',np.linalg.norm(f,axis=-1),'turbo',0,6),('perturbation',np.linalg.norm(delta,axis=-1),'turbo',0,3),('vorticity',curl,'RdBu_r',-30,30)]:
   rgb=np.uint8(colormaps[cmap](np.clip((np.flipud(array)-lo)/(hi-lo),0,1))[...,:3]*255);rgb=cv2.resize(rgb,(512,512),interpolation=cv2.INTER_NEAREST)
   if quantity!='vorticity':
    v=delta if quantity=='perturbation' else f;small=cv2.resize(v,(16,16),interpolation=cv2.INTER_LINEAR);supported=cv2.resize(valid.astype('float32'),(16,16))>.99;small=np.flipud(small);supported=np.flipud(supported)
    for y in range(16):
     for x in range(16):
      if not supported[y,x]:continue
      u,v=small[y,x];start=(int((x+.5)*32),int((y+.5)*32));end=(int(start[0]+u*16),int(start[1]-v*16));cv2.arrowedLine(rgb,start,end,(245,245,245),1,cv2.LINE_AA,tipLength=.2)
   cv2.imwrite(str(SITE/f"{item['prefix']}_{size}_{quantity}.png"),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
report=dict(signature=sig,kind=args.kind,scope=args.scope,selection=selection,model=selection['common_dis'],records=records,limits=limits,method='The same common OpenCV DIS is run independently on each 256×256 image pair, cropped after parent no-blur intensity-capping preprocessing. Native output and bilinear 64×64/16×16 output preserve source pixels/pair. Bright-region masks exclude a 24px ROI border for characterization. Coherent shear/rotation is fitted to each displayed resolution; uniform translation is removed for perturbation views. Arrows are 8× actual displacements in source coordinates. Rotation sign is in the vertically reflected display coordinates.',reference_interval_ms=2.5)
if args.scope=='full':report['method']='The same common DIS is run once on the full 768×720 parent crop, then the fixed 256×256 regions are extracted. This retains common surrounding context and includes image-supported pixels up to ROI boundaries; only the parent-image border is excluded. Native ROI fields and bilinear 64×64/16×16 fields preserve source pixels per pair. Arrows are 8× actual displacement; perturbation views remove uniform drift. Reported timing is for the full parent estimate.'
if args.jax_model:
 report['model']=dict(implementation='FlowGym JAX DIS',name=args.jax_model,**CANDIDATES[args.jax_model],var_refine_iters=0,temporal_propagation=False)
 report['method']=report['method'].replace('OpenCV DIS','FlowGym JAX DIS')+' Timing samples are synchronized warmed estimator-only GPU calls, excluding common preprocessing, transfers and any ROI selector; use the separate interleaved benchmark for budget claims.'
report['engine']='jax' if args.jax_model else 'opencv'
report['same_support']=args.same_support
if args.same_support:report['method']+=' For cross-resolution comparison, each reduced field is bilinearly reconstructed at native pixel coordinates and characterized using the identical native particle mask. This fixes evaluation locations across native/64/16. The former fit on supported reduced-grid nodes is retained separately as grid_sample_metrics; rendered fields are unchanged.'
save_json(study/f'{args.kind}_render.json',report);save_json(SITE/f'roi_{args.kind}.json',report);print('PUBLISHED',args.kind,flush=True)
