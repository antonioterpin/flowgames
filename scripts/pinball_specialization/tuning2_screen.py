"""Full-crop complementary DIS search on shared recordings; no hardware access."""
import argparse,json,time
import cv2,numpy as np,jax,jax.numpy as jnp
from common import OUT,SITE,CANDIDATES,make_dis,coarse,image_mask,save_json,get_cache_dir,preprocessing_signature,residual
P={}
for level,levels,patch,stride,iters in [(0,1,7,5,8),(0,1,9,5,8),(0,1,9,7,6),(0,1,13,7,8),(0,1,13,9,6),(0,2,7,5,4),(0,2,9,7,6),(0,2,13,9,4),(1,1,7,3,8),(1,1,9,4,8),(1,2,9,5,6),(1,2,13,7,6),(1,3,7,5,6),(1,3,9,5,6),(1,3,13,7,6),(2,2,9,4,8),(2,1,13,5,8)]:
 n=f'L{level}n{levels}_p{patch}s{stride}i{iters}';P[n]=dict(start_level=level,levels=levels,patch_size=patch,patch_stride=stride,grad_desc_iters=iters)
for level,levels,patch,stride,iters in [(1,2,11,7,4),(1,2,13,7,3),(1,2,13,9,3),(1,2,17,9,3),(1,2,19,11,3),(1,3,13,9,4),(2,2,13,7,4),(2,1,9,3,8),(2,1,11,4,8),(1,1,13,5,4),(1,1,15,5,6),(0,1,19,11,8)]:
 n=f'L{level}n{levels}_p{patch}s{stride}i{iters}';P[n]=dict(start_level=level,levels=levels,patch_size=patch,patch_stride=stride,grad_desc_iters=iters)
for level,levels,patch,stride,iters in [(0,1,9,9,4),(0,1,13,13,4),(1,1,9,7,4),(1,1,11,9,4),(1,1,13,9,4),(1,1,13,11,6),(1,1,17,13,4),(1,2,13,11,3),(1,2,17,13,3)]:
 n=f'L{level}n{levels}_p{patch}s{stride}i{iters}';P[n]=dict(start_level=level,levels=levels,patch_size=patch,patch_stride=stride,grad_desc_iters=iters)
for level,levels,patch,stride,iters in [(0,1,19,11,16),(0,1,19,11,32),(0,2,19,13,4),(0,2,19,15,4),(0,2,19,13,2)]:
 n=f'L{level}n{levels}_p{patch}s{stride}i{iters}';P[n]=dict(start_level=level,levels=levels,patch_size=patch,patch_stride=stride,grad_desc_iters=iters)
P.update({n:CANDIDATES[n] for n in ['local_13_i6','coarse_13_i4','budget_p13s7i6','local_15','coarse_9']})
P['fixed_C']=dict(patch_size=13,patch_stride=6,grad_desc_iters=4,levels=1,start_level=1)
p=argparse.ArgumentParser();p.add_argument('--captures',default='');p.add_argument('--candidates',default=','.join(P));p.add_argument('--samples',type=int,default=4);p.add_argument('--output',default='tuning2_screen');args=p.parse_args()
output=OUT/f'{args.output}.json';cached=get_cache_dir('offline_cache');refcache=get_cache_dir('roi_common_cache');inputs=[];caps={}
for path in sorted(cached.glob('*_32.npz')):
 cap=path.stem[:-3]
 if args.captures and cap not in args.captures.split(','):continue
 d=np.load(path);meta=json.loads(str(d['meta']));assert meta['rpm'][3:]==[-200,200]
 candidates=[k for k in np.linspace(0,31,8,dtype=int) if (refcache/f"{cap}_{meta['indices'][k]}.npz").exists()]
 if len(candidates)<4:continue
 selected=[candidates[i] for i in np.linspace(0,len(candidates)-1,min(args.samples,len(candidates)),dtype=int)]
 caps[cap]=meta
 for k in selected:
  idx=meta['indices'][k];a,b=d[f'{k}_a'],d[f'{k}_b'];f=np.load(refcache/f'{cap}_{idx}.npz')['flow'];mask=image_mask(a,b);refs={};masks={}
  for s in ['full','64','16']:
   refs[s]=f if s=='full' else coarse(f,int(s));masks[s]=mask if s=='full' else cv2.resize(mask.astype('float32'),(int(s),int(s)))>.99
  px,pt=d[f'{k}_px'],d[f'{k}_pt'];v=cv2.remap(mask.astype('float32'),px[:,0,None].astype('float32'),px[:,1,None].astype('float32'),cv2.INTER_LINEAR)[:,0]>.99;px,pt=px[v],pt[v]
  xy,rf=d[f'{k}_xy'],d[f'{k}_ref'];v=cv2.remap(mask.astype('float32'),xy[:,0,None].astype('float32'),xy[:,1,None].astype('float32'),cv2.INTER_LINEAR)[:,0]>.99;xy,rf=xy[v],rf[v]
  speeds=np.linalg.norm(f,axis=-1)[mask];fx=np.gradient(f,axis=1);fy=np.gradient(f,axis=0);shear=np.sqrt((fx[...,0]-fy[...,1])**2+(fy[...,0]+fx[...,1])**2)[mask]
  inputs.append(dict(cap=cap,idx=idx,a=a,b=b,ja=jnp.asarray(a),jb=jnp.asarray(b),refs=refs,masks=masks,px=px,pt=pt,xy=xy,rf=rf,physics=dict(speed_median=float(np.median(speeds)),speed_p90=float(np.percentile(speeds,90)),shear_p90=float(np.percentile(shear,90)))))
 print('INPUT',cap,len(selected),flush=True)
rows=[]
if output.exists():
 prev=json.loads(output.read_text());assert prev['signature']==preprocessing_signature();rows=prev['rows']
completed={(r['candidate'],r['capture'],r['index']) for r in rows}
for name in args.candidates.split(','):
 if all((name,q['cap'],q['idx']) in completed for q in inputs):continue
 m=make_dis(P[name]);print('COMPILE',name,flush=True)
 for _ in range(10):m(inputs[0]['ja'],inputs[0]['jb']).block_until_ready()
 for q in inputs:
  if (name,q['cap'],q['idx']) in completed:continue
  times=[]
  for _ in range(3):
   start=time.perf_counter_ns();f=m(q['ja'],q['jb']);f.block_until_ready();times.append((time.perf_counter_ns()-start)/1e6)
  f=np.asarray(f);row=dict(candidate=name,capture=q['cap'],index=q['idx'],times_ms=times,counts={s:int(v.sum()) for s,v in q['masks'].items()},physics=q['physics'],epe={},tracks={},correlation_displacement={},ncc={})
  for s in ['full','64','16']:
   pred=f if s=='full' else coarse(f,int(s));mask=q['masks'][s];row['epe'][s]=float(np.linalg.norm(pred-q['refs'][s],axis=-1)[mask].mean()) if mask.any() else None
   up=pred if s=='full' else cv2.resize(pred,(q['a'].shape[1],q['a'].shape[0]))
   for key,points,truth in [('tracks',q['px'],q['pt']),('correlation_displacement',q['xy'],q['rf'])]:
    fv=cv2.remap(up,points[:,0,None].astype('float32'),points[:,1,None].astype('float32'),cv2.INTER_LINEAR)[:,0];row[key][s]=float(np.linalg.norm(fv-truth,axis=-1).mean()) if len(points) else None
   row['ncc'][s]=residual(q['a'],q['b'],up,q['masks']['full'])['ncc']
  rows.append(row)
 save_json(output,dict(signature=preprocessing_signature(),params=P,captures=caps,rows=rows,method='Common native OpenCV DIS R12 (patch12 stride3 iterations64 refinement20) is a proxy reference, not ground truth. Same particle mask for all candidates. Native and bilinear64/16 preserve source pixels per 2.5ms pair. Tracks are FB-filtered pyramidal LK. Correlation displacement uses independent local template matching. Timing is preliminary estimator-only synchronized resident GPU input, not final budget qualification.',updated_unix=time.time()))
 print('DONE',name,'p95',round(float(np.percentile([t for r in rows if r['candidate']==name for t in r['times_ms']],95)),3),flush=True)
 del m;jax.clear_caches()
print('COMPLETE',len(rows),flush=True)
