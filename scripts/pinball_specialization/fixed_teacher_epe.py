"""Score the original 0.9ms library against the fixed ~2ms multiscale DIS."""
import json,time
import cv2,numpy as np,jax.numpy as jnp
from common import OUT,CANDIDATES,make_dis,coarse,image_mask,save_json,get_cache_dir,preprocessing_signature
names={'A':'budget_p17s9i3','B':'broad_15','C':'budget_p19s11i3','teacher':'coarse_13_i4'};models={k:make_dis(CANDIDATES[n]) for k,n in names.items()};rows=[];examples={}
for cap in ['fixed_return_positive','fixed_counter3_counter']:
 d=np.load(get_cache_dir('offline_cache')/f'{cap}_24.npz');meta=json.loads(str(d['meta']))
 for k,idx in enumerate(meta['indices']):
  a,b=d[f'{k}_a'],d[f'{k}_b'];ja,jb=jnp.asarray(a),jnp.asarray(b);flows={key:np.asarray(m(ja,jb).block_until_ready()) for key,m in models.items()}
  h,w=a.shape;yy,xx=np.mgrid[:h,:w].astype('float32');interior=(xx>=24)&(xx<w-24)&(yy>=24)&(yy<h-24);texture=image_mask(a,b)&interior
  refcache=np.load(get_cache_dir('strong_cache')/f'{cap}_{idx}.npz');f=refcache['R12'];qx=xx+f[...,0];qy=yy+f[...,1];back=cv2.remap(refcache['R12_back'],qx,qy,cv2.INTER_LINEAR);fb=np.linalg.norm(f+back,axis=-1);reliable=texture&(fb<.5)&(qx>=24)&(qx<w-24)&(qy>=24)&(qy<h-24)
  masks={'interior':interior,'texture':texture,'reliable_R12':reliable};row=dict(capture=cap,index=idx,epe={})
  for s in ('full','64','16'):
   fields=flows if s=='full' else {key:coarse(f,int(s)) for key,f in flows.items()};mm=masks if s=='full' else {key:cv2.resize(v.astype('float32'),(int(s),int(s)),interpolation=cv2.INTER_LINEAR)>.99 for key,v in masks.items()};row['epe'][s]={}
   for key in ['A','B','C']:
    err=np.linalg.norm(fields[key]-fields['teacher'],axis=-1);row['epe'][s][key]={m:float(err[mask].mean()) for m,mask in mm.items()}
   if k in (0,12,23):
    for key,f in fields.items():examples[f'{cap}_{k}_{key}_{s}']=f
  rows.append(row)
 print('DONE',cap,flush=True)
summary={}
for cap in ['fixed_return_positive','fixed_counter3_counter']:
 rr=[r for r in rows if r['capture']==cap];summary[cap]={s:{k:{mask:float(np.mean([r['epe'][s][k][mask] for r in rr])) for mask in masks} for k in ['A','B','C']} for s in ['full','64','16']}
result=dict(created_unix=time.time(),pairs_per_regime=24,models={key:dict(name=n,**CANDIDATES[n]) for key,n in names.items()},method='Mean endpoint distance to the fixed coarse_13_i4 DIS estimate. Both fields bilinearly sampled to each output grid; displacement in source pixels/pair. Primary score equally weights all grid centers within a 24-pixel interior border. Texture and independent R12-confidence subsets are sensitivity checks. No physical ground truth.',summary=summary,rows=rows)
save_json(OUT/'fixed_teacher_epe.json',result);save_json(OUT/'site/fixed_teacher_epe.json',result)
np.savez_compressed(OUT/'fixed_teacher_examples.npz',**examples)
print(json.dumps(summary,indent=2),flush=True)
