"""Render current masked replay evidence and Figure-12-style field timelines."""
import argparse,json,time
from pathlib import Path
import cv2,numpy as np,jax.numpy as jnp,yaml
import matplotlib
matplotlib.use('Agg')
from matplotlib import colormaps
from common import OUT,SITE,CANDIDATES,make_dis,coarse,image_mask,get_cache_dir,preprocessing_signature,save_json
from shared_diagnostics import flow_pair_diagnostics,PROVENANCE
p=argparse.ArgumentParser();p.add_argument('--scores',default='crop150_noblur_screen');p.add_argument('--pairs',type=int,default=32);p.add_argument('--a',default='budget_p17s9i3');p.add_argument('--b',default='broad_15');p.add_argument('--c',default=None);p.add_argument('--output',default='current');p.add_argument('--magnitude-limit',type=float);p.add_argument('--vorticity-limit',type=float);args=p.parse_args()
scores=json.loads((OUT/f'{args.scores}.json').read_text());assert scores['preprocessing_signature']==preprocessing_signature()
CANDIDATES.update(scores['params']);selected={'A':args.a,'B':args.b}
if args.c:selected['C']=args.c
models={label:make_dis(CANDIDATES[name]) for label,name in selected.items()}
records=[];all_mags=[];all_curls=[];items=[]
cfg=json.loads((OUT/'camera_config.json').read_text());hom=np.asarray(cfg['homography']);steps=yaml.safe_load((OUT/'preprocessing.yaml').read_text());crop=steps['preprocessing_steps'][0];h,w=crop['target_height'],crop['target_width'];ah,aw=cfg['image_height'],cfg['image_width'];x=int((aw-w)*crop['fraction_h']);y=int((ah-h)*crop['fraction_v']);corners=np.array([[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]],np.float32);projected=cv2.perspectiveTransform(corners,np.linalg.inv(hom))[0];projected[:,1]=ah-projected[:,1]
for cap,meta in scores['captures'].items():
 d=np.load(get_cache_dir('offline_cache')/f'{cap}_{args.pairs}.npz');raw=np.load(OUT/'captures'/f'{cap}.npz');frames=raw['frames'];timestamps=raw['timestamps_ns'];chosen=np.linspace(0,args.pairs-1,5,dtype=int);fieldrow=[];base=f'{args.output}_{cap}__'+('__'.join(selected.values()))+f'__{preprocessing_signature()}'
 first=frames[meta['indices'][0]];gain=255/max(1,float(np.percentile(first,99.8)))
 for name,img in [('acquired',first),('rectified',cv2.warpPerspective(first,hom,(aw,ah)))]:cv2.imwrite(str(SITE/f'{base}_{name}.jpg'),np.flipud(np.uint8(np.clip(img*gain,0,255))))
 for i,k in enumerate(chosen):
  a,b=d[f'{k}_a'],d[f'{k}_b'];mask=image_mask(a,b);idx=meta['indices'][k];flows={label:np.asarray(m(jnp.asarray(a),jnp.asarray(b)).block_until_ready()) for label,m in models.items()}
  entry=dict(base=base,i=i,a=a,b=b,mask=mask,flows=flows);items.append(entry)
  cv2.imwrite(str(SITE/f'{base}_raw_{i}.jpg'),np.flipud(np.uint8(a)))
  overlay=cv2.cvtColor(np.uint8(a),cv2.COLOR_GRAY2BGR);overlay[mask]=np.maximum(overlay[mask],np.array([65,145,30],np.uint8));cv2.imwrite(str(SITE/f'{base}_mask_{i}.jpg'),np.flipud(overlay))
  diagnostics={}
  for label,f in flows.items():
   all_mags.append(np.linalg.norm(f,axis=-1)[mask]);all_curls.append(np.abs(np.gradient(f[...,1],axis=1)-np.gradient(f[...,0],axis=0))[mask]);diagnostics[label]={}
   for size in ('full','64','16'):
    flow=f if size=='full' else coarse(f,int(size));valid=mask.copy() if size=='full' else cv2.resize(mask.astype(np.float32),(int(size),int(size)))>.99;diag=flow_pair_diagnostics(a,b,flow);valid &= diag['valid'];diagnostics[label][size]=dict(ncc=float(diag['correlation'][valid].mean()) if valid.any() else None,count=int(valid.sum()))
  fieldrow.append(dict(time_s=float((timestamps[idx]-timestamps[0])/1e9),index=idx,diagnostics=diagnostics))
 label=cap.replace('crop150_sines1_sine_','').replace('crop150_steady2_','').replace('shear150_crop720_','').replace('_',' ')
 label={'opposingfront':'Front opposite rear pair','opposingback':'Rear pair opposite front','front':'Front cylinder alone'}.get(label,label)
 records.append(dict(name=cap,label=label,base=base,rpm=meta['rpm'][:3],frequency_hz=float(raw['sine_frequency_hz']),amplitudes=raw['sine_amplitude_rpm'].tolist(),pairs=fieldrow,block_gaps=int(np.sum(np.diff(raw['block_ids'])!=1))))
 del frames
maglim=float(np.ceil(np.percentile(np.concatenate(all_mags),99)));curlim=max(.05,float(np.ceil(np.percentile(np.concatenate(all_curls),99)*20)/20))
if args.magnitude_limit is not None:maglim=args.magnitude_limit
if args.vorticity_limit is not None:curlim=args.vorticity_limit
for entry in items:
 base,i=entry['base'],entry['i'];payload={}
 for label,f in entry['flows'].items():
  for size in ('full','64','16'):
   g=f if size=='full' else coarse(f,int(size));payload[f'{label}_{size}']=g;spacing=(h/g.shape[0],w/g.shape[1]);curl=np.gradient(g[...,1],spacing[1],axis=1)-np.gradient(g[...,0],spacing[0],axis=0)
   for quantity,array,cmap,lo,hi in [('magnitude',np.linalg.norm(g,axis=-1),'turbo',0,maglim),('vorticity',curl,'RdBu_r',-curlim,curlim)]:
    rgb=np.uint8(colormaps[cmap](np.clip((np.flipud(array)-lo)/(hi-lo),0,1))[...,:3]*255);rgb=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(SITE/f'{base}_{label}_{size}_{quantity}_{i}.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
 np.savez_compressed(SITE/f'{base}_fields_{i}.npz',**payload)
summary={}
for cap in scores['captures']:
 summary[cap]={}
 for name in scores['params']:
  rows=[r for r in scores['rows'] if r['capture']==cap and r['candidate']==name]
  if rows:summary[cap][name]={key:float(np.mean([r[key] for r in rows])) for key in ['epe_full','epe_64','epe_16','tracks_full','tracks_64','tracks_16']}|{'pairs':len(rows),'p95_ms':float(np.percentile([t for r in rows for t in r['times_ms']],95)),'support_full':float(np.mean([r['counts']['full'] for r in rows])),'support_16':float(np.mean([r['counts']['16'] for r in rows])),'support_64':float(np.mean([r['counts']['64'] for r in rows]))}
report=dict(updated_unix=time.time(),signature=preprocessing_signature(),preprocessing=steps,working_shape=[h,w],selected=selected,params=scores['params'],teacher=scores['teacher'],regimes=records,summary=summary,provenance=PROVENANCE,limits=dict(magnitude=maglim,vorticity=curlim),roi=dict(width=aw,height=ah,x=x,y=ah-y-h,width_crop=w,height_crop=h,projected_polygon=projected.tolist()),finding='Replayed the same recorded image pairs using the current crop. A, B, and fixed C see identical input images and use common color limits. Quality and timing comparisons are specific to this crop.',timing_note='Exploratory replay p95 only; synchronized estimator calls with resident GPU inputs. Preprocessing, transfers, and optional CPU diagnostics are outside this budget. A fair interleaved timing check is pending.')
save_json(SITE/f'{args.output}.json',report);save_json(OUT/f'{args.output}_report.json',report)
print('PUBLISHED',args.output,'pairs',len(items),'limits',report['limits'],flush=True)
