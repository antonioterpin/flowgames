"""Survey fixed 256px windows with one common DIS and physically interpretable gradients."""
import argparse,json,time
from pathlib import Path
import cv2,numpy as np
from common import OUT,get_cache_dir,preprocessing_signature,image_mask,save_json
p=argparse.ArgumentParser();p.add_argument('--captures',required=True);p.add_argument('--pairs',type=int,default=32);p.add_argument('--samples',type=int,default=8);args=p.parse_args()
sig=preprocessing_signature();dest=OUT/'roi_study'/sig;dest.mkdir(parents=True,exist_ok=True);cache=get_cache_dir('roi_common_cache');strongcache=get_cache_dir('strong_cache')
params=dict(implementation='OpenCV DIS',finest_scale=0,patch_size=12,patch_stride=3,gradient_iterations=64,variational_refinement_iterations=20,use_mean_normalization=True,use_spatial_propagation=True,threads=1)
model=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);model.setFinestScale(0);model.setPatchSize(12);model.setPatchStride(3);model.setGradientDescentIterations(64);model.setVariationalRefinementIterations(20);model.setUseMeanNormalization(True);model.setUseSpatialPropagation(True)
side=256;dt=.0025;rows=[]
for cap in args.captures.split(','):
 target=dest/f'{cap}.json'
 if target.exists():print('EXISTS',cap,flush=True);continue
 data=np.load(get_cache_dir('offline_cache')/f'{cap}_{args.pairs}.npz');meta=json.loads(str(data['meta']));a=data['0_a'];h,w=a.shape
 xs=sorted(set(list(range(0,w-side+1,64))+[w-side]));ys=sorted(set(list(range(0,h-side+1,64))+[h-side]));regions=[dict(x=x,y=y,width=side,height=side,display_y=h-y-side) for y in ys for x in xs]
 yy,xx=np.mgrid[:16,:16];xx=(xx.ravel()+.5)*16-side/2;yy=(yy.ravel()+.5)*16-side/2;design=np.column_stack([np.ones(256),xx,yy]);samples=[]
 for k in np.linspace(0,args.pairs-1,args.samples,dtype=int):
  idx=meta['indices'][k];a,b=data[f'{k}_a'],data[f'{k}_b'];cp=cache/f'{cap}_{idx}.npz';sp=strongcache/f'{cap}_{idx}_strong_v2.npz'
  if cp.exists():cached=np.load(cp);f=cached['flow'];ms=float(cached['ms'])
  elif sp.exists():cached=np.load(sp);f=cached['R12'];ms=json.loads(str(cached['times']))['R12'];np.savez_compressed(cp,flow=f,ms=ms)
  else:
   t=time.perf_counter();f=model.calc(np.uint8(a),np.uint8(b),None);ms=(time.perf_counter()-t)*1000;np.savez_compressed(cp,flow=f,ms=ms)
  mask=image_mask(a,b);stats=[]
  for roi in regions:
   x,y=roi['x'],roi['y'];u=f[y:y+side,x:x+side];m=mask[y:y+side,x:x+side].astype('float32');weights=cv2.resize(m,(16,16),interpolation=cv2.INTER_AREA);avg=cv2.resize(u*m[...,None],(16,16),interpolation=cv2.INTER_AREA)/(weights[...,None]+1e-12);weights=weights.ravel();weights[weights<.05]=0
   root=np.sqrt(weights);coef=np.linalg.lstsq(design*root[:,None],avg.reshape(-1,2)*root[:,None],rcond=None)[0];J=coef[1:].T;deviator=J-np.eye(2)*np.trace(J)/2;gradient_change=side/np.sqrt(12)*float(np.linalg.norm(deviator));rot=(J[1,0]-J[0,1])/2/dt;shear=np.sqrt((J[0,0]-J[1,1])**2+(J[0,1]+J[1,0])**2)/dt
   fitted=design@coef;resid=np.sqrt(np.sum(weights*np.sum((avg.reshape(-1,2)-fitted)**2,axis=1))/(weights.sum()+1e-12))
   stats.append(dict(variation_px=gradient_change,rotation_per_s=float(rot),shear_per_s=float(shear),divergence_per_s=float(np.trace(J)/dt),coverage=float(m.mean()),supported_cells=int((weights>.05).sum()),bulk_dx=float(coef[0,0]),bulk_dy=float(coef[0,1]),nonlinear_residual_px=float(resid)))
  samples.append(dict(cache_index=int(k),index=idx,reference_ms=ms,regions=stats));print('SURVEY',cap,idx,flush=True)
 summary=[{key:float(np.median([s['regions'][i][key] for s in samples])) for key in samples[0]['regions'][0]} for i in range(len(regions))]
 raw=np.load(OUT/'captures'/f'{cap}.npz')
 result=dict(signature=sig,capture=cap,frequency_hz=float(raw['sine_frequency_hz']),amplitudes=raw['sine_amplitude_rpm'].tolist(),working_shape=[h,w],rpm=meta['rpm'],model=params,regions=regions,summary=summary,samples=samples,method='One common native-scale DIS. Interest is coherent shear/rotation across a 256px window: fit an affine velocity field to particle-supported area-averaged 16×16 cells. Uniform translation is excluded. variation_px is RMS velocity variation of the fitted traceless gradient across the square; rotation and shear rates use the 2.5 ms pair interval. This survey fit is separate from the native/64/16 displayed flow fields. No ground-truth quality claims.')
 save_json(target,result);print('SAVED',target.name,flush=True)
save_json(dest/'protocol.json',dict(signature=sig,model=params,roi_shape=[256,256],input='Parent crop 768x720 at displayed left255 top20. Intensity cap n=3, no blur.',created_unix=time.time()))
