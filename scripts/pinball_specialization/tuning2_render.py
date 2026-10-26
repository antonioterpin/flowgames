"""Compare frozen full-crop tunings and a slow reference on shared recordings."""
import argparse,json,time
import cv2,numpy as np,jax.numpy as jnp
from matplotlib import colormaps
from common import OUT,SITE,make_dis,coarse,image_mask,get_cache_dir,preprocessing_signature,save_json
p=argparse.ArgumentParser();p.add_argument('--captures',required=True);args=p.parse_args()
frozen=json.loads((OUT/'tuning2_frozen_candidate.json').read_text());sig=preprocessing_signature();assert sig==frozen['signature'];frozen['selected']['D']='L0n2_p19s13i2';frozen['params']['L0n2_p19s13i2']=json.loads((OUT/'tuning2_ablation.json').read_text())['params']['L0n2_p19s13i2'];models={label:make_dis(frozen['params'][n]) for label,n in frozen['selected'].items()};cache=get_cache_dir('tuning2_fields');refcache=get_cache_dir('roi_common_cache');records=[]
ref=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);ref.setFinestScale(0);ref.setPatchSize(12);ref.setPatchStride(3);ref.setGradientDescentIterations(64);ref.setVariationalRefinementIterations(20);ref.setUseMeanNormalization(True);ref.setUseSpatialPropagation(True)
limits={'magnitude':6.,'vorticity':.4};samples_k=np.linspace(0,31,8,dtype=int);display_slots=[0,3,7];speed_bins=[0,1,2,3,4,6,100]
for cap in args.captures.split(','):
 d=np.load(get_cache_dir('offline_cache')/f'{cap}_32.npz');meta=json.loads(str(d['meta']));raw=np.load(OUT/'captures'/f'{cap}.npz');ts=raw['timestamps_ns'];base=f'tuning2_{sig}_{cap}';sample_rows=[];pairs=[]
 for sample_slot,k in enumerate(samples_k):
  idx=meta['indices'][k];a,b=d[f'{k}_a'],d[f'{k}_b'];cp=cache/f'{cap}_{idx}.npz';rp=refcache/f'{cap}_{idx}.npz'
  if cp.exists():
   f=dict(np.load(cp))
   if 'D' not in f:
    f['D']=np.asarray(models['D'](jnp.asarray(a),jnp.asarray(b)).block_until_ready());np.savez_compressed(cp,**f)
  else:
   if rp.exists():rr=np.load(rp)['flow']
   else:
    start=time.perf_counter();rr=ref.calc(np.uint8(a),np.uint8(b),None);np.savez_compressed(rp,flow=rr,ms=(time.perf_counter()-start)*1000)
   ja,jb=jnp.asarray(a),jnp.asarray(b);f={label:np.asarray(m(ja,jb).block_until_ready()) for label,m in models.items()};f['R']=rr;np.savez_compressed(cp,**f)
  support=image_mask(a,b);row=dict(index=idx,cache_index=int(k),time_s=float((ts[idx]-ts[0])/1e9),counts={},epe={},speed_bins={});payload={}
  for grid in ['full','64','16']:
   fields={label:v if grid=='full' else coarse(v,int(grid)) for label,v in f.items()};mask=support if grid=='full' else cv2.resize(support.astype('float32'),(int(grid),int(grid)))>.99;row['counts'][grid]=int(mask.sum());row['epe'][grid]={label:float(np.linalg.norm(v-fields['R'],axis=-1)[mask].mean()) for label,v in fields.items() if label!='R'};speed=np.linalg.norm(fields['R'],axis=-1);row['speed_bins'][grid]=[]
   for lo,hi in zip(speed_bins[:-1],speed_bins[1:]):
    m=mask&(speed>=lo)&(speed<hi);row['speed_bins'][grid].append(dict(lo=lo,hi=hi,count=int(m.sum()),epe={label:float(np.linalg.norm(v-fields['R'],axis=-1)[m].mean()) if m.any() else None for label,v in fields.items() if label!='R'}))
   if sample_slot in display_slots:
    i=display_slots.index(sample_slot)
    for label,g in fields.items():
     payload[f'{label}_{grid}']=g;sy,sx=a.shape[0]/g.shape[0],a.shape[1]/g.shape[1];curl=-(np.gradient(g[...,1],sx,axis=1)-np.gradient(g[...,0],sy,axis=0))
     for quantity,array,cmap,lo,hi in [('magnitude',np.linalg.norm(g,axis=-1),'turbo',0,6),('vorticity',curl,'RdBu_r',-.4,.4)]:
      rgb=np.uint8(colormaps[cmap](np.clip((np.flipud(array)-lo)/(hi-lo),0,1))[...,:3]*255);rgb=cv2.resize(rgb,(a.shape[1],a.shape[0]),interpolation=cv2.INTER_NEAREST);cv2.imwrite(str(SITE/f'{base}_{label}_{grid}_{quantity}_{i}.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
  if sample_slot in display_slots:
   np.savez_compressed(SITE/f'{base}_fields_{i}.npz',**payload);cv2.imwrite(str(SITE/f'{base}_raw_{i}.jpg'),np.uint8(np.flipud(a)));pairs.append(dict(index=idx,time_s=row['time_s']))
  sample_rows.append(row)
  print('RENDER',cap,idx,flush=True)
 summary={grid:{label:float(np.mean([r['epe'][grid][label] for r in sample_rows])) for label in models} for grid in ['full','64','16']}
 status='Held-out recording' if cap in frozen['held_out'] else 'Additional motor stress test' if cap==frozen['additional_stress_test'] else 'Additional exploratory motor probe' if cap.startswith('joint_front150_') else 'Candidate-selection recording'
 records.append(dict(name=cap,label=cap.replace('_',' '),base=base,rpm=meta['rpm'][:3],status=status,pairs=pairs,summary=summary,samples=sample_rows))
lat=json.loads((OUT/'tuning2_ablation_latency.json').read_text());report=dict(updated_unix=time.time(),signature=sig,selected=frozen['selected'],params=frozen['params'],working_shape=[720,768],regimes=records,limits=limits,timings={label:lat['summary'][name] for label,name in frozen['selected'].items()},budget_ms=1.,method='All estimators use the same768×720 no-blur intensity-capped image pair and zero initial flow. R is slow native OpenCV DIS R12, a proxy reference, not ground truth and not a budgeted competitor. EPE uses the same candidate-independent particle-rich mask at each grid and source-pixel displacement units. Binning by R12 displacement is descriptive and inherits reference uncertainty. Three equally spaced displayed pairs are chosen from eight evenly spaced scored pairs per recording.',reference=dict(label='R12',finest_scale=0,patch_size=12,patch_stride=3,gradient_iterations=64,variational_iterations=20))
save_json(SITE/'tuning2.json',report);save_json(OUT/'tuning2_report.json',report)
