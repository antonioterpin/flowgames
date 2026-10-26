"""Finite full-crop tuning frontier. Same recordings and mask for every candidate."""
import argparse,json,time
import cv2,numpy as np,jax,jax.numpy as jnp
from common import OUT,SITE,make_dis,coarse,image_mask,get_cache_dir,preprocessing_signature,save_json
p=argparse.ArgumentParser();p.add_argument('--phase',choices=['score','summarize'],default='score');p.add_argument('--add-common-support',action='store_true');args=p.parse_args()
protocol_path=OUT/'tuning2_frontier_protocol.json';output=OUT/'tuning2_frontier_scores.json'
if not protocol_path.exists():
 source=json.loads((OUT/'tuning2_ablation.json').read_text())['params'];names=['L0n1_p19s11i8','L0n2_p19s13i2','L0n2_p19s13i4','L0n2_p19s15i4','L0n1_p13s13i4','local_13_i6','L1n1_p13s5i4','local_15','budget_p13s7i6','fixed_C','L1n1_p13s11i6','L1n1_p11s9i4','L1n1_p17s13i4','L1n2_p13s11i3','L1n2_p13s7i3','L1n2_p17s9i3','coarse_13_i4','L1n3_p13s9i4','L2n1_p13s5i8','L2n1_p11s4i8'];params={n:source[n] for n in names}
 for stride in [11,13]:
  for iterations in [2,4,8]:
   n=f'L0n1_p19s{stride}i{iterations}';params[n]=dict(start_level=0,levels=1,patch_size=19,patch_stride=stride,grad_desc_iters=iterations)
 caps=[];reference=get_cache_dir('roi_common_cache')
 for path in sorted(get_cache_dir('offline_cache').glob('*_32.npz')):
  cap=path.stem[:-3];d=np.load(path);meta=json.loads(str(d['meta']));ix=[meta['indices'][k] for k in np.linspace(0,31,8,dtype=int)]
  if all((reference/f'{cap}_{idx}.npz').exists() for idx in ix):caps.append(cap)
 save_json(protocol_path,dict(created_unix=time.time(),signature=preprocessing_signature(),params=params,captures=caps,pairs=8,budgets_ms=[.4,.5,.6,.75,1.0],selection='Finite exploratory frontier. Equal weight to distinct motor regimes; repeated recordings are averaged within motor regime. Best fixed minimizes mean EPE; best pair selects one entire estimator per regime based on mean EPE, never per-pixel selection. Selection data are not independent validation. Primary grid16; native64 are reported alongside and optimized separately.',reference='Common native OpenCV DIS R12 (12px patch,3px stride,64gradient iterations,20variational iterations); proxy, not truth. Same particle support, sourcepx per2.5ms.'))
protocol=json.loads(protocol_path.read_text());assert protocol['signature']==preprocessing_signature();params=protocol['params']
if args.phase=='score':
 inputs=[];caps={}
 for cap in protocol['captures']:
  d=np.load(get_cache_dir('offline_cache')/f'{cap}_32.npz');meta=json.loads(str(d['meta']));assert meta['rpm'][3:]==[-200,200]
  raw=np.load(OUT/'captures'/f'{cap}.npz');group=json.dumps(dict(rpm=meta['rpm'][:3],frequency_hz=float(raw['sine_frequency_hz']),amplitudes=raw['sine_amplitude_rpm'].tolist()),sort_keys=True);caps[cap]=dict(**meta,group=group)
  for k in np.linspace(0,31,8,dtype=int):
   idx=meta['indices'][k];a,b=d[f'{k}_a'],d[f'{k}_b'];f=np.load(get_cache_dir('roi_common_cache')/f'{cap}_{idx}.npz')['flow'];mask=image_mask(a,b);refs={};masks={}
   for grid in ['full','64','16']:
    refs[grid]=f if grid=='full' else coarse(f,int(grid));masks[grid]=mask if grid=='full' else cv2.resize(mask.astype('float32'),(int(grid),int(grid)))>.99
   px,pt=d[f'{k}_px'],d[f'{k}_pt'];v=cv2.remap(mask.astype('float32'),px[:,0,None].astype('float32'),px[:,1,None].astype('float32'),cv2.INTER_LINEAR)[:,0]>.99;px,pt=px[v],pt[v]
   inputs.append(dict(cap=cap,index=idx,ja=jnp.asarray(a),jb=jnp.asarray(b),shape=a.shape,refs=refs,masks=masks,px=px,pt=pt))
  print('INPUT',cap,flush=True)
 rows=json.loads(output.read_text())['rows'] if output.exists() else [];done={(r['candidate'],r['capture'],r['index']) for r in rows if not args.add_common_support or 'epe_common_support' in r};row_lookup={(r['candidate'],r['capture'],r['index']):i for i,r in enumerate(rows)}
 for name,ps in params.items():
  if all((name,q['cap'],q['index']) in done for q in inputs):continue
  model=make_dis(ps);print('COMPILE',name,flush=True)
  for q in inputs:
   if (name,q['cap'],q['index']) in done:continue
   pred=np.asarray(model(q['ja'],q['jb']).block_until_ready());row=dict(candidate=name,capture=q['cap'],index=q['index'],epe={},epe_common_support={},tracks={},counts={})
   for grid in ['full','64','16']:
    f=pred if grid=='full' else coarse(pred,int(grid));mask=q['masks'][grid];row['counts'][grid]=int(mask.sum());row['epe'][grid]=float(np.linalg.norm(f-q['refs'][grid],axis=-1)[mask].mean()) if mask.any() else None
    delta=f-q['refs'][grid];delta_native=delta if grid=='full' else cv2.resize(delta,(q['shape'][1],q['shape'][0]));row['epe_common_support'][grid]=float(np.linalg.norm(delta_native,axis=-1)[q['masks']['full']].mean());up=f if grid=='full' else cv2.resize(f,(q['shape'][1],q['shape'][0]));px=q['px'];sample=cv2.remap(up,px[:,0,None].astype('float32'),px[:,1,None].astype('float32'),cv2.INTER_LINEAR)[:,0];row['tracks'][grid]=float(np.linalg.norm(sample-q['pt'],axis=-1).mean()) if len(px) else None
   key=(name,q['cap'],q['index'])
   if key in row_lookup:rows[row_lookup[key]]=row
   else:row_lookup[key]=len(rows);rows.append(row)
  save_json(output,dict(signature=protocol['signature'],params=params,captures=caps,rows=rows,protocol=protocol,updated_unix=time.time()));print('DONE',name,flush=True);del model;jax.clear_caches()
 print('COMPLETE',len(rows),flush=True)
