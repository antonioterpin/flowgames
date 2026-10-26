"""Check a frozen portfolio-relative candidate against two references and unused image pairs."""
import json,time
import cv2,numpy as np,jax.numpy as jnp
from common import OUT,get_cache_dir,make_dis,image_mask,coarse,save_json
scores=json.loads((OUT/'tuning2_frontier_scores.json').read_text());names=['L0n1_p19s11i4','L1n3_p13s9i4'];caps=['crop150_steady2_counter','roi_validation1_counter','roi_validation2_counter','shear150_crop720_opposingback'];params={n:scores['params'][n] for n in names};protocol=dict(created_unix=time.time(),models=params,captures=caps,selection_indices=[0,4,8,13,17,22,26,31],additional_indices=[2,6,10,15,19,24,28,30],purpose='Portfolio-relative rank reversal; no filter or comparison against a third fixed model. Model pair selected from R12 results before this R8/additional-pair check. Additional pairs are unseen image pairs in existing recordings, not independent new recordings.');save_json(OUT/'relative_candidate_protocol.json',protocol)
models={n:make_dis(p) for n,p in params.items()};refs={}
for n,p,stride,iters,refine in [('R12',12,3,64,20),('R8',8,2,128,40)]:
 m=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);m.setFinestScale(0);m.setPatchSize(p);m.setPatchStride(stride);m.setGradientDescentIterations(iters);m.setVariationalRefinementIterations(refine);m.setUseMeanNormalization(True);m.setUseSpatialPropagation(True);refs[n]=m
strong=get_cache_dir('strong_cache');r8cache=get_cache_dir('tuning2_r8_cache');r12cache=get_cache_dir('roi_common_cache');rows=[]
for cap in caps:
 d=np.load(get_cache_dir('offline_cache')/f'{cap}_32.npz');meta=json.loads(str(d['meta']))
 for split in ['selection','additional']:
  for k in protocol[split+'_indices']:
   idx=meta['indices'][k];a,b=d[f'{k}_a'],d[f'{k}_b'];mask=image_mask(a,b);sp=strong/f'{cap}_{idx}_strong_v2.npz';reference={}
   for name,m in refs.items():
    cp=(r12cache if name=='R12' else r8cache)/f'{cap}_{idx}.npz';key='flow' if name=='R12' else 'R8'
    if sp.exists():reference[name]=np.load(sp)[name]
    elif cp.exists():reference[name]=np.load(cp)[key]
    else:
     tick=time.perf_counter();reference[name]=m.calc(np.uint8(a),np.uint8(b),None);ms=(time.perf_counter()-tick)*1000;np.savez_compressed(cp,**{key:reference[name]},ms=ms)
   ja,jb=jnp.asarray(a),jnp.asarray(b)
   for name,model in models.items():
    f=np.asarray(model(ja,jb).block_until_ready());errors={}
    for ref,reference_flow in reference.items():
     errors[ref]={}
     for g in ['full','64','16']:
      delta=f-reference_flow if g=='full' else cv2.resize(coarse(f,int(g))-coarse(reference_flow,int(g)),(a.shape[1],a.shape[0]));errors[ref][g]=float(np.linalg.norm(delta,axis=-1)[mask].mean())
    rows.append(dict(capture=cap,split=split,cache_index=k,index=idx,model=name,epe=errors))
  print('DONE',cap,split,flush=True);save_json(OUT/'relative_candidate_validation.json',dict(protocol=protocol,rows=rows))
for cap in caps:
 for split in ['selection','additional']:
  for ref in ['R12','R8']:
   vals={n:{g:float(np.mean([r['epe'][ref][g] for r in rows if r['capture']==cap and r['split']==split and r['model']==n])) for g in ['full','64','16']} for n in names};print('SUMMARY',cap,split,ref,json.dumps(vals),flush=True)
