"""Independent reference sensitivity for the five leading fixed-support motor pairs."""
import json,time
import cv2,numpy as np,jax,jax.numpy as jnp
from common import OUT,SITE,get_cache_dir,make_dis,image_mask,coarse,save_json
frontier=json.loads((OUT/'tuning2_pair_frontier.json').read_text());proposals=next(r['top_consistent'][:5] for r in frontier['results']['epe_common_support'] if r['budget_ms']==.6);caps=sorted({c for p in proposals for group in p['captures'] for c in group});names=[n for n in frontier['params'] if frontier['latency'][n]['p95']<=.6];params={n:frontier['params'][n] for n in names};inputs=[];cache=get_cache_dir('tuning2_r8_cache');strong=get_cache_dir('strong_cache');m=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);m.setFinestScale(0);m.setPatchSize(8);m.setPatchStride(2);m.setGradientDescentIterations(128);m.setVariationalRefinementIterations(40);m.setUseMeanNormalization(True);m.setUseSpatialPropagation(True)
for cap in caps:
 d=np.load(get_cache_dir('offline_cache')/f'{cap}_32.npz');meta=json.loads(str(d['meta']))
 for k in np.linspace(0,31,8,dtype=int):
  idx=meta['indices'][k];a,b=d[f'{k}_a'],d[f'{k}_b'];sp=strong/f'{cap}_{idx}_strong_v2.npz';cp=cache/f'{cap}_{idx}.npz'
  if sp.exists():ref=np.load(sp)['R8']
  elif cp.exists():ref=np.load(cp)['R8']
  else:ref=m.calc(np.uint8(a),np.uint8(b),None);np.savez_compressed(cp,R8=ref)
  mask=image_mask(a,b);R12=np.load(get_cache_dir('roi_common_cache')/f'{cap}_{idx}.npz')['flow'];refs={g:ref if g=='full' else coarse(ref,int(g)) for g in ['full','64','16']};inputs.append(dict(cap=cap,index=idx,ja=jnp.asarray(a),jb=jnp.asarray(b),mask=mask,refs=refs,reference_gap=float(np.linalg.norm(ref-R12,axis=-1)[mask].mean())))
 print('REFERENCE',cap,flush=True)
rows=[]
for name,ps in params.items():
 model=make_dis(ps)
 for q in inputs:
  f=np.asarray(model(q['ja'],q['jb']).block_until_ready());epe={}
  for grid in ['full','64','16']:
   delta=(f if grid=='full' else coarse(f,int(grid)))-q['refs'][grid]
   if grid!='full':delta=cv2.resize(delta,(q['mask'].shape[1],q['mask'].shape[0]))
   epe[grid]=float(np.linalg.norm(delta,axis=-1)[q['mask']].mean())
  rows.append(dict(candidate=name,capture=q['cap'],index=q['index'],epe=epe,reference_gap=q['reference_gap']))
 del model;jax.clear_caches();print('MODEL',name,flush=True)
results=[]
for p in proposals:
 estimates={n:{g:[float(np.mean([r['epe'][g] for r in rows if r['candidate']==n and r['capture'] in group])) for group in p['captures']] for g in ['full','64','16']} for n in names};a,b=p['estimators'];item=dict(regimes=p['regimes'],captures=p['captures'],proposed_estimators=[a,b],grids={})
 for grid in ['full','64','16']:
  best=min(names,key=lambda n:np.mean(estimates[n][grid]));fixed=float(np.mean(estimates[best][grid]));selected=(estimates[a][grid][0]+estimates[b][grid][1])/2;item['grids'][grid]=dict(A_by_regime=estimates[a][grid],B_by_regime=estimates[b][grid],same_crossover=estimates[a][grid][0]<estimates[b][grid][0] and estimates[b][grid][1]<estimates[a][grid][1],fixed=best,fixed_epe=fixed,proposed_oracle_epe=selected,gain_percent=100*(fixed-selected)/fixed)
 results.append(item)
result=dict(signature=frontier['signature'],updated_unix=time.time(),budget_ms=.6,params=params,rows=rows,results=results,method='The five motor pairs ranked highest by R12 fixed-physical-support EPE16 at0.6ms are reevaluated against native R8. Their two candidate tunings and regime assignment remain frozen. The fixed comparator is reoptimized among all16 budget-eligible models on each samepair and eachgrid. Reduced fields are reconstructed at native coordinates; identical nativeparticlemask atallscales. This is reference-sensitivity analysis, not groundtruth or freshdata validation.')
save_json(OUT/'tuning2_r8_sensitivity.json',result);save_json(SITE/'tuning2_r8_sensitivity.json',result)
for r in results:print([q['rpm'] for q in r['regimes']],{g:dict(gain=round(v['gain_percent'],2),cross=v['same_crossover']) for g,v in r['grids'].items()},flush=True)
