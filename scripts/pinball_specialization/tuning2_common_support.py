"""Audit reduced fields on exactly the same physical pixel support as native fields."""
import json
import cv2,numpy as np
from common import OUT,SITE,get_cache_dir,coarse,image_mask,save_json
r=json.loads((SITE/'tuning2.json').read_text());cache=get_cache_dir('tuning2_fields')
for cap in r['regimes']:
 d=np.load(get_cache_dir('offline_cache')/f"{cap['name']}_32.npz")
 for row in cap['samples']:
  k=row['cache_index'];mask=image_mask(d[f'{k}_a'],d[f'{k}_b']);f=dict(np.load(cache/f"{cap['name']}_{row['index']}.npz"));row['epe_common_support']={}
  for grid in ['full','64','16']:
   row['epe_common_support'][grid]={}
   for label in r['selected']:
    delta=f[label]-f['R']
    if grid!='full':delta=cv2.resize(coarse(delta,int(grid)),(mask.shape[1],mask.shape[0]))
    row['epe_common_support'][grid][label]=float(np.linalg.norm(delta,axis=-1)[mask].mean())
 if cap['status'].startswith('Held'):
  for row in cap['samples']:
   k=row['cache_index'];mask=image_mask(d[f'{k}_a'],d[f'{k}_b']);f=dict(np.load(cache/f"{cap['name']}_{row['index']}.npz"));refs=np.load(get_cache_dir('strong_cache')/f"{cap['name']}_{row['index']}_strong_v2.npz");row['strong_common_support']={}
   for ref in ['R8','R12_more']:
    row['strong_common_support'][ref]={}
    for grid in ['full','64','16']:
     row['strong_common_support'][ref][grid]={}
     for label in r['selected']:
      delta=f[label]-refs[ref]
      if grid!='full':delta=cv2.resize(coarse(delta,int(grid)),(mask.shape[1],mask.shape[0]))
      row['strong_common_support'][ref][grid][label]=float(np.linalg.norm(delta,axis=-1)[mask].mean())
  cap['summary_strong_common_support']={ref:{g:{n:float(np.mean([row['strong_common_support'][ref][g][n] for row in cap['samples']])) for n in r['selected']} for g in ['full','64','16']} for ref in ['R8','R12_more']}
 cap['summary_common_support']={g:{n:float(np.mean([row['epe_common_support'][g][n] for row in cap['samples']])) for n in r['selected']} for g in ['full','64','16']}
 print(cap['name'],cap['summary_common_support'],flush=True)
r['common_support_method']='Reduce candidate andreference identically to64×64/16×16, bilinearly reconstructboth atnative coordinates, andapply exactlythe same nativeparticlemask as native-gridEPE. This tests grid-representation differences without changingphysicalscoringlocations. Originalnode-sampledEPE remains available separately.'
save_json(SITE/'tuning2.json',r);save_json(OUT/'tuning2_report.json',r)
