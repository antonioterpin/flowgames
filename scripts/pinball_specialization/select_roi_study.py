"""Choose three disjoint windows with different motor regimes emphasizing each one."""
import itertools,json
import numpy as np
from common import OUT,preprocessing_signature,save_json
root=OUT/'roi_study'/preprocessing_signature();docs=[json.loads(p.read_text()) for p in sorted(root.glob('*.json')) if p.name not in ['protocol.json','selection.json'] and p.name!='validation.json'];docs=[d for d in docs if 'regions' in d]
assert docs
regions=docs[0]['regions'];assert all(d['regions']==regions for d in docs)
E=np.array([[q['variation_px'] for q in d['summary']] for d in docs]);coverage=np.array([[q['coverage'] for q in d['summary']] for d in docs]);F=np.array([[[q['variation_px'] for q in s['regions']] for s in d['samples']] for d in docs])
def overlap(a,b):return max(a['x'],b['x'])<min(a['x']+256,b['x']+256) and max(a['y'],b['y'])<min(a['y']+256,b['y']+256)
pairs={tuple(sorted((a,b))):not overlap(regions[a],regions[b]) for a in range(len(regions)) for b in range(a+1,len(regions))}
triples=[t for t in itertools.combinations(range(len(regions)),3) if all(pairs[p] for p in itertools.combinations(t,2))];ranked=[]
for offset in range(0,len(triples),256):
 T=np.array(triples[offset:offset+256]);V=E[:,T];frames=F[:,:,T];winner=np.argmax(V,axis=-1);frame_winner=np.argmax(frames,axis=-1);Q=[];MI=[];RAT=[];WIN=[]
 for slot in range(3):
  target=V[:,:,slot];other=np.max(np.delete(V,slot,axis=-1),axis=-1);ratio=target/(other+1e-9);wins=np.mean(frame_winner==slot,axis=1);valid=(winner==slot)&(target>.07)&(coverage[:,T[:,slot]]>.08)&(wins>=.625);score=np.where(valid,ratio,0);mi=np.argmax(score,axis=0);j=np.arange(len(T));Q.append(score[mi,j]);MI.append(mi);RAT.append(ratio[mi,j]);WIN.append(wins[mi,j])
 weakest=np.min(Q,axis=0);mean=np.mean(Q,axis=0)
 for j in np.where(weakest>0)[0]:ranked.append((float(weakest[j]),float(mean[j]),tuple(T[j]),tuple(int(x[j]) for x in MI),[float(x[j]) for x in RAT],[float(x[j]) for x in WIN]))
ranked.sort(reverse=True)
print('Survey settings',len(docs),'windows',len(regions),'nonoverlap triples',len(triples),'feasible',len(ranked))
if not ranked:
 save_json(root/'selection.json',dict(status='No three-way dominance found yet',captures=[d['capture'] for d in docs]));raise SystemExit
best=ranked[0];_,_,tri,motors,ratios,wins=best
result=dict(status='Exploratory ROI selection; needs independent repeat',signature=preprocessing_signature(),common_dis=docs[0]['model'],parent_crop=[255,20,768,720],working_shape=docs[0]['working_shape'],roi_size=256,regimes=[d['capture'] for d in docs],selected=[dict(label=f'ROI {i+1}',region_index=int(r),region=regions[r],capture=docs[m]['capture'],rpm=docs[m]['rpm'],frequency_hz=docs[m].get('frequency_hz',0),amplitudes=docs[m].get('amplitudes',[0,0,0]),dominance_ratio=ratios[i],frame_winning_fraction=wins[i],interest_across_rois=E[m,list(tri)].tolist(),coverage_across_rois=coverage[m,list(tri)].tolist()) for i,(r,m) in enumerate(zip(tri,motors))],survey_matrix={d['capture']:{f'ROI {i+1}':d['summary'][int(r)] for i,r in enumerate(tri)} for d in docs},method='Three nonoverlapping 256×256 windows. Each selected motor regime has a different window with largest median coherent shear/rotation variation, above 0.07 source px/pair, coverage above 8%, and dominant in at least 5/8 sampled pairs. Optimized minimum dominance ratio across the three settings. Exploratory selection on these recordings, not validated causal localization.',top_alternatives=[dict(min_ratio=x[0],mean_ratio=x[1],roi_indices=[int(v) for v in x[2]],captures=[docs[v]['capture'] for v in x[3]]) for x in ranked[:10]])
save_json(root/'selection.json',result)
for s in result['selected']:print(s['label'],s['region'],s['capture'],'ratio',round(s['dominance_ratio'],2),'frames',s['frame_winning_fraction'],'variation',np.round(s['interest_across_rois'],3))
