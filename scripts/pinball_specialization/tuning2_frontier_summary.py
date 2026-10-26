"""Evaluate best fixed and best two-tuning regime oracle at identical measured budgets."""
import itertools,json,time
import numpy as np
from common import OUT,SITE,save_json
scores=json.loads((OUT/'tuning2_frontier_scores.json').read_text());lat=json.loads((OUT/'tuning2_frontier_latency.json').read_text());policy=json.loads((OUT/'tuning2_frontier_analysis_policy.json').read_text());names=list(scores['params']);excluded=set(policy['excluded_from_selection']);caps=[c for c in scores['captures'] if c not in excluded];grids=['full','64','16'];groups=sorted({scores['captures'][c]['group'] for c in caps});E=np.array([[[np.mean([r['epe'][g] for r in scores['rows'] if r['candidate']==n and r['capture']==c]) for g in grids] for c in caps] for n in names]);assert np.isfinite(E).all();G=np.stack([E[:,[i for i,c in enumerate(caps) if scores['captures'][c]['group']==group]].mean(axis=1) for group in groups],axis=1)
results={}
for scope,chosen_groups in [('all_regimes',list(range(len(groups)))),('positive_counter_150',[i for i,g in enumerate(groups) if json.loads(g)['rpm'] in [[150,150,150],[150,-150,0]] and json.loads(g)['frequency_hz']==0])]:
 data=G[:,chosen_groups];result=[]
 for budget in scores['protocol']['budgets_ms']:
  eligible=[i for i,n in enumerate(names) if lat['summary'][n]['p95']<=budget];row=dict(budget_ms=budget,eligible_count=len(eligible),grids={})
  if not eligible:continue
  for gi,grid in enumerate(grids):
   fixed=min(eligible,key=lambda i:data[i,:,gi].mean());pair=min(itertools.combinations_with_replacement(eligible,2),key=lambda ij:np.minimum(data[ij[0],:,gi],data[ij[1],:,gi]).mean());f=float(data[fixed,:,gi].mean());o=float(np.minimum(data[pair[0],:,gi],data[pair[1],:,gi]).mean());selection=[pair[int(data[pair[1],k,gi]<data[pair[0],k,gi])] for k in range(len(chosen_groups))]
   row['grids'][grid]=dict(fixed=names[fixed],fixed_epe=f,pair=[names[i] for i in pair],oracle_epe=o,gain_percent=100*(f-o)/f,regime_assignment={groups[chosen_groups[k]]:names[i] for k,i in enumerate(selection)},fixed_latency_ms=lat['summary'][names[fixed]]['p95'],pair_latency_ms=[lat['summary'][names[i]]['p95'] for i in pair],same_choice_all_grids={other:dict(fixed_epe=float(data[fixed,:,gj].mean()),oracle_epe=float(np.mean([data[i,k,gj] for k,i in enumerate(selection)]))) for gj,other in enumerate(grids)})
  result.append(row)
 results[scope]=dict(regime_count=len(chosen_groups),recordings=[c for c in caps if scores['captures'][c]['group'] in [groups[i] for i in chosen_groups]],rows=result)
held={}
for cap in excluded:
 if cap not in scores['captures']:continue
 held[cap]={n:{g:float(np.mean([r['epe'][g] for r in scores['rows'] if r['capture']==cap and r['candidate']==n])) for g in grids} for n in names}
summary=dict(updated_unix=time.time(),signature=scores['signature'],scope='Exploratory finite25-configuration frontier; one entire estimator chosen per motor regime. Pair selection and regime assignment use these data and are optimistic oracle bounds. No trained selector or held-out global frontier validation.',reference='Slow nativeOpenCV DIS R12 proxy; identical image-derived particle support atnative/64/16. Sourcepixels per2.5ms; reducedgrids are bilinear.',timing_scope=lat['scope']+' CUDA_VISIBLE_DEVICES=2; RTX4090. Estimator-only budget, no preprocessing/transfers/classifier.',params=scores['params'],latency=lat['summary'],analysis_policy=policy,scopes=results,postselection_repeat=held)
save_json(OUT/'tuning2_frontier.json',summary);save_json(SITE/'tuning2_frontier.json',summary)
for scope,r in results.items():
 print(scope,'regimes',r['regime_count'])
 for row in r['rows']:
  s=row['grids']['16'];print(row['budget_ms'],'fixed',s['fixed'],round(s['fixed_epe'],3),'pair',s['pair'],round(s['oracle_epe'],3),'gain%',round(s['gain_percent'],2))
