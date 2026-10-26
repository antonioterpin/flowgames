"""Search every pair of motor regimes, with best fixed baselines specific to that pair."""
import itertools,json,time
import numpy as np
from common import OUT,SITE,save_json
s=json.loads((OUT/'tuning2_frontier_scores.json').read_text());lat=json.loads((OUT/'tuning2_frontier_latency.json').read_text());policy=json.loads((OUT/'tuning2_frontier_analysis_policy.json').read_text());names=list(s['params']);caps=[c for c in s['captures'] if c not in policy['excluded_from_selection']];groups=sorted({s['captures'][c]['group'] for c in caps});grids=['full','64','16'];results={}
for metric in ['epe','epe_common_support']:
 if any(metric not in r for r in s['rows']):raise RuntimeError('Wait for fixed-support replay to complete')
 E=np.array([[[np.mean([r[metric][g] for r in s['rows'] if r['candidate']==n and r['capture']==c]) for g in grids] for c in caps] for n in names]);G=np.stack([E[:,[i for i,c in enumerate(caps) if s['captures'][c]['group']==group]].mean(axis=1) for group in groups],axis=1);budget_results=[]
 for budget in s['protocol']['budgets_ms']:
  eligible=[i for i,n in enumerate(names) if lat['summary'][n]['p95']<=budget];ranked=[];unrestricted=[]
  for g1,g2 in itertools.combinations(range(len(groups)),2):
   M=G[eligible][:,[g1,g2],:];fixed_index=M.mean(axis=1).argmin(axis=0);fixed_scores=M.mean(axis=1).min(axis=0);loss=(M[:,None,0,:]+M[None,:,1,:])/2
   consistent=np.all(M[:,None,0,:]<M[None,:,0,:]-1e-9,axis=2)&np.all(M[None,:,1,:]<M[:,None,1,:]-1e-9,axis=2)
   for constrained,target in [(True,ranked),(False,unrestricted)]:
    allowed=consistent if constrained else np.ones(consistent.shape,bool)
    if not allowed.any():continue
    a,b=np.unravel_index(np.argmin(np.where(allowed,loss[:,:,2],np.inf)),allowed.shape);oracle=loss[a,b];gain=100*(fixed_scores-oracle)/fixed_scores
    if gain[2]<=1e-6:continue
    record=dict(regimes=[json.loads(groups[g1]),json.loads(groups[g2])],captures=[[c for c in caps if s['captures'][c]['group']==g] for g in [groups[g1],groups[g2]]],estimators=[names[eligible[a]],names[eligible[b]]],p95_ms=[lat['summary'][names[eligible[i]]]['p95'] for i in [a,b]],same_crossover_all_scales=bool(consistent[a,b]),epe_by_regime={grid:[[float(M[a,k,gi]),float(M[b,k,gi])] for k in range(2)] for gi,grid in enumerate(grids)},fixed={grid:dict(name=names[eligible[fixed_index[gi]]],epe=float(fixed_scores[gi])) for gi,grid in enumerate(grids)},oracle={grid:float(oracle[gi]) for gi,grid in enumerate(grids)},gain_percent={grid:float(gain[gi]) for gi,grid in enumerate(grids)},minimum_gain_percent=float(gain.min()))
    target.append(record)
  ranked.sort(key=lambda r:r['gain_percent']['16'],reverse=True);unrestricted.sort(key=lambda r:r['gain_percent']['16'],reverse=True);budget_results.append(dict(budget_ms=budget,eligible_count=len(eligible),positive_gap_pairs=len(ranked),top_consistent=ranked[:10],top_unrestricted=unrestricted[:5]))
 results[metric]=budget_results
report=dict(updated_unix=time.time(),signature=s['signature'],method='Enumerate all171 pairs of19 motorregimes. For eachbudget andregimepair, comparebesttwo-estimator regimeoracle tobestfixed estimator on THATPAIR. Average repeated recordings withinregime; equalweight thetworegimes. Primary16²score. Consistentcandidate list additionallyrequires sameA-better-in-first/B-better-in-second directionatnative,64²,16². Fixedbaseline is optimizedseparatelyateachgrid. Exploratoryselection; no independent validationclaim.',models=len(names),regimes=len(groups),params=s['params'],latency=lat['summary'],analysis_policy=policy,results=results)
save_json(OUT/'tuning2_pair_frontier.json',report);save_json(SITE/'tuning2_pair_frontier.json',report)
for metric,rs in results.items():
 print(metric)
 for r in rs:
  print('BUDGET',r['budget_ms'],'consistentpairs',r['positive_gap_pairs'])
  for x in r['top_consistent'][:3]:print([q['rpm'] for q in x['regimes']],x['estimators'],'gains',{g:round(v,2) for g,v in x['gain_percent'].items()})
