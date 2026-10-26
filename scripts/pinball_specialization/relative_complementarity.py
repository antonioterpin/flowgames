"""Pairwise complementarity within a supplied estimator portfolio, without global-baseline filtering."""
import json,itertools,time
import numpy as np
from common import OUT,save_json
s=json.loads((OUT/'tuning2_frontier_scores.json').read_text());lat=json.loads((OUT/'tuning2_frontier_latency.json').read_text())['summary'];policy=json.loads((OUT/'tuning2_frontier_analysis_policy.json').read_text());caps=[c for c in s['captures'] if c not in policy['excluded_from_selection']];names=list(s['params']);grids=['full','64','16'];groups=sorted({s['captures'][c]['group'] for c in caps});by={}
for r in s['rows']:
 by.setdefault((r['candidate'],r['capture']),[]).append([r['epe_common_support'][g] for g in grids])
E=np.array([[np.mean(by[n,c],axis=0) for c in caps] for n in names]);ranked=[]
for ai,bi in itertools.combinations(range(len(names)),2):
 if max(lat[names[ai]]['p95'],lat[names[bi]]['p95'])>1.0:continue
 group_values=[]
 for group in groups:
  ids=[i for i,c in enumerate(caps) if s['captures'][c]['group']==group];a=E[ai,ids];b=E[bi,ids];group_values.append(dict(group=group,captures=[caps[i] for i in ids],a=a.mean(axis=0),b=b.mean(axis=0),a_margin=float(np.min((b-a)/b)),b_margin=float(np.min((a-b)/a))))
 for first in group_values:
  if first['a_margin']<=0:continue
  for second in group_values:
   if second['b_margin']<=0:continue
   score=min(first['a_margin'],second['b_margin']);record=dict(minimum_relative_margin=score,models=[names[ai],names[bi]],params=[s['params'][names[i]] for i in [ai,bi]],p95_ms=[lat[names[i]]['p95'] for i in [ai,bi]],regimes=[json.loads(first['group']),json.loads(second['group'])],captures=[first['captures'],second['captures']],epe=[dict(A=q['a'].tolist(),B=q['b'].tolist()) for q in [first,second]],margins=[first['a_margin'],second['b_margin']]);ranked.append(record)
ranked.sort(key=lambda x:x['minimum_relative_margin'],reverse=True);save_json(OUT/'relative_complementarity.json',dict(updated_unix=time.time(),method='A-versus-B rank reversal only. Identical native particle support at full/64/16. Minimum proportional advantage across both chosen regimes, all three output grids, and every existing selection recording of that regime. R12 proxy reference; no requirement to beat a third fixed estimator. Exploratory reanalysis.',count=len(ranked),ranked=ranked[:50]))
print('FEASIBLE',len(ranked))
for q in ranked[:8]:print(json.dumps(q))
