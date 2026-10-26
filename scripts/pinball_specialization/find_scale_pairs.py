"""Rank exploratory crossovers without selecting a favorable output scale."""
import argparse,json,itertools
import numpy as np
from common import OUT,save_json
p=argparse.ArgumentParser();p.add_argument('--input',default='scale_audit');args=p.parse_args();d=json.loads((OUT/f'{args.input}.json').read_text());rows=d['rows']
keys=[f'{metric}_{scale}' for metric in ('corr','tracks') for scale in ('full','16','64')]
names=sorted({r['candidate'] for r in rows});caps=sorted({r['capture'] for r in rows});means={};timings={};wins={}
for n in names:
 nr=[r for r in rows if r['candidate']==n];timings[n]=float(np.percentile([t for r in nr for t in r['times_ms']],95))
 for c in caps:
  cr=[r for r in nr if r['capture']==c]
  if cr:means[n,c]=np.array([np.mean([r[k] for r in cr]) for k in keys])
rankings=[]
for a,b in itertools.combinations(names,2):
 aw=[];bw=[]
 for c in caps:
  if (a,c) not in means or (b,c) not in means:continue
  aa,bb=means[a,c],means[b,c];diff=(bb-aa)/np.maximum(aa,bb)
  if np.min(diff)>0:aw.append((c,float(np.min(diff))))
  if np.max(diff)<0:bw.append((c,float(np.min(-diff))))
 for (ca,ga),(cb,gb) in itertools.product(aw,bw):
  if d['captures'][ca]['rpm']==d['captures'][cb]['rpm']:continue
  rankings.append(dict(A=a,B=b,A_capture=ca,B_capture=cb,min_gain=min(ga,gb),A_min_gain=ga,B_min_gain=gb,p95_ms=max(timings[a],timings[b]),A_errors=means[a,ca].tolist(),B_errors_on_A=means[b,ca].tolist(),A_errors_on_B=means[a,cb].tolist(),B_errors=means[b,cb].tolist()))
rankings.sort(key=lambda r:r['min_gain'],reverse=True)
result=dict(keys=keys,candidates=len(names),captures=len(caps),candidate_pairs=len(names)*(len(names)-1)//2,consistent_crossovers=len(rankings),timings_ms=timings,budgets={str(budget):[r for r in rankings if r['p95_ms']<=budget][:20] for budget in (.9,2,10,100)},top=rankings[:30])
save_json(OUT/f'{args.input}_rankings.json',result)
print('CANDIDATES',len(names),'CAPTURES',len(caps),'CROSSOVERS',len(rankings))
for budget,ranking in result['budgets'].items():
 print('BUDGET',budget)
 for r in ranking[:3]:print({k:r[k] for k in ('A','B','A_capture','B_capture','min_gain','p95_ms')})
