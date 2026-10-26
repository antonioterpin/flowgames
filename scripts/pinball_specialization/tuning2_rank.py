import argparse,json,itertools
import numpy as np
from common import OUT
p=argparse.ArgumentParser();p.add_argument('--scores',default='tuning2_screen');p.add_argument('--budget',type=float,default=.9);p.add_argument('--metric',default='epe');args=p.parse_args()
d=json.loads((OUT/f'{args.scores}.json').read_text());names=sorted({r['candidate'] for r in d['rows']});caps=sorted(set.intersection(*[{r['capture'] for r in d['rows'] if r['candidate']==n} for n in names]));times={n:float(np.percentile([t for r in d['rows'] if r['candidate']==n for t in r['times_ms']],95)) for n in names};names=[n for n in names if times[n]<=args.budget];grids=['full','64','16'];E=np.array([[[np.mean([r[args.metric][g] for r in d['rows'] if r['candidate']==n and r['capture']==c]) for g in grids] for c in caps] for n in names]);results=[]
for i,j in itertools.combinations(range(len(names)),2):
 diff=(E[j]-E[i])/np.maximum(E[j],E[i]);amin=diff.min(axis=1);bmin=(-diff).min(axis=1);a=int(amin.argmax());b=int(bmin.argmax());score=min(amin[a],bmin[b]);results.append((score,i,j,a,b))
for score,i,j,a,b in sorted(results,reverse=True)[:10]:
 print('PAIR',names[i],names[j], 'min gain',round(score,3),'times',round(times[names[i]],3),round(times[names[j]],3))
 for ci in [a,b]:
  print(caps[ci],np.round(E[i,ci],3),np.round(E[j,ci],3),'best',[(grids[k],names[int(E[:,ci,k].argmin())],round(float(E[:,ci,k].min()),3)) for k in range(3)])
print('LATENCIES',times)
