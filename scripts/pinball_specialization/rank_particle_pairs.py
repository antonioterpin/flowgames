"""Rank only particle-supported scores; report baseline and coverage constraints."""
import argparse,itertools,json,numpy as np
from common import OUT,save_json
p=argparse.ArgumentParser();p.add_argument('--input',default='particle_screen');args=p.parse_args();d=json.loads((OUT/f'{args.input}.json').read_text());rows=d['rows'];names=sorted({r['candidate'] for r in rows});caps=sorted({r['capture'] for r in rows});keys=[f'{m}_{s}' for m in ['epe','tracks'] for s in ['full','64','16']];means={};cost={};counts={}
for n in names:
 nr=[r for r in rows if r['candidate']==n];cost[n]=float(np.percentile([t for r in nr for t in r['times_ms']],95))
 for c in caps:
  cr=[r for r in nr if r['capture']==c];means[n,c]=np.array([np.mean([r[k] for r in cr]) for k in keys]);counts[c]=dict(mean16=float(np.mean([r['counts']['16'] for r in cr])),min16=min(r['counts']['16'] for r in cr),mean_tracks=float(np.mean([r['tracked_particles'] for r in cr])))
rank=[]
for a,b in itertools.combinations(names,2):
 if max(cost[a],cost[b])>1.05:continue
 aw=[];bw=[]
 for c in caps:
  aa,bb=means[a,c],means[b,c];diff=(bb-aa)/np.maximum(aa,bb)
  if np.min(diff)>0:aw.append((c,float(np.min(diff))))
  if np.max(diff)<0:bw.append((c,float(np.min(-diff))))
 for (ca,ga),(cb,gb) in itertools.product(aw,bw):
  if d['captures'][ca]['rpm']==d['captures'][cb]['rpm']:continue
  selected=(means[a,ca]+means[b,cb])/2;budget=max(.9,cost[a],cost[b]);feasible=[n for n in names if cost[n]<=budget];fixed=np.array([(means[n,ca]+means[n,cb])/2 for n in feasible]);best=fixed.min(0);gain=(best-selected)/best
  rank.append(dict(A=a,B=b,A_capture=ca,B_capture=cb,min_gain=min(ga,gb),p95_ms=max(cost[a],cost[b]),min_mean16=min(counts[ca]['mean16'],counts[cb]['mean16']),min_count16=min(counts[ca]['min16'],counts[cb]['min16']),gains_vs_best_fixed=gain.tolist(),worst_vs_best_fixed=float(gain.min()),dominators=[n for n,e in zip(feasible,fixed) if np.all(e<selected)],best_fixed=[feasible[i] for i in fixed.argmin(0)]))
rank.sort(key=lambda r:r['min_gain'],reverse=True);save_json(OUT/f'{args.input}_rankings.json',dict(keys=keys,candidates=len(names),captures=len(caps),cost=cost,coverage=counts,rankings=rank))
print('CROSSOVERS',len(rank))
for title,rs in [('FIXED B',[r for r in rank if 'broad_15' in (r['A'],r['B'])]),('ALL',rank),('BETTER FIXED CHECK',sorted(rank,key=lambda r:r['worst_vs_best_fixed'],reverse=True))]:
 print(title)
 for r in rs[:6]:print(r)
