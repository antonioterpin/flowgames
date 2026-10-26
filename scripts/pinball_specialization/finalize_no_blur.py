"""Publish complete, explicitly inconclusive results of the no-blur round."""
import json,time,shutil
import numpy as np
from common import OUT,SITE,save_json
scores=json.loads((OUT/'crop150_noblur_expanded2.json').read_text());strong=json.loads((OUT/'current_strong_all.json').read_text());latency=json.loads((OUT/'current_latency_expanded.json').read_text());report=json.loads((SITE/'current.json').read_text());caps=['crop150_steady2_positive','crop150_steady2_counter'];A,B='early_l1_p13s5i2','budget_p13s7i6';C='dense_p13s6i4';eligible=[n for n,v in latency['summary'].items() if v['p95']<=.4]
report['params']=scores['params'];report['summary']={}
for cap in caps:
 report['summary'][cap]={}
 for n in scores['params']:
  rs=[r for r in scores['rows'] if r['capture']==cap and r['candidate']==n]
  if not rs:continue
  report['summary'][cap][n]={k:float(np.mean([r[k] for r in rs])) for k in ['epe_full','epe_64','epe_16','tracks_full','tracks_64','tracks_16']}|dict(pairs=len(rs),p95_ms=float(np.percentile([t for r in rs for t in r['times_ms']],95)),**{f'support_{s}':float(np.mean([r['counts'][s] for r in rs])) for s in ['full','64','16']})
comparisons={}
for ref in strong['references']:
 comparisons[ref]={}
 for size in ['full','64','16']:
  means={c:{n:float(np.mean([r['epe'][size][ref][n]['support'] for r in strong['rows'] if r['capture']==c])) for n in eligible} for c in caps}
  oracle=(means[caps[0]][A]+means[caps[1]][B])/2;ranked=sorted([(n,float(np.mean([means[c][n] for c in caps]))) for n in eligible],key=lambda t:t[1]);best,value=ranked[0]
  comparisons[ref][size]=dict(A=[means[c][A] for c in caps],B=[means[c][B] for c in caps],oracle_epe=oracle,best_fixed=best,best_fixed_epe=value,oracle_improvement_percent=100*(1-oracle/value))
report['finding']='Inconclusive round. A/B EPE rankings reverse between co-rotation and rear counter-rotation across native, 64×64 and 16×16 grids and all three expensive DIS references. But a fixed tuning within the same 0.4 ms p95 budget beats this pair at native and 64×64 resolution. At 16×16 the pair has only a 4–5% advantage against R12/R12+, and 1.5% against R8. Particle-track error favors B in both regimes. This does not establish a strong ART-selector benefit.'
report['timing_note']='Expanded randomized interleaving: A p95 0.391 ms; B 0.350 ms; fixed dense_p13s6i4 0.385 ms. All three fit the same exploratory 0.4 ms p95 budget. A and fixed C had individual block p95 values above 0.4 ms. At the original 0.9 ms budget, more accurate fixed tunings also fit. Preprocessing, transfers and optional CPU diagnostics are excluded.'
report['updated_unix']=time.time();report['accepted']=False;report['budget_ms']=.4;report['strong_comparisons']=comparisons
summary=dict(status='inconclusive; no validated ART advantage',updated_unix=time.time(),input=dict(blur_sigma=0,cap_n=3,background_subtraction=0,display_crop=[255,88,768,640]),propeller_commands_rpm={'8':-200,'20':200},candidate_A=dict(name=A,params=scores['params'][A]),candidate_B=dict(name=B,params=scores['params'][B]),same_budget_fixed_C=dict(name=C,params=scores['params'][C]),budget_ms=.4,primary_replay_pairs_per_regime=32,strong_reference_pairs_per_regime=8,latency=latency['summary'],comparisons=comparisons,limitations=['Exploratory selection on recorded data; no held-out confirmation or trained ART selector.','EPE references are estimated flow, not ground truth.','Particle-track reference favors B in both regimes.','No hard-real-time guarantee: A and fixed C have some blocks with p95 above 0.4 ms.','No accepted advantage over best tested fixed estimator at native/64 resolution.'],prs=['https://github.com/fbanelli/flowgym/pull/69','https://github.com/antonioterpin/flowgames/pull/323'])
save_json(SITE/'current.json',report);save_json(OUT/'current_report.json',report);save_json(OUT/'no_blur_round_summary.json',summary);save_json(SITE/'no_blur_round_summary.json',summary);save_json(SITE/'current_strong_challenge.json',strong);save_json(SITE/'current_latency.json',latency);save_json(SITE/'crop150_noblur_all.json',scores)
p=OUT/'preprocessing.yaml';shutil.copyfile(p,SITE/'preprocessing.yaml')
page=(OUT.parents[1]/'scripts/pinball_specialization/current_page.html').read_text();page=page.replace("$('#fixed').value='local_13'", "$('#fixed').value='dense_p13s6i4'").replace("names=[report.selected.A,report.selected.B,'local_13']", "names=[report.selected.A,report.selected.B,'dense_p13s6i4']").replace('<th>Fixed local_13</th>', '<th>Same-budget fixed C</th>').replace("A's global p95 is below 0.4 ms, but its slowest block p95 was 0.410 ms.", "A's global p95 is below 0.4 ms, but its slowest block p95 was 0.425 ms. Fixed C also had a block above 0.4 ms.").replace('<a href="current.json">Current report and per-pair diagnostics</a>', '<a href="no_blur_round_summary.json">Round conclusion and limitations</a> · <a href="current.json">Current report and per-pair diagnostics</a>')
(SITE/'index.html').write_text(page)
print(json.dumps(comparisons,indent=2))
