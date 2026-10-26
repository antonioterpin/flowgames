"""Publish A/B/fixed-C images and evidence from one consistent crop epoch."""
import json,time,math,shutil
import cv2,numpy as np
from common import OUT,SITE,get_cache_dir,image_mask,save_json,preprocessing_signature
report=json.loads((SITE/'crop720.json').read_text());scores=json.loads((OUT/'crop720_scores.json').read_text());lat=json.loads((OUT/'crop720_latency.json').read_text());strong=json.loads((OUT/'crop720_strong.json').read_text())
assert report['signature']==scores['preprocessing_signature']==lat['signature']==strong['signature']==preprocessing_signature()
strong_complete=len(strong['rows'])==16
labels=list(report['selected']);assert labels==['A','B','C'];names=report['selected'];budget=math.ceil(max(lat['summary'][n]['p95'] for n in names.values())*20)/20
for regime in report['regimes']:
 cap=regime['name'];d=np.load(get_cache_dir('offline_cache')/f'{cap}_32.npz');meta=json.loads(str(d['meta']))
 for i,pair in enumerate(regime['pairs']):
  k=meta['indices'].index(pair['index']);mask=image_mask(d[f'{k}_a'],d[f'{k}_b']);fields=np.load(SITE/f"{regime['base']}_fields_{i}.npz");pair['fixed_disagreement']={};pair['mean_displacement']={}
  for size in ['full','64','16']:
   m=mask if size=='full' else cv2.resize(mask.astype('float32'),(int(size),int(size)),interpolation=cv2.INTER_LINEAR)>.99
   fc=fields[f'C_{size}'];pair['fixed_disagreement'][size]={label:float(np.linalg.norm(fields[f'{label}_{size}']-fc,axis=-1)[m].mean()) for label in ['A','B']}
   pair['mean_displacement'][size]={label:float(np.linalg.norm(fields[f'{label}_{size}'],axis=-1)[m].mean()) for label in labels}
 regime['fixed_disagreement']={size:{label:float(np.mean([p['fixed_disagreement'][size][label] for p in regime['pairs']])) for label in ['A','B']} for size in ['full','64','16']}
report['timings']={label:lat['summary'][name] for label,name in names.items()};report['budget_ms']=budget;report['accepted']=False
report['finding']='Current crop: left 255, top 20, width 768, height 720. A, B and fixed C are shown on the same five recorded pairs with identical no-blur, intensity-capped inputs and common color scales. Fixed C is dense_p13s6i4 (patch 13, stride 6, four iterations); its tuning stays unchanged between regimes. Scores and timings below were recomputed for this crop.'
report['timing_note']='Current 768×720 input; warmed interleaved p95: '+', '.join(f'{label} {report["timings"][label]["p95"]:.3f} ms' for label in labels)+f'. All three meet a {budget:.2f} ms p95 budget. The former 0.4 ms budget excludes A on this crop. Preprocessing, transfers and optional CPU diagnostics are excluded; p95 is not a hard deadline guarantee.'
report['updated_unix']=time.time();report['evidence_scope']='39 replay tunings scored on 32 pairs per regime; 31 retimed tunings plus slow multiscale teacher checked against three expensive references on 8 pairs per regime. Same recorded data; no new camera acquisition.'
report['strong_complete']=strong_complete
report['data_urls']=dict(strong='crop720_strong.json',latency='crop720_latency.json',scores='crop720_scores.json')
for filename,data in [('current.json',report),('crop720.json',report),('crop720_scores.json',scores),('crop720_latency.json',lat)]:save_json(SITE/filename,data)
save_json(OUT/'current_report.json',report)
page=(OUT.parents[1]/'scripts/pinball_specialization/current_page.html').read_text()
page=page.replace('current_strong_challenge.json','crop720_strong.json').replace('current_strong.json','crop720_strong.json').replace('current_latency.json','crop720_latency.json').replace('crop150_noblur_all.json','crop720_scores.json')
page=page.replace('<option value="0.45">0.45 ms</option>', '<option value="0.45">0.45 ms</option><option value="0.5">0.5 ms</option>')
page=page.replace("report=next;$('#inputShape')", "report=next;if(report.budget_ms)$('#latencyBudget').value=String(report.budget_ms);$('#inputShape')")
page=page.replace("+' iterations';}).join(' · ')", "+' iterations'+(report.timings?.[label]?' · p95 '+report.timings[label].p95.toFixed(3)+' ms':'');}).join(' · ')")
page=page.replace('<p>Vector-field downloads:', '<p>${r.fixed_disagreement?\'Mean vector difference from fixed C on scored regions (five displayed pairs): C–A \'+r.fixed_disagreement[grid].A.toFixed(3)+\' px/pair; C–B \'+r.fixed_disagreement[grid].B.toFixed(3)+\' px/pair. This measures agreement, not accuracy.\':\'\'}</p><p>Vector-field downloads:')
page=page.replace("A's global p95 is below 0.4 ms, but its slowest block p95 was 0.425 ms. Fixed C also had a block above 0.4 ms. These are empirical timing distributions, not hard real-time guarantees.", 'Timings are measured on the current crop. Check the selected budget and individual block tails; empirical p95 is not a hard real-time guarantee.')
page=page.replace('Steady co-rotation has about 1 pixel of typical short-pair displacement; rear counter-rotation has about 3 pixels.', 'The fixed setting provides an intermediate allocation of spatial sampling and search iterations; its actual outputs are shown as the third pair of rows below.')
page=page.replace('<a href="no_blur_round_summary.json">Round conclusion and limitations</a> · ', '')
page=page.replace("function strongAudit(){if(!strong||!latency||!report)return;", "function strongAudit(){if(!strong||!latency||!report)return;if(strong.signature!==report.signature||latency.signature!==report.signature)return;if(strong.rows.length<16){$('#strongTable').textContent='Recomputing expensive references on this crop: '+strong.rows.length+' / 16 pairs. The fields below are ready.';return;}")
(SITE/'index.html').write_text(page)
print('PUBLISHED THREE ESTIMATORS',report['working_shape'],'crop',report['roi'],'budget',budget)
for r in report['regimes']:print(r['name'],'C differences',r['fixed_disagreement'])
