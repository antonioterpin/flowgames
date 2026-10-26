"""Summarize admissible held-out cylinder comparisons without a GT claim."""
import json
import time
import numpy as np
from common import OUT,SITE,save_json

d=json.loads((OUT/'final_validation_metrics.json').read_text());rows=d['rows']
groups={
 'co_rotation_150':[r for r in rows if (r['capture'].startswith('validation_fast') or r['capture'].startswith('fixed_return'))],
 'counter_rotation_150':[r for r in rows if r['capture'].startswith('fixed_counter3') and r['capture'].endswith('_counter')],
}
result={'protocol':d['protocol'],'updated_unix':time.time(),'groups':{},'limitations':['Correlation windows and sparse particle tracks are independent diagnostics, not physical ground truth.','The timing criterion is p95 estimator-only GPU latency; preprocessing, transfers and an ART selector are excluded.','These results evaluate the fixed library; no trained online ART selector is claimed.','All varying-propeller trials are excluded.']}
rng=np.random.default_rng(20261025)
for name,rs in groups.items():
 if not rs:continue
 out=dict(pair_count=len(rs),captures=sorted(set(r['capture'] for r in rs)),reference_windows_mean=float(np.mean([r['reference_windows'] for r in rs])),tracked_particles_mean=float(np.mean([r['tracked_particles'] for r in rs])),reference_median_displacement=float(np.mean([r['reference_median_displacement'] for r in rs])))
 out['errors']={metric:{str(grid):{k:float(np.mean([r[f'{k}_{metric}_{grid}'] for r in rs])) for k in ['A','B']} for grid in ['full',16,64]} for metric in ['corr','tracks']}
 out['repeat_errors_16']={capture:{metric:{k:float(np.mean([r[f'{k}_{metric}_16'] for r in rs if r['capture']==capture])) for k in ['A','B']} for metric in ['corr','tracks']} for capture in out['captures']}
 out['timings_ms']={}
 for k in ['A','B']:
  t=np.array([t for r in rs for t in r[k+'_times_ms']]);out['timings_ms'][k]=dict(p50=float(np.median(t)),p95=float(np.percentile(t,95)),p99=float(np.percentile(t,99)),exceed_budget_fraction=float(np.mean(t>d['protocol']['budget_ms'])))
 # Descriptive block-bootstrap interval; limited independent repeat count remains explicit.
 expected='A' if name=='co_rotation_150' else 'B';other='B' if expected=='A' else 'A';out['expected_winner']=expected
 out['gain_over_other']={}
 for metric in ['corr','tracks']:
  key=lambda r:(r['capture'],int(r['t_seconds']))
  block_keys=sorted(set(key(r) for r in rs));blocks=np.array([np.mean([r[f'{other}_{metric}_16']-r[f'{expected}_{metric}_16'] for r in rs if key(r)==b]) for b in block_keys])
  boot=np.mean(rng.choice(blocks,size=(3000,len(blocks)),replace=True),axis=1)
  out['gain_over_other'][metric]=dict(mean_px=float(np.mean([r[f'{other}_{metric}_16']-r[f'{expected}_{metric}_16'] for r in rs])),block_bootstrap_95=np.percentile(boot,[2.5,97.5]).tolist(),blocks=len(blocks),note='Descriptive 1-second blocks; not a claim of independent individual frames.')
 result['groups'][name]=out
if len(result['groups'])==2:
 for metric in ['corr','tracks']:
  fixed={k:float(np.mean([g['errors'][metric]['16'][k] for g in result['groups'].values()])) for k in ['A','B']}
  selected=float(np.mean([g['errors'][metric]['16'][g['expected_winner']] for g in result['groups'].values()]))
  result[f'regime_oracle_{metric}']=dict(always_A=fixed['A'],always_B=fixed['B'],regime_selected=selected,relative_gain_vs_better_member=1-selected/min(fixed.values()),note='Equal weight per actuation regime; uses known regime, not a trained image selector; compared with these two fixed members.')
save_json(OUT/'final_validation_summary.json',result)
save_json(SITE/'validation.json',result)
print(json.dumps(result,indent=2))
