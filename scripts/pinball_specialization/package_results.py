"""Publish reviewable scientific data and provenance, without touching Git."""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np
from common import OUT,SITE,coarse,save_json

report=json.loads((SITE/'report.json').read_text())
summary=json.loads((SITE/'validation.json').read_text())
summary['common_preprocessing_pair_ms']=15.6
summary['limitations'].append('The current NumPy/OpenCV replay preprocessing takes about 15.6 ms/pair on CPU and is outside the DIS-only budget; no 0.9 ms end-to-end pipeline claim is made.')
save_json(SITE/'validation.json',summary)
exports=SITE/'exports';exports.mkdir(exist_ok=True)
for regime in report['regimes']:
 name=regime['name'];tag=regime['asset_name'];source=OUT/f'{tag}_selected_fields.npz'
 d=np.load(source);payload={}
 for key in d.files:
  payload[key+'_full']=d[key]
  for size in [16,64]:payload[key+f'_{size}']=coarse(d[key],size)
 np.savez_compressed(exports/f'{name}_flows.npz',**payload)
 regime['data_url']=f'exports/{name}_flows.npz'
 regime['source_capture']=f'{name}.npz'
 regime['source_sha256']=hashlib.sha256((OUT/'captures'/f'{name}.npz').read_bytes()).hexdigest()
 regime['units']='Displacement in source-image pixels per short illumination pair; arrays use native x-right,y-down coordinates and are not vertically reflected.'
report['preprocessing_overhead_note']='Common CPU preprocessing measured about 15.6 ms per pair; estimator p95 budget excludes it, transfers, and selector inference.'
save_json(SITE/'report.json',report)
for name in ['runtime.json','final_validation_lock.json','final_validation_metrics.json','preprocessing.yaml','excluded_trials.json']:
 shutil.copyfile(OUT/name,SITE/name)
# A small standalone record, with explicit operational commands for the user.
notes='''PINBALL DIS SPECIALIZATION — 2026-10-25

Dashboard: http://100.93.224.45:8766/
Host alias: http://at-rtx4090x4.tail24c359.ts.net:8766/
Dashboard service: systemctl --user status flowgames-pinball-dashboard
Stop dashboard: systemctl --user stop flowgames-pinball-dashboard

PROPELLERS ARE INVARIANT: ID 8=-200 RPM, ID 20=+200 RPM.
The persistent hold_controller.py owns the CAN bus and keeps circulation
running between camera captures. Cylinder requests expire automatically;
expired requests set IDs 3/4/5 to zero while preserving propeller commands.
SIGTERM to that controller stops ALL five motors. Do not launch a competing
CAN controller. The standard shared lock inode is held exclusively.

CURRENT CANDIDATE LIBRARY, same preprocessed 1024x640 region:
DIS A: JAX DIS, patch=17, stride=9, gradient iterations=3,
       start_level=1, levels=1, variational refinement=0.
DIS B: JAX DIS, patch=15, stride=5, gradient iterations=4,
       start_level=2, levels=1, variational refinement=0.
Both use full-resolution output, zero initial flow, no temporal propagation.
Budget: 0.9 ms p95 synchronized GPU estimator-only time after warmup.
Common CPU preprocessing ~15.6 ms/pair, transfers, and selector are excluded.
No learned ART selector was trained or deployed by this experiment.

Cylinders 3=rear right, 4=rear left, 5=front.
Setting A: [150,150,150] RPM (IDs 3,4,5).
Setting B: [150,-150,0] RPM.
Both propellers remain [-200,200]. Each final run settled for 60 seconds.
Final library validation uses fixed_return_positive and fixed_counter3_counter.
Each contains 360 acquired frames; 24 evenly spaced short-pulse pairs were
scored, with 5 evenly spaced pairs displayed in the Figure-12-style views.

The independent references are (1) bidirectionally checked normalized window
correlation, 48 px windows, +/-20 px search; (2) forward/backward-filtered
pyramidal LK particle tracks. Neither is physical ground truth. The reported
5.4% balanced reference improvement is an oracle using the known regime,
compared with the better fixed library member. Nearby feasible fixed baselines
were checked. A ~0.942 ms fixed estimator improves on the chosen pair if the
budget is relaxed to ~1 ms. This is a tight-budget candidate, not a universal
accuracy claim or proof of realized learned-selector performance.

GEOMETRY AND DISPLAY:
Acquisition: supplied 1028x896 ROI, offsets 580/164, supplied homography.
Working rectified crop: x=3..1027, y=168..808, 1024x640. This removes the
channel-wall strip at the bottom of the vertically reflected display.
Source configs in ~/configs_exp were not changed. Working preprocessing is
results/pinball_specialization/preprocessing.yaml. No source-image resizing.
16x16 and 64x64 observations use bilinear center sampling, preserving source
pixel displacement units. Curl is computed at each grid with its original
pixel spacing. Display images are reflected vertically; native NPZ vectors
are not reflected. Red curl means counterclockwise in the displayed view.
Raw acquired images are retained before homography/preprocessing in captures/.
ROI overview images are contrast-enhanced for visibility, not camera changes.

PAIRING:
Camera frame starts are ~16.669 ms apart, while configured laser illumination
separation alternates 2.5 ms / ~30.8 ms. BlockID parity can change after a
missed trigger. Final pairs use an independent fixed OpenCV DIS check to
identify the short phase for each recording; candidate quality is not used
for phase selection. See pairing metadata in report.json/final metrics.

EXCLUSIONS:
All low_inlet and validation_slow runs varied propeller speeds and are excluded
from the requested result. An initial mixed-phase sweep is explicitly rejected.
The first fixed_counter2_negative analysis used the wrong illumination phase;
those values are isolated in rejected_phase_metrics.json and are not part of
any final claim. The original paper's dense A tuning exhausted GPU memory at
the larger crop; its B tuning was ~12 ms in the first screen.

REPRODUCE OFFLINE (no hardware access):
CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \\
 XLA_FLAGS=--xla_gpu_autotune_level=0 OPENBLAS_NUM_THREADS=1 \\
 .venv/bin/python scripts/pinball_specialization/validate_final_pair.py

Scripts are uncommitted under scripts/pinball_specialization/.
All results are ignored by Git under results/pinball_specialization/.
FlowGames checkout is origin/main at 4ddb8ff; no worktree or commit was created.
Paper source: PR #61, commit 5547997327177a302a6f71e353e64b7d10ae81fd.
'''
(OUT/'EXPERIMENT.txt').write_text(notes);(SITE/'EXPERIMENT.txt').write_text(notes)
manifest={'flowgames_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'files':{}}
for p in sorted((OUT/'captures').glob('*.npz')):
 manifest['files'][str(p.relative_to(OUT))]=dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),excluded_propeller_setting=p.stem.startswith(('low_inlet','validation_slow')))
save_json(OUT/'manifest.json',manifest)
print('Packaged two full/16/64 vector exports, frozen config, validation records and provenance.')
