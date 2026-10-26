"""Publish the offline target calibration; no hardware or GPU access."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from common import ROOT, SITE
from experiments.drag_control.setup_v1.flow_tracking import FlowTrackingTask

OUT = ROOT / 'results/pinball_specialization/flow_targets_20261026'
rows = pq.read_table(OUT / 'fields.parquet').to_pylist()
assert len(rows) == 1920
with initialize_config_module(config_module='experiments.drag_control.setup_v1.configs', version_base=None):
    config = OmegaConf.to_container(compose(config_name='config', overrides=['+experiment=pinball_flow_tracking']), resolve=True)
task = FlowTrackingTask.from_config(config['flow_tracking'])
if task.bottom_target is not None:
    # The current spatial task has its own live page, without old calibration panels.
    import runpy
    runpy.run_path(str(Path(__file__).with_name('publish_spatial_tracking.py')))
    raise SystemExit(0)
summary = []
by_recording = []
mean_fields = []
for model in ('A', 'B', 'Fixed', 'R12'):
    for split in ('train', 'val'):
        for label in (0, 1):
            selected = [r for r in rows if r['model'] == model and r['split'] == split and r['label'] == label]
            groups = defaultdict(list)
            for r in selected:
                groups[r['recording']].append(r['mean_u'])
            for recording, q in groups.items():
                by_recording.append(dict(model=model, split=split, label=label, recording=recording,
                    samples=len(q), mean=float(np.mean(q)), p05=float(np.percentile(q, 5)), p95=float(np.percentile(q, 95))))
            q = np.array([r['mean_u'] for r in selected])
            center = float(np.mean([np.mean(values) for values in groups.values()]))
            summary.append(dict(model=model, split=split, label=label, samples=len(q), recordings=len(groups),
                mean=center, p05=float(np.percentile(q,5)), p95=float(np.percentile(q,95)),
                nominal_target=task.targets[label],
                mean_absolute_error_to_fixed_target=float(np.mean(np.abs(q-task.targets[label])))))
            for axis in ('u','v'):
                assert all(len(r[axis]) == 256 for r in selected)
            mean_fields.append(dict(model=model, split=split, label=label,
                u=np.mean([r['u'] for r in selected],axis=0).tolist(),
                v=np.mean([r['v'] for r in selected],axis=0).tolist(),
                support=np.mean([r['support'] for r in selected],axis=0).tolist()))

target_spec = dict(
    status='prepared_not_started', waveform='square', hold_seconds=15, period_seconds=30,
    targets=list(task.targets), property='Mean endpoint error against a uniform target vector field on all 256 cells',
    formula_native='mean(norm(flow - [target_u,0],axis=-1))', grid=[16,16,2],
    units='source-image pixels per short-pulse image pair',
    reward='-mean_endpoint_error/2',
    measurement_estimator='pinball_fixed', policy_estimator='pinball_dis_art',
    target_source='User-chosen uniform vector targets (-2,0) and (0,0). Existing recordings do not establish attainability of either full field.',
    calibration_source='Equal-weight means from three training recordings per regime, 60 uniformly spaced pairs per recording.',
    validation='Separate existing validation recording per regime, 60 uniformly spaced pairs each; not used to set endpoints.',
    motor_regimes=[dict(label=0,name='opposingback',rpm3=-150,rpm4=-150,rpm5=150),dict(label=1,name='counter',rpm3=150,rpm4=-150,rpm5=0)],
    propellers={'8':-200,'20':200},
    observations='Target vector, ART 16x16 flow, torque, five motor RPMs, previous three actions, 30-second phase clock. No-flow omits only the ART flow; reference flow is filtered out of policy observations.',
    source_parquet_sha256=hashlib.sha256((OUT/'fields.parquet').read_bytes()).hexdigest(),
    limitations=['No physical ground truth; R12 is a sensitivity check.',
        'Steady endpoints are observed; 15-second transition reachability has not been measured.',
        'Uniform flow and a still viewing area may be unattainable with fixed propellers; this is a tracking objective.',
        'Periodic tracking alone does not demonstrate that flow observations are necessary.'],
)
(OUT/'targets.json').write_text(json.dumps(target_spec,indent=2)+'\n')
pq.write_table(pa.Table.from_pylist(summary),OUT/'summary.parquet',compression='zstd')
pq.write_table(pa.Table.from_pylist(by_recording),OUT/'recording_summary.parquet',compression='zstd')
schedule=[dict(elapsed_s=float(t),target=task.target(float(t))) for t in np.arange(0,60,1/30)]
pq.write_table(pa.Table.from_pylist(schedule),OUT/'schedule.parquet',compression='zstd')
payload=dict(protocol=target_spec,summary=summary,recordings=by_recording,fields=mean_fields,verification=json.loads((OUT/'verification.json').read_text()) if (OUT/'verification.json').exists() else None)
(SITE/'flow-targets.json').write_text(json.dumps(payload,separators=(',',':'))+'\n')
html=r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>16×16 flow tracking</title><style>
:root{color-scheme:dark}body{font:16px Arial,sans-serif;background:#10151e;color:#e9eef5;max-width:1100px;margin:30px auto;padding:0 22px;line-height:1.55}a{color:#8fd8ff}.panel{background:#192433;border:1px solid #334155;border-radius:12px;padding:20px;margin:22px 0}canvas{width:100%;height:300px}.flows{display:grid;grid-template-columns:1fr 1fr;gap:15px}.flows canvas{height:auto;aspect-ratio:768/720}td,th{padding:10px;border-bottom:1px solid #405067;text-align:left}table{width:100%;border-collapse:collapse}.muted{color:#b3c2d5}.accent{color:#79dfb6}select,input{font:inherit}code{color:#a5e0ff} @media(max-width:650px){.flows{grid-template-columns:1fr}td,th{font-size:12px;padding:6px}}</style>
<h1>Track a flow target, switch every 15 seconds</h1><p><a href="#training">Current training</a> · <a href="drag-training.html">Previous drag training</a> · <a href="drag-feedback-comparison.html">Flow / no-flow drag comparison</a></p>
<p class="accent">Loading current tracking status…</p>
<!--LIVE_TRACKING_PANEL-->
<section class="panel"><h2>Moving left, then staying still</h2><p>The target alternates between the uniform vectors <b>(−2, 0)</b> and <b>(0, 0)</b>, held for 15 seconds each. The former asks for leftward displacement of 2 source-image pixels per image pair; the latter asks for zero motion throughout the viewing area.</p><p>The reward is <b>−mean endpoint error / 2</b>, evaluated on all <b>256 vectors of the 16×16 field</b> after deployed antialiased downsampling. Vertical motion and spatially varying motion are penalized too. Opposite flows cannot cancel to satisfy the still target.</p><p id="formula"></p><canvas id="schedule"></canvas><label>Preview episode time <input id="time" type="range" min="0" max="59.99" step="0.1" value="0"> <span id="preview"></span></label></section>
<section class="panel"><h2>Existing recordings: horizontal displacement</h2><table><thead><tr><th>Motor regime (3,4,5 RPM)</th><th>Training mean u</th><th>Validation mean u</th><th>Validation 5–95% range</th></tr></thead><tbody id="targets"></tbody></table><p class="muted">These are descriptions of the existing regimes, not demonstrations that the new uniform targets are reachable. Three training and one validation recording per regime, 60 uniformly spaced pairs each (480 pairs total). Quantiles describe temporal variation.</p></section>
<section class="panel"><h2>Mean measured 16×16 fields</h2><label>Measurement <select id="model"><option>Fixed</option><option>R12</option><option>A</option><option>B</option></select></label> <label>Split <select id="split"><option value="val">Validation</option><option value="train">Training</option></select></label><div class="flows"><div><h3>Opposing back: recorded regime</h3><canvas id="field0"></canvas></div><div><h3>Counter: recorded regime</h3><canvas id="field1"></canvas></div></div><p class="muted">Same arrow scale in both panels; vectors and image rows are vertically flipped for display. Color indicates displacement magnitude. Dashed line marks the image midpoint for orientation; the reward uses every vector.</p><table><thead><tr><th>Estimator</th><th>Opposing back, validation mean</th><th>Counter, validation mean</th></tr></thead><tbody id="estimators"></tbody></table></section>
<section class="panel"><h2>Timing verification</h2><p id="timing">Pending offline replay.</p><p class="muted">Includes ART selection, both DIS estimates, common preprocessing, both 16×16 reductions and CPU synchronization. Camera acquisition, uploads, publication, logging and the controller are excluded. Live reference compute/transfer and publish/log timings will be recorded separately. This is not yet a physical 30 Hz test.</p></section>
<section class="panel"><h2>Reward and observations</h2><p><code>reward = −mean(norm(flow − [target_u, 0])) / 2</code>. Perfect tracking gives 0; an error equal to the endpoint separation gives −1. A single frozen fixed DIS measures reward for both targets. ART selects the flow presented to the controller. The fixed reward field is not a policy observation.</p><p>The policy receives the two-component target vector, its ART-selected 16×16 field, torque, motor speeds, previous actions and a 30-second phase clock. The no-flow variant receives the same target and scalar feedback, with no measured flow. The target never commands motors directly.</p><p>200-episode upper limit, 1,800 control steps per episode. Same existing physical entrypoint, three cylinders limited to ±150 RPM, propeller 8 at −200 RPM and 20 at +200 RPM. Startup includes the established 60-second still-water torque zero; settling and baseline collection remain in the lifecycle. Local logging only.</p><p class="muted">These steady recordings establish distinguishable regimes. They do not establish reachability of the requested targets, transition speed or a feedback advantage. R12 is a slower sensitivity check, not physical ground truth. Several motor settings may approximate the same target flow.</p></section>
<script>
let data;const $=s=>document.querySelector(s),fmt=x=>x.toFixed(3);
function context(id){const c=$(id),b=c.getBoundingClientRect(),d=devicePixelRatio||1;c.width=b.width*d;c.height=b.height*d;const g=c.getContext('2d');g.scale(d,d);return [g,b.width,b.height]}
function schedule(){const [g,w,h]=context('#schedule'),a=data.protocol.targets,[lo,hi]=[a[0]-.5,a[1]+.5],L=55,R=20,T=20,B=35,x=t=>L+t/60*(w-L-R),y=q=>T+(hi-q)/(hi-lo)*(h-T-B),t=+$('#time').value;g.font='13px Arial';g.fillStyle='#c4d1e1';for(const q of a){g.strokeStyle='#3c4b60';g.beginPath();g.moveTo(L,y(q));g.lineTo(w-R,y(q));g.stroke();g.fillText(fmt(q),0,y(q)+4)}for(let s=0;s<=60;s+=15)g.fillText(s+' s',x(s)-8,h-10);g.strokeStyle='#79dfb6';g.lineWidth=3;g.beginPath();g.moveTo(x(0),y(a[0]));for(let k=0;k<4;k++){g.lineTo(x((k+1)*15),y(a[k%2]));if(k<3)g.lineTo(x((k+1)*15),y(a[(k+1)%2]))}g.stroke();let target=a[Math.floor(t/15)%2];g.fillStyle='#ffb26b';g.beginPath();g.arc(x(t),y(target),6,0,2*Math.PI);g.fill();$('#preview').textContent=t.toFixed(1)+' s → '+fmt(target)}
function flows(){const m=$('#model').value,s=$('#split').value;for(let label=0;label<2;label++){const f=data.fields.find(v=>v.model===m&&v.split===s&&v.label===label),[g,w,h]=context('#field'+label),L=12,T=12,W=w-24,H=h-24,cw=W/16,ch=H/16;for(let row=0;row<16;row++)for(let col=0;col<16;col++){let i=(15-row)*16+col,u=f.u[i],v=-f.v[i],mag=Math.hypot(u,v);g.fillStyle='hsl('+(220-190*Math.min(1,mag/4))+',55%,'+(17+12*Math.min(1,mag/4))+'%)';g.fillRect(L+col*cw,T+row*ch,cw,ch);let x=L+(col+.5)*cw,y=T+(row+.5)*ch,dx=u*cw*.3,dy=v*ch*.3;g.strokeStyle='#e8f5ff';g.lineWidth=1.2;g.beginPath();g.moveTo(x,y);g.lineTo(x+dx,y+dy);let angle=Math.atan2(dy,dx);g.lineTo(x+dx-3*Math.cos(angle-.5),y+dy-3*Math.sin(angle-.5));g.moveTo(x+dx,y+dy);g.lineTo(x+dx-3*Math.cos(angle+.5),y+dy-3*Math.sin(angle+.5));g.stroke()}g.setLineDash([6,5]);g.strokeStyle='#ffcf88';g.lineWidth=2;g.beginPath();g.moveTo(L,T+H/2);g.lineTo(L+W,T+H/2);g.stroke();g.setLineDash([])}}
fetch('flow-targets.json').then(r=>r.json()).then(d=>{data=d;if(d.verification){const t=d.verification.combined_pipeline_ms;$('#timing').textContent='ART plus common reward measurement: median '+t.median.toFixed(2)+' ms · 95th percentile '+t.p95.toFixed(2)+' ms · '+t.samples+' synchronized calls.';}$('#formula').textContent='Targets: '+fmt(d.protocol.targets[0])+' ↔ '+fmt(d.protocol.targets[1])+', held for 15 seconds each. Period: 30 seconds.';$('#targets').innerHTML=d.protocol.motor_regimes.map(r=>{let v=d.summary.find(x=>x.model==='Fixed'&&x.split==='val'&&x.label===r.label);return '<tr><td>'+r.name+' ('+[r.rpm3,r.rpm4,r.rpm5].join(', ')+')</td><td>'+fmt(d.summary.find(x=>x.model==='Fixed'&&x.split==='train'&&x.label===r.label).mean)+'</td><td>'+fmt(v.mean)+'</td><td>'+fmt(v.p05)+' to '+fmt(v.p95)+'</td></tr>'}).join('');$('#estimators').innerHTML=['A','B','Fixed','R12'].map(m=>'<tr><td>'+m+'</td>'+[0,1].map(l=>'<td>'+fmt(d.summary.find(x=>x.model===m&&x.split==='val'&&x.label===l).mean)+'</td>').join('')+'</tr>').join('');schedule();flows()});$('#time').oninput=schedule;$('#model').onchange=flows;$('#split').onchange=flows;window.onresize=()=>{if(data){schedule();flows()}};
</script></html>'''
panel=(Path(__file__).parent/'flow_tracking_live_panel.html').read_text()
assert html.count('<!--LIVE_TRACKING_PANEL-->') == 1, 'Live panel insertion point is missing'
html=html.replace('<!--LIVE_TRACKING_PANEL-->',panel,1)
(SITE/'flow-targets.html').write_text(html)
# Keep the previously shared landing pages useful when the active task changes.
notice = ('<aside id="current-tracking-link" style="padding:18px;margin:18px 0;'
          'border:2px solid #79dfb6;border-radius:10px;background:#192433;color:#e9eef5">'
          '<b>Current experiment: flow-target tracking</b> · '
          '<a style="color:#8fd8ff" href="flow-targets.html?v=training-curves#training">'
          'Open live training curves and episode results</a>'
          '<br>The drag results below belong to the earlier experiment.</aside>')
for name in ['index.html', 'drag-training.html', 'art-training.html']:
    landing = SITE / name
    if landing.exists():
        page = landing.read_text()
        if 'id="current-tracking-link"' not in page and '<h1' in page:
            message = notice if name == 'drag-training.html' else notice.replace(
                '<br>The drag results below belong to the earlier experiment.', '')
            landing.write_text(page.replace('<h1', message + '<h1', 1))
print(json.dumps(target_spec,indent=2))
