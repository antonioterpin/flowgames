"""Publish the current spatial-target dashboard; no hardware or GPU access."""
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SITE=ROOT/'results/pinball_specialization/site'
panel=Path(__file__).with_name('flow_tracking_live_panel.html').read_text()
html='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Live spatial flow tracking</title><style>
:root{color-scheme:dark}body{font:16px Arial,sans-serif;background:#10151e;color:#e9eef5;max-width:1100px;margin:30px auto;padding:0 22px;line-height:1.55}a{color:#8fd8ff}.panel{background:#192433;border:1px solid #334155;border-radius:12px;padding:20px;margin:22px 0}canvas{width:100%;height:300px}.flows{display:grid;grid-template-columns:1fr 1fr;gap:15px}td,th{padding:10px;border-bottom:1px solid #405067;text-align:left}table{width:100%;border-collapse:collapse}.muted{color:#b3c2d5}.accent{color:#79dfb6}select,input{font:inherit}@media(max-width:650px){.flows{grid-template-columns:1fr}td,th{font-size:12px;padding:6px}}
</style></head><body><h1>Spatial flow tracking · ART of PIV</h1><p class="accent">Loading the fresh training run…</p>'''+panel+'''</body></html>'''
assert html.count('id="training"')==1
assert 'id="target-split"' in html
(SITE/'flow-targets.html').write_text(html)
print('Published flow-targets.html: spatial targets, live fields, episode curves, timings and input images.')
