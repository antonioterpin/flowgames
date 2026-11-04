# Flow-tracking episode report

```bash
uv run --no-sync python -m experiments.flow_tracking.visualize
```

Open the printed Tailscale URL (on the lab machine,
**http://100.93.224.45:8791**). Use `--host 127.0.0.1` for localhost,
`--port PORT` to choose a port, or `--run PATH` to select a recording.
The latest run is selected at startup. Stop with Ctrl+C.

Refresh the page or press **Refresh records** to load all recorded episodes.
Each row contains the upper/lower horizontal-flow plot against references,
selected flow fields, and both PIV exposures at the same times. Click a
snapshot to enlarge it. Times and display gain remain in the URL.

Defaults follow the paper's tracking-sequence provenance and renderer:
**1, 10, 20, 29, 31, 33, 45, 59 s**; viridis magnitude **0–6 px/pair**;
fixed arrows at **0.64 grid units per displacement pixel**; every second
vector; one vertical reflection. All tracking plots share axes. The
**15 / 45 s** preset uses the main figure's phase midpoints.

Matches stay in the same target phase, within the adjustable ±0.1 s tolerance.
Actual timestamps and offsets are shown. Images use logging timestamps;
flow uses acquisition timestamps, so this is an approximate temporal match.
Raw images are vertically reflected without reapplying model preprocessing.
The shared PIV display gain defaults to 4×; select 1× for raw grayscale.

Legacy images overwritten by reused filenames appear as gaps. New experiment
processes save unique `image_pair/episodeN_STEP.npy` files with both exposures.
The report supports both formats and never substitutes overwritten records.

Local capture uses the existing experiment settings: `storage.enabled=true`,
`storage.image_period_s=0.001`, `storage.flow_period_s=0.001`, and
`storage.wandb_payloads=false`. The 1 ms period is below the 30 Hz image-stream
interval, so each pair processed by that stream is eligible for recording.
Both full-resolution exposures are saved in the raw pair file; resets are
excluded. These settings do not recover frames skipped by acquisition or
processing. The filename fix applies on the next experiment launch.

The report reads appended metadata only on refresh, loads visible media on
demand, and uses no hardware or GPU. Images are limited to 640-pixel previews,
two concurrent requests, and a 48-entry cache. No live viewer runs alongside it.

Tests: `uv run --no-sync pytest -o addopts='' tests/units/experiments/test_flow_tracking_visualization.py`
