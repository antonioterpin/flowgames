# Quieting simulation data collection

Collect the two-actuator periodic Navier–Stokes quieting task from
[FlowGym PR #27](https://github.com/fbanelli/flowgym/pull/27). The physical
solver, persistent SynthPix particles, fixed DIS library, seeded physical
variation, and completed-pair PID feedback come from that experiment.
FlowGames owns simulation and collection; FlowGym owns estimators and CNNs.
Training, policy evaluation, sensitivity campaigns and paper exports are
outside this collection command.

## Run

From a source checkout:

```bash
uv sync --extra dev
PYTHONPATH=src uv run python -m experiments.quieting.run
```

For CUDA, provision the appropriate extra first (`--extra cuda13` or
`--extra cuda12`). Follow the project's GPU selection guidance.

The Hydra preset is
[`nominal.yaml`](../../src/experiments/quieting/configs/nominal.yaml).
The default run collects 12 training and six validation seeds under five
teacher policies (90 episodes, 380 pairs each). Dense float32 flow labels
alone occupy about 67 GiB at the nominal 512×512 resolution, plus PNGs and
logs. Start with the smoke configuration to check the pipeline.
The 30 test seeds remain
held out. Each teacher runs its own closed loop; a given seed shares the
same initial flow, viscosity and initial particle realization across teachers.

An inexpensive CPU smoke run using real SynthPix and DIS:

```bash
PYTHONPATH=src JAX_PLATFORMS=cpu uv run python -m experiments.quieting.run \
  task.grid=32 task.fine_mode=4 task.dt=0.01 task.cadence=0.02 \
  task.horizon=0.04 task.initial_broad=0.1 camera.size=32 \
  'splits.train=[41000]' 'collect_splits=[train]' 'teachers=[ideal_pair]' \
  output=/tmp/quieting-smoke
```

Use a fresh output directory. Existing paths are rejected, including partial
runs, so collected data cannot be silently overwritten or mixed. Hydra saves
its resolved command/configuration alongside its run directory; Goggles also
stores the typed collection configuration inside the dataset. To shard a
campaign, override seed lists and use a separate output path for each worker.
For concurrent commands, give each process a unique `GOGGLES_SOCKET` (short
Unix socket path) so their logging lifecycles are independent.

`collect_splits=[test]` explicitly collects the held-out cohort. Do not add
those episodes to training or validation. Teacher choices are
`whole_frame_oracle`, `specialist0`, `specialist1`, `reference`, and
`ideal_pair`. The oracle chooses between the first two library entries by
whole-frame endpoint error; the independent reference is entry two.

## Data contract

Goggles' `LocalStorageHandler` writes all artifacts and the `log.jsonl`
manifest. No experiment-specific serializer, cache, dataset class or logger
handler is introduced. Emissions use synchronous handoff for backpressure;
collection calls `gg.finish()` to drain the transport and finalize storage.

For prefix `<split>/<seed>-<teacher>` and `N` command intervals:

| Path | Contents |
| --- | --- |
| `artifacts/config_0.json` | Schema version 1, resolved study and collected splits |
| `artifacts/<prefix>/episode_0.json` | Physical/image seeds, initial amplitudes, viscosity and pulse realization |
| `images/<prefix>/frame_0.png` … `frame_N.png` | Lossless uint8 grayscale particle images |
| `vector_fields/<prefix>/truth_1.npy` … `truth_N.npy` | Dense `(H, W, 2)` material displacements in pixel `(x, y)` units |
| `log.jsonl` | Goggles events with split, seed, teacher, step and relative artifact paths |
| `artifacts/<prefix>/complete_N.json` | Number of successfully simulated pairs |

Pair `j` (one-based) consists of frames `j-1` and `j`, labelled by
`truth_j.npy`. Pair 1 is the initial unforced exposure interval
`[-cadence, 0]`. A metric event at step `j` has command time
`(j-1) * cadence`. Its `commands` apply to the **next** interval, never to the
pair used to compute them. The last command's response is recorded in RMS
samples, but its subsequent image pair is outside this training dataset.

Metric payloads contain `commands`, `choice` (`-1` for ideal feedback),
`epe`, `window_epe`, `observed`, `ideal_observed`, `modal_estimates` and `rms`.
The three-entry EPE arrays follow the configured specialist0, specialist1,
reference order. Modal estimates flatten the `(3, 2)` coefficient array in
that same order. RMS contains both endpoints and all PDE substeps of the
following held-command interval; neighboring rows share an endpoint.
Ground-truth flow is the integrated material displacement, not instantaneous
endpoint velocity. PNGs retain the renderer's original pixel values.

Read the generated files using standard tools, for example:

```python
from pathlib import Path

import cv2
import numpy as np

root = Path("/tmp/quieting-smoke")
prefix = "train/41000-ideal_pair"
previous = cv2.imread(str(root / "images" / prefix / "frame_0.png"), 0)
current = cv2.imread(str(root / "images" / prefix / "frame_1.png"), 0)
truth = np.load(root / "vector_fields" / prefix / "truth_1.npy")
```

These images and labels are inputs for downstream estimator training.
The old PR #27 `images.npy`/`trajectory.npz` campaign layout is not the output
format here; its training and paper scripts need an adapter to consume this
Goggles dataset. Existing archived campaigns remain valid at their original
FlowGym commit.

## Validation

```bash
PYTHONPATH=src JAX_PLATFORMS=cpu uv run pytest \
  tests/units/experiments/test_quieting_physics.py \
  tests/units/experiments/test_quieting_collection.py
```

Tests check analytic shear decay, periodic sampling, incompressibility,
forcing and PID signs, original seeded realizations, disjoint cohorts, and
real collection through a separate Goggles host. The collection test reads
back the PNG/NumPy files and event stream after process shutdown.
