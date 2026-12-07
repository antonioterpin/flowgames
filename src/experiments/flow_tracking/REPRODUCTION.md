# ART of PIV reproduction

Collect labeled image pairs, train the DIS selector, and export its checkpoint
for the pinball flow-tracking experiment described in main-paper Section 3.2.2
and Supplementary F.1-F.4.

Run these commands from the repository root with the FlowGames environment
active and `PYTHONPATH=src`. Choose writable output directories outside the
shared reference archive.

## Collection protocol

```bash
python -m experiments.flow_tracking.collect plan
python -m experiments.flow_tracking.collect plan --test
```

Internal motor order is `[3,4,5,8,20]`. Paper cylinders 1, 2, 3 correspond to
motors 5, 3, 4. Label A (index 0) uses cylinder commands `[-150,-150,150]` RPM;
B (index 1) uses `[150,-150,0]` RPM. Propellers hold `[-200,200]` RPM between
recordings. Verify this motor correspondence on the apparatus before capture.

Configure the sensor ROI, offsets, rectified dimensions, and homography in
the machine-local camera calibration. Rectified grayscale images must be at
least 768x720 pixels for the model crop. Run collection as the sole experiment
using its CAN channel and camera, with the actuators in speed mode.

```bash
python -m experiments.flow_tracking.collect acquire --output "$SESSION"
python -m experiments.flow_tracking.collect acquire --test --output "$TEST_SESSION"
```

The default plan collects three training recordings and one validation
recording per setting. Each recording follows 30 seconds of settling and
captures 3601 sensor frames at 60 Hz, yielding 1800 complete short-pulse pairs
for either starting phase. The archived study used 3600 frames and retained
1799 pairs per recording. Test collection is a separate invocation. The
archived train/validation gap was 35.8 minutes; this plan runs the listed
recordings consecutively. Schedule a separate collection session when a
larger time gap is required.

Captures retain sensor pixels, camera timestamps, block IDs, host timestamps,
motor commands, and feedback. Each `captures/<record_id>/` directory contains
`vector_fields/*.npy`, an `artifacts/capture.json` field index, and `log.jsonl`
with the saved payload paths. The field index is written after all arrays.
A recording is buffered in RAM before saving, requiring several GB plus
conversion overhead.

Exports contain lossless sensor and rectified PNGs under
`recordings/<record_id>/images/{sensor_raw,frames}/`. Their log entries include
frame index, block ID, and camera and host timestamps. Completed exports have
`artifacts/recording.json` with pixel hashes and validation results. `pairs.csv`
references rectified frames; dataset preparation applies the model crop and
intensity transforms.

Pair phase is inferred from motion and warped-image correlation at up to five
windows across each recording. Ambiguous or changing phase, dropped blocks,
nonmonotonic timestamps, and incorrect RPM feedback reject the recording.
Sensor cadence allows 1% deviation from 60 Hz. Host timestamps and feedback
allow gaps of one second; feedback must cover both recording endpoints within
that limit. Feedback is sampled about every 0.5 seconds. The 2500 us pulse
separation is a trigger setting; frame timestamps measure sensor cadence.

Acquisition requires a new session directory. Cylinders stop before frame
stacking and storage, with propeller circulation retained between recordings.
On completion, exceptions, or interrupts, motors stop and release before camera
cleanup, and both device cleanups are attempted.

Use offline export to recover a saved capture into a fresh destination.
`--archive` accepts a completed capture directory or a legacy NPZ file:

```bash
python -m experiments.flow_tracking.collect export \
  --archive "$CAPTURE" --camera-config "$CAMERA_JSON" \
  --record "$RECORD_JSON" --output "$SESSION"
```

The record JSON contains `record_id`, `split`, `label`, and `command_rpm` in
five-motor internal order. Only completed exports enter the manifest. To combine
later test data, write a four-column manifest with paths relative to its
location and keep each recording wholly within its assigned split.

## Dataset preparation and training

The archived DIS manifest is
`/shared/art-of-piv/datasets/pinball_20261025/manifests/dis_all_pairs.csv`.
It contains 10794 training, 3598 validation, and 3598 test pairs. Labels specify
expert estimator preferences; the MAT `V` arrays are placeholders.

`--source` selects a clean FlowGym checkout at the `flowgym_revision` commit
in `configs/art_of_piv.yaml`. This pins the dataset builder and training CLI,
including their cache format. Its committed `uv.lock` and `flowgym_extras`
select the training dependencies. Commands run with `uv run --frozen` in the
workspace's `.flowgym-env`; initial setup needs cached packages or network
access. CPU execution is supported when CUDA is unavailable.

```bash
python -m experiments.flow_tracking.art_of_piv prepare \
  --manifest "$MANIFEST" --source "$FLOWGYM_SOURCE" --output "$WORKSPACE"
python -m experiments.flow_tracking.art_of_piv train \
  --workspace "$WORKSPACE" --source "$FLOWGYM_SOURCE"
```

Prepare into a new workspace. The manifest must use explicit `train`, `val`,
or `test` splits and labels A=0 or B=1. Training and validation each require
both labels. Each pair must share a recording directory, each recording must
keep one split and label, and frames cannot repeat. Frames must be uint8
grayscale and at least 768x720 pixels (width x height).

Preparation records the source revision, lock hash, manifest path and hash,
and resolved recipe. It saves the deployment settings and ordered A/B library
in `deployment.yaml` and `library.yaml`. The builder applies crop and intensity
transforms once. Validation uses the full split without augmentation
(`num_batches: all`). Test pairs remain reserved for evaluation.

Defaults are seed 0, batch size 16, 3000 updates, Adam learning rate 0.001,
validation and saving every 500 steps, and photometric augmentation from the
recipe. Training requires cached expert labels. Re-prepare after moving a
workspace or its inputs because the generated recipes contain absolute paths.

## Checkpoint selection, evaluation, and deployment

```bash
python -m experiments.flow_tracking.art_of_piv select --checkpoint "$TRAINING_ROOT"
python -m experiments.flow_tracking.art_of_piv evaluate \
  --workspace "$WORKSPACE" --manifest "$MANIFEST" \
  --checkpoint "$SELECTED_CHECKPOINT" --split val --output "$VALIDATION_OUTPUT"
python -m experiments.flow_tracking.art_of_piv evaluate \
  --workspace "$WORKSPACE" --manifest "$MANIFEST" \
  --checkpoint "$SELECTED_CHECKPOINT" --split test --output "$TEST_OUTPUT"
```

Selection uses validation `mean_error`, with the earliest step breaking ties.
Pass one run's checkpoint root. For evaluation and export, pass the prepared
workspace used to train the selected checkpoint. Both commands use its
`deployment.yaml` and ordered `library.yaml`. Evaluation restores weights in
the installed runtime and scores every pair in the selected split, including
a final partial batch. Outputs include relative image references, predictions,
probabilities, confusion counts, and counts by recording. Accuracy measures
label agreement. Use `--limit N` for an explicitly marked smoke evaluation.

```bash
python -m experiments.flow_tracking.art_of_piv export \
  --workspace "$WORKSPACE" --checkpoint "$SELECTED_CHECKPOINT" \
  --output "$DEPLOYMENT_BUNDLE"
```

The bundle contains the checkpoint, estimator library, checksums, and
`estimator.yaml` with relative artifact paths. Resolve its runtime paths after
moving the bundle with:

```python
from pathlib import Path
from experiments.flow_tracking.art_of_piv import load_deployment

config = load_deployment(Path("bundle/estimator.yaml"))
```

Set the tracking run's `flow_estimator_checkpoint` to the bundle's absolute
checkpoint path. See the [tracking guide](../../../docs/experiments/flow_tracking.md)
for launch, observation selection, and evaluation settings.

## Validation

```bash
python -m pytest -o addopts='' \
  tests/units/experiments/test_flow_tracking_reproduction.py \
  tests/units/experiments/test_flow_tracking_collection_safety.py \
  tests/units/experiments/test_pinball_flow_tracking.py
```

These tests cover recording and dataset validation, device cleanup, deployment
paths, and policy inputs using temporary data and simulated device responses.
Physical timing, sustained capture throughput, and motor correspondence require
validation on the apparatus.
