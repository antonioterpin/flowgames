# ART selector recovery: Stage 1

This workflow prepares the DIS selector used by the physical experiment in
main-paper Section 3.2.2 and Supplementary F.1-F.4. It does not change the
existing tracking task, resets, Dreamer configuration, or visualization.

Run commands from the repository root with the FlowGames environment active
and `PYTHONPATH=src`. Outputs must use a writable directory outside the shared
reference archive. Hardware is opened only by `collect acquire`.

## Collection protocol

```bash
python -m experiments.flow_tracking.collect plan
python -m experiments.flow_tracking.collect plan --test
```

Commands preserve internal motor order `[3,4,5,8,20]`. Paper cylinders 1, 2,
3 correspond to motors 5, 3, 4. Label A (index 0) uses cylinder commands
`[-150,-150,150]` in internal order; B (index 1) uses `[150,-150,0]`.
Propellers remain at `[-200,200]` between recordings. No signs are inverted.

Acquisition requires a verified machine-local camera calibration with a
1028x896 sensor ROI and homography. Sensor offsets come from that calibration;
they are not inferred from the paper. The physical motor correspondence must
be checked on the actual apparatus before acquisition.

```bash
python -m experiments.flow_tracking.collect acquire --output "$SESSION"
python -m experiments.flow_tracking.collect acquire --test --output "$TEST_SESSION"
```

The default plan collects three training recordings per setting, then one
validation recording per setting, each after 30 seconds of settling and with
3600 sensor frames. Test collection is a separate invocation. The historical
study inserted ROI collection between DIS training and validation; this
DIS-only workflow records its actual timestamps instead of collecting unrelated
ROI data. For a new reproduction, retain an explicit time gap before validation
and collect the test session later. The historical 35.8-minute separation is
provenance of the original data, not a guaranteed delay of these commands.

Run collection as the sole physical experiment on its CAN channel and camera.
The existing actuator run-lock semantics are retained; no historical lock
monkeypatch or persistent motor controller is recovered.

The camera backend owns calibration and laser setup. Raw SDK results are read
to retain block IDs and camera timestamps omitted by `grab_image`. Frames are
stored as an NPZ and exported as untouched sensor PNGs and full-size rectified
PNGs. `pairs.csv` references rectified images. Crop/cap/stretch occurs during
dataset preparation, not PNG export. Pair phase is inferred from image motion
and warping and checked at multiple points; ambiguous phase, dropped blocks,
nonmonotonic timestamps, or incorrect RPM feedback reject the recording.
Depending on its first pulse phase, a fresh recording can have 1799 or 1800
complete pairs; the archived study has exactly 1799 per recording.

Acquisition rejects existing session directories and requires speed actuation mode
before opening hardware. Recover incomplete exports through the offline export
command instead of acquiring over existing raw data. Cylinders stop before
stacking or writing frames, while propeller circulation continues. On shutdown,
motor stopping and release precede camera cleanup; both cleanups are attempted.

Validation allows 1% deviation from the 60 Hz sensor cadence. Historical clocks
differ by about 0.015%; host delivery and feedback tolerate gaps up to one
second, covering two nominal feedback periods. Feedback must span both ends
of acquisition within one second; legacy `updated_unix` stamps are supported.
The configured 2500 us pulse separation is not independently measured by
frame-start timestamps.

Acquisition currently buffers a recording in RAM before NPZ export, requiring
several GB plus conversion overhead. Motor feedback is sampled approximately
every 0.5 seconds. Completed exports alone enter the manifest. Interrupted
exports remain incomplete and are not silently reused. Both devices close on
exceptions and interrupts; final shutdown uses the normal actuator close,
which stops all motors. This does not modify tracking reset behavior.

To export an original capture without hardware:

```bash
python -m experiments.flow_tracking.collect export \
  --archive "$CAPTURE_NPZ" --camera-config "$CAMERA_JSON" \
  --record "$RECORD_JSON" --output "$SESSION"
```

The record JSON has `record_id`, `split`, `label`, and `command_rpm` in the
five-motor internal order. Use a fresh destination; originals remain unchanged.
To combine later test data, create a four-column manifest with image paths
relative to the new manifest. Do not move frames between recording splits.

## Existing data and pinned training tools

The portable original DIS manifest is
`/shared/art-of-piv/datasets/pinball_20261025/manifests/dis_all_pairs.csv`.
It contains 10794 training, 3598 validation and 3598 test pairs. Labels are
expert preferences, not velocity ground truth. MAT `V` arrays are placeholders.

```bash
python -m experiments.flow_tracking.art audit --manifest "$MANIFEST"
```

Use a separate clean FlowGym source checkout at the revision in
`configs/art.yaml` (`a4e5056e691833f07caaca0012797ac70b39b189`). No local
patch is required. Its committed `uv.lock` and `cuda12,wandb` extras define the
training environment. `uv run --frozen` creates an isolated `.flowgym-env`
inside the output workspace; it does not replace FlowGames' runtime environment
or the source checkout's existing environment. Initial environment creation
requires cached packages or network access. CPU execution works when CUDA is
unavailable; no accelerator throughput is promised.

```bash
python -m experiments.flow_tracking.art prepare \
  --manifest "$MANIFEST" --source "$FLOWGYM_SOURCE" --output "$WORKSPACE"
python -m experiments.flow_tracking.art audit-dataset \
  --workspace "$WORKSPACE" --source "$FLOWGYM_SOURCE"
python -m experiments.flow_tracking.art train \
  --workspace "$WORKSPACE" --source "$FLOWGYM_SOURCE"
```

Preparation requires a new workspace. It invokes FlowGym's label builder,
copies only the two shared estimator configurations, and saves the source
revision, lock hash, manifest identity and resolved training recipe. The
training router has no image preprocessing because the builder has already
applied the deployment crop and intensity transforms. Validation is unaugmented
and exhausts the complete split with `num_batches: all`. Test pairs can be built
but never enter the training or validation sampler.

The default recipe is seed 0, batch 16, 3000 updates, constant Adam learning
rate 0.001, validation and saving every 500 steps, and the published photometric
augmentation. FlowGym owns optimization, validation and checkpoint writing.
The train command audits the dataset in the pinned source environment first.
Cache formats can differ from the installed runtime package: use `--source`
for training-dataset audits, rather than assuming matching runtime caches.
No complete training run was executed during Stage 1.

Prepared recipes contain resolved absolute paths for upstream tools launched
from their source directory. Re-prepare after relocating those inputs or a
prepared workspace. Source manifests and deployment bundles are independently
portable; runtime artifact resolution does not rely on private home paths.

## Checkpoint selection, evaluation and deployment

```bash
python -m experiments.flow_tracking.art select --checkpoint "$TRAINING_ROOT"
python -m experiments.flow_tracking.art evaluate \
  --manifest "$MANIFEST" --checkpoint "$SELECTED_CHECKPOINT" \
  --split val --output "$VALIDATION_OUTPUT"
python -m experiments.flow_tracking.art evaluate \
  --manifest "$MANIFEST" --checkpoint "$SELECTED_CHECKPOINT" \
  --split test --output "$TEST_OUTPUT"
```

Selection uses checkpoint validation `mean_error`, then earliest step for ties.
Point selection at one run's checkpoint root, not a directory combining seeds.
Evaluation restores weights in the installed runtime and processes every pair
of the requested split exactly once, including the final partial batch. It
writes image references relative to `predictions.csv`, predictions, probabilities, confusion
counts and per-recording counts. Accuracy means label agreement. `--limit N`
is an explicitly marked smoke evaluation, not full validation.

```bash
python -m experiments.flow_tracking.art export \
  --checkpoint "$SELECTED_CHECKPOINT" --output "$DEPLOYMENT_BUNDLE"
```

The bundle copies the checkpoint and library, includes checksums, and writes
`estimator.yaml` with relative artifact paths. Resolve it from any directory:

```python
from pathlib import Path
from experiments.flow_tracking.art import load_deployment
config = load_deployment(Path("bundle/estimator.yaml"))
```

This returns absolute runtime paths rebased against the bundle's current
location. The existing tracking preset already uses this DIS library/router;
its `flow_estimator_checkpoint` can name the bundle's absolute checkpoint
path. Stage 1 does not change that launcher.

## Review boundary and validation

Recovered behavior comes from archive commit `b98a8c06`: collection/export and
manifest semantics from `art_collection.py`, metadata acquisition from
`capture.py`, phase inference from `common.py`, recording/cache checks from
`audit_art_collection.py` and `audit_art_dataset.py`, and held-out scoring from
`evaluate_art_agent.py`. No historical script or FlowGym source tree is copied.

Focused tests use temporary fixtures and mocked devices. Run:

```bash
python -m pytest -o addopts='' \
  tests/units/experiments/test_flow_tracking_reproduction.py \
  tests/units/experiments/test_flow_tracking_collection_safety.py
```

Hardware timing, sustained capture/export performance and the current physical
motor layout remain unvalidated. Stage 2 owns the tracking reset correction,
evaluation preset and finite completion checks, required figure/trace exports,
full workflow documentation and PR preparation. Historical tracking recordings
and Dreamer weights are needed only for exact historical figure regeneration;
their absence does not prevent a new physical reproduction.

## Stage 1 offline validation record

Validated against FlowGames `7ca7776e`, the installed runtime package
`flow-gym-suite==0.2.1`, and pinned FlowGym source `a4e5056e`:

- All 17990 DIS manifest pairs resolve; no frame reuse or recording split leakage.
- Five phase windows in each original validation recording reproduce its saved
  parity and all 1799 pair indices exactly.
- Deployment preprocessing of a saved corrected frame differs from its archived
  MAT input by at most 0.0001221 on the 0-255 scale.
- The pinned builder processes four original pairs into 720x768 float32 MATs;
  its own environment verifies every categorical cache entry and placeholder.
- The preserved checkpoint 500 predicts all 3598 validation labels correctly,
  with confusion matrix `[[1799,0],[0,1799]]`.
- A copied, relocated checkpoint bundle restores through the existing pair
  estimator factory and produces a finite 720x768x2 DIS field.

No hardware or complete training run was executed. Large dataset contents were
not exhaustively rehashed. These checks establish selector replay and a small
preparation path, not physical acquisition throughput or a new trained model.
