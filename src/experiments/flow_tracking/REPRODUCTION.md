# ART of PIV reproduction

Reproduce the DIS selector for the pinball flow-tracking experiment
(main paper Section 3.2.2 and Supplementary F.1-F.4).

Set up the [FlowGames environment](../../../README.md) with `uv` available.
Run the commands from the repository root with that environment active and
`PYTHONPATH=src`. Set the path variables below to your inputs and writable
destinations outside the shared reference archive.

## 1. Choose the input data

To use the archived recordings, set `MANIFEST` to
`/shared/art-of-piv/datasets/pinball_20261025/manifests/dis_all_pairs.csv`
and skip to step 3. To collect new recordings, first inspect the plans.

```bash
python -m experiments.flow_tracking.collect plan
python -m experiments.flow_tracking.collect plan --test
```

[The collection config](configs/collection.yaml) defines the paper-to-motor
mapping, commands, recording schedule, camera timing, and acceptance limits.
Verify the motor mapping on the apparatus before capture.

## 2. Collect and export new recordings

Use a verified [machine-local calibration](../../../local.yaml.example) for
the sensor ROI, offsets, rectified dimensions, and homography. Use MyActuator
motors in speed mode and give collection exclusive access to the CAN channel
and camera. Allow several GB of free RAM for buffering each recording.

```bash
python -m experiments.flow_tracking.collect acquire --output "$SESSION"
python -m experiments.flow_tracking.collect acquire --test --output "$TEST_SESSION"
```

Use a new directory for each session. Cylinders stop between recordings while
the propellers maintain circulation. The collector attempts motor and camera
cleanup on completion, error, or interrupt. Validate timing and sustained
capture throughput on the apparatus.

Each session's `pairs.csv` lists completed exports. Collection rejects
recordings with invalid frame timing or continuity, ambiguous or changing
pulse phase, or invalid motor feedback. To recover a saved capture into a
fresh destination, use the session's `camera_config.json` and save the matching
record from `collection_plan.json` as `RECORD_JSON` with `record_id`, `split`,
`label`, and `command_rpm` in the collection config's `motor_ids` order.
`CAPTURE` can be a completed capture directory or a legacy NPZ file.

```bash
python -m experiments.flow_tracking.collect export \
  --archive "$CAPTURE" --camera-config "$CAMERA_JSON" \
  --record "$RECORD_JSON" --output "$RECOVERY_SESSION"
```

Set `MANIFEST` to the exported `pairs.csv` or combine the session manifests
for train, validation, and test. Keep the header `frame1,frame2,label,split`
and make image paths relative to the combined manifest.

## 3. Prepare the dataset and train the selector

Use rectified uint8 grayscale pairs at least as large as the crop specified by
`target_width` and `target_height` in the
[DIS router config](../shared/configs/flow_estimators/pinball_dis_router.yaml).
Keep each pair in one recording directory and each recording in one split with
one label. Use every frame at most once.
Use `train`, `val`, and `test` as split names and the A/B label IDs in
[the collection config](configs/collection.yaml). Both training and validation
need both labels. Reserve test pairs for final evaluation.

Use a new `WORKSPACE` and a clean FlowGym checkout at the `flowgym_revision`
in [the training recipe](configs/art_of_piv.yaml). The recipe defines the
training settings and dependency extras. FlowGym's `uv.lock` pins its
environment. Initial setup needs cached packages or network access. CPU
execution is supported when CUDA is unavailable.

```bash
python -m experiments.flow_tracking.art_of_piv prepare \
  --manifest "$MANIFEST" --source "$FLOWGYM_SOURCE" --output "$WORKSPACE"
python -m experiments.flow_tracking.art_of_piv train \
  --workspace "$WORKSPACE" --source "$FLOWGYM_SOURCE"
```

Training requires cached expert labels and uses the full validation split
without augmentation. Keep the prepared workspace with the run. It records
the source revision, lock and manifest hashes, resolved recipe, and deployment
settings. Re-run preparation if you move the workspace or its inputs.

## 4. Select and evaluate a checkpoint

Set `TRAINING_ROOT` to one run's checkpoint root. Use the path printed by
`select` as `SELECTED_CHECKPOINT`. Selection minimizes validation
`mean_error` and breaks ties in favor of the earliest step. Use the same
prepared workspace and dataset for both evaluations.

```bash
python -m experiments.flow_tracking.art_of_piv select --checkpoint "$TRAINING_ROOT"
python -m experiments.flow_tracking.art_of_piv evaluate \
  --workspace "$WORKSPACE" --manifest "$MANIFEST" \
  --checkpoint "$SELECTED_CHECKPOINT" --split val --output "$VALIDATION_OUTPUT"
python -m experiments.flow_tracking.art_of_piv evaluate \
  --workspace "$WORKSPACE" --manifest "$MANIFEST" \
  --checkpoint "$SELECTED_CHECKPOINT" --split test --output "$TEST_OUTPUT"
```

## 5. Export and run flow tracking

```bash
python -m experiments.flow_tracking.art_of_piv export \
  --workspace "$WORKSPACE" --checkpoint "$SELECTED_CHECKPOINT" \
  --output "$DEPLOYMENT_BUNDLE"
```

Keep the bundle together when moving it. Set `flow_estimator_checkpoint` to
the absolute path of its `checkpoint` directory and follow the
[pinball tracking guide](../../../docs/experiments/flow_tracking.md) to launch
the experiment. To load a moved bundle in Python, pass its `estimator.yaml`
path to `experiments.flow_tracking.art_of_piv.load_deployment`.

## Optional software checks

```bash
python -m pytest -o addopts='' \
  tests/units/experiments/test_flow_tracking_reproduction.py \
  tests/units/experiments/test_flow_tracking_collection_safety.py \
  tests/units/experiments/test_pinball_flow_tracking.py
```
