# Pinball flow tracking

Train or evaluate a Dreamer policy that controls the pinball cylinders to track
uniform and split-region flow targets. The ART of PIV reproduction steps below
train and export the flow estimator used by the experiment.

## Run the experiment

Set up the [FlowGames environment](../../README.md) and run commands from the
repository root. For hardware runs, point `FLOWGAMES_LOCAL_CONFIG` to your
verified [machine-local calibration](../../local.yaml.example). Check the motor
mapping and commands against the apparatus before starting. During resets, the
experiment stops the motors, restores the baseline, and waits for flow to settle.

Review the [experiment configuration](../../src/experiments/flow_tracking/configs/config.yaml)
for targets, timing, motor speeds, vision and Dreamer device settings, and
recording intervals. Set `FLOW_ESTIMATOR_CHECKPOINT` to a matching checkpoint
directory or versioned FlowGym checkpoint URI.

```bash
FLOWGAMES_SIM=false uv run python -m experiments.flow_tracking.run \
  flow_estimator_checkpoint="$FLOW_ESTIMATOR_CHECKPOINT"
```

Append `--cfg job --resolve` to inspect the resolved configuration before
starting hardware. Use simulation to check the run lifecycle and the apparatus
to validate the physical flow response.

- Add `viewer=true` for live monitoring. Use `viewer_views` to choose which
  panels to show.
- Use `flow_tracking.include_flow_averaging=true` to smooth flow estimates.
  The published default is `[target_flow, flow, episode_time, tracking_reward,
  motor_speeds, previous_action]`. Use `agent.observations=[...]` to select
  the complete input set and `agent.zero_observations` to mask selected inputs.
- To evaluate a trained policy, add `agent.eval=true`, set
  `agent.load_model` to the completed Dreamer checkpoint at `logs/ckpt` in
  the training run, and set `agent.max_episodes` for the evaluation budget.
  See [the evaluation termination issue](https://github.com/antonioterpin/flowgames/issues/327).

The agent polls for observation readiness every `POLLING_TIME_S` (10 us,
100 kHz nominal). Fresh 30 Hz publisher samples pace control steps.

## Review a recording

Runs under `results/experiments/flow_tracking/` contain tracking metrics and
recorded camera pairs and flow fields when storage is enabled. Training runs
also contain Dreamer checkpoints and learning curves.

```bash
uv run --no-sync python -m experiments.flow_tracking.visualize
```

Open the printed Tailscale URL, or add `--host 127.0.0.1` for local access.
The report opens the latest recording. Use `--run PATH` to choose another run
and `--port PORT` to change the port. Refresh to load newly recorded episodes
and click a snapshot to enlarge it. Stop the report with Ctrl+C.

The report shows measured flow against targets, with flow snapshots and both
raw and preprocessed camera exposures. Snapshot times are matched
approximately within the same target phase. When available, the report uses
preprocessing settings saved with the run, with the
[estimator preset](../../src/experiments/shared/configs/flow_estimators/pinball_dis_router.yaml)
as a fallback.

## Reproduce the ART of PIV flow estimator

Use the active FlowGames environment and set `PYTHONPATH=src`. Set the path
variables in the commands to your inputs and fresh, writable destinations
outside the shared reference archive.

### 1. Choose or collect recordings

To use the archived dataset, set `MANIFEST` to
`/shared/art-of-piv/datasets/pinball_20261025/manifests/dis_all_pairs.csv`
and continue to dataset preparation.

For new recordings, review the
[collection configuration](../../src/experiments/flow_tracking/configs/collection.yaml)
and inspect the training/validation and test plans before capture.

```bash
python -m experiments.flow_tracking.collect plan
python -m experiments.flow_tracking.collect plan --test
```

Verify the motor mapping and machine-local camera calibration. Use
MyActuator motors in speed mode, give the collector exclusive access to the CAN
channel and camera, and allow several GB of free RAM for capture. Cylinders stop
between recordings while the propellers maintain circulation. The collector
attempts motor and camera cleanup on completion, error, or interrupt. Verify
capture timing and sustained throughput on the apparatus.

```bash
python -m experiments.flow_tracking.collect acquire --output "$SESSION"
python -m experiments.flow_tracking.collect acquire --test --output "$TEST_SESSION"
```

Each session's `pairs.csv` lists completed exports. To re-export a capture
directory or legacy NPZ, set `CAMERA_JSON` to the session's
`camera_config.json` and save the matching entry from `collection_plan.json`
as `RECORD_JSON`. Include `record_id`, `split`, `label`, and `command_rpm`
in the configured `motor_ids` order.

```bash
python -m experiments.flow_tracking.collect export \
  --archive "$CAPTURE" --camera-config "$CAMERA_JSON" \
  --record "$RECORD_JSON" --output "$RECOVERY_SESSION"
```

Set `MANIFEST` to the exported `pairs.csv` or combine session manifests with
the header `frame1,frame2,label,split` and paths relative to the combined
manifest.

### 2. Prepare the dataset and train

Use rectified uint8 grayscale pairs at least as large as the crop in the
estimator preset. Keep both frames of a pair in one recording directory.
Assign each recording one split and one label, and use each frame at most
once. Use the label IDs from the collection configuration and the split names
`train`, `val`, and `test`. Include both labels in training and validation.
Reserve test recordings for final evaluation.

Use a clean `FLOWGYM_SOURCE` checkout at the `flowgym_revision` pinned in the
[training recipe](../../src/experiments/flow_tracking/configs/art_of_piv.yaml).
Initial setup needs cached packages or network access. CPU execution is
supported when CUDA is unavailable.

```bash
python -m experiments.flow_tracking.art_of_piv prepare \
  --manifest "$MANIFEST" --source "$FLOWGYM_SOURCE" --output "$WORKSPACE"
python -m experiments.flow_tracking.art_of_piv train \
  --workspace "$WORKSPACE" --source "$FLOWGYM_SOURCE"
```

Keep the prepared workspace with the run. Re-run preparation if you move the
workspace or its inputs.

### 3. Select, evaluate, and export

Set `TRAINING_ROOT` to the run's checkpoint root. Use the path printed by
`select` as `SELECTED_CHECKPOINT`. Selection uses the lowest validation
`mean_error`, with ties going to the earliest step. Use the same prepared
workspace and manifest for both evaluations.

```bash
python -m experiments.flow_tracking.art_of_piv select --checkpoint "$TRAINING_ROOT"
python -m experiments.flow_tracking.art_of_piv evaluate \
  --workspace "$WORKSPACE" --manifest "$MANIFEST" \
  --checkpoint "$SELECTED_CHECKPOINT" --split val --output "$VALIDATION_OUTPUT"
python -m experiments.flow_tracking.art_of_piv evaluate \
  --workspace "$WORKSPACE" --manifest "$MANIFEST" \
  --checkpoint "$SELECTED_CHECKPOINT" --split test --output "$TEST_OUTPUT"
python -m experiments.flow_tracking.art_of_piv export \
  --workspace "$WORKSPACE" --checkpoint "$SELECTED_CHECKPOINT" \
  --output "$DEPLOYMENT_BUNDLE"
```

Keep the exported bundle together when moving it. Set
`FLOW_ESTIMATOR_CHECKPOINT` to the absolute path of its `checkpoint` directory
and follow [Run the experiment](#run-the-experiment).
