# Pinball spatial flow tracking

`experiments.flow_tracking.run` owns the flow-tracking task, configuration,
network, reset, and output directory. Dreamer controls continuous cylinder
actions to track uniform and split-region flow targets. Set the target sequence,
bottom-region target, switching interval and episode duration under
`flow_tracking`. Top and bottom refer to the vertically flipped camera display.
The [experiment configuration](../../src/experiments/flow_tracking/configs/config.yaml)
owns the motor layout, targets, observation grid, model selection and budgets.

The learned flow estimator selects between the two DIS tunings in
`pinball_dis_library.yaml`.
After reduction to the observation grid, the configured flow filter smooths
incoming fields.
Averaging resets each episode and uses only available fields while its window
fills. Reward is `-mean(||F - target||₂)/2`, using this averaged field in
source-image pixels per image pair.

The vision node publishes the averaged field on `vision.flow_reference` with
its episode time, in place of the `vision.flow` observation. Dreamer observes:

- `target_flow` and `flow`: two-component images on the observation grid. Both map
  `[-flow_scale, flow_scale]` to Dreamer's `[0, 1]` image
  range, so the convolutional encoder sees them as one 4-channel image.
- `time`: episode time divided by `episode_seconds`, in `[0, 1]`.
- `tracking_reward`: the reward of the same field.
- `motors.speed` of the configured cylinders, and the previous action.

Actions are continuous `[-1, 1]` per cylinder, scaled by `cylinder_max_rpm`.
Propellers hold their configured signed speeds. Resets stop the motors,
restore the baseline and wait `reset_settle_s`. This experiment uses no torque
node or torque-reference collection.

Supply the matching flow-estimator checkpoint at launch. The preset includes
the router architecture and DIS library; model weights are supplied separately. Use the
camera calibration in your machine's `FLOWGAMES_LOCAL_CONFIG` overlay. For a
configuration-only check, append `--cfg job --resolve`:

```bash
FLOWGAMES_SIM=false \
  uv run python -m experiments.flow_tracking.run \
  flow_estimator_checkpoint="$FLOW_ESTIMATOR_CHECKPOINT"
```

Configure the vision GPU and Dreamer devices for the available hardware.
Native local storage captures camera pairs and flow fields at the requested
`storage` intervals, plus per-step estimator choices and logits,
cylinder commands and motor feedback, the per-half targets, measured flows,
errors and reward (`vision/reference/*`), and timing metrics. The packed
observation is 2-D, so the environment logs its statistics. Checkpoints and
learning curves use Dreamer's local logger. Add `viewer=true` to watch the
flow and the motors live.

The viewer selects an ordered list of named groups. For example,
`viewer=true 'viewer_views=[flow,motors]'` shows the flow image and motor
traces; adding `tracking` also shows top/bottom target and measured flow plus
reward.

For evaluation, add `agent.eval=true
agent.load_model=<training-run>/logs/ckpt` and set `agent.max_episodes` for the
desired evaluation budget.
The checkpoint must contain a completed Dreamer save. Evaluation flushes its
logger on exit; finite evaluation termination remains tracked in
[#327](https://github.com/antonioterpin/flowgames/issues/327).

Local-only camera pairs are uint8 `(H, W, 2)` arrays at
`vector_fields/vision/image_pair_<step>.npy`. Read the two frames with
`pair = numpy.load(path)` and `pair[..., 0]`, `pair[..., 1]`. With
`storage.wandb_payloads=true`, pairs retain the two-image format. Full image
and flow payloads are gated to active episodes. Recording every requested
pair and bounding the storage backlog still need physical validation
([#328](https://github.com/antonioterpin/flowgames/issues/328)).

Runs are stored under `results/experiments/flow_tracking/`. Existing
`experiments.drag_control.setup_v1.run` presets continue to control drag.
Configuration checks (`--cfg job --resolve`) and unit tests start no devices.
The simulated camera is useful for lifecycle checks; this experiment does
not supply a simulation of the physical pinball flow response.
