# Pinball spatial flow tracking

`experiments.flow_tracking.run` owns the flow-tracking task, configuration,
network, reset, and output directory. It uses 30 Hz steps, 60-second episodes
(1800 steps), Dreamer `size25m` and continuous cylinder actions. The two 16×16 targets are uniform
leftward flow `(-2,0)` and a stationary top half with the bottom still moving
`(-2,0)`. Each episode is 30 seconds uniform, then 30 seconds split
(`flow_tracking.switch_period_s`). Top means native
camera rows 8–15 after the vertical display flip.

The learned flow estimator selects between the two DIS tunings in
`pinball_dis_library.yaml`.
After reduction to 16×16, each 30 Hz field is averaged with the two before it.
Averaging resets each episode and uses only available fields while its window
fills. Reward is `-mean(||F - target||₂)/2`, using this averaged field in
source-image pixels per image pair.

The vision node publishes the averaged field on `vision.flow_reference` with
its episode time, in place of the `vision.flow` observation. Dreamer observes:

- `target_flow` and `flow`: 16×16×2 images. Both map
  `[-flow_scale, flow_scale]` (4 by default) to Dreamer's `[0, 1]` image
  range, so the convolutional encoder sees them as one 4-channel image.
- `time`: episode time divided by `episode_seconds`, in `[0, 1]`.
- `tracking_reward`: the reward of the same field.
- `motors.speed` of cylinders 3, 4 and 5 only, and the previous action.

Actions are the standard continuous `[-1, 1]` per cylinder, scaled to
±150 RPM. Propellers 8 and 20 stay at −200 and +200 RPM. The torque node is not
launched: resets use the sequence (motors to zero, baseline,
60-second settle) without the torque-reference collection. The preset trains
for 20 episodes.

Supply the matching flow-estimator checkpoint at launch. The preset includes
the router architecture and DIS library; model weights are supplied separately. Use the
camera calibration in your machine's `FLOWGAMES_LOCAL_CONFIG` overlay. For a
configuration-only check, append `--cfg job --resolve`:

```bash
FLOWGAMES_SIM=false CUDA_VISIBLE_DEVICES=0,2 \
  uv run python -m experiments.flow_tracking.run \
  flow_estimator_checkpoint="$FLOW_ESTIMATOR_CHECKPOINT"
```

The preset reserves GPU 1 for flow estimation; Dreamer sees GPUs 0 and 2.
Native local storage requests every camera pair and flow field (capture
periods shorter than one frame), plus per-step estimator choices and logits,
cylinder commands and motor feedback, the per-half targets, measured flows,
errors and reward (`vision/reference/*`), and timing metrics. The packed
observation is 2-D, so the environment logs its statistics. Checkpoints and
learning curves use Dreamer's local logger. Add `viewer=true` to watch the
flow and the motors live.

The viewer selects an ordered list of named groups. For example,
`viewer=true 'viewer_views=[flow,motors]'` shows the flow image and motor
traces; the default `[flow,tracking,motors]` also shows top/bottom target and
measured flow plus reward.

For evaluation, add `agent.eval=true
agent.load_model=<training-run>/logs/ckpt agent.max_episodes=10`.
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
`experiments.drag_control.setup_v1.run` presets continue to control drag;
the unmerged tracking preset from #324 is replaced by this entry point.
Configuration checks (`--cfg job --resolve`) and unit tests start no devices.
The simulated camera is useful for lifecycle checks; this experiment does
not supply a simulation of the physical pinball flow response.
