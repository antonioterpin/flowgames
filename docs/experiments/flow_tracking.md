# Pinball spatial flow tracking

Dreamer controls continuous cylinder actions to track uniform and split-region
flow targets. Configure targets, switching interval, episode duration, and flow
scale under `flow_tracking`. Top and bottom refer to the vertically reflected
camera display. The learned estimator selects between two DIS tunings.

By default, observations and reward use the latest flow estimate. Set
`flow_tracking.include_flow_averaging=true` for a causal three-field average
that resets each episode. Reward is the negative mean vector error divided by
the distance between the two top-flow targets, in source-image pixels per pair.

Default policy inputs are `target_flow`, `flow`, and `episode_time`. The two
fields share the fixed `[-flow_scale, flow_scale]` to `[0, 1]` mapping;
`episode_time` becomes the normalized `time` input in Dreamer. Select inputs
with `agent.add_observations` and `agent.remove_observations`, as in foil
control. Available names are `target_flow`, `flow`, `episode_time`,
`tracking_reward`, `motor_speeds`, and `previous_action`.

For example, `agent.add_observations=[motor_speeds,previous_action]` adds cylinder
feedback and action history. `agent.remove_observations=[episode_time]` hides
time from the policy. The previous-action relay runs when that input is
selected. `agent.zero_observations` masks selected inputs while retaining their
shapes. Reward and tracking diagnostics continue to use the measured flow
regardless of policy input selection.

Actions are continuous `[-1, 1]` per cylinder, scaled by `cylinder_max_rpm`.
Propellers hold their configured signed speeds. Resets stop the motors,
restore the baseline and wait `reset_settle_s`.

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
errors and reward (`vision/reference/*`), and timing metrics. Large observation
vectors are recorded as summary statistics. Checkpoints and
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
`vector_fields/vision/image_pair/episodeN_STEP.npy`. Read the two frames with
`pair = numpy.load(path)` and `pair[..., 0]`, `pair[..., 1]`. With
`storage.wandb_payloads=true`, pairs retain the two-image format. Full image
and flow payloads are gated to active episodes. Recording every requested
pair and bounding the storage backlog still need physical validation
([#328](https://github.com/antonioterpin/flowgames/issues/328)).

Runs are stored under `results/experiments/flow_tracking/`. Use `--cfg job
--resolve` to inspect the configuration. The simulated camera supports
lifecycle checks; validate the physical flow response on the apparatus.
