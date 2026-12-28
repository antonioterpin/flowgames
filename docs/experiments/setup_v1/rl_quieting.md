# Experiment: RL quieting (setup v1)

## Goal

Train a closed-loop Dreamer policy that actuates the cylinders to shape
the flow the **camera** sees -- e.g. minimize the mean flow speed in a
region of the channel -- while the propellers hold the inflow. It is
drag control's setup with the torque reward replaced by an image reward:
what is scored, where, and by which flow estimator are all config.

## Hardware setup

| Component         | Model / Type                       | Qty |
| ----------------- | ---------------------------------- | --- |
| Cylinder actuator | MyActuator CAN motors              | 1-6 |
| Propellers        | MyActuator CAN motors              | 1-3 |
| Camera            | Optolution (flow observation + reward) | 1 |
| Torque sensor     | Transmetra TD50, only when `torque` is observed | 0-1 |

## Control

- **Agent**: Dreamer (`agent=dreamer`), or a no-learning baseline (below).
- **Observation**: `agent.observations` selects `flow` (the `vision.flow`
  grid from `agent.estimator`, with shape `vision.flow_height/width`),
  `torque` (filtered torque, launches the torque sensor), `motor_speed`
  and `previous_action`. The default is `[flow, motor_speed, previous_action]`.
- **Action**: per-cylinder normalized speed in `[-1, 1]`; the propellers
  are never commanded by the agent.
- **Reward**: a configurable function of the same `vision.flow` field,
  below. The flow is published even when the agent does not observe it.

## The reward

The reward is a fixed pipeline whose stages are chosen by config
(`src/experiments/rl_quieting/shared/flow_rewards.py`):

```
flow (H, W, 2) -> quantity -> region mask -> reduce -> sense / reference / scale
```

| Key | Choices |
|---|---|
| `reward.quantity` | `magnitude`, `kinetic_energy`, `u`, `v`, `abs_u`, `abs_v`, `vorticity`, `enstrophy`, `fluctuation`, `turbulent_kinetic_energy` |
| `reward.reduce` | `mean`, `rms`, `max`, `median` |
| `reward.sense` | `minimize` (reward = -metric), `maximize` |
| `reward.reference` | `none`, `baseline` (score against the metric averaged at reset) |
| `reward.normalize` | divide by the baseline, so +0.2 means 20 % better than baseline |
| `reward.scale` | multiplies the reward |
| `reward.fluctuation_alpha` | weight of the newest field in the running mean that `fluctuation` / `turbulent_kinetic_energy` are measured against (about `1/alpha` steps); it restarts each episode |
| `region.boxes` | normalized `[x0, y0, x1, y1]` boxes (x along columns, y along rows, origin top-left); their union is scored, `[]` is the whole image |

Presets: `reward=quieting` ( the raw mean flow magnitude,
reward = -(mean |u| over the region) in px/frame, no baseline),
`fluctuation` (unsteadiness about the running mean), `enstrophy`
(rotation), `mixing` (maximize unsteadiness) -- the last three relative
to the reset baseline; `region=full`, `center`,
`downstream_half`. A new quantity or reduction is one entry in
`QUANTITIES` / `REDUCTIONS`.

> [!NOTE]
> Flow values are displacements in pixels per frame **at the estimator's
> input resolution**; resizing the grid does not rescale them. Change
> `vision.flow_input_*` or the estimator and the metric's scale changes
> too -- a normalized baseline reference (`reward.reference=baseline
> reward.normalize=true`) keeps rewards comparable across them.

### Which flow the reward scores

One estimator (`agent.estimator`) produces the `vision.flow` grid that
both the agent observes and the reward scores, so the reward's
resolution is the observation grid's (`vision.flow_height/width`).
Estimator names resolve as in drag control: a variant under
`shared/configs/flow_estimators/` or the shared default.

`agent.estimator=art_of_piv_cylinder_rpm_photo` selects an ART of PIV router
trained on the cylinder collection. Its weights are not in the repository:
`load_from` names a W&B model artifact (`wandb://entity/project/name:version/step`),
which FlowGym downloads into `artifacts/` on first use, so the run needs
W&B access. The router expects the collection's camera crop, so the
matching `camera=cylinder_collection` crop is required; pass `camera=null` to keep
the shared camera with a different estimator.

```bash
uv run python -m experiments.rl_quieting.setup_v1.run \
    agent.estimator=admm_huber_dis
```

### Baseline

With `reward.reference=baseline` the reset, after `reset_settle_s`,
scores `baseline.skip_samples` flow fields to prime the metric and
averages the next `baseline.n_samples` into the reference; the reward is
then `reference - metric` (divided by the reference with
`reward.normalize=true`). The baseline is re-measured before every
episode, so it drifts with the channel.

## Configuration (Hydra)

See the [configuration source](../../../src/experiments/rl_quieting/setup_v1/configs/config.yaml) for the current fields and settings.

## Example commands

```bash
# Quiet the whole image with three cylinders
GOGGLES_PORT=9474 CUDA_VISIBLE_DEVICES=0 uv run python -m \
    experiments.rl_quieting.setup_v1.run cylinders=three

# Quiet the unsteadiness in a custom box, observing torque too
GOGGLES_PORT=9474 uv run python -m experiments.rl_quieting.setup_v1.run \
    reward=fluctuation 'region.boxes=[[0.6,0.2,1.0,0.8]]' \
    'agent.observations=[flow,torque,motor_speed,previous_action]'
```

## Baselines (no learning)

The scripted-sine oracle runs through the same env, reset and reward as
Dreamer and logs each episode's mean per-step reward, so an RL run can be
compared against open-loop policies. Every cylinder gets the normalized
command `bias + amp * sin(2 pi freq_hz t)` (`|amp| + |bias| <= 1`):

```bash
# Sinusoidal movement (agent.sine.amp / bias / freq_hz)
uv run python -m experiments.rl_quieting.setup_v1.run agent=oracle \
    agent.sine.amp=0.8 agent.sine.freq_hz=1.0

# No movement
uv run python -m experiments.rl_quieting.setup_v1.run agent=static

# Constant offset
uv run python -m experiments.rl_quieting.setup_v1.run agent=static \
    agent.sine.bias=0.3
```

Run a baseline with the same `reward=` / `region=` as the agent it is
compared to.

## What a run stores

With `storage.enabled=true`, the run folder
`results/experiments/rl_quieting/<timestamp>/` gets, beside the Hydra
config:

- `log.jsonl`: every metric -- the reward each step
  (`agent0/reward`, `cumulative_reward`, `running_avg_reward`), the reset
  baseline (`data_collection/flow_reward_reference`), flow statistics,
  timings -- one JSON event per line;
- `images/vision/image{1,2}_<step>.png`: the full-resolution camera pair
  every `storage.image_period_s` seconds;
- `vector_fields/vision/flow_<step>.npy`: the flow field every
  `storage.flow_period_s` seconds.

The log is large (~0.5 MB per second of run, mostly debug lines and
timings). The same metrics also stream to W&B unless
`FLOWGAMES_USE_WANDB=false`, and so do the captured pairs and fields while
`storage.wandb_payloads` is true; false keeps them in
the run folder only (`flowgames_payloads` scope, see
`experiments/shared/run_storage.py`).

## Plots

```bash
uv run python -m experiments.rl_quieting.setup_v1.plot \
    results/experiments/rl_quieting/<timestamp>
```

writes into the run's `plots/`: `rewards.png` (each step's reward and
its running mean, per episode, with the reset baselines) and
`flow_episode<N>.png` (`--snapshots` flow fields across the episode, the
speed as a colour map and the direction as arrows over the nearest camera
frame, the reward region in red).

## Live viewer

`viewer=true` serves the browser viewer at the configured viewer endpoint: the
camera pair, the flow field, one panel per motor (cylinders commanded vs
measured, propellers measured) and the torque when observed. The pair is
published downscaled to `viewer_image_shape` to stay
under the bus' throughput; the stored images keep full resolution. The
reward is not in the viewer; W&B shows it live.

## Limitations

- Dreamer and the oracle baselines only; PPO/SAC would need their config
  builders wired the same way.
- No simulation coupling: the simulated camera renders a flow that does
  not respond to the cylinders, so a sim run only smoke-tests the wiring.

## Inspect the effective configuration

Read the selected presets and resolve command-line overrides before launching:

```bash
uv run python -m experiments.rl_quieting.setup_v1.run --cfg job --resolve
```

Append the same overrides you intend to use for the run. Device settings may
also come from [local hardware configuration](../../hw_diagnostics/local-config.md).
The config files and resolved run settings are authoritative for rates,
budgets, device IDs, model sizes and reward tuning.
