# Experiment: foil control (setup v1)

Run pose searches, repeated measurements, and static holds on the KSTX06plus
morphing foil with propeller-driven flow and load-cell force measurements.
Before a hardware run, follow the [foil preflight checks](../../hw_diagnostics/foil-preflight.md).

## Choose an agent, objective and action correction

These three selectors compose independently:

| Selector | Presets |
|---|---|
| `agent` | `beacon`, `random_search`, `ldmax_analysis`, `repeatability`, `replay`, `ppo`, `dreamer` (`dreamer_cpu` for CPU runs) |
| `objective` | `mean_lift_to_drag`, `lift_to_drag`, `lift_max`, `drag_min`, `lift_to_drag_std_min`, `lift_std_min`, `drag_std_min`, `drag_min_lift_1pct` |
| `action` | `scale`, `project`, `clip` |

For example, minimize L/D fluctuations with BEACON and projected actions:

```bash
FLOWGAMES_SIM=true uv run --extra sim-foil python -m \
  experiments.foil_control.setup_v1.run \
  agent=beacon objective=lift_to_drag_std_min action=project
```

Change any selector to run another combination. Use `FLOWGAMES_SIM=false`
for hardware, and append `--cfg job --resolve` to inspect a configuration.
The objective presets make BEACON maximize the mean of the same reward
Dreamer receives, including the warm-started
[`ldmax_analysis` search](#episode-based-ld-search); `repeatability`
repeats the trial with the best recorded mean reward. Replay records that
reward while playing its supplied actions. `mean_lift_to_drag` rewards
changes in mean lift divided by floored mean drag; `lift_to_drag` maximizes
the mean per-observation ratio;
`lift_max` maximizes lift, `drag_min` minimizes drag, and
`lift_to_drag_std_min`, `lift_std_min`, and `drag_std_min` minimize rolling
standard deviation of L/D, lift, and drag respectively. The
`drag_min_lift_1pct` preset minimizes drag with a soft lift constraint around
an explicit target, configured below.

The action presets map normalized controls independently to joint angles.
`scale` and `project` correct targets beyond the configured tip clearance. `scale`
uniformly scales the target; `project` projects to the feasible region,
falling back to scaling if the projection fails. They override machine-local
mapping/correction defaults. Without these selectors, existing agent and
actuator defaults remain in effect, including BEACON's novelty search.

To shift commands around a fixed pose, provide `foil.offset_deg` in geometric
degrees, in `joint_nodes` order. An optional `foil.max_displacement_deg` clips
each decoded command before adding that offset; both accept a scalar or one
value per joint. For example:

```bash
uv run python -m experiments.foil_control.setup_v1.run \
  agent=beacon objective=lift_max action=clip \
  '++foil.offset_deg=[3,-2,3,-2,3,-2,3]' ++foil.max_displacement_deg=0.5
```

`clip` disables the wall constraint and applies the configured displacement
cap. The same offset and cap work with `scale` and `project`; those existing
wall corrections run afterward and may move the final pose outside the local
cap. There are no shifted wall bounds. Absolute joint travel remains capped
at +/-10 degrees. Offsets are fixed, not accumulated; a zero command targets
the offset pose, subject to wall correction. Rewards are unchanged.

## Ratio of episode mean forces

Use `objective=mean_lift_to_drag` for an undiscounted episode return equal
to mean lift divided by floored mean drag:

```bash
uv run python -m experiments.foil_control.setup_v1.run \
  agent=dreamer objective=mean_lift_to_drag action=project \
  reward.mean_lift_to_drag.min_readings=30 \
  reward.mean_lift_to_drag.min_drag_mn=1.0
```

At each completed reward delivery, the potential is
`Q = mean_lift / max(mean_drag, min_drag_mn)`, and reward is
`Q - previous_Q`, starting from zero by default. The sum of rewards is the
last scored potential, even when the agent skips an estimate or receives
it repeatedly. The floor applies
after averaging drag; negative individual readings remain in that mean.

The `loadcell.force_mean` observation contains
`[mean_lift_mn, mean_drag_mn, n_readings]`. Each published load-cell force
pair has equal weight, independently of the agent polling rate. After the
final starting pose settles, the means are cleared and reset waits for
`min_readings` fresh samples (default 30, about one second at 30 Hz).
The episode starts with this estimate available. These warmup samples
remain in the means alongside the episode samples, up to the last scored
estimate. Fixed-rate sampling approximates a time average; irregularly
spaced readings are not time-weighted.

The reset observation earns zero reward. The first action credits the
accumulated potential, including warmup readings. The denominator floor
`reward.mean_lift_to_drag.min_drag_mn` defaults to 1 mN and must be finite
and positive. Mean drag at or below the floor, including zero or negative
values, uses the floor. Nonfinite force means still fail the run.

Set `reward.mean_lift_to_drag.subtract_initial_potential=true` to credit
improvement over the neutral potential:
`return = Q_final - Q_neutral`, applying the same floor to both ratios.
The neutral means are collected before each episode using
`reference.topic=loadcell.forces` and `reference.duration`; those samples
are excluded from the episode means. The offset is subtracted once, at the
first eligible reward.

Read `agent0/cumulative_reward` for the final ratio, or its improvement
over neutral when the offset is enabled. The generic episode `score` is
this return divided by the episode's step count.

## Observation ablations for learning agents

PPO and Dreamer start with `[joint_angles, forces]`; `mean_lift_to_drag`
also adds `force_mean` and `episode_time`. Modify that set with
`agent.add_observations`, `agent.remove_observations`, and
`agent.zero_observations`. Zeroing keeps an input's shape while hiding its
signal. Rewards and action presets are independent of these changes.

| Name | Policy input |
|---|---|
| `joint_angles` | Seven measured joint angles in degrees (motor feedback) |
| `forces` | Lift and drag in mN |
| `force_mean` | Mean lift and drag in mN across warmup and the episode, then the number of readings |
| `lift`, `drag` | One force component in mN; remove `forces` to avoid duplication |
| `lift_to_drag` | Lift divided by drag from the same reading, drag floored at 1 mN (the per-step L/D reward's ratio); `agent.add_observations=[lift_to_drag]` gives `[joint feedback, lift, drag, lift/drag]` |
| `flow` | Flow grid with two velocity channels |
| `episode_time` | Completed agent steps divided by `max_steps_per_episode`, capped at 1 |
| `previous_action` | Seven normalized commands from the previous step, before actuator mapping, offset, clipping or wall correction |

Time and previous action start at zero on each reset. Rejected actions do
not advance them; terminal feedback repeats the last complete observation.
Removing or zeroing force inputs does not remove the load cell needed for
rewards. Zeroed inputs need no sensor subscription; zeroed flow does not
start a camera.

For example, add flow, time and command history, and remove motor feedback:

```bash
uv run python -m experiments.foil_control.setup_v1.run \
  agent=dreamer objective=lift_max action=project \
  'agent.add_observations=[flow,episode_time,previous_action]' \
  'agent.remove_observations=[joint_angles]' \
  agent.estimator=dis_jax +vision.flow_height=32 +vision.flow_width=32
```

The following `observations=<preset>` choices implement the reduced input
sets from [Appendix A.8 of the paper](https://arxiv.org/abs/2512.08463).
Each has a `_flow` variant that adds observed flow:

| Preset | Inputs without flow |
|---|---|
| `drag` | Drag |
| `drag_time` | Drag and episode time |
| `drag_action_feedback` | Drag, previous action and joint feedback |
| `drag_time_action_feedback` | Drag, episode time, previous action and joint feedback |

`observations=flow` adds flow to the default joint/force inputs. Presets set
the same addition/removal lists; CLI overrides replace the corresponding
list. To keep a flow input present but zero, as in Appendix A.10, add
`agent.zero_observations=[flow]` to any flow preset. For example, sweep
all four reduced sets with live and zeroed flow:

```bash
uv run python -m experiments.foil_control.setup_v1.run --multirun \
  agent=dreamer objective=drag_min action=project \
  observations=drag_flow,drag_time_flow,drag_action_feedback_flow,drag_time_action_feedback_flow \
  'agent.zero_observations=[],[flow]'
```

Use the four presets without `_flow` to omit the flow input entirely.

The same options work with `agent=ppo` and `agent=dreamer_cpu`. Estimator
names use the shared presets, as in fluidic pinball; `vision.*` overrides
camera and flow settings. Flow shape follows `flow_height` and `flow_width`
including for zeroed flow. PPO flattens the grid with
other inputs; Dreamer receives the grid. Use 16x16, 32x32 or 64x64 with the
shipped Dreamer encoder; smaller grids can require a different encoder.

Without flow, the camera stays off. Selected inputs, shapes and zeroed
inputs are recorded in run metadata. A saved policy must use matching
observation topics and shapes when resumed or evaluated. In simulation,
the camera uses its configured synthetic flow; the foil force model does
not generate wake images.

## Drag minimization with a soft lift constraint

`objective=drag_min_lift_1pct` gives a zero-penalty band within +/- 1% of an
explicit target lift. For example, a 100 mN target permits 99--101 mN:

```bash
uv run python -m experiments.foil_control.setup_v1.run \
  agent=beacon objective=drag_min_lift_1pct action=project \
  reward.lift_constraint.target_mn=100
```

The target is required. `reward.lift_constraint.tolerance_pct` changes the
percentage; the band uses the target's magnitude, so negative targets work
too (a zero target gives a zero-width band). The reward is
`-drag - weight * penalty(violation)`, where
`violation = max(abs(lift - target) - abs(target) * tolerance_pct / 100, 0)`
in mN. The constraint is soft: lower drag can compensate for lift violations,
depending on `reward.lift_constraint.weight`.

Choose `reward.lift_constraint.penalty=linear` for cost equal to the
violation, or `huber` for quadratic cost near the band and linear
cost farther away. With `delta = reward.lift_constraint.huber_delta_mn`,
Huber cost is `0.5 * violation**2` up to `delta`, and
`delta * (violation - 0.5 * delta)` above it. Both costs are zero inside the
band, including its endpoints. The same preset works with Dreamer and replay.

## Open-loop replay

Hold a fixed normalized action:

```bash
uv run python -m experiments.foil_control.setup_v1.run \
  agent=replay objective=lift_max action=scale \
  'agent.action=[0.2,0,0,0,0,0,0]'
```

Or replay a saved sequence:

```bash
uv run python -m experiments.foil_control.setup_v1.run \
  agent=replay objective=drag_min action=project \
  agent.trajectory_path=/path/to/actions.csv agent.rate_hz=30
```

Dense CSV columns or NPZ keys must be `action_1` through `action_7`, with
normalized values in [-1, 1]. For an event CSV (`t,motor,value`), use those
names in the motor column and leave `agent.rate_hz=null`; timestamps are
seconds. A file takes precedence over `agent.action`. Each reset reaches
and settles at the first file action before playback starts from time zero.
`agent.on_exhausted=hold` holds the last action; `loop` repeats
the sequence. Keep the source run's mapping and joint limits to reproduce
its physical motion. See the [replay formats](../../guides/launchers/replay-agent.md#supported-file-formats).

To replay a whole run, point `agent.trajectory_path` at a folder of
per-episode files: episode N plays its Nth `.csv` or `.npz` file in
file-name order (`ep000.csv`, `ep001.csv`, ...), and after the last file
the folder starts again. Set `agent.max_episodes` to the number of files.
A sequence that starts at home (all zeros) settles once per reset, at home,
as a learning run does; any other first action is reached and settled at
after the neutral settle and reference.

## Reset and measurement

Devices remain running between evaluations. The load cell tares once at
startup, before the flow starts.

Each proposed pose runs for one episode. The reset returns the joints to
the zero-command pose and sets the propeller speeds, waits `reset_settle_s`,
and collects the configured reference. The settle starts only once both
propellers report their speeds: a propeller that misses its command is
commanded again, every 2 s up to `propellers.actuator.max_attempts` times
(20), and one that never reaches its speed ends the run. It then moves to the candidate and waits
`reset_settle_s` again. Episode timing and recording start after this sequence.

Set `home_settle_s` to wait a different time at home than at the candidate.
For example, `home_settle_s=20.0 reset_settle_s=50.0 max_steps_per_episode=300`
waits 20 s at home and 50 s at the candidate, then measures for 10 s.
A run whose episodes start at home, such as a learning run, waits
`reset_settle_s` there. The reference is collected after the home wait.
`max_steps_per_episode` sets the measurement length. Scores use every episode
observation, including the initial observation returned by reset.

## BEACON pose search

BEACON (Tang, Chakrabarty & Paulson, *Digital Discovery*, 2026) varies the
seven normalized controls of the KSTX06plus foil to explore achievable lift and
drag. It selects poses by predicted novelty and estimates the boundary
of the sampled force values. The [solver guide](open_loop_optimization.md#solvers)
describes candidate selection and the evaluator interface. The boundary
report requires two-dimensional outcomes; other output dimensions still
produce trial records, predictions and metrics.

The parameters `action_1` through `action_7` range from -1 to 1, with
`grid_step` expressed in normalized units. BEACON measures only the controls
the foil holds as commanded: candidates whose pose the soft wall would
correct are removed before the posterior is sampled, and so are initial
points. The foil would hold such a pose elsewhere, on the wall, and its
forces would belong to that other pose. The filter uses the foil node's own
settings, so the two cannot disagree; with `wall_limit_mm=null` (as with
`action=clip`) every control is available. Configure joint travel with
`max_angle_deg` and final-tip clearance with `wall_limit_mm` in the shared
[`kstx06plus` configuration](../../../src/experiments/shared/configs/kstx06plus.yaml)
or through `+foil.<name>=<value>` overrides. See
[Sequential joint controls](#sequential-joint-controls) to choose the mapping.

Simulation and hardware use the same entry point:

```bash
# Simulation
FLOWGAMES_SIM=true uv run --extra sim-foil python -m \
  experiments.foil_control.setup_v1.run agent=beacon

# Hardware
FLOWGAMES_SIM=false uv run python -m \
  experiments.foil_control.setup_v1.run agent=beacon
```

Search and numerical defaults are defined in the shared
[`BEACON configuration`](../../../src/experiments/shared/configs/beacon.yaml),
which both the solver and agent presets compose.
Override settings with `agent.<name>=<value>`, including
`agent.candidate_pool_size=<count>` and `agent.numerics.pool_bucket=<count>`.
Device overrides such as `+foil.wall_limit_mm=<distance>` and
`+load_cell.sampling_hz=<rate>` configure the receiving nodes.
The run's `obs_polling_freq` sets the observation polling rate.

### Random search

`agent=random_search` measures poses as the novelty search does, but picks
them without a model: every pose is a uniform draw from the same command
grid, inside the soft wall and never repeated. It sets
`agent.init_sampler=grid_uniform`, which draws every grid value of every
control with equal probability, and makes `agent.init_size` follow
`agent.budget`, so the Gaussian process is never fitted. Reset, devices,
trial records and the boundary report are the novelty search's, so the two
compare directly at the same budget:

```bash
uv run python -m experiments.foil_control.setup_v1.run \
  agent=random_search agent.budget=500 +foil.wall_limit_mm=35
```

`agent.seed` selects the draws. The default `agent.init_sampler=lhs` keeps
the novelty search's Latin-hypercube start. Snapped to the grid, a Latin
hypercube draws the two end values of each control half as often as the
others; `grid_uniform` draws them alike.

With `storage.enabled=true`, `log.jsonl` records forces, observations and
rewards. Boundary trials are under `artifacts/`; `boundary/*` scalar metrics in
`log.jsonl` track area and point counts through the search. `artifacts/trial_<step>.json`
contains one record per evaluated pose, its force statistics and acquisition
metadata.

## Foil rewards and search objectives

In `experiments.foil_control.setup_v1.run`, `mode` selects the reward returned
to every agent. Rewards use filtered load-cell forces. Instantaneous L/D
modes floor drag at 1 mN; `mean_lift_to_drag` floors mean drag at its
configured `min_drag_mn` (default 1 mN). The objective presets above select
the mode and configure BEACON to optimize its episode mean:

| Mode | Reward at each observation |
|---|---|
| `lift_to_drag` | The measured L/D ratio. |
| `mean_lift_to_drag` | Change in mean lift divided by floored mean drag, optionally offset by the neutral ratio. |
| `lift_max` | Measured lift in mN. |
| `drag_min` | Negative measured drag in mN, so maximizing reward minimizes drag. |
| `lift_to_drag_std_min` | Negative rolling L/D standard deviation, so maximizing reward minimizes fluctuations. |
| `lift_std_min` | Negative rolling standard deviation of lift in mN. |
| `drag_std_min` | Negative rolling standard deviation of drag in mN. |
| `drag_min_lift_constrained` | Negative drag minus the soft lift penalty; selected by `objective=drag_min_lift_1pct`. |

For all standard-deviation modes, `reward.average_readings` sets the moving-average
window and `reward.window_readings` sets the standard-deviation window.
Both are positive sample counts; their defaults are in the
[foil configuration](../../../src/experiments/foil_control/setup_v1/configs/config.yaml).
For example, set `reward.average_readings=3 reward.window_readings=50`.
Both filters use available samples until full and restart each episode,
so the first reward is zero. The windows count reward deliveries, and
their duration depends on the observation rate. Force filtering applies
before each reward is computed.

For BEACON, `agent.objective` selects what the search optimizes:

| Objective | Search behavior |
|---|---|
| `null` | Explore the range of episode-mean lift and drag. |
| `lift_to_drag` | Model episode-mean lift and drag and maximize their ratio, using the drag floor. The `agent=beacon_ldmax` preset selects this objective. |
| `mean_reward` | Model and maximize the episode mean of the reward selected by `mode`. Force statistics remain available as trial diagnostics. |

To maximize mean per-observation L/D:

```bash
uv run python -m experiments.foil_control.setup_v1.run \
    agent=beacon agent.objective=mean_reward mode=lift_to_drag
```

To maximize the ratio of episode-mean forces:

```bash
uv run python -m experiments.foil_control.setup_v1.run \
    agent=beacon agent.objective=lift_to_drag
```

The solver proposes normalized controls, the actuator holds each pose, and
the agent scores the observations after settling. `FLOWGAMES_SIM=true` selects simulation and
`FLOWGAMES_SIM=false` selects hardware. The simulation law is selected in
`simulation.law`, with parameters under `simulation.sim_params`. NeuralFoil
requires the `sim-foil` extra and logs its confidence as a diagnostic.

Search settings are under `agent`, including `agent.budget`, `agent.seed`,
and `agent.local_centres`. Joint bounds and tip clearance come from the
actuator's `foil` configuration. Append `--cfg job --resolve` to a command
to inspect its configuration before running.

All reward modes support `storage.enabled=false`. With storage enabled,
`log.jsonl` records forces, observations and rewards, and
`artifacts/trial_<step>.json` retains each completed evaluation. Reward
searches record `scores/mean_reward` progress metrics. Searches with the
`lift_to_drag` objective record measured forces, L/D, the best measured ratio
and the best posterior-mean estimate under `objective/*`, with the trial
number as their step.

Use `agent=static` with `agent.action=[...]` to hold selected controls, or the
repeatability preset below to measure the best recorded L/D pose again.

## Repeating the best pose

The repeatability preset selects the measured BEACON trial with the highest
lift-to-drag ratio and supplies its normalized controls to the replay agent:

```bash
uv run python -m experiments.foil_control.setup_v1.run agent=repeatability \
    agent.beacon_run=results/experiments/foil_control/<source-run>
```

Add any `objective=<preset>` to repeat the trial with the highest recorded
mean reward instead, such as `objective=drag_min` for the lowest-drag pose.
The ranking uses the reward recorded by the source run, so the source run
must use the same reward mode.

Each episode repeats the [reset sequence](#reset-and-measurement), then
holds the selected pose for the whole episode. Set the number and length of
episodes with
`agent.max_episodes` and `max_steps_per_episode`. The resolved actuator
configuration supplies joint limits and tip clearance. Propeller speeds
come from `propellers.prop_speeds_rpm`, as for every other agent.
Keep the source run's actuator mapping and limits to reproduce its physical pose.

Use `storage.enabled=true` to record the run locally. The run's `log.jsonl`
contains raw and filtered forces, actions, observations and rewards with
episode timestamps. The selected trial is included in the run metadata.
The same records can be sent to the configured remote storage handler and
downloaded for analysis or replay.

## Episode-based L/D search

Use `agent=ldmax_analysis` to initialize BEACON from earlier trials and
measure new poses through the same observations and rewards as a learning
agent:

```bash
uv run python -m experiments.foil_control.setup_v1.run agent=ldmax_analysis \
    agent.warm_start=results/experiments/foil_control/<earlier-search>
```

Without an objective preset, the search maximizes the ratio of episode-mean
lift to drag. Any `objective=<preset>` instead maximizes the episode mean of
that preset's reward: `lift_to_drag` (per observation), `lift_max`,
`drag_min`, the three fluctuation presets, or `drag_min_lift_1pct` with
`reward.lift_constraint.target_mn`. Set `agent.objective=null` to continue
the novelty exploration from the earlier trials.

A reward search ranks the source trials by their recorded mean reward, so
record them with the same reward mode. A novelty search's mode does not
affect its proposals: run it with `mode=<reward mode>` only, since an
`objective=` preset would replace novelty with that reward.

The source folder must contain recorded trials with enough complete force
measurements to fit the model. Trials whose pose the current foil settings'
soft wall would correct are left out of the model, with a warning: their
forces were measured at the pose the wall moved them to. Each trial must contain `action_1` through
`action_7` in [-1, 1]. Replay and warm starts reject degree-based `joint_*`
records, even when their values fall inside that range. BEACON excludes
source controls from new proposals; `agent.budget` counts only new episodes.

Reset moves directly from the previous pose to the next candidate, keeps the
propellers running, confirms their speeds and waits `reset_settle_s`. The whole settled episode is
scored, including its initial observation and excluding the repeated terminal
observation. `max_steps_per_episode` controls its length. The agent ends the
run when its search finishes.

Scores include mean lift and drag, their population standard deviations,
per-step L/D statistics and `mean_reward`. They use the filtered forces
observed by the environment. Use compatible measurement settings and flow
conditions and the same actuator mapping and limits for the source trials
so their scores remain comparable.

The [analysis preset](../../../src/experiments/foil_control/setup_v1/configs/agent/ldmax_analysis.yaml)
sets the default budget and inherits the shared
BEACON settings. Override solver settings with `agent.<setting>=<value>`.

The run retains `artifacts/trial_<step>.json` for replay and warm starts.
Raw forces, observations and rewards are recorded in `log.jsonl`. Use `agent=repeatability` to
measure a selected pose again.

## Episode images and video

Set `network_camera.mode=image` to save an image at
`network_camera.capture_at_s` into each episode, or
`network_camera.mode=video` to save episode clips. See the
[recording guide](../../guides/launchers/recording.md) for setup,
output paths and timing limitations.

`++vision.log_full_s.image=<period>` logs the PIV camera's image pairs
during every episode with any agent, at most one pair per `<period>`
seconds: 0.033 keeps every pair of the 30 Hz image stream, larger periods
skip pairs (the camera launcher's
[full payload logging](../../guides/launchers/camera.md)). With
`++vision.log_full_wandb=false` they stay out of W&B and the run's storage
writes each pair as one raw uint8 array,
`vector_fields/vision/image_pair/episode<N>_<step>.npy`, about 1.5 MB per
pair, so about 2.7 GB per 60 s episode at the full rate. When the agent
observes flow the pairs come from the camera that feeds it; otherwise the
camera runs only to log them, publishing nothing and estimating no flow, so
the agent's observations do not change. Videos are assembled from the
logged pairs afterwards.

The node endpoints are configured by `FLOWGAMES_ENVIRONMENT_PORT`,
`FLOWGAMES_FOIL_PORT`, `FLOWGAMES_LOADCELL_PORT`,
`FLOWGAMES_PROPELLERS_PORT`, `FLOWGAMES_VISION_PORT` and
`FLOWGAMES_NETWORK_CAMERA_PORT`.
`FLOWGAMES_AGENT_RPC_PORT` configures the agent-environment endpoint.

## Reference collection

A reference can come from any numeric topic delivered to the environment,
including a dimensionless ratio or a vector of measurements. Collection
stores the mean of complete finite samples; an interval without a finite
sample fails.

Select the source with `reference.topic` and the collection
interval with `reference.duration`. The defaults are in the
[foil configuration](../../../src/experiments/foil_control/setup_v1/configs/config.yaml).
For example, `reference.topic=foil.joint_angles reference.duration=2.0`
measures a baseline for the joint-angle topic. Set `reference=null` to
disable collection.

Every reset pose uses the same `reset_settle_s` wait, including the offset
pose, unless `home_settle_s` sets the wait at home.
Reference collection follows the first pose's settling wait and finishes
before movement to a fixed or agent-supplied pose. That pose then settles
for `reset_settle_s` before the episode starts. Searches that move directly
between candidate poses skip the neutral reference and settle once at the
new pose.

The result is retained in reset state as `<topic>_reference` and logged under
`data_collection/<topic>_reference`; vector components have indexed metric
names. The reference is available for comparison; rewards use the measured
values directly. See [reset measurements](../../guides/architecture/environment.md#agent-supplied-reset-steps)
for the collection command and aggregation callbacks.

## Sequential joint controls

Set `+foil.action_mapping=sequential` to search feasible poses within the
configured joint limits and final-tip clearance. `independent` maps joint targets independently.
Reuse the source run's mapping and limits when replaying saved controls;
the same input can produce different poses under different settings.
Measured joint angles are recorded in degrees. See
[Foil action mapping](../../guides/launchers/actuator.md#foil-action-mapping)
for the mapping behavior and requirements.

## Hold a static foil pose

Use `agent=static` to hold the seven normalized controls in `agent.action` for each
episode:

```bash
FLOWGAMES_SIM=true uv run --extra sim-foil python -m \
  experiments.foil_control.setup_v1.run agent=static
```

The static preset holds a constant pose after the
[reset sequence](#reset-and-measurement). The episode summary
includes the initial reward and every subsequent measurement, excluding the
repeated terminal reward. Override `agent.action` with seven values in [-1, 1]
to select another input
and `agent.max_episodes` to set the number of episodes.
