# Experiment: foil control (setup v1)

Run pose searches, repeated measurements, and static holds on the KSTX06plus
morphing foil with propeller-driven flow and load-cell force measurements.
Before a hardware run, follow the [foil preflight checks](../../hw_diagnostics/foil-preflight.md).

## Reset and measurement

Devices remain running between evaluations. The load cell tares once at
startup, before the flow starts.

Each proposed pose runs for one episode. The reset returns the joints to
neutral and sets the propeller speeds, waits `reset_settle_s`, and collects
the configured reference. It then moves to the candidate and waits
`reset_settle_s` again. Episode timing and recording start after this sequence.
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
`grid_step` expressed in normalized units. Search, static and replay agents
send these controls unchanged, including during reset. The receiving actuator
maps them to angles using its `action_mapping` and `max_angle_deg` settings.
The shared
[`kstx06plus` configuration](../../../src/experiments/shared/configs/kstx06plus.yaml)
sets `wall_limit_mm`, the maximum lateral distance from the final link tip
to the channel centerline. Both actuator backends enforce this limit. Sequential
mapping constructs feasible targets; independent mapping applies the configured
`wall_violation` correction when necessary. The whole normalized action box is
available to the solver. The actuator logs corrections during each episode.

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

With `storage.enabled=true`, `log.jsonl` records forces, observations and
rewards. Boundary trials are under `artifacts/`; `boundary/*` scalar metrics in
`log.jsonl` track area and point counts through the search. `artifacts/trial_<step>.json`
contains one record per evaluated pose, its force statistics and acquisition
metadata.

## Foil rewards and search objectives

In `experiments.foil_control.setup_v1.run`, `mode` selects the reward returned
to BEACON, learning agents and static agents. Both foil modes compute
lift-to-drag (L/D) from the filtered load-cell forces and use the same drag floor:

| Mode | Reward at each observation |
|---|---|
| `lift_to_drag` | The measured L/D ratio. |
| `lift_to_drag_std` | The rolling population standard deviation of a moving average of L/D. |

For `lift_to_drag_std`, `reward.average_readings` sets the moving-average
window and `reward.window_readings` sets the standard-deviation window.
Both are positive sample counts; their defaults are in the
[foil configuration](../../../src/experiments/foil_control/setup_v1/configs/config.yaml).
For example, set `reward.average_readings=3 reward.window_readings=50`.
Both filters use available samples until full and restart each episode,
so the first reward is zero. The windows count reward deliveries, and
their duration depends on the observation rate. Force filtering applies
before either reward is computed.

For BEACON, `agent.objective` selects what the search optimizes:

| Objective | Search behavior |
|---|---|
| `null` (default) | Explore the range of episode-mean lift and drag. |
| `lift_to_drag` | Model episode-mean lift and drag and maximize their ratio, using the drag floor. The `agent=beacon_ldmax` preset selects this objective. |
| `mean_reward` | Model and maximize the episode mean of the reward selected by `mode`. Force statistics remain available as trial diagnostics. |

To maximize mean per-observation L/D:

```bash
uv run python -m experiments.foil_control.setup_v1.run \
    agent=beacon agent.objective=mean_reward mode=lift_to_drag
```

To maximize rolling L/D fluctuations:

```bash
uv run python -m experiments.foil_control.setup_v1.run \
    agent=beacon agent.objective=mean_reward mode=lift_to_drag_std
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

Both reward modes support `storage.enabled=false`. With storage enabled,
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

The source folder must contain recorded trials with enough complete force
measurements to fit the model. Each trial must contain `action_1` through
`action_7` in [-1, 1]. Replay and warm starts reject degree-based `joint_*`
records, even when their values fall inside that range. BEACON excludes
source controls from new proposals; `agent.budget` counts only new episodes.

Reset moves directly from the previous pose to the next candidate, keeps the
propellers running and waits `reset_settle_s`. The whole settled episode is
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

Every reset pose uses the same `reset_settle_s` wait, including neutral.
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

Set `+foil.action_mapping=sequential` to map each normalized joint control
into its feasible interval after earlier joints have been chosen. Every
choice leaves a feasible completion for the remaining joints, within the
configured joint limits and final-tip clearance. The default mapping is
`independent`. Both hardware and simulation use the same mapping.

All agents retain normalized controls in their trial records, actions,
replay events and reset targets. Only the receiving actuator maps controls
to angles. The same input can therefore produce different poses in the two
modes; measured joint angles remain physical degrees. See the [actuator guide](../../guides/launchers/actuator.md)
for the mapping's geometric assumptions.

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
