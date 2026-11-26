# Experiment: multielementwing control (setup v1)

## Goal

Run the same learning, pose-search and replay experiments as
[foil control](foil_control.md), measuring the combined forces of all active
wings or a chosen subset. Firmware lift and drag are already calibrated in mN.
The force selection affects rewards and search statistics; every active wing
remains controllable and observable.

## Hardware setup

| Component | Model / Type | Qty |
| --- | --- | --- |
| Multielementwing | Teensy with 12 servos and 8 load cells, over USB | 1 |
| Airfoils | Mounted on every active element | `active_elements` |
| Propellers | MyActuator CAN motors from the selected `propellers` preset | From preset |

Set `active_elements` to match the mounted wings and flashed firmware.
The firmware parks inactive elements downstream and reports their coordinates
as 0. No cylinder is mounted.

## Control

The agent controls the active elements `1..n`, with
`n = active_elements` (2 to 4 allowed).

- **Agent**: `ppo`, `dreamer`, `dreamer_cpu`, `beacon` or `replay`.
- **Action**: `3 n` values in `[-1, 1]` for `x1 y1 t1 ... tn`, the
  position and angle of each active element (6 values for `x1 y1 t1 x2 y2
  t2`). The multielementwing node maps each value linearly onto the band
  `[coord_min, coord_max]` of its coordinate.
- **Default observation**: `5 n` values on `multielementwing.observation`: the
  applied pose of the active elements (feedback indices `0..3n-1`) and
  their lift and drag `L1 D1 ... Ln Dn` (indices `12..12+2n-1`); 10 values
  for `n = 2`. A filter bank selects them from the 25-value feedback at the
  control rate; a force with an ADC error keeps its last valid value. The
  forces are averages, see [Force average](#force-average).
- **Forces**: `reward.elements=null` sums all active wings. `[2]` measures
  wing 2; `[1,3]` sums wings 1 and 3. IDs are physical, one-based and must be
  active, unique and nonempty. Lift and drag are summed separately before
  applying the objective, including its fluctuation window or lift target.
- **Constraints**: all agents use normalized coordinates mapped into the
  configured firmware bands. Foil's articulated-joint `scale`/`project`
  correction does not apply to these independently bounded coordinates.

## Force average

The multielementwing node averages the load-cell forces over the last
telemetry samples before it publishes them. The observation, every objective
and BEACON's force statistics read these averages. A window of $N$ samples
delays the forces by $(N - 1) / 2$ control ticks (`period_us`). A longer
window lowers the noise and the response to a new pose comes later.

The fluctuation objectives smooth `reward.average_readings` of these averages
again, so a longer window also lowers the standard deviation they measure.
Compare fluctuation rewards and BEACON's force statistics between runs with
the same window only, and evaluate a checkpoint with the window it was trained
with.

The window is the `filter_configs` list in the shared
`shared/configs/multielementwing.yaml`. A list in the experiment replaces the
shared one, and an empty list publishes the raw forces:

```bash
uv run python -m experiments.multielementwing_control.setup_v1.run \
    '+multielementwing.filter_configs=[]'

uv run python -m experiments.multielementwing_control.setup_v1.run \
    '+multielementwing.filter_configs=[{type: AverageFilter, parameters: {window_size: 5}}]'
```

A sample with an ADC error stays out of the average, and the next valid sample
continues it. The tare at the start and every blocking move of a reset restart
the average, so an episode starts with forces measured at the pose the reset
moved to.

## Objectives

Choose `objective=<name>` independently of the agent. These presets and their
reward calculations are shared with foil. With BEACON, a preset selects
`agent.objective=mean_reward`; without one, `agent=beacon` explores novelty in
the selected `(lift_mn, drag_mn)` outcomes.

| Objective | Maximized reward |
| --- | --- |
| `lift_to_drag` | Selected lift / max(selected drag, `reward.min_drag`) |
| `lift_max` | Selected lift |
| `drag_min` | Negative selected drag |
| `lift_to_drag_std_min` | Negative rolling L/D standard deviation |
| `lift_std_min` | Negative rolling lift standard deviation |
| `drag_std_min` | Negative rolling drag standard deviation |
| `drag_min_lift_1pct` | Negative drag minus a soft lift-target penalty |

Fluctuation objectives first smooth `reward.average_readings` deliveries,
then measure standard deviation over `reward.window_readings` smoothed
values. Partial windows use the available samples. Histories restart each
episode. A global ADC error or a nonfinite selected force returns zero reward
and clears fluctuation history; failed samples are excluded from BEACON force
statistics. Search stops without recording a candidate if the firmware
refuses it or reports a blocked path during measurement. Nonfinite unselected channels do not affect the selected sum.

The constrained objective uses `reward.lift_constraint.target_mn` for the
selected lift sum. The tolerance half-width is
`abs(target_mn) * tolerance_pct / 100`. Outside that band, drag is penalized by
`weight * penalty(violation)`. Choose `penalty=linear` or `huber`; Huber uses
`huber_delta_mn`. This is a soft preference, not a feasibility guarantee.

`mode=lift_to_drag` matches foil's instantaneous ratio of the selected force
sums. The fluctuation objectives penalize rolling standard deviation after a
moving average. `reward.average_readings` and `reward.window_readings` count
reward deliveries; both filters use available samples until full and restart
each episode.

## Policy observations

PPO and Dreamer use the same additions, removals and masks as foil. Wing
`pose` is the counterpart of foil `joint_angles`. Default runs retain the
original vector topic, channel order and `5 n` width.

| Input name | Values |
| --- | --- |
| `pose` | Applied `x y t` coordinates of all active wings |
| `forces` | Selected `L D` pairs in mN, or their summed pair |
| `lift`, `drag` | One component per selected wing, or its sum |
| `flow` | Camera-derived velocity grid, with two components per cell |
| `episode_time` | Completed steps divided by the episode horizon, capped at 1 |
| `previous_action` | Previous normalized command for all active wings; zero at reset |

Use `agent.add_observations=[...]`, `agent.remove_observations=[...]` and
`agent.zero_observations=[...]`. Removal changes the policy shape; zeroing
keeps the shape and fills the input with zeros. Masked sensors do not need
subscriptions. An input cannot be both added and removed, and at least one
input must remain. Neither operation changes the forces the reward reads.

`agent.observation_elements=null` observes all active wings. Set `[2]` or
`[1,3]` to observe a single wing or subset, in the given order. This is
independent of `reward.elements`. By default, force channels remain separate;
`agent.sum_observed_forces=true` sums lift and drag before exposing `forces`,
`lift` or `drag`. Pose and action inputs always include all active wings.

The nine foil presets are available under the same names:

| `observations=` | Policy inputs |
| --- | --- |
| `drag` | Drag |
| `drag_time` | Drag and episode time |
| `drag_action_feedback` | Pose, drag and previous action |
| `drag_time_action_feedback` | Pose, drag, episode time and previous action |
| Each of the four above with `_flow` | The same inputs plus flow |
| `flow` | Default pose and forces plus flow |

Scalar inputs concatenate on `multielementwing.observation`, ordered as
pose, forces, lift, drag, episode time, previous action, omitting removed
inputs. Flow stays on `vision.flow`. The resolved names, shapes, masks,
observed wings and aggregation choice are saved with the run.

Live flow uses `agent.estimator` and the `vision` overrides, including
`vision.flow_height` and `vision.flow_width`. Its camera participates in
start, reset and shutdown. `agent.zero_observations=[flow]` keeps the same
grid shape without starting a camera. BEACON and replay retain the inputs
needed for measurement and playback and reject policy-ablation options.

For example, minimize drag under a lift target on wings 1 and 3 while the
policy sees wing 2's drag, episode time, all active poses and previous actions,
and flow. Set `LIFT_TARGET_MN` to the desired target in mN:

```bash
uv run python -m experiments.multielementwing_control.setup_v1.run \
  agent=dreamer_cpu objective=drag_min_lift_1pct active_elements=4 \
  reward.elements=[1,3] reward.lift_constraint.target_mn="$LIFT_TARGET_MN" \
  observations=drag_time_action_feedback_flow agent.observation_elements=[2]
```

Set `agent=ppo` to use the same observation and reward options with PPO.
`agent.train_epochs_per_episode` and `agent.train_batch_size` control its
training; `agent.load_model` resumes a checkpoint and `agent.eval=true`
evaluates it. Dreamer retains its model-size, override and checkpoint options.

## Run sequence

1. **Start**: the multielementwing node moves to `home_pose` with a
   blocking `MOVE_TO`, waits `tare_settle_s` for the setup and the water to
   come to rest, and tares the load cells there. The flow must be off.
2. **Reset**, before every episode: the multielementwing moves to the home
   pose and waits until it is there, the propellers stop and start again
   at their preset speed, and the environment waits `reset_settle_s` for
   the flow to settle. The load cells keep the tare from the start.
3. **Candidate**: BEACON applies its proposed pose during reset; replay
   applies its first recorded pose. Both wait for the move and another
   `reset_settle_s` before measurement.
4. **Episode**: the selected agent applies up to `max_steps_per_episode`
   actions. BEACON holds one candidate for the whole episode; replay follows
   its trajectory; PPO and Dreamer learn from the configured reward. Actions and complete observations are paced to at most
   `control_hz`; each complete observation also requires fresh feedback.
   Inference and training can slow the loop. The minimum measurement duration
   is `max_steps_per_episode / control_hz`. Reward-window durations depend on
   the actual observation rate.

## Configuration (Hydra)

See the [configuration source](../../../src/experiments/multielementwing_control/setup_v1/configs/config.yaml) for the current fields and settings.

`active_elements` must equal `N_ACTIVE_ELEMENTS` of the flashed firmware,
which parks the other elements and reports their coordinates as 0. The
protocol does not report it, so FlowGames cannot check it. A Dreamer
checkpoint requires the same action and observation shapes it was trained with.

Coordinates are `x1 y1 t1 ... x4 y4 t4` in `[0, 1]`; `home_pose` and the
bands always list all 12, and the coordinates of parked elements have no
effect. A narrower band
limits the range the agent trains in; a band with equal ends holds its
coordinate. The home pose must lie inside the bands. `lift_sign` and
`drag_sign` turn the sign of a load cell if larger measured values mean
less lift or drag. These signs affect rewards and search statistics; policy
force inputs retain the calibrated sensor values.

See the [configuration source](../../../src/experiments/multielementwing_control/setup_v1/configs/agent/dreamer.yaml) for the current fields and settings.

The multielementwing node starts from the shared
`shared/configs/multielementwing.yaml`, which detects the Teensy's data
port; a fixed port goes into the `multielementwing` section of
`local.yaml`. The propellers load `shared/configs/myactuator.yaml` with
the motors of the selected preset.

Outputs: `results/experiments/multielementwing_control/<timestamp>`, with
Dreamer's logs, replay and checkpoints under `logs/`.

## Simulation

With `FLOWGAMES_SIM=true` the multielementwing is the generic simulated
actuator, whose feedback echoes the last command and has no forces, and
the propellers are the simulated MyActuator motors. The observation then
holds the commanded pose and zero forces. Force objectives return zero; a
nonzero lift target can produce a penalty. This checks process wiring and
agent lifecycle, not multiwing hydrodynamics. On a CPU, Dreamer's policy
and training share the one JAX device:

```bash
FLOWGAMES_SIM=true uv run python -m \
    experiments.multielementwing_control.setup_v1.run \
    agent=dreamer_cpu
```

## Modes of operation

### Training on the setup

```bash
uv run python -m experiments.multielementwing_control.setup_v1.run
```

Before the first run, check the home pose and both ends of every band with
`CHECK_TARGET`, for example with block 6 of
`tests/hw_diagnostics/multielementwing/actuator_bench.py`, and start with
still water so the tare is taken without flow.

### Training with three elements

Flash the firmware with `N_ACTIVE_ELEMENTS = 3`, mount an airfoil on
element 3 and check its band, then run:

```bash
uv run python -m experiments.multielementwing_control.setup_v1.run \
    active_elements=3
```

### Search selected wings with a soft lift target

```bash
uv run python -m experiments.multielementwing_control.setup_v1.run \
    agent=beacon objective=drag_min_lift_1pct active_elements=4 \
    'reward.elements=[1,3]' reward.lift_constraint.target_mn="$LIFT_TARGET_MN" \
    agent.budget="$SEARCH_BUDGET"
```

Set `LIFT_TARGET_MN` and `SEARCH_BUDGET` for the intended experiment.
This minimizes drag under the chosen combined-lift target for wings 1 and 3. Set `agent.objective=null` to explore the selected force outcomes
instead. Each trial records the normalized `x1,y1,t1,...` controls,
`mean_reward`, selected force means and standard deviations in mN, L/D
statistics, and the valid force-reading count. The resolved run configuration
records the selected wing IDs and objective settings.

### Replay a fixed pose or trajectory

```bash
uv run python -m experiments.multielementwing_control.setup_v1.run \
    agent=replay objective=lift_max 'reward.elements=[2]' \
    agent.action="$NORMALIZED_POSE"

uv run python -m experiments.multielementwing_control.setup_v1.run \
    agent=replay objective=drag_std_min \
    agent.trajectory_path="$TRAJECTORY_PATH" agent.rate_hz="$TRAJECTORY_HZ"
```

Set `NORMALIZED_POSE` to a normalized list with three coordinates per active
wing. Set `TRAJECTORY_PATH` and, for dense files, `TRAJECTORY_HZ` from the recording.
Dense CSV or NPZ files use the active coordinate names `x1,y1,t1,x2,y2,t2,...`
and require `agent.rate_hz`. Event CSV uses `t,motor,value`, with `t` in seconds
and those coordinate names as motor IDs. Every value must be finite and in
`[-1,1]`. `agent.action` and `agent.trajectory_path` are mutually exclusive;
with neither, replay holds the configured home pose. Playback restarts each
episode. `agent.on_exhausted` accepts `hold`, `loop` or `stop`.

### Resume from a checkpoint

```bash
uv run python -m experiments.multielementwing_control.setup_v1.run \
    agent.load_model=/abs/path/to/logs/ckpt/agent
```

Dreamer saves `logs/ckpt/agent` (latest) and `logs/ckpt/agent_best` (best
episode) at every episode end.

## Logged signals

- The 25-value multielementwing feedback and the `5 n`-value observation
  (filter bank input and output)
- The raw forces of every telemetry sample in an episode, as
  `multielementwing/raw_forces`, while a force filter is configured
- The propeller speeds
- Search trials and recorded streams under the run directory
- The actions, observations and rewards of every step in Dreamer's replay
  under `logs/replay/`
- Per-episode score and length (`logs/scores.jsonl`), Dreamer training
  metrics (`logs/metrics.jsonl`), and W&B when enabled

The environment allocates component and agent RPC ports together at startup.
A port value of 0 requests automatic allocation. `agent_rpc_port: null` uses
`FLOWGAMES_AGENT_RPC_PORT`; set `agent_rpc_port=0` to force automatic selection,
or `agent_rpc_port=<port>` to select a fixed endpoint. Component overrides use
`FLOWGAMES_ENVIRONMENT_PORT`, `FLOWGAMES_MOTORS_PORT`,
`FLOWGAMES_FILTER_BANK_PORT`, and `FLOWGAMES_MULTIELEMENTWING_PORT`.
`FLOWGAMES_PORT_OFFSET` shifts fixed ports, following the shared network
configuration. Colliding endpoints are rejected before components launch.

## Inspect the effective configuration

Read the selected presets and resolve command-line overrides before launching:

```bash
uv run python -m experiments.multielementwing_control.setup_v1.run --cfg job --resolve
```

Append the same overrides you intend to use for the run. Device settings may
also come from [local hardware configuration](../../hw_diagnostics/local-config.md).
The config files and resolved run settings are authoritative for rates,
budgets, device IDs, model sizes and reward tuning.
