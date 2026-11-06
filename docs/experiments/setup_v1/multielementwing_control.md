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
| Airfoils | Mounted on elements 1 and 2 | 2 |
| Propellers | MyActuator CAN motors (preset `propellers=two`: IDs 8 and 20) | 2 |

This is the default with `active_elements: 2`. Elements 3 and 4 carry no
airfoil; the firmware parks them downstream and reports their coordinates
as 0. No cylinder is mounted.

## Control

The agent controls the active elements `1..n`, with
`n = active_elements` (2 by default, 2 to 4 allowed).

- **Agent**: `ppo`, `dreamer`, `dreamer_cpu`, `beacon` or `replay`.
- **Action**: `3 n` values in `[-1, 1]` for `x1 y1 t1 ... tn`, the
  position and angle of each active element (6 values for `x1 y1 t1 x2 y2
  t2`). The multielementwing node maps each value linearly onto the band
  `[coord_min, coord_max]` of its coordinate.
- **Default observation**: `5 n` values on `multielementwing.observation`: the
  applied pose of the active elements (feedback indices `0..3n-1`) and
  their lift and drag `L1 D1 ... Ln Dn` (indices `12..12+2n-1`); 10 values
  for `n = 2`. A filter bank selects them from the 25-value feedback at the
  control rate; a force with an ADC error keeps its last valid value.
- **Forces**: `reward.elements=null` sums all active wings. `[2]` measures
  wing 2; `[1,3]` sums wings 1 and 3. IDs are physical, one-based and must be
  active, unique and nonempty. Lift and drag are summed separately before
  applying the objective, including its fluctuation window or lift target.
- **Constraints**: all agents use normalized coordinates mapped into the
  configured firmware bands. Foil's articulated-joint `scale`/`project`
  correction does not apply to these independently bounded coordinates.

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

The default `mode=lift_to_drag` matches foil's instantaneous ratio. The
positive fluctuation mode `mode=lift_to_drag_std` also remains available. The
original rolling ratio of mean forces remains available as
`mode=lift_to_drag_windowed`, using
`round(reward.window_s * control_hz)` deliveries (at least one). Invalid
samples consume window slots without contributing forces, so stale readings
expire; an empty valid window returns zero.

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
input must remain. Neither operation changes the reward's raw measurements.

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
policy sees only wing 2's drag, time, pose, previous action and flow:

```bash
uv run python -m experiments.multielementwing_control.setup_v1.run \
  agent=dreamer_cpu objective=drag_min_lift_1pct active_elements=4 \
  reward.elements=[1,3] reward.lift_constraint.target_mn=100 \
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
   `control_hz`; each complete observation also requires fresh raw feedback.
   Inference and training can slow the loop, so 1800 steps at 30 Hz take at
   least 60 seconds and the reward window can span longer than `window_s`.

## Configuration (Hydra)

```yaml
# configs/config.yaml
defaults:
  - agent: dreamer
  - propellers: two
  - _self_
  - objective: null
  - observations: null

mode: lift_to_drag
active_elements: 2          # elements 1..n, = firmware N_ACTIVE_ELEMENTS
control_hz: 30              # environment, observation and both nodes
max_steps_per_episode: 1800 # at least 60 s
reset_settle_s: 60.0

multielementwing:           # over shared/configs/multielementwing.yaml
  home_pose: [0, 0, 0.3, 0, 0, 0.3, 0, 0, 0, 0, 0, 0]
  coord_min: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
  coord_max: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  tare_on_start: true
  tare_settle_s: 5.0

reward:
  elements: null           # all active wings; e.g. [2] or [1,3]
  average_readings: 5
  window_readings: 100
  window_s: 0.5             # legacy lift_to_drag_windowed only
  min_drag: 1.0              # mN, matching foil
  lift_sign: 1.0
  drag_sign: 1.0
```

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

```yaml
# configs/agent/dreamer.yaml
type: dreamer
max_episodes: 10
load_model: null
dreamer_configs: [flowgames, size25m]
dreamer_overrides: {}
```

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
    agent=dreamer_cpu agent.max_episodes=2 max_steps_per_episode=100 \
    reset_settle_s=1 +agent.dreamer_overrides.batch_size=1 \
    +agent.dreamer_overrides.batch_length=8 \
    +agent.dreamer_overrides.report_length=8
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
    'reward.elements=[1,3]' reward.lift_constraint.target_mn=100 \
    agent.budget=100
```

This minimizes drag with a soft target of 100 mN combined lift from wings 1
and 3. Set `agent.objective=null` to explore the selected force outcomes
instead. Each trial records the normalized `x1,y1,t1,...` controls,
`mean_reward`, selected force means and standard deviations in mN, L/D
statistics, and the valid force-reading count. The resolved run configuration
records the selected wing IDs and objective settings.

### Replay a fixed pose or trajectory

```bash
uv run python -m experiments.multielementwing_control.setup_v1.run \
    agent=replay objective=lift_max 'reward.elements=[2]' \
    'agent.action=[0,0,0,0,0,0]'

uv run python -m experiments.multielementwing_control.setup_v1.run \
    agent=replay objective=drag_std_min \
    agent.trajectory_path=/abs/path/actions.csv agent.rate_hz=30
```

Dense CSV or NPZ files use the active coordinate names `x1,y1,t1,x2,y2,t2,...`
and require `agent.rate_hz`. Event CSV uses `t,motor,value`, with `t` in seconds
and those coordinate names as motor IDs. Every value must be finite and in
`[-1,1]`. `agent.action` and `agent.trajectory_path` are mutually exclusive;
with neither, replay holds the configured home pose. Playback restarts each
episode. `agent.on_exhausted` accepts `hold` (default), `loop` or `stop`.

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
- The propeller speeds
- Search trials and recorded streams under the run directory
- The actions, observations and rewards of every step in Dreamer's replay
  under `logs/replay/`
- Per-episode score and length (`logs/scores.jsonl`), Dreamer training
  metrics (`logs/metrics.jsonl`), and W&B when enabled

The environment allocates component and agent RPC ports together at startup.
All default to 0 (automatic). `agent_rpc_port: null` uses
`FLOWGAMES_AGENT_RPC_PORT`; set `agent_rpc_port=0` to force automatic selection,
or `agent_rpc_port=<port>` to select a fixed endpoint. Component overrides use
`FLOWGAMES_ENVIRONMENT_PORT`, `FLOWGAMES_MOTORS_PORT`,
`FLOWGAMES_FILTER_BANK_PORT`, and `FLOWGAMES_MULTIELEMENTWING_PORT`.
`FLOWGAMES_PORT_OFFSET` shifts fixed ports, following the shared network
configuration. Colliding endpoints are rejected before components launch.
