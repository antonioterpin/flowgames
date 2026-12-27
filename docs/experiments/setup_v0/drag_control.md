# Experiment: drag control (setup v0)

## Goal

Train a closed-loop RL policy that actuates the cylinder motor to either
**reduce** or **increase** the measured drag, while the propellers hold
the inflow at a fixed baseline. The agent (PPO, SAC, or Dreamer) is selected
from the command line; the hardware layout is fixed.

## Hardware setup

| Component         | Model / Type                          | Qty |
| ----------------- | ------------------------------------- | --- |
| Cylinder actuator | Maxon EPOS2 (serial, single motor)    | 1   |
| Propellers        | Apisqueen ESC (serial, 3 propellers)  | 3   |
| Torque sensor     | Transmetra TD50 + GSV3 amplifier      | 1   |
| Camera            | Used when `agent.observations` lists `flow`     | 1   |

The cylinder motor uses the Maxon EPOS serial protocol and the
propellers use the Apisqueen serial protocol; the port for each device
is set in its hardware config.

## Control

- **Agent**: one of `ppo`, `sac`, or `dreamer`, selected via `agent=<name>`.
- **Observation**: `agent.observations` selects `torque` (the filtered
  torque, also the reward signal), `flow` (the flow field from the camera /
  flow estimator), `motor_speed` (cylinder speed), and `previous_action`.
  All agent presets default to `[torque, motor_speed, previous_action]`.
- **Action**: normalized cylinder command in `[-1, 1]`, scaled by
  `max_actuation_speed` (RPM) from `shared/configs/maxon.yaml`.
- **Reward**: drag-based, sign flipped by `mode`:
  - `drag_reduction`--reward increases as |drag| decreases.
  - `drag_increase`--reward increases as |drag| increases.

## Configuration (Hydra)

See the [configuration source](../../../src/experiments/drag_control/setup_v0/configs/config.yaml) for the current fields and settings.

`viewer=true` serves the browser viewer at <http://localhost:9925>
(static parts in `configs/viewer.yaml`): the torque panel plus the
cylinder command/feedback overlay. The viewer registers as one more
async, non-acting agent on the environment, so it adds no node and no
network connection.

## Simulation

With `FLOWGAMES_SIM=true` the run hosts a simulated water channel (the
config's `simulation` section): the sim
actuators push their commands to it and the sim torque sensor pulls the
resulting torque, so the reward responds to the agent. The torque node
gets the short-lag sim filter chain, each reset first clears the
channel state, and the torque reference is still collected -- the
reward is reference-relative on both backends. The shipped
`prop_baseline` equals the law's `freq_shift_neutral`, so the resonance
band sits unshifted and `drag_reduction`'s designed optimum is a 3 Hz
full-amplitude cylinder oscillation (`drag_increase`: 1 Hz). Ignored on
hardware.

Per-agent overrides live under `configs/agent/`:

See the [configuration source](../../../src/experiments/drag_control/setup_v0/configs/agent/ppo.yaml) for the current fields and settings.

See the [configuration source](../../../src/experiments/drag_control/setup_v0/configs/agent/sac.yaml) for the current fields and settings.

SAC runs on the same episode-aligned SB3 lifecycle as PPO; `train_freq`
and the replay buffer follow SB3 semantics, with the updates SB3 would
interleave with collection run in the reset window instead (see the
[SAC launcher guide](../../guides/launchers/sac-agent.md)).

See the [configuration source](../../../src/experiments/drag_control/setup_v0/configs/agent/dreamer.yaml) for the current fields and settings.

Dreamer itself is the `third_party/dreamerv3` submodule (a fork with
generic real-time adaptations, see its `FORK.md`); the FlowGames-side
glue and the `flowgames` config block live in
`shared/agents/dreamer/`. Policy synchronization can happen after each step,
at episode boundaries, or every N steps:

```bash
# one policy per episode
... agent=dreamer +agent.dreamer_overrides.jax.policy_sync_mode=episode
# every configured interval of steps
... agent=dreamer +agent.dreamer_overrides.jax.policy_sync_mode=steps \
    +agent.dreamer_overrides.jax.policy_sync_steps="$SYNC_STEPS"
```

Flow estimator variants live in `shared/configs/flow_estimators/`
(shared by both setups); `dis_jax` is the shared component
file `shared/configs/flow_estimator.yaml`. Estimator files carry only
the algorithm -- every shape the vision node runs at is a key of the
config's `vision` section (e.g. `vision.flow_input_height=256`). Device
configs (`apisqueen.yaml`, `maxon.yaml`, `torque_sensor.yaml`) resolve
through the shared loader, so machine-local values come from
`local.yaml` at the repository root.

Outputs:
- Single runs -> `results/experiments/drag_control_v0/<timestamp>`
- Multirun   -> `results/experiments/drag_control_v0/multirun_<timestamp>/<job>`

## Modes of operation

### PPO with flow field

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock CUDA_VISIBLE_DEVICES=0 uv run python -m \
    experiments.drag_control.setup_v0.run agent=ppo \
    'agent.observations=[torque,flow,motor_speed,previous_action]'
```

### Dreamer without flow field

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9473.sock uv run python -m \
    experiments.drag_control.setup_v0.run agent=dreamer
```

### Scripted-sine oracle (calibration, no learning)

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.drag_control.setup_v0.run agent=oracle \
    mode=drag_reduction agent.sine.freq_hz=3.0 agent.sine.amp=1.0
```

`agent=oracle` drives every commanded cylinder with one fixed command,
`agent.sine.bias + agent.sine.amp * sin(2 pi agent.sine.freq_hz t)`
(`|amp| + |bias| <= 1`), through the unchanged
env, reset, and reward plumbing, and logs each episode's mean per-step
reward at episode end -- the instrument for calibrating signs and reward
values before any RL run. `agent.sine.amp=0` holds a constant offset
(`bias`), or no motion at all.

### Evaluate or resume a saved model

```bash
# Deterministic evaluation of a saved model (per-episode means logged
# in the oracle's format):
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.drag_control.setup_v0.run agent=ppo \
    agent.load_model=/abs/path/to/model.zip agent.eval=true \
    agent.max_episodes=5

# Resume training from a saved model (trains this run's own episode
# budget on top of the loaded weights):
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.drag_control.setup_v0.run agent=ppo \
    agent.load_model=/abs/path/to/model.zip
```

Saving is an on-reset activity for every agent. Every PPO or SAC run keeps
two artifacts in its output directory, refreshed at each episode
boundary: `model_latest.zip` (also written on exit, including Ctrl-C)
and `model_best.zip` (the episode with the highest mean per-step
reward); a SAC run also writes `model_replay_buffer.pkl` at its end, and
resuming from either snapshot restores that replay history and continues
SB3's counters (`agent.eval=true` evaluates SAC like PPO). Dreamer mirrors the scheme under the run's `logs/ckpt/`
directory: `agent` (latest, saved when the actor sees an episode end)
and `agent_best` (best episode mean); resume via
`agent.load_model=/abs/path/to/logs/ckpt/agent`. Evaluation is not
implemented for Dreamer yet. On Ctrl-C the agent keeps running until
the environment delivers the run-over signal, so the latest model is
saved before exit.

### Multirun over reward modes

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.drag_control.setup_v0.run --multirun \
    agent=ppo mode=drag_reduction,drag_increase
```

## Logged signals

- Cylinder command & measured speed (RPM)
- Torque (filtered)
- Flow-field estimates when `agent.observations` lists `flow`
- Per-episode reward and score

## Inspect the effective configuration

Read the selected presets and resolve command-line overrides before launching:

```bash
uv run python -m experiments.drag_control.setup_v0.run --cfg job --resolve
```

Append the same overrides you intend to use for the run. Device settings may
also come from [local hardware configuration](../../hw_diagnostics/local-config.md).
The config files and resolved run settings are authoritative for rates,
budgets, device IDs, model sizes and reward tuning.
