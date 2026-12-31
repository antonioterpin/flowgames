# Experiment: drag control (setup v1)

## Goal

Learn cylinder actuation to either
**reduce** or **increase** the measured drag, while the propellers hold
the inflow. The agent (PPO, SAC, Dreamer, or Pontryagin) and the cylinder / propeller
layout are both selected from the command line.

## Hardware setup

| Component         | Model / Type                      | Qty |
| ----------------- | --------------------------------- | --- |
| Cylinder actuator | MyActuator CAN motors (IDs 1..N)  | 1-6 |
| Propellers        | MyActuator CAN motors (IDs 19..24)| 1-2 |
| Torque sensor     | Transmetra TD50 + GSV3 amplifier  | 1   |
| Camera            | Used when `agent.observations` lists `flow` | 1   |

All motors communicate over CAN (channel 0, 1 Mbit/s).

## Control

- **Agent**: one of `ppo`, `sac`, `dreamer`, or `pontryagin`, selected via `agent=<name>`.
- **Observation**: `agent.observations` selects `torque` (the filtered
  torque, also the reward signal), `flow` (the flow grid, which launches
  the vision node), `motor_speed` (controlled cylinder speeds in action
  order), and `previous_action`. PPO, SAC and Dreamer default to
  `[torque, motor_speed, previous_action]`; Pontryagin defaults to `[torque]`. The full motor-speed feedback
  remains available for the viewer and logging.
- **Action**: per-cylinder normalized command in `[-1, 1]`, scaled by
  `max_actuation_speed` on the actuator.
- **Reward**: drag-based, sign flipped by `mode`:
  - `drag_reduction`--reward increases as |drag| decreases.
  - `drag_increase`--reward increases as |drag| increases.

## Configuration (Hydra)

See the [configuration source](../../../src/experiments/drag_control/setup_v1/configs/config.yaml) for the current fields and settings.

The viewer builder accepts an ordered `views` list, for example
`build_viewer_config(layout, views=["flow", "motors"])`. Named groups live
in `configs/viewer.yaml`, and motor panels follow the resolved layout.

`viewer=true` serves the browser viewer at <http://localhost:9925>
(static parts in `configs/viewer.yaml`): the torque panel plus one panel
per motor of the resolved layout -- cylinders overlay the commanded
speed on the measured one, propellers plot the measured speed alone, so
a propeller drifting off its reset baseline is directly visible. The
viewer registers as one more async, non-acting agent on the
environment, so it adds no node and no network connection.

## Simulation

With `FLOWGAMES_SIM=true` the run hosts a simulated water channel (the
config's `simulation` section): the
sim actuators push their per-motor commands to it and the sim torque
sensor pulls the resulting torque, so the reward responds to the agent.
The `geometry` ids follow the selected cylinders/propellers presets,
the torque node gets the short-lag sim filter chain, each reset first
clears the channel state, and the torque reference is still collected
-- the reward is reference-relative on both backends. A null
`freq_shift_neutral` derives the neutral from the propeller preset's
reset level at run time, so the resonance band sits unshifted at
baseline and `drag_reduction`'s designed optimum is a full-amplitude
cylinder oscillation at the 3 Hz band edge. Ignored on hardware.

Per-agent overrides live under `configs/agent/`:

See the [configuration source](../../../src/experiments/drag_control/setup_v1/configs/agent/ppo.yaml) for the current fields and settings.

See the [configuration source](../../../src/experiments/drag_control/setup_v1/configs/agent/sac.yaml) for the current fields and settings.

SAC runs on the same episode-aligned SB3 lifecycle as PPO; `train_freq`
and the replay buffer follow SB3 semantics, with the updates SB3 would
interleave with collection run in the reset window instead (see the
[SAC launcher guide](../../guides/launchers/sac-agent.md)).

See the [configuration source](../../../src/experiments/drag_control/setup_v1/configs/agent/dreamer.yaml) for the current fields and settings.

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

See the [configuration source](../../../src/experiments/drag_control/setup_v1/configs/agent/pontryagin.yaml) for the current fields and settings.

Pontryagin optimizes an open-loop action trajectory using Pontryagin's maximum
principle (PMP) with recursive least squares (RLS). `agent.max_episodes`
sets the optimization budget and `max_steps_per_episode` sets the trajectory
horizon. Use low-dimensional observations because RLS scales poorly with
flow grids (see the [Pontryagin launcher guide](../../guides/launchers/pontryagin-agent.md)).

Flow estimator variants live in `shared/configs/flow_estimators/`
(e.g. `dis_jax_star.yaml`, `admm_huber_dis.yaml`); `dis_jax` is the shared component file
`shared/configs/flow_estimator.yaml`. Estimator files carry only the
algorithm -- every shape the vision node runs at is a key of the
config's `vision` section (e.g. `vision.flow_input_height=256`). The
camera comes from `shared/configs/camera_optolution.yaml` (machine
values from `local.yaml`); `camera=cylinder_collection`
(`shared/configs/camera/`) swaps in the cylinder collection's
976x808 crop and homography, fed to the estimator without a resize, for
estimators trained on that collection. The MyActuator and torque configs resolve
through the shared loader, and the filter bank is
`shared/configs/filter_bank.yaml`.

Outputs:
- Single runs -> `results/experiments/drag_control/<timestamp>`
- Multirun  -> `results/experiments/drag_control/multirun_<timestamp>/<job>`

## Modes of operation

### PPO with the selected motor layout

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock CUDA_VISIBLE_DEVICES=0 uv run python -m \
    experiments.drag_control.setup_v1.run agent=ppo
```

### Pontryagin with torque observations

```bash
uv run --extra pontryagin python -m experiments.drag_control.setup_v1.run \
    agent=pontryagin
```

### Dreamer with flow field, 3 cylinders

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9473.sock uv run python -m \
    experiments.drag_control.setup_v1.run \
    agent=dreamer cylinders=three 'agent.observations=[torque,flow,motor_speed,previous_action]'
```

### Dreamer observing the ART of PIV router's flow

The router trained on the cylinder collection
(`art_of_piv_cylinder_rpm_photo`) picks one of two DIS configs per image
pair; the agent observes the chosen flow on the 16x16 grid. It expects the
collection's camera crop, so select `camera=cylinder_collection`. The
vision node logs the router's choice and logits per flow
(`vision/flow/choice`, `vision/flow/logit_<member>`); `+vision.gpu` puts
it on a GPU apart from Dreamer's.

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9473.sock CUDA_VISIBLE_DEVICES=0,1 uv run python -m \
    experiments.drag_control.setup_v1.run \
    agent=dreamer 'agent.observations=[torque,flow,motor_speed,previous_action]' \
    agent.estimator=art_of_piv_cylinder_rpm_photo \
    camera=cylinder_collection +vision.gpu=3 \
    'cylinders.cylinder_ids=[3,4,5]' 'propellers.prop_ids=[8,20]' \
    'propellers.prop_speeds_rpm=[-200,200]'
```

### Scripted-sine oracle (calibration, no learning)

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.drag_control.setup_v1.run agent=oracle \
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
    experiments.drag_control.setup_v1.run agent=ppo \
    agent.load_model=/abs/path/to/model.zip agent.eval=true \
    agent.max_episodes=5

# Resume training from a saved model (trains this run's own episode
# budget on top of the loaded weights):
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.drag_control.setup_v1.run agent=ppo \
    agent.load_model=/abs/path/to/model.zip
```

Every PPO or SAC run keeps
two artifacts in its output directory, refreshed at each episode
boundary: `model_latest.zip` (also written on exit, including Ctrl-C)
and `model_best.zip` (the episode with the highest mean per-step
reward); a SAC run also writes `model_replay_buffer.pkl` at its end, and
resuming from either snapshot restores that replay history and continues
SB3's counters (`agent.eval=true` evaluates SAC like PPO). Dreamer mirrors the scheme under the run's `logs/ckpt/`
directory: `agent` (latest, saved when the actor sees an episode end)
and `agent_best` (best episode mean); resume via
`agent.load_model=/abs/path/to/logs/ckpt/agent`. Evaluate a completed save
with `agent=dreamer agent.eval=true
agent.load_model=/abs/path/to/logs/ckpt`. The evaluation logger is flushed
on every exit path; finite evaluation termination is still tracked in
[#327](https://github.com/antonioterpin/flowgames/issues/327).
On Ctrl-C the PPO, SAC and Dreamer agents keep running until
the environment delivers the run-over signal, so the latest model is
saved before exit. Pontryagin saves `model.npy` when optimization completes,
with one action vector per trajectory step.

### Multirun over reward modes

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.drag_control.setup_v1.run --multirun \
    agent=ppo mode=drag_reduction,drag_increase
```

## Logged signals

- Per-cylinder command & measured speed (RPM)
- Torque (filtered)
- Flow-field estimates when `agent.observations` lists `flow`, with an
  ART of PIV router's choice and logits (`vision/flow/choice`,
  `vision/flow/logit_<member>`)
- Per-episode reward and score

With `storage.enabled=true` the run folder also keeps
everything locally (`experiments/shared/run_storage.py`):

- `log.jsonl`: every metric above, with its episode, step and time.
- `vector_fields/vision/image_pair_<step>.npy`: the full camera pair as
  one uint8 `(H, W, 2)` array every `storage.image_period_s` (0.1 s, about
  every third pair at the ~30 Hz camera rate). Raw arrays avoid per-pair
  PNG encoding in the storage handler. With `storage.wandb_payloads=true`
  the pair is logged as two images instead, so W&B can render them.
- `vector_fields/vision/flow_<step>.npy`: the published flow grid every
  `storage.flow_period_s` (0.1 s).

Images and flow fields are stored only during episodes, not during resets
or shutdown.

Pairs and flow fields are captured only when `agent.observations` lists
`flow`, so a torque-only run does not launch the camera for them. They
stay out of W&B (`storage.wandb_payloads: false`): the vision node emits
them on the `flowgames_payloads` scope, which only the run folder's
storage records, while every metric still streams to W&B. Set
`storage.wandb_payloads=true` to upload them too, or
`FLOWGAMES_USE_WANDB=false` to keep everything local.

## Inspect the effective configuration

Read the selected presets and resolve command-line overrides before launching:

```bash
uv run python -m experiments.drag_control.setup_v1.run --cfg job --resolve
```

Append the same overrides you intend to use for the run. Device settings may
also come from [local hardware configuration](../../hw_diagnostics/local-config.md).
The config files and resolved run settings are authoritative for rates,
budgets, device IDs, model sizes and reward tuning.
