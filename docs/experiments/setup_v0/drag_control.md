# Experiment: drag control (setup v0)

## Goal

Train a closed-loop RL policy that actuates the cylinder motor to either
**reduce** or **increase** the measured drag, while the propellers hold
the inflow at a fixed baseline. The agent (PPO or Dreamer) is selected
from the command line; the hardware layout is fixed.

## Hardware setup

| Component         | Model / Type                          | Qty |
| ----------------- | ------------------------------------- | --- |
| Cylinder actuator | Maxon EPOS2 (serial, single motor)    | 1   |
| Propellers        | Apisqueen ESC (serial, 3 propellers)  | 3   |
| Torque sensor     | Transmetra TD50 + GSV3 amplifier      | 1   |
| Camera            | Used when `agent.flow=true`           | 1   |

The cylinder motor uses the Maxon EPOS serial protocol and the
propellers use the Apisqueen serial protocol; the port for each device
is set in its hardware config.

## Control

- **Agent**: one of `ppo` or `dreamer`, selected via `agent=<name>`.
- **Observation**: torque (always) + motor speed + previous action, plus
  optional flow field from the camera / flow estimator when
  `agent.flow=true`.
- **Action**: normalized cylinder command in `[-1, 1]`, scaled by
  `max_actuation_speed` (RPM) from `shared/configs/maxon.yaml`.
- **Reward**: drag-based, sign flipped by `mode`:
  - `drag_reduction`--reward increases as |drag| decreases.
  - `drag_increase`--reward increases as |drag| increases.

## Configuration (Hydra)

```yaml
# configs/config.yaml
defaults:
  - agent: ppo
  - _self_

mode: drag_reduction  # drag_reduction | drag_increase
viewer: false         # serve the browser viewer (configs/viewer.yaml)
```

`viewer=true` serves the browser viewer at <http://localhost:9925>
(static parts in `configs/viewer.yaml`): the torque panel plus the
cylinder command/feedback overlay. The viewer registers as one more
async, non-acting agent on the environment, so it adds no node and no
network connection.

Per-agent overrides live under `configs/agent/`:

```yaml
# configs/agent/ppo.yaml
type: ppo
max_episodes: 60
flow: true
estimator: dis_jax
```

```yaml
# configs/agent/dreamer.yaml
type: dreamer
max_episodes: 10
flow: false
estimator: dis_jax
```

Flow estimator variants live in `common/configs/flow_estimators/`
(shared by both setups); the default `dis_jax` is the shared component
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

### PPO with flow field (defaults)

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock CUDA_VISIBLE_DEVICES=0 uv run python -m \
    experiments.drag_control.setup_v0.run agent=ppo
```

### Dreamer without flow field

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9473.sock uv run python -m \
    experiments.drag_control.setup_v0.run agent=dreamer
```

### Multirun over reward modes

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.drag_control.setup_v0.run --multirun \
    agent=ppo mode=drag_reduction,drag_increase
```

## Logged signals

- Cylinder command & measured speed (RPM)
- Torque (filtered)
- Flow-field estimates when `agent.flow=true`
- Per-episode reward and score via Goggles / W&B
