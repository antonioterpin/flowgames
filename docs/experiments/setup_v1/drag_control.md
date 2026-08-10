# Experiment: drag control (setup v1)

## Goal

Train a closed-loop RL policy that actuates the cylinders to either
**reduce** or **increase** the measured drag, while the propellers hold
the inflow. The agent (PPO or Dreamer) and the cylinder / propeller
layout are both selected from the command line.

## Hardware setup

| Component         | Model / Type                      | Qty |
| ----------------- | --------------------------------- | --- |
| Cylinder actuator | MyActuator CAN motors (IDs 1..N)  | 1-6 |
| Propellers        | MyActuator CAN motors             | the `propellers` config group |
| Torque sensor     | Transmetra TD50 + GSV3 amplifier  | 1   |
| Camera            | Used when `agent.flow=true`       | 1   |

All motors communicate over CAN (channel 0, 1 Mbit/s).

## Control

- **Agent**: one of `ppo` or `dreamer`, selected via `agent=<name>`.
- **Observation**: torque (always) plus optional flow field from the
  camera / flow estimator when `agent.flow=true`.
- **Action**: per-cylinder normalized command in `[-1, 1]`, scaled by
  `max_actuation_speed` on the actuator.
- **Reward**: drag-based, sign flipped by `mode`:
  - `drag_reduction`--reward increases as |drag| decreases.
  - `drag_increase`--reward increases as |drag| increases.

## Configuration (Hydra)

```yaml
# configs/config.yaml
defaults:
  - agent: ppo
  - cylinders: one
  - propellers: three
  - _self_

mode: drag_reduction  # drag_reduction | drag_increase
```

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

Flow estimator configs are in `configs/flow_estimators/` (e.g.
`dis_jax.yaml`, `dis_jax_star.yaml`, `admm_huber_dis.yaml`). Camera and
filter-bank configs are `configs/vision.yaml` and
`configs/filter_bank.yaml`.

Outputs:
- Single runs -> `results/experiments/drag_control/<timestamp>`
- Multirun  -> `results/experiments/drag_control/multirun_<timestamp>/<job>`

## Modes of operation

### PPO, default 1 cylinder + 3 propellers

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock CUDA_VISIBLE_DEVICES=0 uv run python -m \
    experiments.drag_control.setup_v1.run agent=ppo
```

### Dreamer with flow field, 3 cylinders

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9473.sock uv run python -m \
    experiments.drag_control.setup_v1.run \
    agent=dreamer cylinders=three agent.flow=true
```

### Multirun over reward modes

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.drag_control.setup_v1.run --multirun \
    agent=ppo mode=drag_reduction,drag_increase
```

## Logged signals

- Per-cylinder command & measured speed (RPM)
- Torque (filtered)
- Flow-field estimates when `agent.flow=true`
- Per-episode reward and score via Goggles / W&B
