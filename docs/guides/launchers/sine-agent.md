# Sine agent launcher

## Tutorial: how to configure sinusoidal agents

This launcher runs agents that generate sinusoidal control signals as open-loop control without feedback. The agent generates predetermined sinusoidal commands continuously throughout the episode.

### Rules

- The sine phase is anchored to the first ready observation of each episode, not to launch: `t_start` is re-seeded on every not-ready-to-ready transition, so each episode restarts from phase 0. The reset / torque-reference window before an episode starts is jitter-dependent, and re-anchoring keeps every episode reproducible.
- The command output is normalized in [-1.0, 1.0] per actuator.
- Physical amplitude scaling is applied by the actuator configuration.
- The agent polls continuously and sends actions whenever ready.
- Parameters can be scalars (broadcast to all actuators) or lists (per-actuator).

### Config keys

#### Required
- `agent_id` (str): Unique agent identifier. Used to route observations and actions in the environment's multi-agent interface.
- `action_topic` (str): Topic name on which the agent publishes actions. The environment reads actions from this topic.

#### Optional
- `amp` (float or list[float]): Amplitude of the control signal(s). Can be:
  - Single float: broadcast to all actuators (e.g., 0.5)
  - List of floats: one per actuator (e.g., [0.5, 0.3, 0.7])
  - Constraint: abs(bias) + abs(amp) <= 1.0 per actuator. Default: 0.5.

- `freq_hz` (float or list[float]): Frequency (Hz) of the sinusoidal oscillation(s). Can be:
  - Single float: broadcast to all actuators (e.g., 1.0)
  - List of floats: one per actuator (e.g., [1.0, 2.0, 1.5])
  - Default: 1.0.

- `bias` (float or list[float]): DC offset/bias of the control signal(s). Can be:
  - Single float: broadcast to all actuators (e.g., 0.0)
  - List of floats: one per actuator (e.g., [0.0, 0.1, -0.1])
  - Constraint: abs(bias) + abs(amp) <= 1.0 per actuator. Default: 0.0.

- `n_actuators` (int): Number of actuators. Default: 1.

- `motor_ids` (list[int]): CAN motor IDs to address. When provided, the emitted action dict is keyed by CAN motor ID. Use this when multiple sine agents share the same action topic and must address disjoint motor subsets.

### Examples

#### Single actuator (default)

```python
config = {
    "agent_id": "sine_agent_0",
    "action_topic": "motor.action",
    "amp": 1.0,
    "freq_hz": 1.0,
    "bias": 0.0,
}
```

This generates:

$$u(t) = 0.0 + 1.0 \cdot \sin(2\pi \cdot 1.0 \cdot t)$$

#### Multiple actuators with Same Signal (scalar broadcast)

```python
config = {
    "agent_id": "sine_agent_0",
    "action_topic": "propellers.action",
    "amp": 0.5,
    "freq_hz": 2.0,
    "bias": 0.0,
    "n_actuators": 3,
}
```

This broadcasts the same signal to 3 actuators: $[u(t), u(t), u(t)]$ where

$$u(t) = 0.5 \cdot \sin(2\pi \cdot 2.0 \cdot t)$$

#### Multiple actuators with Per-Actuator Signals (list parameters)

```python
config = {
    "agent_id": "sine_agent_0",
    "action_topic": "propellers.action",
    "amp": [0.5, 0.3, 0.7],
    "freq_hz": [1.0, 2.0, 1.5],
    "bias": [0.0, 0.1, -0.1],
    "n_actuators": 3,
}
```

This generates independent signals for each actuator $[u_0(t), u_1(t), u_2(t)]$, where

$$u_i(t) = \text{bias}_i + \text{amp}_i \cdot \sin(2\pi \cdot \text{freq\_hz}_i \cdot t)$$

Physical scaling is controlled by the actuator configuration via its `max_actuation_speed` or similar parameter.

## Source

[`src/experiments/shared/agents/sine.py`](https://github.com/antonioterpin/flowgames/blob/main/src/experiments/shared/agents/sine.py)
