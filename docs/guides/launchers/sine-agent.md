# Sine agent launcher

## Tutorial: how to configure sinusoidal agents

This launcher runs agents that generate sinusoidal control signals as open-loop control without feedback. The agent generates predetermined sinusoidal commands continuously throughout the episode.

### Rules

- The sine phase anchors to each episode's first ready observation.
- It is not tracked continuously from launch: every episode starts at phase 0.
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
  - Constraint: abs(bias) + abs(amp) <= 1.0 per actuator.

- `freq_hz` (float or list[float]): Frequency (Hz) of the sinusoidal oscillation(s). Can be:
  - Single float: broadcast to all actuators (e.g., 1.0)
  - List of floats: one per actuator (e.g., [1.0, 2.0, 1.5])
  -

- `bias` (float or list[float]): DC offset/bias of the control signal(s). Can be:
  - Single float: broadcast to all actuators (e.g., 0.0)
  - List of floats: one per actuator (e.g., [0.0, 0.1, -0.1])
  - Constraint: abs(bias) + abs(amp) <= 1.0 per actuator.

- `n_actuators` (int): Number of actuators.

- `motor_ids` (list[int]): CAN motor IDs to address. When provided, the emitted action dict is keyed by CAN motor ID. Use this when multiple sine agents share the same action topic and must address disjoint motor subsets.

### Broadcasting and per-actuator signals

Scalar `amp`, `freq_hz` and `bias` broadcast to every controlled actuator.
Lists provide one value per actuator. In either case the normalized command is

$$u_i(t) = \text{bias}_i + \text{amp}_i \sin(2\pi \text{freq\_hz}_i t).$$

Physical scaling comes from the actuator's `max_actuation_speed` or equivalent
setting. Use the selected experiment's team configuration for amplitudes,
frequencies, motor IDs and actuator counts; see the
[team configurations](../../../src/experiments/open_loop_optimization/setup_v1/configs/teams/cyl1_solo.yaml).

## Source

[`src/experiments/shared/agents/sine.py`](https://github.com/antonioterpin/flowgames/blob/main/src/experiments/shared/agents/sine.py)
