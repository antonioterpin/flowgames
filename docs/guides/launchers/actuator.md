# Actuator launcher

## Tutorial: how to configure publishing

This launcher runs the actuation controller and (optionally) publishes the current actuator feedback at a fixed rate.

### Publishing rules

- Publishing and logging are controlled only by config flags (`publish_feedback` and `log_feedback`).
- If publishing is enabled: the node must have exactly ONE data publisher topic in addition to the info topic (0 data topics or >1 data topics => error).

### Config keys

#### Required
- `name` (str): Node identifier
- `sampling_hz` (float): Main acquisition frequency in Hz for reading actuator feedback

#### Optional
- `publish_feedback` (bool): Whether to publish feedback
- `log_feedback` (bool): Whether to log feedback metrics
- `sim_publish_delay_min_s` (float, SIM only): Minimum random delay after each publish
- `sim_publish_delay_max_s` (float, SIM only): Maximum random delay after each publish (adds up to configured jitter)

```{note}
Key names must match the fields of the concrete actuator config class
(`ActuatorConfigApisqueen`, `ActuatorConfigMaxon`, `ActuatorConfigMyActuator`)
or the launcher-level keys listed above. Keys the environment injects when it
spawns the node (e.g. `command_topic`, `env_node_name`) are recorded by the
environment under `injected_keys` and accepted through that record.
`get_actuator_config_from_dict` drops anything else and logs a warning naming
the known fields, so a typo leaves the default in force rather than raising.
```

### Example: SIM configuration

```python
config = {
    "name": "flowgames.actuation",
    "publish_feedback": True,
    "sampling_hz": 50.0,
    "sim_publish_delay_min_s": 0.000,     # optional
    "sim_publish_delay_max_s": 0.002,     # optional (adds up to 2ms jitter)
    "info_topic": "system.info",          # needed to communicate to the
                                          # environment the state of the
                                          # actuators (e.g. "ready")
}
```

### Example: HW configuration

```python
config = {
    "name": "flowgames.actuation",
    "port": "/dev/ttyUSB0",
    "baud_rate": 115200,
    "n_actuators": 3,
    "max_actuation_speed": 0.30,            # unnormalized max speed command
                                            # (default 0.25)
    "max_attempts": 10,
    "publish_feedback": True,               # enable publishing on HW
    "sampling_hz": 10.0,
    "info_topic": "system.info",            # needed to communicate to the
                                            # environment the state of the
                                            # actuators (e.g. "ready")
}
```

## Foil action mapping

The KSTX06plus node accepts `action_mapping: independent` (the default) or
`action_mapping: sequential`. Set this in the component's actuator config.
For the foil experiment, the launcher override is:

```bash
uv run python -m experiments.foil_control.setup_v1.run \
    +foil.action_mapping=sequential
```

Both modes take normalized actions in `[-1, 1]` and use the configured
`max_angle_deg` for each joint. Independent mapping multiplies each action
by that joint's limit. Sequential mapping selects the joints in geometric
order. Each action spans the range allowed by the earlier choices while
leaving a feasible completion for the remaining joints. Later actions preserve
earlier choices.

Sequential mapping requires all foil joints, a positive `wall_limit_mm`,
and a complete joint command at every step. Every complete normalized
action maps to a target within the joint bounds and the final link tip's
lateral limit. Whole-surface clearance requires additional geometry.
The existing wall guard also checks the setpoints sent during motion.

The same mapping runs in simulation and on hardware. Pose-based searches,
the pose oracle and repeatability runs apply its inverse, so their
`pose_deg` or joint parameters still denote physical angles. An all-zero
action keeps the neutral pose. Saved normalized actions depend on the
mapping and actuator limits used to record them; use those same settings
when replaying them.

## Source

[`src/flowgames/actuation/actuator_launcher.py`](https://github.com/antonioterpin/flowgames/blob/main/src/flowgames/actuation/actuator_launcher.py)
