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

### Example: SIM configuration

```python
config = {
    "name": "flowbench.actuation",
    "publish_feedback": true,
    "sampling_hz": 50.0,
    "sim_publish_delay_min_s": 0.000,     # optional
    "sim_publish_delay_max_s": 0.002,     # optional (adds up to 2ms jitter)
    "info_topic": "system.info",          # needed to communicate to the
                                           # environment the state of the actuators (e.g. "ready")
}
```

### Example: HW configuration

```python
config = {
    "name": "flowbench.actuation",
    "port": "/dev/ttyUSB0",
    "baud_rate": 115200,
    "n_actuators": 3,
    "max_actuation": 0.30,
    "max_attempts": 10,
    "publish_feedback": True,               # enable publishing on HW
    "sampling_hz": 10.0,
    "info_topic": "system.info",            # needed to communicate to the
                                             # environment the state of the actuators (e.g. "ready")
}
```

## Source

[`src/flowbench/actuation/actuator_launcher.py`](https://github.com/antonioterpin/flowbench-sw/blob/feat-canbus/src/flowbench/actuation/actuator_launcher.py)
