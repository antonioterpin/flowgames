# Torque sensor launcher

## Tutorial: how to configure publishing

This launcher runs the TorquePublisher and publishes the latest filtered torque at a fixed rate. It also reads the sensor at an (optionally) different rate.

### Rules

- Torque is sampled at `sampling_hz` from the latest filtered measurement.
- If a sampling cycle is late, the node samples once, drops missed slots, and
  resumes one period after that work completes. It never duplicates the latest
  torque in a catch-up burst.
- Publishing and logging are controlled independently by `publish_torque` and `log_torque` flags (both default to True).
- At least one of `publish_torque` or `log_torque` must be enabled.
- If publishing is enabled, the node must have exactly ONE data publisher topic in addition to the info topic for `config["name"]`.

### Config keys

#### Required (both SIM and HW)
- `name` (str): TinyROS node name. Used to look up publisher topics.
- `sampling_hz` (float): Sampling/acquisition rate in Hz (> 0).
- `first_episode_number` (int): First episode index for the episodic logger.
  - Hard-indexed by the launcher, so omitting it raises `KeyError` at startup.

#### Optional (both SIM and HW)
- `publish_torque` (bool): Whether to publish torque measurements.
- `log_torque` (bool): Whether to log torque measurements.
- `measure_hz` (float): Internal sensor read rate in Hz (> 0). If omitted, defaults to sampling_hz.
- `timeout` (float): Max allowed time (seconds) without a valid measurement before logging an error.
- `filter_configs` (list[dict]): List of filter configurations applied to the torque signal.

#### Hardware-only (TorqueSensorGSV)
- `port` (str): Serial port device (e.g. "/dev/ttyUSB1").
- `baud_rate` (int): Serial baud rate (only 38400 is supported).

#### Simulation-only (TorqueSensorSim)
- `sim_config` (dict): Parameters controlling simulated disturbances:
  - `sin_freq_hz` (float, optional): Frequency of the sinusoidal disturbance (Hz).
  - `sin_amplitude` (float, optional): Amplitude of the sinusoidal disturbance.

```{note}
Key names must match the fields of `TorqueSensorConfig` or the launcher-level
keys listed above. Keys the environment injects when it spawns the node (e.g.
`command_topic`, `env_node_name`) are recorded by the environment under
`injected_keys` and accepted through that record. `parse_torque_config` drops
anything else and logs a warning naming the known fields, so a typo leaves the
default in force rather than raising.
```

### Example: SIM configuration

```python
config = {
    "name": "flowgames.torque.torque",
    "first_episode_number": 0,
    "sampling_hz": 50.0,
    "measure_hz": 200.0,
    "sim_config": {
        "sin_freq_hz": 0.5,
        "sin_amplitude": 0.005,
    },
    "info_topic": "system.info",
}
```

### Example: HW configuration

```python
config = {
    "name": "flowgames.torque.torque",
    "first_episode_number": 0,
    "port": "/dev/ttyUSB1",
    "baud_rate": 38400,
    "timeout": 1.0,
    "sampling_hz": 100.0,
    "measure_hz": 1000.0,
    "info_topic": "system.info",
}
```

## Source

[`src/flowgames/torque/torque_sensor_launcher.py`](https://github.com/antonioterpin/flowgames/blob/main/src/flowgames/torque/torque_sensor_launcher.py)
