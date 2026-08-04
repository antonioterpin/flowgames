# Water channel simulator launcher

## Tutorial: how to configure the channel

This launcher runs the water channel simulator on its own physics clock and
publishes sensor data at independently configured rates.

### Important design notes

- **Actuator topics**: inferred as all subscribers EXCEPT cmd_topic.
- **Sensor topics**: inferred as all publishers EXCEPT info_topic.
- This implicit inference keeps config minimal, but assumes the node only subscribes to actuators + cmd, and publishes sensors + info.
- If your node has other topics, this assumption will break.

### Publishing and logging behavior

- Sensor data is published at rates configured in `sensor_publish_hz`.
- Each topic is published independently at its own rate.
- Physics advances at `state_update_config.update_hz`, independently of which
  sensor topics are due. Sensor deadlines sample the latest completed state and
  never trigger extra physics updates.
- If `update_hz` is omitted, the physics clock defaults to the fastest sensor
  rate. Set it explicitly for mixed-rate simulations and step-clocked laws.
- If the launcher falls behind, overdue physics and publication ticks are
  dropped. It runs each task once and re-anchors it one full period after
  recovery instead of emitting a catch-up burst.
- Actuator values start as None and are populated as callbacks arrive.
- The `update_state_fn` MUST be robust to None actuator values.
- Actuator callbacks only store the latest value; state updates are periodic.

### Important notes

- The simulation loop starts immediately without waiting for actuators.
- The `update_state_fn` should handle None values gracefully:
  - Initialize state logic to bootstrap with None inputs
  - Return valid sensor values even when actuators are None
- Actuators populate their values via TinyROS callbacks once messages arrive.
- **Thread-safe**: locks protect all state during concurrent callback execution.

### Config keys

#### Required
- `name` (str): Component name for logging AND TinyROS node name. Used for logger setup and to look up publisher/subscriber topics.
- `cmd_topic` (str): Topic for receiving commands (subtracted from actuators).
- `info_topic` (str): Topic for publishing lifecycle messages (ready/terminated).
- `sensor_publish_hz` (dict[str, float]): Per-sensor publish frequencies (topic -> Hz).

#### Optional
- `state_update_config` (dict[str, Any]): Configuration parameters passed to
  `update_state_fn` (e.g., physics coefficients). A positive finite `update_hz`
  also sets the independent physics frequency.
- `first_episode_number` (int): Starting episode number for logging (default: 0).

### Example configuration

```python
config = {
    "name": "flowgames.channel",
    "cmd_topic": "cmd",
    "info_topic": "system.info",
    "sensor_publish_hz": {
        "flow_field": 50.0,
        "pressure": 50.0,
    },
    "first_episode_number": 0,
    "state_update_config": {
        "update_hz": 100.0,
        "param_1": 0.5,
        "param_2": 1.0,
    },
}
```

### Example `update_state_fn` Implementation

```python
def update_state_fn(sim_params, actuator_values, sensor_values, state_values):
    # sim_params is the state_update_config
    # actuator_values is a dict mapping topic -> latest message (or None if not
    # received yet)
    propeller_cmd = actuator_values["propeller"]
    if propeller_cmd is None:
        propeller_cmd = 0.0

    # Extract parameters from sim_params
    flow_field = propeller_cmd * sim_params["flow_coefficient"]
    pressure = flow_field * sim_params["pressure_coefficient"]

    return {
        "flow_field": flow_field,
        "pressure": pressure,
    }, {}
```

## Source

[`src/flowgames/sim_water_channel/channel_launcher.py`](https://github.com/antonioterpin/flowgames/blob/main/src/flowgames/sim_water_channel/channel_launcher.py)
