# Simulation guide

Use this guide when setting up experiments to run in simulation mode instead of on hardware.

## Key concepts

FlowGames supports **automatic water channel simulation launching**. When you configure a simulation, the environment automatically:

1. Starts the water channel simulator during setup
2. Connects all components via TinyROS based on `sim_connections` declarations
3. Runs your custom physics simulation each cycle

No manual network wiring needed--it's all automatic!

---

## 1. Define your physics simulation

Write a Python function that computes the water channel state each cycle:

```python
# simulations.py
def my_water_sim(sim_params, actuators, sensors, state):
    """
    Compute water channel physics.

    Args:
        sim_params: Dict of parameters from config
        actuators: Dict of current actuator commands
        sensors: Dict of last sensor readings
        state: Dict of internal simulation state

    Returns:
        Tuple of (updated_sensors, updated_state)
    """
    # Handle initialization (actuators may be None)
    if actuators.get("propeller_speeds") is None:
        return sensors, state

    # Your physics here
    propeller_speed = actuators["propeller_speeds"]
    drag = 0.001 * (propeller_speed ** 2)

    return {"drag": drag}, state
```

**Key tips:**
- Always return `(dict_of_sensors, dict_of_state)`
- Handle `None` actuator values during initialization
- `state` persists across calls, allowing accumulation of internal history

### Built-in laws

Instead of writing your own, pick one from `flowgames.sim_water_channel.laws.LAWS`
(selectable by name from a YAML/Hydra config):

- **`resonant_drag`** -- deterministic matched filter; the known optimum is a
  sinusoid at `resonant_freq_hz` at maximum amplitude.
- **`factored_drag`** -- deterministic torque factoring into an amplitude gain
  and a frequency sign; the published torque is maximal at (full amplitude,
  `f_low`) and minimal at (full amplitude, `f_high`), with an optional
  propeller actuator sliding the whole band.
- **`wake_coupled_drag`** -- deterministic multi-motor generalization of
  `factored_drag` for one actuator node driving several CAN motors
  (setup_v1). Each cylinder contributes its factored response, an
  oscillating cylinder shields everything downstream of it in the declared
  flow order, and the propeller level slides the resonance band and adds a
  quadratic inflow drag. Every cylinder has a dominant strategy, so
  team-vs-team games have a closed-form equilibrium value (see
  `flowgames.sim_water_channel.wake_coupled`).
- **`foil_force`** -- the KSTX06plus foil's lift and drag, `[lift, drag]`
  in mN under the topic `loadcell`, which the simulated load cell reads,
  from the shape the simulated KSTX06plus pushes: NeuralFoil at alpha 0
  gives CL and CD for the pose's Reynolds number, then force = C x 1/2 rho
  U^2 x span x chord. Requires `actuator_key` (the twin's name) and
  `water_speed_m_s`; `aero_model` is `neuralfoil` (the `sim-foil` extra:
  `uv sync --extra sim-foil`) or `constant` with `cl` and `cd`. A bad
  setting or a missing NeuralFoil is logged and gives no forces; the law
  never raises. See the [load cell launcher guide](launchers/load-cell.md#simulation).

---

## 2. Configure simulation in environment config

Add a `simulation` dict to your environment configuration:

```python
# config/my_experiment.py
from simulations import my_water_sim

config = {
    "env_node_name": "flowgames",
    "command_topics": {
        "sim_water_channel": "flowgames.cmd",
    },
    "reset_spec": [],
    "info_topic": "flowgames.info",
    "first_episode_number": 0,
    "experiment": "drag_control_sim",
    "training_run_name": "v1_baseline",

    # ← NEW: Automatic simulation configuration
    "simulation": {
        "sim_channel_config": {
            "name": "sim_water_channel",
            "cmd_topic": "flowgames.cmd",
            "info_topic": "flowgames.info",
            "sensor_publish_hz": {
                "drag": 100.0,
            },
            "state_update_config": {
                # Independent physics clock; sensor rates only sample state.
                "update_hz": 100.0,
                "friction": 0.001,
                # Add any physics parameters
            },
        },
        "update_state_fn": my_water_sim,  # ← Your physics function
    },
}
```

`state_update_config.update_hz` is the simulator's physics frequency. It is
independent of `sensor_publish_hz`, so adding a slower observation topic does
not change the plant dynamics. If the key is omitted, the launcher uses the
fastest configured sensor rate for backward compatibility. Missed ticks are
dropped and the clock is re-anchored after a stall; they are not replayed in a
burst.

---

## 3. Declare component connections

In each component's config, declare how it connects to the water channel:

```python
"process_configs": {
    "propellers": {
        "type": "propulsion",
        "launch_fn_name": "launch_propulsion",
        "config": {
            "name": "propellers",
            # ← NEW: Declare simulator connections
            "sim_connections": [
                {
                    "name": "propeller_speeds",
                    "direction": "to_sim",      # Component → simulator
                    "cb_name": "on_propeller_cmd",
                },
            ],
        },
    },
    "sensors": {
        "type": "sensor_hub",
        "launch_fn_name": "launch_sensors",
        "config": {
            "name": "sensors",
            "sim_connections": [
                {
                    "name": "drag",
                    "direction": "from_sim",    # Simulator → component
                    "cb_name": "on_drag_sensor",
                },
            ],
        },
    },
}
```

**Connection fields:**
- **`name`**: Topic name (appears as key in `actuators`/`sensors` dicts in your simulation)
- **`direction`**: `"to_sim"` (component publishes) or `"from_sim"` (simulator publishes)
- **`cb_name`**: Callback name for the simulator to invoke. Must be unique!

---

## 4. Launch environment in simulation mode

```python
# Set environment to simulation mode before importing FlowGames
import os
os.environ["FLOWGAMES_SIM"] = "true"

from flowgames.environment import FlowGamesEnvironment
from config.my_experiment import (
    config, agents_cfg, network_cfg, process_configs, launcher_fns, reward_fns,
)

# Create environment (water channel starts automatically)
env = FlowGamesEnvironment(
    config=config,
    agents_config=agents_cfg,
    network_config=network_cfg,
    process_configs=process_configs,
    launcher_fns=launcher_fns,
    reward_fns=reward_fns,
)

# Setup and run
env.setup()
# ... run experiment ...
env.close()
```

---

## 5. Troubleshooting

### "simulation config must contain 'update_state_fn' key"

**Problem:** You provided `sim_channel_config` but forgot `update_state_fn`.

**Fix:** Add the function to the `simulation` dict:

```python
"simulation": {
    "sim_channel_config": {...},
    "update_state_fn": my_water_sim,  # ← Add this
}
```

### Water channel not receiving actuator commands

**Problem:** Actuators exist but simulator doesn't see their values.

**Fix:** Check `sim_connections` in the component config:

```python
"config": {
    "sim_connections": [
        {
            "name": "propeller_speeds",
            "direction": "to_sim",
            "cb_name": "on_propeller_cmd",
        },
    ],
}
```

The topic name must match what the component publishes.

### Sensors always None or unchanged

**Problem:** Sensor values not updating.

**Fix:** Verify `update_state_fn` returns a dict with the sensor keys:

```python
# ✅ Correct
return {"drag": computed_value}, state

# ❌ Wrong (missing keys)
return {}, state

# ❌ Wrong (wrong type)
return Sensor(drag=...), state
```

### Callback name conflicts

**Problem:** Error about duplicate callback names.

**Fix:** Each `cb_name` must be unique across all components with `to_sim` connections. Check all `sim_connections` and ensure no duplicates:

```python
# ✅ Unique names
propellers: "on_propeller_cmd"
sensors: "on_drag_sensor"
cylinder: "on_cylinder_command"

# ❌ Duplicates (ERROR)
cylinder1: "on_cylinder_command"
cylinder2: "on_cylinder_command"
```

---

## Done criteria

- Simulation function handles `None` actuators gracefully
- All `sim_connections` have unique callback names
- `FLOWGAMES_SIM=true` environment variable is set
- Environment initializes without errors
- Water channel starts in `setup()` and reports "ready"

---

## Related

- [Physics simulator architecture](architecture/subsystems.md#-physics-simulator)
- [Environment lifecycle](architecture/environment.md)
- [Subsystems architecture](architecture/subsystems.md)
