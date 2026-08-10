# Network configuration

The network configuration defines the distributed process architecture of your experiment. It specifies:
- **Nodes**: Individual processes (environment, agent, sensors, actuators)
- **Topics**: Named communication channels between nodes
- **Connections**: How nodes subscribe to and publish on topics

## Location

Network configuration lives in `configs/network.py` within your experiment directory.

## Structure

Define two classes:

```python
from tinyros import TinyNetworkConfig
import os
from dotenv import load_dotenv

load_dotenv()

class Nodes:
    """Node identifiers used in the experiment."""
    ENV = "environment"
    ACTUATOR = "actuator"
    SENSOR = "sensor"

class Topics:
    """Topic names for inter-process communication."""
    # Command topics (env → process)
    SENSOR_CMD = "sensor.command"
    ACTUATOR_CMD = "actuator.command"

    # Action topics (env → actuator)
    ACTUATOR_ACTION = "actuator.action"

    # Data topics (process → env)
    SENSOR_DATA = "sensor.data"
    ACTUATOR_STATE = "actuator.state"

    # System metadata
    INFO = "system.info"
```

## Network configuration dictionary

Create a `_NETWORK_CONFIG` dictionary defining nodes and their connections:

```python
_NETWORK_CONFIG: dict = {
    "nodes": {
        # Define each node with its hostname and port
        Nodes.ENV: {
            "port": int(os.getenv("FLOWGAMES_ENVIRONMENT_PORT", 6000)),
            "host": "localhost",
        },
        Nodes.ACTUATOR: {
            "port": int(os.getenv("FLOWGAMES_ACTUATOR_PORT", 6001)),
            "host": "localhost",
        },
        Nodes.SENSOR: {
            "port": int(os.getenv("FLOWGAMES_SENSOR_PORT", 6002)),
            "host": "localhost",
        },
    },
    "connections": {
        # From ENV perspective: what topics does it publish?
        Nodes.ENV: {
            Topics.ACTUATOR_CMD: [
                {"actor": Nodes.ACTUATOR, "cb_name": "on_cmd"},
            ],
            Topics.SENSOR_CMD: [
                {"actor": Nodes.SENSOR, "cb_name": "on_cmd"},
            ],
            Topics.ACTUATOR_ACTION: [
                {"actor": Nodes.ACTUATOR, "cb_name": "on_actuation_command"},
                # Multiple subscribers
                {"actor": Nodes.SENSOR, "cb_name": "on_input"},
            ],
        },
        # From SENSOR perspective: what topics does it publish?
        Nodes.SENSOR: {
            Topics.SENSOR_DATA: [
                {"actor": Nodes.ENV, "cb_name": "on_sensor_data"},
            ],
            Topics.INFO: [
                {"actor": Nodes.ENV, "cb_name": "on_info"},
            ],
        },
        # From ACTUATOR perspective
        Nodes.ACTUATOR: {
            Topics.ACTUATOR_STATE: [
                {"actor": Nodes.ENV, "cb_name": "on_actuator_state"},
            ],
            Topics.INFO: [
                {"actor": Nodes.ENV, "cb_name": "on_info"},
            ],
        },
    },
}

# Expose the config using load_from_config()
NETWORK_CONFIG = TinyNetworkConfig.load_from_config(config=_NETWORK_CONFIG)
```

## Key points

- **Ports**: Use environment variables for port numbers to enable remapping without code changes
- **Callbacks**: Each subscription specifies a callback function name in the receiving process (e.g., `"on_cmd"`, `"on_info"`)
- **Multiple subscribers**: One topic can be subscribed to by multiple nodes (as shown with `ACTUATOR_ACTION` above)
- **INFO topics**: It's conventional for each node to publish an `INFO` topic that the environment subscribes to
- **Asymmetric topology**: A node can publish topics that only specific other nodes subscribe to

## Callback naming conventions

Common callback names used across FlowGames:

| Callback | Used for | Purpose |
|----------|----------|---------|
| `"on_cmd"` | Command topics | Receive initialization/reset commands from environment |
| `"on_actuation_command"` | Action topics | Receive motor/actuator commands from agent/environment |
| `"on_input"` | Filter bank input | Receive processed commands for filtering |
| `"on_info"` | System info | Receive metadata and heartbeats |
| Custom (e.g., `"on_sensor_data"`) | Data topics | Receive measurements/observations from sensors |

## Example: drag_control (setup_v0)

```python
# src/experiments/drag_control/setup_v0/configs/network.py
class Nodes:
    ENV = "environment"
    PROP = "propellers"          # Apisqueen ESC (3 motors)
    MOTOR = "cylinder"            # Maxon EPOS2 (1 motor)
    VISION = "vision"
    TORQUE = "torque"
    FILTER = "filter_bank"

class Topics:
    # Commands
    PROP_CMD = "propellers.command"
    MOTOR_CMD = "cylinder.command"
    TORQUE_CMD = "torque.command"
    VISION_CMD = "vision.command"
    FILTER_CMD = "filter_bank.command"

    # Actions
    PROP_ACTION = "propellers.speeds_command"
    MOTOR_ACTION = "cylinder.speed_command"

    # Observations
    MOTOR_SPEED = "cylinder.speed"
    TORQUE_FILTERED = "torque.filtered"
    VISION_FLOW = "vision.flow"
    PREVIOUS_ACTION = "agent.previous_action"

    # Metadata
    INFO = "system.info"

_NETWORK_CONFIG: dict = {
    "nodes": {
        Nodes.ENV: {"port": 6000, "host": "localhost"},
        Nodes.PROP: {"port": 6001, "host": "localhost"},
        Nodes.MOTOR: {"port": 6002, "host": "localhost"},
        Nodes.VISION: {"port": 6003, "host": "localhost"},
        Nodes.TORQUE: {"port": 6004, "host": "localhost"},
        Nodes.FILTER: {"port": 6005, "host": "localhost"},
    },
    "connections": {
        Nodes.ENV: {
            Topics.PROP_CMD: [{"actor": Nodes.PROP, "cb_name": "on_cmd"}],
            Topics.MOTOR_CMD: [{"actor": Nodes.MOTOR, "cb_name": "on_cmd"}],
            Topics.TORQUE_CMD: [{"actor": Nodes.TORQUE, "cb_name": "on_cmd"}],
            Topics.VISION_CMD: [{"actor": Nodes.VISION, "cb_name": "on_cmd"}],
            Topics.FILTER_CMD: [{"actor": Nodes.FILTER, "cb_name": "on_cmd"}],
            Topics.PROP_ACTION: [
                {"actor": Nodes.PROP, "cb_name": "on_actuation_command"}
            ],
            Topics.MOTOR_ACTION: [
                {"actor": Nodes.MOTOR, "cb_name": "on_actuation_command"},
                # Filter gets motor commands
                {"actor": Nodes.FILTER, "cb_name": "on_input"},
            ],
        },
        Nodes.PROP: {
            Topics.INFO: [{"actor": Nodes.ENV, "cb_name": "on_info"}],
        },
        Nodes.MOTOR: {
            Topics.MOTOR_SPEED: [
                {"actor": Nodes.ENV, "cb_name": "on_cylinder_speed"}
            ],
            Topics.INFO: [{"actor": Nodes.ENV, "cb_name": "on_info"}],
        },
        Nodes.TORQUE: {
            Topics.TORQUE_FILTERED: [
                {"actor": Nodes.ENV, "cb_name": "on_torque_filtered"}
            ],
            Topics.INFO: [{"actor": Nodes.ENV, "cb_name": "on_info"}],
        },
        Nodes.VISION: {
            Topics.VISION_FLOW: [
                {"actor": Nodes.ENV, "cb_name": "on_vision_flow"}
            ],
            Topics.INFO: [{"actor": Nodes.ENV, "cb_name": "on_info"}],
        },
        Nodes.FILTER: {
            Topics.PREVIOUS_ACTION: [
                {"actor": Nodes.ENV, "cb_name": "on_agent_previous_action"}
            ],
            Topics.INFO: [{"actor": Nodes.ENV, "cb_name": "on_info"}],
        },
    },
}

NETWORK_CONFIG = TinyNetworkConfig.load_from_config(config=_NETWORK_CONFIG)
```

## Checklist

- [ ] Define `Nodes` class with all process identifiers
- [ ] Define `Topics` class with all communication channels
- [ ] Create `_NETWORK_CONFIG` dict with:
  - [ ] `nodes` (host, port for each process)
  - [ ] `connections` (topic subscriptions)
- [ ] Each node publishes an `INFO` topic that ENV subscribes to
- [ ] Export as `NETWORK_CONFIG = TinyNetworkConfig.load_from_config(config=_NETWORK_CONFIG)`

## See also

- [Process and environment config](environment.md) -- How to configure nodes and orchestrate the experiment lifecycle
- [Agent config](agents.md) -- How to configure learning algorithms
