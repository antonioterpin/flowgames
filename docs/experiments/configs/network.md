# Network configuration

The network configuration defines the distributed process architecture of your experiment. It specifies:
- **Nodes**: Individual processes (environment, agent, sensors, actuators)
- **Topics**: Named communication channels between nodes
- **Connections**: How nodes subscribe to and publish on topics

## Location

Network configuration lives in `configs/network.py` within your experiment directory.

## Structure

The experiment defines `Nodes` and `Topics`, then builds a `TinyNetworkConfig`
with node endpoints and publisher-to-subscriber connections. Each subscription
names a receiving actor and callback. A topic may have several subscribers;
each component reports lifecycle state to the environment on its info topic.

Use the shared network builder to allocate endpoints and apply environment
overrides. Keep port choices in the configuration layer rather than copying
fixed endpoints into a new experiment.

## Callback naming conventions

Common callback names used across FlowGames:

| Callback | Used for | Purpose |
|----------|----------|---------|
| `"on_cmd"` | Command topics | Receive initialization/reset commands from environment |
| `"on_actuation_command"` | Action topics | Receive motor/actuator commands from agent/environment |
| `"on_input"` | Filter bank input | Receive processed commands for filtering |
| `"on_info"` | System info | Receive metadata and heartbeats |
| Custom (e.g., `"on_sensor_data"`) | Data topics | Receive measurements/observations from sensors |

## Working examples

See the [drag-control network](../../../src/experiments/drag_control/setup_v0/configs/network.py)
and the [wing network](../../../src/experiments/multielementwing_control/setup_v1/configs/network.py)
for the current topology and endpoint allocation.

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
