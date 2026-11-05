# Environment configuration

This section covers two complementary aspects of experiment configuration:

1. **Process configuration** -- How to configure and launch individual nodes
2. **Environment configuration** -- How to orchestrate the experiment lifecycle and reset sequence

## Process configuration

The process configuration layer specifies parameters for each node: what to launch, how to configure it, and what initializers to use.

### Location

Process configs are built by a `build_process_configs()` function in your experiment.

### YAML-based configuration

For hardware nodes (actuators, sensors), parameters are typically stored in YAML files:

```yaml
# configs/actuator.yaml
actuator_model: MyActuator
actuation_mode: speed
channel: 0
bitrate: "1M"
read_timeout_ms: 10
max_attempts: 10
publish_feedback: true
sampling_hz: 30
```

```yaml
# configs/sensor.yaml
sensor_type: DistanceSensor
i2c_address: 0x48
calibration_file: "data/sensor_calibration.json"
sampling_hz: 100
```

### Building process configs

Create a function that assembles the per-node configurations:

```python
def build_process_configs(
    *,
    max_episodes: int,
    max_steps_per_episode: int,
    **kwargs
) -> dict[str, dict[str, Any]]:
    """Assemble process configurations for all nodes.

    Args:
        max_episodes: Number of training episodes
        max_steps_per_episode: Max steps per episode
        **kwargs: Additional parameters (agent_type, learning_rate, etc.)

    Returns:
        Dict mapping node names to their configurations
    """
    return {
        Nodes.ACTUATOR: {
            "type": "actuator",
            "launch_fn_name": "launch_actuator",
            "config": "src/experiments/setup_v0/myexp/configs/actuator.yaml",
        },
        Nodes.SENSOR: {
            "type": "sensor",
            "launch_fn_name": "launch_sensor",
            "config": "src/experiments/setup_v0/myexp/configs/sensor.yaml",
        },
        Nodes.AGENT: {
            "type": "agent",
            "launch_fn_name": "launch_ppo_agent",
            "config": {
                # For agents, configs can be dicts
                "network": "mlp",
                "learning_rate": 3e-4,
                "max_episodes": max_episodes,
                "max_steps_per_episode": max_steps_per_episode,
                "entropy_coef": 0.01,
            },
        },
    }
```

### Structure of a process config entry

Each node in the returned dict has:

| Key | Type | Description |
|-----|------|-------------|
| `type` | `str` | Node type (e.g., "actuator", "sensor", "agent") -- for identification |
| `launch_fn_name` | `str` | Name of the launcher function to instantiate this node |
| `config` | `str` or `dict` | Path to YAML file or dict of parameters |

### Dynamic configuration

For complex setups, load configs based on experiment parameters:

```python
def build_process_configs(
    *,
    agent_type: str,
    estimator: str,
    **kwargs
) -> dict:
    """Build configs based on runtime parameters."""

    # Select agent config based on type
    if agent_type == "ppo":
        agent_cfg = build_ppo_config(**kwargs)
    else:
        agent_cfg = build_dreamer_config(**kwargs)

    # Select vision config based on estimator choice
    vision_cfg = load_piv_camera_config(estimator=estimator)

    return {
        Nodes.AGENT: {
            "type": "agent",
            "launch_fn_name": f"launch_{agent_type}_agent",
            "config": agent_cfg,
        },
        Nodes.VISION: {
            "type": "vision",
            "launch_fn_name": "launch_camera",
            "config": vision_cfg,
        },
        # ... other nodes
    }
```

### Example: drag_control (setup_v0)

```python
# src/experiments/drag_control/setup_v0/process_configs.py
def build_process_configs(...):
    return {
        Nodes.MOTOR: {
            "type": "cylinder_motor",
            "launch_fn_name": "launch_actuator",
            "config": "src/experiments/shared/configs/maxon.yaml",
        },
        Nodes.TORQUE: {
            "type": "torque",
            "launch_fn_name": "launch_torque_sensor",
            "config": "src/experiments/shared/configs/torque_sensor.yaml",
        },
        # ...
    }
```

### Process config checklist

- [ ] Create `build_process_configs(**kwargs)` function
- [ ] For each node, specify `type`, `launch_fn_name`, and `config`
- [ ] Use YAML files for static hardware configs
- [ ] Use dicts for dynamic agent configs
- [ ] Use `functools.partial` to pass experiment parameters to launcher functions

---

## Environment configuration

The environment configuration specifies how the environment initializes, resets, and executes. It defines:
- **Node identifiers** and communication topics
- **Reset sequence** -- commands executed during each reset
- **Metadata** -- experiment metadata (name, episode count, max steps, etc.)

### Location

Environment config is built by `build_env_config()` in your experiment.

### Structure

```python
from flowgames.environment.types import FlowGamesCmd
import functools

def build_env_config(
    *,
    training_run_name: str,
    max_episodes: int,
    experiment_name: str,
    **kwargs
) -> dict[str, Any]:
    """Build environment configuration for reset and metadata.

    Args:
        training_run_name: Identifier for this training run
        max_episodes: Total episodes to run
        experiment_name: Name of the experiment

    Returns:
        Dict with env_node_name, command_topics, reset_spec, and metadata
    """
    return {
        # Which node is the environment controller?
        "env_node_name": Nodes.ENV,

        # Map each node to its command topic
        "command_topics": {
            Nodes.ACTUATOR: Topics.ACTUATOR_CMD,
            Nodes.SENSOR: Topics.SENSOR_CMD,
        },

        # Reset sequence: phases of commands to execute during reset
        "reset_spec": [
            # Phase 1: Set initial actuator states in parallel
            [
                (
                    Nodes.ACTUATOR,
                    FlowGamesCmd(
                        command="set_actuators",
                        data={
                            "actuation_mode": "speed",
                            "values": [0.0],
                            "wait": False,  # Non-blocking
                        },
                    ),
                ),
                (
                    Nodes.SENSOR,
                    FlowGamesCmd(
                        command="reset",
                        data={"bias": 0.0},
                    ),
                ),
            ],
            # Phase 2: Wait for stabilization
            [
                (
                    Nodes.ENV,
                    FlowGamesCmd(
                        command="sleep",
                        data={"duration": 30.0},  # 30 seconds
                    ),
                ),
            ],
            # Phase 3: Collect calibration data
            [
                (
                    Nodes.ENV,
                    FlowGamesCmd(
                        command="data_collection",
                        data={
                            "topic": Topics.SENSOR_DATA,
                            "fn": functools.partial(
                                collect_sensor_reference,
                                sensor_topic=Topics.SENSOR_DATA,
                                output_key="sensor_reference",
                                window_size=100,
                                stable_after=5.0,
                            ),
                        },
                    ),
                ),
            ],
        ],

        # Metadata
        "info_topic": Topics.INFO,
        "first_episode_number": 0,
        "experiment": experiment_name,
        "training_run_name": training_run_name,
        "max_episodes": max_episodes,
        "max_steps_per_episode": 1000,

        # Finite orchestration budgets (positive, finite seconds)
        "component_startup_timeout_s": 180.0,
        "component_ready_timeout_s": 120.0,
        "data_collection_timeout_s": 120.0,
        "agent_reset_timeout_s": 120.0,
    }
```

### Lifecycle deadlines

Every readiness barrier has a finite budget. The defaults are intentionally
generous for hardware, and each can be overridden independently:

| Key | Default | Covers |
|-----|---------|--------|
| `component_startup_timeout_s` | 180 s | Initial `ready` report from all tracked component processes |
| `component_ready_timeout_s` | 120 s | Acknowledgement after reset and episode lifecycle commands |
| `data_collection_timeout_s` | 120 s | An environment-local reset data-collection step reaching `ready` |
| `agent_reset_timeout_s` | 120 s | A referenced agent submitting commands at its reset insertion point |

Values must be positive finite numbers. On expiry, the environment logs a
terminal error and timing metric. Component timeouts include the last
state/error, PID, and process liveness and mark the component `fatal`.
Data-collection timeouts include the reset step, topic, and age of the last
message. A failed episode transition requests normal bounded shutdown so
component finalizers can flush their logs.

### Garbage collection

By default, the environment disables Python's automatic cyclic garbage
collection during episodes (`"gc_off_during_episodes": True`). Full heap
scans can otherwise stall topic callbacks for hundreds of milliseconds.
Each episode boundary re-enables GC and collects the previous episode's
unreachable cycles. After reset and agent readiness, a final collection runs
before the episode clock and component start signals; GC stays disabled
until the next boundary. Shutdown re-enables GC and collects even when the
last episode has no following reset.

Every explicit collection logs `timing/gc_<phase>_collect_s`,
`timing/gc_<phase>_collected_objects`, and `timing/gc_<phase>_tracked_objects`
for `<phase>` in `reset` (episode boundary), `episode_start` (final
pre-episode collection), and `shutdown`. A growing post-collection tracked count is evidence
to investigate retained objects, not proof of their owner or a memory leak.
This policy does not freeze or unfreeze the heap. Reference counting still
releases noncyclic garbage during episodes; unreachable cycles can accumulate
until the next boundary. The policy applies to the environment process, not
to its component or agent processes. Shutdown restores GC under a lock: an
episode transition that outlives shutdown cannot disable it again.

Startup (after the first pre-episode collection), every episode boundary
(after any collection), and shutdown also log process memory under
`memory/`: `memory/<name>_rss_b` and `memory/<name>_uss_b` (bytes) for the
environment and for each spawned component or agent process, sampled from the
environment with `psutil`. Compare the same series across episodes to spot a
leak in any process; a component that has already exited is skipped. GC-tracked
object counts are only available for the environment process.

Set `"gc_off_during_episodes": False` to leave GC control to the caller,
including when the caller has already disabled it.

### Reset sequence details

The `reset_spec` is a **list of phases**, where each phase is a **list of tuples**:

```python
reset_spec: list[list[tuple[str, FlowGamesCmd]]]
```

- **Phases execute sequentially**: Phase 2 waits for Phase 1 to complete
- **Commands within a phase execute in parallel**: All tuples in a phase run concurrently
- **FlowGamesCmd structure**:
  - `command`: String identifier (e.g., `"set_actuators"`, `"sleep"`, `"data_collection"`)
  - `data`: Dict of command-specific parameters

### Common reset commands

| Command | Purpose | Parameters |
|---------|---------|------------|
| `set_actuators` | Set motor speeds or positions | `actuation_mode`, `values`, `wait` |
| `reset` | Reset a device to initial state | Device-specific (e.g., `bias` for sensors) |
| `sleep` | Block for N seconds | `duration` (float, seconds) |
| `data_collection` | Collect and process sensor data | `topic`, `fn` (callable), `output_key` |

### Data collection example

Use `functools.partial` to bind parameters at config time:

```python
from experiments.shared.data_collection import collect_sensor_reference

reset_spec = [
    # ... initial setup phases ...
    [
        (
            Nodes.ENV,
            FlowGamesCmd(
                command="data_collection",
                data={
                    "topic": Topics.SENSOR_DATA,
                    "fn": functools.partial(
                        collect_sensor_reference,
                        sensor_topic=Topics.SENSOR_DATA,
                        output_key="sensor_calibration",
                        window_size=50,
                        stable_after=3.0,
                        stability_range=(0.0, 0.1),
                    ),
                },
            ),
        ),
    ],
]
```

The collected value (`sensor_calibration`) is stored in `state.extra` and available to reward/observation functions.

### Example: drag_control (setup_v0)

```python
# src/experiments/drag_control/setup_v0/build_config.py
def build_env_config(...):
    return {
        "command_topics": {
            Nodes.MOTOR: Topics.MOTOR_CMD,
            Nodes.PROP: Topics.PROP_CMD,
        },
        "reset_spec": [
            # Stop all actuators
            [
                (Nodes.MOTOR, FlowGamesCmd(command="set_actuators", data={...})),
                (Nodes.PROP, FlowGamesCmd(command="set_actuators", data={...})),
            ],
            # Wait for system to stabilize
            [(Nodes.ENV, FlowGamesCmd(command="sleep", data={"duration": 60}))],
            # Collect torque baseline
            [
                (
                    Nodes.ENV,
                    FlowGamesCmd(
                        command="data_collection",
                        data={"topic": Topics.TORQUE_FILTERED, "fn": collect_fn, ...}
                    ),
                )
            ],
        ],
        # Metadata
        "max_episodes": 60,
        "max_steps_per_episode": 1800,
    }
```

### Environment config checklist

- [ ] Create `build_env_config(**kwargs)` function
- [ ] Set `env_node_name` to your environment process
- [ ] Map all controlled nodes in `command_topics`
- [ ] Define `reset_spec` as list of phases (each phase = list of tuples)
- [ ] Include all metadata: experiment name, run name, episode/step counts
- [ ] Tune lifecycle deadlines for the slowest expected hardware operation
- [ ] Use `FlowGamesCmd` to wrap commands with parameters

---

## See also

- [Network config](network.md) -- How to define process topology and communication
- [Agent config](agents.md) -- How to configure learning algorithms
- [Experiment Launchers Guide](../../guides/launchers/index.md) -- How launcher functions work
