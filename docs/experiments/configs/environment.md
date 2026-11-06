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

See the [configuration source](../../../src/experiments/shared/configs/myactuator.yaml) for the current fields and settings.

See the [configuration source](../../../src/experiments/shared/configs/torque_sensor.yaml) for the current fields and settings.

### Building process configs

Create a function that assembles the per-node configurations:

See the [configuration source](../../../src/experiments/drag_control/setup_v1/process_configs.py) for the current fields and settings.

### Structure of a process config entry

Each node in the returned dict has:

| Key | Type | Description |
|-----|------|-------------|
| `type` | `str` | Node type (e.g., "actuator", "sensor", "agent") -- for identification |
| `launch_fn_name` | `str` | Name of the launcher function to instantiate this node |
| `config` | `str` or `dict` | Path to YAML file or dict of parameters |

### Dynamic configuration

For complex setups, load configs based on experiment parameters:

See the [configuration source](../../../src/experiments/shared/node_configs.py) for the current fields and settings.

### Example: drag_control (setup_v0)

See the [configuration source](../../../src/experiments/drag_control/setup_v0/process_configs.py) for the current fields and settings.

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

See the [configuration source](../../../src/experiments/drag_control/setup_v1/build_config.py) for the current fields and settings.

### Lifecycle deadlines

Every readiness barrier has a finite budget. Read current values in the
[environment constructor](../../../src/flowgames/environment/env.py);
each can be overridden independently:

| Key | Covers |
| ----- | -------- |
| `component_startup_timeout_s` | Initial `ready` report from all tracked component processes |
| `component_ready_timeout_s` | Acknowledgement after reset and episode lifecycle commands |
| `data_collection_timeout_s` | An environment-local reset data-collection step reaching `ready` |
| `agent_reset_timeout_s` | A referenced agent submitting commands at its reset insertion point |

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

See the [configuration source](../../../src/experiments/shared/data_collection.py) for the current fields and settings.

The collected value is stored under its configured output key in `state.extra` and available to reward/observation functions.

### Example: drag_control (setup_v0)

See the [configuration source](../../../src/experiments/drag_control/setup_v0/build_config.py) for the current fields and settings.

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
