# Agent configuration

Agent configuration specifies how agents interact with the environment: their observations, reward functions, and optional filters or video logging.

---

## Overview

Agent configuration is built using `AgentsConfig.make()` (defined in `src/flowgames/agents/types.py`), which takes four main inputs:

1. **Game config** -- Maps agent IDs to reward function identifiers
2. **Observation specs** -- Maps agent IDs to lists of observation dictionaries
3. **Filters config** (optional) -- Per-agent observation and action filters applied at runtime
4. **Video logs** (optional) -- Topics to record as videos for visualization

All agent-level functions and configurations live in the experiment's `agents.py` file.

---

## 1. Game configuration (reward functions)

Maps agent IDs to reward function identifiers. The reward function name must be available in `reward_fns.py` and registered via `functools.partial` bindings.

### Format

**As a Python dict:**
```python
game = {
    "agent_0": "zero_reward",      # Agent 0 gets zero reward
    "agent_1": "drag_reduction",   # Agent 1 gets drag minimization
}
```

**As YAML:**
```yaml
agent_0: zero_reward
agent_1: drag_reduction
```

Each agent ID appearing here **must also appear** in `obs_specs`.

### Example from drag_control

```python
# src/experiments/drag_control/shared/agents.py
GAME: dict[str, str] = {"agent0": "default"}
```

---

## 2. Observation specifications

Maps each agent ID to an ordered list of dictionaries. Each dictionary has
`topic`, the name published by a node, and `include_age`, a boolean that controls
whether the observation also contains the sample's age in seconds.

### Format

```python
obs_specs = {
    "agent_0": [
        {"topic": "torque.filtered", "include_age": False},
        {"topic": "motor.speed", "include_age": False},
        {"topic": "action.previous", "include_age": False},
    ],
    "agent_1": [
        {"topic": "vision.flow", "include_age": True},
        {"topic": "torque.filtered", "include_age": False},
    ],
}
```

Pass one agent's list directly as `AgentConfig(obs_spec=...)`, or pass the
agent-to-list mapping as `AgentsConfig.make(obs_specs=...)`. Both fields in
each entry are required, and each topic must appear only once per agent.

Set `AgentConfig.reward_spec` via the optional `AgentsConfig.make(reward_specs=...)`
mapping (agent ID → topic list). Declare reward dependencies explicitly, even
when the topic also appears in `obs_spec`.

### Per-topic age observations

`include_age=True` adds a scalar float under `<topic>_age_s` to
`feedback["observation"]`. For example, `vision.flow_age_s = 0.12` means the
environment received the cached flow value 120 ms before the observation
snapshot. `include_age=False` emits only the topic's value.

Ages use the environment's monotonic wall clock. They measure time since the
**last accepted value for that topic**, not time since the agent's previous
poll, and not sensor acquisition time or transport latency. Each value and its
receipt timestamp belong to the same state snapshot. New samples reset their
own ages; repeated reads do not. Action topics and the environment clock topic
use the same mechanism. Episode reset clears both values and timestamps.
Absent topics in partial observations have no value or age entry.

Age keys cannot collide with real observation keys. They are derived values,
so do not subscribe to them in the network config or include them in
`reward_spec`. The `obs_freshness` and `obs_counts` metadata
refer only to source topics; elapsed age and per-agent freshness are distinct.
Observation filters transform source values and leave the ages in seconds.

For Gym/Gymnasium wrappers, explicitly add each enabled age to `obs_shapes`,
for example `{"vision.flow": (64, 64, 2), "vision.flow_age_s": (),
"motor.speed": (1,)}`. Scalar shape `()` contributes one number to flattened
observations. Include every enabled age so the returned dictionary matches
the advertised observation space.

### Pace agents by elapsed time and computation

Set independent per-agent minimum intervals (seconds, finite and non-negative):

```python
agents = AgentsConfig.make(
    obs_barrier=False,
    env_agent_rpc_port=2500,
    env_agent_server_name="flowgames.agent.server",
    game={"agent0": "zero_reward"},
    obs_specs={
        "agent0": [
            {"topic": "vision.flow", "include_age": True},
            {"topic": "motor.speed", "include_age": True},
        ],
    },
    async_obs_agents={"agent0"},
    async_action_agents={"agent0"},
    reuse_observations_agents={"agent0"},
    min_obs_intervals_s={"agent0": 0.02},
    min_action_intervals_s={"agent0": 0.05},
)
```

The same options on `AgentConfig` are `min_obs_interval_s`,
`min_action_interval_s`, and `reuse_observations`. `AgentConfig.update()` and
`AgentSpec`/`build_agents_config()` preserve them. Omitted intervals default
to zero, and `reuse_observations` defaults to `False`.

An early `get_obs` call waits until its observation interval has elapsed.
An early `perform_action` waits until its action interval has elapsed since
that agent's previous action dispatch completed. The first call/action of an
episode is immediate. Computation, transport, and environment processing count
toward elapsed time: a policy that takes 80 ms to compute its next action needs
no extra wait with a 50 ms action minimum. There is no fixed-rate scheduler or
catch-up burst. Zero removes that interval's delay. Pending calls are serialized
per agent and operation; observation and action RPCs have separate worker pools.
Agents should keep at most one outstanding request per operation.

With `async_obs=True`, `get_obs` returns the samples currently available.
Until all observation and reward topics have arrived at least once in the
episode, the result is partial and has no reward.

Set `reuse_observations=True` to allow complete observations from cached
samples after that first arrival of every required topic. Every complete
observation includes a newly computed reward, even if no sensor has published
since the previous call. This lets the policy run faster than a slow sensor;
use `include_age=True` to tell the policy how old each sample is.
`reuse_observations` requires `async_obs=True`.

With `reuse_observations=False`, each complete observation requires a fresh
sample from every observation topic. Including a clock topic therefore limits
complete observations to the clock's tick rate. Synchronous observations wait
for the observation/action cycle and, when enabled, the cross-agent observation
barrier. Synchronous actions wait for the action barrier. These waits can make
the time between steps longer than the configured minimum intervals.

For synchronous actions, `get_obs` reports `ready=False` while the agent's
submitted action awaits dispatch, including when cached samples are available.
Gym/Gymnasium `step()` raises `RuntimeError` if the environment rejects an
action during an active episode. A rejection at an episode boundary or during
shutdown returns terminal feedback with the last observation and reward.

Episode transitions and shutdown interrupt pacing waits immediately. Waiting
actions are rejected without being published, and agents use the done/readiness
handshake to enter the next episode. RPC timeouts in custom agents and wrappers
must exceed the configured intervals plus processing/transport time. Wrapper
polling frequency controls retries for not-ready/partial feedback; it adds no
sleep after a complete observation.

### Example from drag_control

```python
# src/experiments/shared/agents_config.py
from flowgames.agents.types import ObservationSpec


def build_drag_control_obs_specs(
    *,
    topics: Any,
    observations: Collection[str],
) -> dict[str, ObservationSpec]:
    """Build observation dictionaries for the agent.

    ``observations`` holds the optional topics named by
    ``agent.observations`` (``torque`` -> ``topics.TORQUE_FILTERED``,
    ``flow`` -> ``topics.VISION_FLOW``).
    """
    obs: list[str] = [topics.MOTOR_SPEED, topics.PREVIOUS_ACTION]
    optional = [topics.VISION_FLOW, topics.TORQUE_FILTERED]
    obs = [t for t in optional if t in observations] + obs
    return {"agent0": [{"topic": topic, "include_age": False} for topic in obs]}
```

---

## 3. Filters configuration (optional)

Applies optional observation and action filters at runtime. Filters are composable and stateful (state persists across steps).

### Structure

```
agent_id
  ├── observation_filters
  │     └── topic_name -> list[filter_config]
  └── action_filters
        └── topic_name -> list[filter_config]
```

Each filter is defined by `type` (the filter class name) and `parameters` (keyword arguments).

### Format

**As a Python dict:**
```python
filters_config = {
    "agent_0": {
        "observation_filters": {
            "torque.filtered": [
                {
                    "type": "MinMaxFilter",
                    "parameters": {
                        "min_val": -1.0,
                        "max_val": 1.0,
                    },
                },
                {
                    "type": "ExpAverageFilter",
                    "parameters": {"alpha": 0.2},
                },
            ]
        },
        "action_filters": {},
    }
}
```

**As YAML:**
```yaml
agent_0:
  observation_filters:
    torque.filtered:
      - type: MinMaxFilter
        parameters:
          min_val: -1.0
          max_val: 1.0
      - type: ExpAverageFilter
        parameters:
          alpha: 0.2
  action_filters: {}
```

### Rules

- Filter lists may be empty; empty lists result in no filter being applied.
- Observation filter topics must appear in the agent's `obs_spec`.
- Filters are applied in order (chained left-to-right).
- Available filters come from the `goggles` library.

---

## 4. Video logging configuration (optional)

Specifies topics to log as videos (MP4 or GIF) during experiments. Useful for visualizing flows, predictions, or debug data.

### Structure

```
agent_id
  └── topic_name -> VideoLogSpec
```

### Format

**As Python:**
```python
from flowgames.agents.types import VideoLogSpec

video_logs = {
    "agent_0": {
        "vision.flow": VideoLogSpec(
            num_frames=100,           # Accumulate 100 frames
            frame_shape=(64, 64, 3),  # RGB heatmap
            transform=flow_to_rgb,    # Optional transform function
            format="gif",             # Output as GIF
            fps=15,                   # 15 frames per second
        ),
    }
}
```

### VideoLogSpec fields

| Field | Type | Description |
|-------|------|-------------|
| `num_frames` | int | Number of frames to accumulate before saving a video |
| `frame_shape` | tuple[int, ...] | Shape of each frame after transform (2D for grayscale, 3D for RGB) |
| `transform` | Callable or None | Optional function to transform raw topic value to frames |
| `format` | "mp4" or "gif" | Output format |
| `fps` | int | Frames per second for the video |

---

## Complete example: drag_control

```python
# src/experiments/drag_control/shared/agents.py
from flowgames.agents.types import AgentsConfig

class Agents:
    AGENT_0 = "agent0"

# Synchronization settings
ENV_AGENT_RPC_PORT: int = 2500
ENV_AGENT_SERVER_NAME: str = "flowgames.agent.server"
OBS_BARRIER: bool = False  # do the sync-obs agents wait for each other?

# Game (reward functions)
GAME: dict[str, str] = {Agents.AGENT_0: "default"}

# Video logging (optional)
VIDEO_LOGS: None = None

def build_drag_control_agents_config(
    *,
    topics: Any,
    observations: Collection[str],
) -> AgentsConfig:
    """Build agent configuration for drag_control."""
    obs_specs = build_drag_control_obs_specs(
        topics=topics, observations=observations
    )

    return AgentsConfig.make(
        obs_barrier=OBS_BARRIER,
        env_agent_rpc_port=ENV_AGENT_RPC_PORT,
        env_agent_server_name=ENV_AGENT_SERVER_NAME,
        game=GAME,
        obs_specs=obs_specs,
        filters_config=None,
        video_logs=VIDEO_LOGS,
        # async_obs_agents / async_action_agents: per-agent async opt-ins
    )
```

---

## Calling `AgentsConfig.make()`

All parameters:

```python
agents_config = AgentsConfig.make(
    # Synchronization
    obs_barrier: bool,                     # Do the sync-obs agents wait for
                                           # each other?

    # RPC communication
    env_agent_rpc_port: int,               # Port for agent-environment
                                           # communication
    env_agent_server_name: str,            # Server name (usually
                                           # "flowgames.agent.server")

    # Configuration
    game: str | dict[str, str],            # Path to YAML file or dict mapping
                                           # agent IDs to reward fns
    # Agent IDs to lists of topic/include_age dictionaries
    obs_specs: dict[str, ObservationSpec],
    reward_specs: dict[str, list[str]] | None = None,  # Per-agent reward topics
    filters_config: dict | str | None = None,      # Path to YAML file or dict
                                                   # (optional)
    # Dict mapping agent IDs to VideoLogSpec mappings (optional)
    video_logs: dict[str, dict[str, VideoLogSpec]] | None = None,
    async_obs_agents: set[str] | None = None,        # Agent IDs that take
                                                     # partial obs (per-agent)
    async_action_agents: set[str] | None = None,     # Agent IDs whose actions
                                                     # apply immediately
                                                     # (per-agent)
    reuse_observations_agents: set[str] | None = None,
    min_obs_intervals_s: dict[str, float] | None = None,
    min_action_intervals_s: dict[str, float] | None = None,
)
```

---

## Checklist

- [ ] Define synchronization settings (`obs_barrier`; per-agent `async_obs_agents` / `async_action_agents`)
- [ ] Define game config (agent ID → reward function name mapping)
- [ ] Build observation specs (agent ID → list of `topic`/`include_age` dictionaries)
- [ ] Add filters config if observation/action filtering is needed
- [ ] Add video logging if you want to visualize topics
- [ ] Call `AgentsConfig.make()` with all parameters
- [ ] Test with `FLOWGAMES_SIM=true` before running on hardware

---

## See also

- [Process and environment config](environment.md) -- How to configure nodes and reset procedures
- [Network config](network.md) -- How to define inter-process communication topology
- [Experiment Launchers Guide](../../guides/launchers/index.md) -- How launcher functions work
