# Replay agent launcher

## Tutorial: how to configure replay agents

This launcher runs an open-loop agent that replays a pre-recorded action sequence against the FlowGames action interface. The sequence is loaded from a file once at launch and indexed by elapsed time on each tick; there is no feedback from the environment into the command.

### Temporization modes

Two temporization modes are supported:

#### Fixed rate
- The file stores dense per-motor arrays and a single rate (`rate_hz`) governs all motors together.
- On a query at elapsed time $t$, the command for each motor is the sample at index $\lfloor t \cdot \text{rate\_hz} \rfloor$.

#### Per-event
- The file stores `(t, motor, value)` rows, one event per row.
- Each motor has its own independent event stream.
- On a query at elapsed time $t$, the returned value for a motor is the value of the latest event whose timestamp is $\le t$.
- This lets different motors be commanded at different times.

### Clock behavior

The clock starts on the **first** `ready` tick (not at launch), so a warm-up pause does not cause the agent to skip part of the trajectory.

### End-of-trajectory behavior

The trajectory clock re-anchors at every episode start (not-ready → ready transition), so each episode replays from `t=0`. Within an episode, when the trajectory is exhausted the behavior depends on `on_exhausted`:

- `"stop"` (default) -- go silent for the rest of the episode (emit nothing; the actuator holds its last received command). The agent stays alive across episodes and exits only when the run ends (`run_done`).
- `"hold"` -- keep emitting the last command of the trajectory until the episode ends.
- `"loop"` -- restart the trajectory clock from the beginning and continue emitting. Equivalent to an infinite repeat of the file within the episode.

### Supported file formats

#### `.npz` (fixed-rate)
- `rate_hz` required in config.
- Each key is a motor name and its value is a 1-D `float` array of normalised commands in $[-1, 1]$.

#### `.csv` with header `t,motor,value` (per-event)
- `rate_hz` must be omitted.
- Each subsequent row is one event.
- Rows may be unsorted; they are sorted per-motor at load.

#### `.csv` with any other header (fixed-rate)
- `rate_hz` required.
- The header lists motor names; each row is one tick for all motors.

#### Value range

All values must be normalised commands in $[-1, 1]$; physical amplitude scaling is applied by the actuator configuration.

### Config keys

#### Required
- `agent_id` (str): Unique agent identifier.
- `action_topic` (str): Topic name on which actions are published.
- `trajectory_path` (str): Path to the trajectory file.
- `motor_ids` (list[int]): Actuator addresses (list index for v0, CAN ids for v1). Length must match `motor_names`.
- `motor_names` (list[str]): Logical motor names as they appear in the trajectory file. Same order and length as `motor_ids`.

#### Optional
- `rate_hz` (float): Required for fixed-rate trajectories, must be omitted for per-event trajectories.
- `on_exhausted` (str): `"stop"` (default), `"hold"`, or `"loop"`.

### Examples

#### Configuration example

```python
config = {
    "agent_id": "replay_0",
    "action_topic": "motors.action",
    "trajectory_path": "trajectories/run1.csv",
    "motor_names": ["cyl_0", "cyl_1"],
    "motor_ids": [11, 12],  # CAN ids in setup_v1
    "rate_hz": 30.0,
}
```

## Source

[`src/experiments/replay/shared/agents/replay/launcher.py`](https://github.com/antonioterpin/flowgames/blob/main/src/experiments/replay/shared/agents/replay/launcher.py)
