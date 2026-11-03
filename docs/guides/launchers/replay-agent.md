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

The trajectory clock re-anchors after an explicit `episode_done` signal,
on the first ready observation of the next episode, so each episode replays from `t=0`. Within an episode, when the trajectory is exhausted the behavior depends on `on_exhausted`:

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
- `trajectory_path` (str) or `events` (mapping): A trajectory file or inline
  per-motor `(position, value)` pairs; supply exactly one.
- `motor_ids` (list[int]): Actuator addresses when using the default
  `action_format: motor_ids`. Length must match `motor_names`.
- `motor_names` (list[str]): Logical motor names as they appear in the trajectory file. Same order and length as `motor_ids`.

#### Optional
- `rate_hz` (float): Required for fixed-rate trajectories, must be omitted for per-event trajectories.
- `on_exhausted` (str): `"stop"` (default), `"hold"`, or `"loop"`.

### Reuse from an experiment

`action_format: vector` emits normalized arrays in `motor_names` order,
which supports actuators such as the foil without a CAN-ID mapping.
`clock: steps` indexes event positions by observation step; the default,
`clock: elapsed`, uses monotonic elapsed seconds.

Supply `env_wrapper_config` to use the experiment's Gymnasium environment.
This mode accepts `on_exhausted: hold` or `loop`; direct RPC replay also
supports `stop`, which waits without sending actions. `episodes` optionally
bounds playback and ends the run when that budget is reached. Multi-agent
experiments should use the environment's shared budget instead. Without
`episodes`, the environment's run budget controls playback.

A launcher can supply `observer_factory` to process completed measurement
windows. `settle_steps` and `window_steps` select the observations and their
monotonic time interval. The observer receives `record(episode, window)` and
`close()`; it does not control movement or episode resets. Terminal samples
are excluded, incomplete windows are rejected, and a completed window is
preserved when a run ends during the subsequent rest.

The foil `agent=repeatability` preset uses this interface: it builds a
pose/neutral trajectory and supplies an observer that emits measurement
intervals through Goggles. The launcher attaches storage and generates reports
after the run finishes. The shared runner also executes
parameterized policies for open-loop search.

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
