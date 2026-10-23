# Load cell launcher

## Tutorial: how to configure publishing

This launcher runs the LoadCellPublisher, the node for the lift/drag load cell on CAN node 108, and publishes the latest good filtered `[lift, drag]`, in mN, at a fixed rate. The load cell streams at 100 Hz on its own; there is no read rate to set.

### Rules

- `[lift, drag]` is sampled at `sampling_hz` from the latest good filtered reading.
- The published value is never NaN. A reading with a NaN skips the filter, and the last good value is held.
- On every sample, the node's health is checked. A driver fault (another sender commanding node 108), or no good reading for `max_hold_s` outside a tare, signals `fatal` with the reason and ends the run.
- At startup the node tares, unless `tare_at_startup` is false, then signals `ready()`.
- A `tare` command (for example a `reset_spec` stage between episodes, sent once the flow has stopped and settled) pauses publishing, tares, resets the filter, and publishes the first post-tare value before answering `ready()`. A failed tare answers `fatal` instead.
- If the load cell cannot be opened (an operator tool holding the bus, or a silent node), the node signals `fatal` with the reason at once.
- If a sampling cycle is late, the node samples once, drops missed slots, and resumes one period after that work completes.
- Publishing and logging are controlled independently by `publish_forces` and `log_forces` (both default to True). At least one must be enabled.
- If publishing is enabled, the node must have exactly ONE data publisher topic in addition to the info topic for `config["name"]`.
- There is no simulated load cell yet: in a simulated run the node refuses to start.

### Config keys

#### Required
- `name` (str): TinyROS node name. Used to look up publisher topics.
- `sampling_hz` (float): Sampling rate in Hz (> 0).
- `first_episode_number` (int): First episode index for the episodic logger.

#### Optional
- `publish_forces` (bool, default true): One switch for both forces. When true, the node publishes `[lift, drag]` in mN, in that order, as one 2-element array on its data topic. Lift and drag cannot be published separately.
- `log_forces` (bool, default true): One switch for both forces. When true, the node logs lift and drag to the episodic logger as `<name>/forces_mn_0` (lift) and `<name>/forces_mn_1` (drag). Independent of `publish_forces`, but turning both off is refused at startup.
- `tare_at_startup` (bool, default true): Whether the node tares when it starts. Turn it off for a run that starts with the flow already running, since a tare then zeroes the flow's own drag.
- `filter_configs` (list[dict], default none): Filter chain applied to each good reading. Do not flip a sign here: the node's own `_LN_`/`_DN_` settings set the signs.
- `max_hold_s` (float, default 1.0): How long the node may go without a good reading, outside a tare, before the run ends.
- `channel` (int, default 0), `bitrate` (str, default `"1M"`; one of 125K, 250K, 500K, 1M), `node` (int, default 108): Where the load cell is on the bus.
- `startup_timeout_s` (2.0), `stale_after_s` (0.1), `reply_timeout_s` (1.0), `tare_settle_s` (2.0): The driver's times, in seconds.

```{note}
Key names must match the fields of `LoadCellConfig` or the launcher-level
keys listed above. Keys the environment injects when it spawns the node are
accepted through the environment's `injected_keys` record.
`parse_load_cell_config` drops anything else and logs a warning naming the
known fields, so a typo leaves the default in force rather than raising.
```

### Example: HW configuration

```python
config = {
    "name": "flowgames.load_cell",
    "first_episode_number": 0,
    "sampling_hz": 30.0,
    "node": 108,
    "tare_at_startup": True,
    "filter_configs": [
        {"type": "AverageFilter", "parameters": {"window_size": 3}},
    ],
    "info_topic": "system.info",
}
```

## Source

[`src/flowgames/loadcell/load_cell_launcher.py`](https://github.com/antonioterpin/flowgames/blob/main/src/flowgames/loadcell/load_cell_launcher.py)
