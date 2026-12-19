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
- In a simulated run the node reads the simulated load cell, which takes its forces from the simulated water channel: see [Simulation](#simulation).

### Config keys

#### Required
- `name` (str): TinyROS node name. Used to look up publisher topics.
- `sampling_hz` (float): Sampling rate in Hz (> 0).
- `first_episode_number` (int): First episode index for the episodic logger.

#### Optional
- `publish_forces` (bool): One switch for both forces. When true, the node publishes `[lift, drag]` in mN, in that order, as one 2-element array on its data topic. Lift and drag cannot be published separately.
- `log_forces` (bool): One switch for both forces. When true, the node logs lift and drag to the episodic logger as `<name>/forces_mn_0` (lift) and `<name>/forces_mn_1` (drag). Independent of `publish_forces`, but turning both off is refused at startup.
- `tare_at_startup` (bool): Whether the node tares when it starts. Turn it off for a run that starts with the flow already running, since a tare then zeroes the flow's own drag.
- `filter_configs` (list[dict]): Filter chain applied to each good reading. Invalid filter names and parameters fail when the config is loaded. Do not flip a sign here: the node's own `_LN_`/`_DN_` settings set the signs.
- `max_hold_s` (float): How long the node may go without a good reading, outside a tare, before the run ends.
- `channel` (int), `bitrate` (str; one of 125K, 250K, 500K, 1M), `node` (int): Where the load cell is on the bus.
- `startup_timeout_s`, `stale_after_s`, `reply_timeout_s`, `tare_settle_s`: The driver's times, in seconds.
- `sim_topic` (str), `sim_rate_hz` (float), `sim_noise_mn` (two floats): In simulation only: the channel topic the load cell reads, how often it reads it, and the standard deviation of the noise added to lift and drag, in mN. The setup at rest measured about `[0.7, 1.2]`.

```{note}
Key names must match the fields of `LoadCellConfig` or the launcher-level
keys listed above. Keys the environment injects when it spawns the node are
accepted through the environment's `injected_keys` record.
`parse_load_cell_config` drops anything else and logs a warning naming the
known fields; a typo therefore leaves the default in force.
```

### Experiment filtering

Experiments that load `src/experiments/shared/configs/load_cell.yaml` use
its moving-average preset. `window_size` counts valid incoming readings;
`sampling_hz` controls how often the latest filtered value is published.
The window duration therefore depends on the device's incoming reading
rate, or `sim_rate_hz` in simulation.

Averaging reduces noise and delays the response to a changed pose. A tare
clears the filter. Its history otherwise carries across episodes, so account
for it when choosing settling and measurement durations.

The `load_cell` section in `local.yaml` can replace the shared filter chain.
Explicit experiment component settings take precedence. For a foil-control
run, `'+load_cell.filter_configs=[]'` disables filtering for that component.
A nonempty list replaces the chain.

With `log_forces=true`, raw readings are recorded before filtering through
the node's episode logger as `<node name>/raw_forces_mn`. Standard storage
handlers receive these readings alongside filtered forces and timestamps.

### Example: HW configuration

See the [configuration source](../../../src/experiments/shared/configs/load_cell.yaml) for the current fields and settings.

## Simulation

In a simulated run (`FLOWGAMES_SIM=true`) the factory builds `SimLoadCell`. A thread reads the simulated water channel's `sim_topic` at `sim_rate_hz` and hands each `[lift, drag]`, plus any noise, to the node, as the CAN driver's read thread does. A tare does nothing: the simulated cell has no zero drift, and on the setup a tare happens with the flow off. Without a channel the load cell reads zeros.

The forces come from the channel's `foil_force` law, which turns the shape the simulated KSTX06plus pushes into lift and drag with NeuralFoil. NeuralFoil is an optional extra, about 600 MB, so install it first:

```bash
uv sync --extra dev --extra sim-foil
```

Configure the channel law and load cell to use the same force topic:

See the [configuration source](../../../src/experiments/foil_control/setup_v1/configs/config.yaml) for the current fields and settings.

| `sim_params` key | Meaning |
| --- | --- |
| `actuator_key` | Required: the name the simulated KSTX06plus pushes its shape under |
| `water_speed_m_s` | Required: the water speed, in m/s |
| `aero_model` | `neuralfoil`, or `constant` for fixed coefficients `cl` and `cd` |
| `lift_sign` | `-1` turns lift the other way, if the setup's load cell disagrees |
| `lift_gain`, `drag_gain` | Scale each force, to match the setup: NeuralFoil is 2D |
| `n_crit`, `model_size` | NeuralFoil's settings |
| `topic` | The topic the forces go under; the load cell's `sim_topic` |

The force signs and gains determine how joint angles map to measured lift. Before the simulated KSTX06plus first pushes, the law uses the neutral foil, so the load cell's startup never waits on the actuator. NeuralFoil only runs when the shape changes. Its confidence below 0.5 is logged at most once a second, since its answer is doubtful for some poses.

## Source

[`src/flowgames/loadcell/load_cell_launcher.py`](https://github.com/antonioterpin/flowgames/blob/main/src/flowgames/loadcell/load_cell_launcher.py)
