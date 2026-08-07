# Core tests

Top-level files in `tests/units/` cover the shared `flowgames` library
modules that belong to no single subsystem — the modules that sit
directly in `src/flowgames/`.

| File | What it tests |
|---|---|
| `test_rates.py` | `flowgames.rates`, the derived-rate rules shared by the demos and the dashboard: `sim_measure_hz_for` oversampling the publish rate and flooring a slow one (and the two branches meeting at the crossover), that a hardware torque config takes the amp's own datarate instead of deriving one, `status_hz_for` capping a fast command loop's lifecycle poll, and `pull_hz_for` clearing the topic rate so the freshness protocol cannot cap the measured rate |
| `test_utils.py` | `flowgames.utils`: bounded `advance_periodic_deadline` recovery and `align_to_period_grid` (past/future starts, zero/negative periods, O(1) exact behavior over huge gaps), the `flag_to_bool`/`to_scalar` transport unwrappers and their single-element rule, the per-instance `synchronized` lock (lazy creation, reentrancy, serialization), the `timeout` decorator on both strategies (static/dynamic/absent budgets, trace-function restoration, custom exception type), `sleep_with_progress` tick decomposition, `load_network_config`'s six documented failures, `figure_to_numpy`, and `main_process_timestamp`'s ancestor walk |
| `test_settings.py` | `flowgames.settings` environment overrides — `RUN_ON_HARDWARE` polarity against `FLOWGAMES_SIM`, `DEBUG`, `CHANNEL_RPC`, `WANDB_PROJECT` (reimported with a patched environment; `dotenv` no-oped so an ambient `.env` cannot leak in) |
| `test_logging.py` | The FlowGames observability contract with goggles: logger scopes, `config_wandb` grouping, `<node>/<topic>` key layout, the `time` custom-step axis, episodic gating/rotation, and the one console handler `attach_console()` builds (shared dedup name, `FLOWGAMES_DEBUG`-driven level, default and widened scopes) |
| `test_usb.py` | The shared USB-serial discovery helper: VID/PID and description filtering, per-device grouping by serial number and both fallbacks (location prefix, then the device node when neither identifier is reported), data-interface selection |
| `test_component_base.py` | `Component.register_callbacks()`: delegation of publisher calls to the component and name-collision errors |
| `test_component_node.py` | `ComponentNode.on_cmd` lifecycle dispatch (`stop`, `stop_episode`, `start_episode`), `episode_start_time` validation, unknown-command rejection, and `terminated()` joining its publish futures before it returns |
| `test_transport_backpressure.py` | real Portal fan-out isolation when one subscriber stalls beyond the old in-flight limit, latest-value coalescing and Goggles health metrics, bounded shutdown, and one shared lifecycle-delivery deadline |
| `test_pick_detected_device.py` | `flowgames.utils.pick_detected_device`: default and indexed selection, plus the errors naming the device when detection came back empty or the index is out of range |

## Coverage notes

- Only modules directly under `src/flowgames/` belong here. Anything
  that mirrors a subpackage lives in that subpackage's folder, and
  checks on the repository itself (rather than on a module) live in
  [repository guards](../repo.md).
