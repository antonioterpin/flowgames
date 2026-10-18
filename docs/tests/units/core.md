# Core tests

Top-level files in `tests/units/` cover the shared `flowgames` library
modules that belong to no single subsystem -- the modules that sit
directly in `src/flowgames/`.

| File | What it tests |
|---|---|
| `test_diagnostics_cli.py` | Registered checkout shortcuts: argument forwarding, exit-code propagation, import-path cleanup, and installation guidance when checkout files are missing |
| `test_rates.py` | `flowgames.rates`: `status_hz_for` capping a fast command loop's lifecycle poll, `pull_hz_for` clearing the topic rate so the freshness protocol cannot cap the measured rate, and that a torque node's `measure_hz` is the device's own configured rate, untouched by a publish-rate override |
| `test_utils.py` | `flowgames.utils`: bounded `advance_periodic_deadline` recovery and `align_to_period_grid` (past/future starts, zero/negative periods, O(1) exact behavior over huge gaps), the `flag_to_bool`/`to_scalar` transport unwrappers and their single-element rule, the per-instance `synchronized` lock (lazy creation, reentrancy, serialization), the `timeout` decorator on both strategies (static/dynamic/absent budgets, trace-function restoration, custom exception type), `sleep_with_progress` tick decomposition, `load_network_config`'s documented failures, `figure_to_numpy`, and `main_process_timestamp`'s ancestor walk |
| `test_settings.py` | `flowgames.settings` environment overrides -- `RUN_ON_HARDWARE` polarity against `FLOWGAMES_SIM`, `DEBUG`, `CHANNEL_RPC`, `WANDB_PROJECT` (reimported with a patched environment; `dotenv` no-oped so an ambient `.env` cannot leak in) |
| `test_logging.py` | The FlowGames observability contract with goggles: logger scopes, `config_wandb` grouping, `<node>/<topic>` key layout, the `time` custom-step axis, episodic gating/rotation, and the one console handler `attach_console()` builds (shared dedup name, `FLOWGAMES_DEBUG`-driven level, default and widened scopes) |
| `test_usb.py` | The shared USB-serial discovery helper: VID/PID and description filtering, per-device grouping by serial number and both fallbacks (location prefix, then the device node when neither identifier is reported), data-interface selection |
| `test_can.py` | The shared Kvaser CAN plumbing (`flowgames.can`): every `CanBitrate` member is a string that round-trips through YAML, `to_canlib_bitrate` maps each rate to its canlib constant and raises without the Kvaser driver, the error-frame and 29-bit frame flags equal canlib's values; Kvaser channel discovery listing physical channels before virtual ones, and the no-channel diagnosis (socketcan conflict, unbound adapter, canlib/linuxcan skew, no Kvaser hardware, missing canlib) logged once per process; the bus lock (`CanBusLock`): runs share a channel, an operator tool is refused during a run and a run while a tool is open, two tools refuse each other, each with a message saying who holds the lock, channels lock separately, taking a held lock again changes nothing, a refusal is immediate and leaves nothing held, the lock is free after its `with` block and after its process is killed, one file per channel in `FLOWGAMES_CAN_LOCK_DIR` (the temp directory by default); every lock test passes its own directory, and the CAN test folders' conftests give each test a private one, so no test touches a real run's lock; the `_PARAM_` dump reassembler shared by the joints and the load cell (`ParameterDumpAssembler`): a joint's dump reassembled from its 8-byte frames with nothing returned before `_P_END`, a dump that lost frames parsed without raising and with keys missing, frames before `_P_BEG_` ignored, a new `_P_BEG_` restarting the reassembly, and the load cell's protocol handing out the shared class and markers under its old names |
| `test_pids.py` | The central PID-file registry (`flowgames.pids`): records carry the kernel starttime so a recycled pid is never signalled (a zombie counts as dead), register/unregister round-trip and idempotence, `track_current_process`'s atexit cleanup, reaping a live child (SIGTERM), a SIGTERM-ignoring child (SIGKILL escalation), and a whole detached process group, corrupt records skipped not fatal, and the `list`/`clean`/`kill --yes` CLI |
| `test_component_base.py` | `Component.register_callbacks()`: delegation of publisher calls to the component and name-collision errors |
| `test_component_node.py` | `ComponentNode.on_cmd` lifecycle dispatch (`stop`, `stop_episode`, `start_episode`), `episode_start_time` validation, unknown-command rejection, and `terminated()` joining its publish futures before it returns |
| `test_transport_backpressure.py` | real Portal fan-out isolation when one subscriber stalls beyond the in-flight limit, latest-value coalescing and Goggles health metrics, bounded shutdown, and one shared lifecycle-delivery deadline |
| `test_pick_detected_device.py` | `flowgames.utils.pick_detected_device`: default and indexed selection, plus the errors naming the device when detection came back empty or the index is out of range |

## Coverage notes

- Only modules directly under `src/flowgames/` belong here. Anything
  that mirrors a subpackage lives in that subpackage's folder, and
  checks on the repository itself (rather than on a module) live in
  [repository guards](../repo.md).
