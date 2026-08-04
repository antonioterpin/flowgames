# Core tests

Top-level files in `tests/units/` cover the shared `flowgames` library
modules that belong to no single subsystem — the modules that sit
directly in `src/flowgames/`.

| File | What it tests |
|---|---|
| `test_utils.py` | `flowgames.utils.align_to_period_grid`: grid alignment for past/future starts, zero/negative periods, and O(1) exact behavior over huge gaps |
| `test_settings.py` | `flowgames.settings` environment overrides (reimported with a patched environment; `dotenv` no-oped so an ambient `.env` cannot leak in) |
| `test_logging.py` | The FlowGames observability contract with goggles: logger scopes, `config_wandb` grouping, `<node>/<topic>` key layout, the `time` custom-step axis, episodic gating/rotation, and the one console handler `attach_console()` builds (shared dedup name, `FLOWGAMES_DEBUG`-driven level, default and widened scopes) |
| `test_usb.py` | The shared USB-serial discovery helper: VID/PID and description filtering, per-device grouping by serial number (with location fallback), data-interface selection |
| `test_component_base.py` | `Component.register_callbacks()`: delegation of publisher calls to the component and name-collision errors |
| `test_component_node.py` | `ComponentNode.on_cmd` lifecycle dispatch (`stop`, `stop_episode`, `start_episode`), `episode_start_time` validation, unknown-command rejection, and `terminated()` joining its publish futures before it returns |
| `test_pick_detected_device.py` | `flowgames.utils.pick_detected_device`: default and indexed selection, plus the errors naming the device when detection came back empty or the index is out of range |

## Coverage notes

- Only modules directly under `src/flowgames/` belong here. Anything
  that mirrors a subpackage lives in that subpackage's folder, and
  checks on the repository itself (rather than on a module) live in
  [repository guards](../repo.md).
