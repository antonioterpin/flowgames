# Core tests

Top-level files in `tests/units/` cover the shared `flowgames` library
modules that belong to no single subsystem — the modules that sit
directly in `src/flowgames/`.

| File | What it tests |
|---|---|
| `test_utils.py` | `flowgames.utils.align_to_period_grid`: grid alignment for past/future starts, zero/negative periods, and O(1) exact behavior over huge gaps |
| `test_settings.py` | `flowgames.settings` environment overrides (reimported with a patched environment; `dotenv` no-oped so an ambient `.env` cannot leak in) |
| `test_logging.py` | The FlowGames observability contract with goggles: logger scopes, `config_wandb` grouping, `<node>/<topic>` key layout, the `time` custom-step axis, episodic gating/rotation, and the one console handler `attach_console()` builds (shared dedup name, `FLOWGAMES_DEBUG`-driven level, default and widened scopes) |
| `test_console_handler_guard.py` | The pre-commit scanner `scripts/check_console_handler.py`: no console handler is built outside `flowgames.logging`, direct constructions are flagged with their line, monkeypatched test doubles are not |
| `test_comment_hygiene_guard.py` | The pre-commit scanner `scripts/check_comment_hygiene.py`: misaligned continuation comments and over-wide comments are flagged in both Python and markdown fences, while tool directives, unbreakable URLs, standalone comments and over-long *code* lines are not |
| `test_usb.py` | The shared USB-serial discovery helper: VID/PID and description filtering, per-device grouping by serial number (with location fallback), data-interface selection |
| `test_component_base.py` | `Component.register_callbacks()`: delegation of publisher calls to the component and name-collision errors |

## Coverage notes

- Only modules directly under `src/flowgames/` belong here. Anything
  that mirrors a subpackage lives in that subpackage's folder, and
  checks on the repository itself (rather than on a module) live in
  [repository guards](../repo.md).
