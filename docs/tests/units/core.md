# Core tests

Top-level files in `tests/units/` cover the shared `flowgames` library
modules and cross-cutting guards that belong to no single subsystem.

| File | What it tests |
|---|---|
| `test_utils.py` | `flowgames.utils.align_to_period_grid`: grid alignment for past/future starts, zero/negative periods, and O(1) exact behavior over huge gaps |
| `test_settings.py` | `flowgames.settings` environment overrides (reimported with a patched environment; `dotenv` no-oped so an ambient `.env` cannot leak in) |
| `test_logging.py` | The FlowGames observability contract with goggles: logger scopes, `config_wandb` grouping, `<node>/<topic>` key layout, the `time` custom-step axis, episodic gating/rotation, and the one console handler `attach_console()` builds (shared dedup name, `FLOWGAMES_DEBUG`-driven level, default and widened scopes) |
| `test_console_handler_guard.py` | The pre-commit scanner `scripts/check_console_handler.py`: no console handler is built outside `flowgames.logging`, direct constructions are flagged with their line, monkeypatched test doubles are not |
| `test_usb.py` | The shared USB-serial discovery helper: VID/PID and description filtering, per-device grouping by serial number (with location fallback), data-interface selection |
| `test_component_base.py` | `Component.register_callbacks()`: delegation of publisher calls to the component and name-collision errors |
| `test_replay_agent.py` | The replay agent trajectory loader: fixed-rate `.npz`/`.csv` sources and per-event CSV temporization |
| `test_replay_launcher.py` | `launch_replay_agent`'s episode loop against a scripted fake RPC client: polling gaps, episode boundaries, and trajectory-clock re-anchoring only after `episode_done` |
| `test_docs_extras.py` | Every `--extra <name>` token in the docs names an extra actually declared in `pyproject.toml` (fails in CI instead of at provisioning time) |
