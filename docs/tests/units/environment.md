# Environment subsystem tests

| File / Folder | What it tests |
|---|---|
| `test_state.py` | `FlowGamesEnvironmentState` immutability and structural sharing |
| `test_types.py` | JAX PyTree compatibility of `FlowGamesAction`/`FlowGamesFeedback`, `FlowGamesInfo` state semantics, `FlowGamesCmd` roundtrips |
| `test_utils_config_validation.py` | `flowgames.environment.utils.config_validation` argument checks: rejection of missing/ill-typed config keys, invalid agents/network/process configs, launcher and reward-fn wiring errors |
| `test_config_validation_wiring.py` | The same validator's wiring blocks: `command_topics`, `reset_spec`, `filters_config`, optional-key typing, and the config-as-path branch |
| `test_latest_measures_thread_safety.py` | Concurrent `on_topic` writes never produce torn arrays |
| `test_sim_channel_autolauncher.py` | Automatic simulated water channel wiring: command/info topic autowiring and network updates from the channel config |
| `test_wandb_handler.py` | The environment owns exactly one W&B handler on the `flowgames` scope: the project comes from `flowgames.settings.WANDB_PROJECT` (the `FLOWGAMES_WANDB_PROJECT` override), `wandb_extras` reach its run config, and its name is both set at construction (so goggles round-trips it) and written in one place (so shutdown detaches it) |
| `test_console_attach.py` | `_init_loggers` attaches the shared console handler (`attach_console`) whether or not W&B is enabled, so console output never depends on the W&B flag |
| [Finite State Machine](environment-fsm.md) | Initialization, actions, observations, per-agent async modes, full cycles, thread safety |
| `wrappers/test_gym_wrapper.py` | `FlowGamesGymEnv` (Gym) wrapper API contract with monkeypatched RPC: action space, reset/step shapes, done propagation, close forwarding |

## Coverage notes

- The **Gymnasium** wrapper
  (`src/flowgames/environment/wrappers/gymnasium_env/`) currently has no
  unit tests; only the Gym wrapper is covered.
- The agent **configuration types** the environment consumes live in
  `flowgames.agents` and are covered by [agent tests](agents.md).
