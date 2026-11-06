# Environment subsystem tests

| File / Folder | What it tests |
|---|---|
| `test_observation_ages.py` | Per-topic opt-in ages, absent samples, age reset on new samples, and matching timestamps across state snapshots. |
| `test_agent_pacing.py` | Per-agent observation/action intervals, computation overruns, zero limits, cached complete deliveries and rewards, per-topic ages, timestamp snapshot consistency, config propagation, and interruption by episode transitions/shutdown. |
| `test_observation_logging.py` | Large vectors and image observations emit bounded summary metrics, short motor/action vectors preserve per-channel values, reduction budgets hold, and original observations remain unchanged. |
| `test_state.py` | `FlowGamesEnvironmentState` immutability and structural sharing |
| `test_state_methods.py` | The same state's mutators and inspectors: `crashed_processes` exit-code mapping, `kill_process` pruning every dict, component-status and per-agent updates, the `extra` helpers, and untracked `add_process(track_status=False)` |
| `test_types.py` | JAX PyTree compatibility of `FlowGamesAction`/`FlowGamesFeedback`, `FlowGamesInfo` state semantics, `FlowGamesCmd` roundtrips |
| `test_utils_config_validation.py` | `flowgames.environment.utils.config_validation` argument checks: rejection of missing/ill-typed config keys, invalid agents/network/process configs, launcher and reward-fn wiring errors |
| `test_config_validation_wiring.py` | The same validator's wiring blocks: `command_topics`, `reset_spec`, `filters_config`, optional-key typing, and the config-as-path branch |
| `test_env_utils_helpers.py` | The helpers beside that validator: `convert_reset_spec_dicts_to_cmd` normalizing dict steps while preserving step grouping, `prepare_video` conditioning every accepted frame layout to the buffer's shape (including the 2D-into-2D grayscale case) and rejecting the rest, and `compile_environment_filters` on empty input |
| `test_readiness_timeouts.py` | Deterministic startup, command-ready, and reset data-collection deadlines; fatal state/diagnostics, callback cleanup, and callback-thread error propagation |
| `test_latest_measures_thread_safety.py` | Concurrent `on_topic` writes never produce torn arrays |
| `test_sim_channel_autolauncher.py` | Automatic simulated water channel wiring: command/info topic autowiring and network updates from the channel config |
| `test_network_ports.py` | Automatic node and agent RPC endpoints, fixed-port offsets, shared child wiring, input immutability, invalid ports and local endpoint collisions. |
| `test_assemble.py` | `flowgames.environment.assemble`, the spec-to-environment wiring the viewer demos and the dashboard share: `build_network` declaring every node and wiring commands, optional actions, and only the observed data topics; `build_env_config`/`build_agents_config`/`build_process_configs` defaults, copies, and component-before-agent order; `collect_ports` labeling, `occupied_ports` against a real listener, `preflight_ports` naming the port and the fix; age flags and interval settings surviving assembly; and the teardown reap surviving a refusing handle, a missing pid, and every psutil race in `_sigkill_tree` |
| `test_spawn_config_injection.py` | `_spawn_config` records every key it injects under `INJECTED_KEYS_KEY` (merging upstream records), and an env-built actuator config passes `get_actuator_config_from_dict` without an unknown-key warning |
| `test_wandb_handler.py` | The environment owns exactly one W&B handler on the `flowgames` scope: the project comes from `flowgames.settings.WANDB_PROJECT` (the `FLOWGAMES_WANDB_PROJECT` override), `wandb_extras` reach its run config, and its name is both set at construction (so serialization preserves it) and written in one place (so shutdown detaches it) |
| `test_console_attach.py` | `_init_loggers` attaches the shared console handler (`attach_console`) whether or not W&B is enabled, so console output never depends on the W&B flag |
| `test_clock.py` | The environment clock: `ClockConfig` field validation and derived periods, and `run_clock` -- the published time sequence, per-episode restarts, single episode-end request at the tick budget, rejected publishes not advancing the count, wall pacing at the configured rate, the simulated-equals-wall-time invariant, and prompt stop |
| `test_phase_clock.py` | Optional per-agent phase-clock behavior: disabled versus enabled observations, phase generation from episode-relative elapsed time, episode resets, frequency validation, and wrapper observation-shape integration |
| `test_done_flag_wait.py` | `_wait_for_done_flag_delivery` waits on its condition instead of polling: the timeout handed to `Condition.wait` is asserted, never overshoots the deadline, and an agent-less environment returns at once |
| `test_episode_readiness.py` | Agent readiness, ordered reset insertion, command validation, submission deadlines, and cancellation before teardown. |
| `test_data_collection.py` | Fixed-duration topic collection, copied samples, arbitrary aggregations, empty input, reset metrics, cancellation and callback cleanup. |
| `test_episode_gc.py` | Default and opt-out GC policies through real setup, repeated resets and final shutdown; collection precedes episode start signals, unreachable cycles are reclaimed at episode boundaries, interrupted shutdown restores GC, externally frozen objects stay frozen, shutdown restores GC even against a late or in-flight reset, and each reset logs RSS/USS for the environment and components. |
| [Finite State Machine](environment-fsm.md) | Initialization, actions, observations, per-agent async modes, full cycles, thread safety |
| `wrappers/test_gym_wrappers.py` | `FlowGamesGymEnv` and `FlowGamesGymnasiumEnv` API contracts with monkeypatched RPC, parametrized over both: action/observation spaces and encoders, `make_env` endpoint resolution and observation transforms (completed steps, previous accepted actions and reset state; partial/rejected/terminal deliveries do not advance derived inputs), reset/step shapes, action encoding and rejection, idempotent shutdown after terminal feedback, done propagation, close forwarding, plus the Gym 4-tuple and Gymnasium `terminated`/`truncated` 5-tuple returns, configured scalar observation ages; and the polling loop's completeness contract: partial async deliveries (`ready` without `complete`) are polled through on reset and step, and partial-only delivery ends in a diagnosable timeout error |
| `wrappers/test_wrappers_input_checks.py` | `input_checks_env` rejects every malformed wrapper input -- agent/RPC identity, action descriptions (including the moe and discrete field requirements), observation shapes, the four timeouts -- and accepts well-formed ones for every action type |

## Coverage notes

- The agent **configuration types** the environment consumes live in
  `flowgames.agents` and are covered by [agent tests](agents.md).
