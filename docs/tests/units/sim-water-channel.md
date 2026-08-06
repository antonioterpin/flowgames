# Simulated water channel tests

`tests/units/sim_water_channel/` covers the simulated water channel: the
`UpdateStateFn` laws that stand in for the physics, plus the plumbing that
carries their outputs to the rest of the stack (RPC coupling and the
multi-process TinyROS pipeline).

## Laws (pure functions, fast)

| File | What it tests |
|---|---|
| `test_resonant_law.py` | `resonant_drag_law`'s known optimum: the matched-filter torque peaks for a sinusoid at `resonant_freq_hz`, scores ~0 off-resonance and for a constant command, and is maximal at maximum amplitude. |
| `test_factored_law.py` | `factored_drag_law`'s torque factoring into amplitude gain x frequency sign: the published torque (after the sensor's `ScaleFilter` of -1) is maximal at (full amplitude, `f_low`) and minimal at (full amplitude, `f_high`), asserted against independently-derived values. |
| `test_wake_coupled_law.py` | `wake_coupled_drag_law`'s closed-form equilibria: solo optima at (full speed, band edge), the geometric team sum, the upstream advantage (`+sigma` in 1v1), block and interleaved team-vs-team values, propeller band shift and quadratic inflow drag, the wall-to-simulated `time_scale` conversion, and the fail-fast validation (flow order, shielding range, identity-free payloads). |
| `test_wake_mode.py` | `wake_mode_law`'s stochastic wake model, anchored to the closed forms of the reference model (see below). |
| `test_law_registry.py` | The `LAWS` registry and `get_law`, the name-keyed entry point a YAML/subprocess run selects a law through: every documented name resolves to its function, and an unknown one raises listing the alternatives. |

## Plumbing

| File | What it tests |
|---|---|
| `test_input_checks.py` | `input_checks` rejects every malformed launcher/node input: argument types, required and optional config keys, field values (non-empty strings, episode number, publish rates), and the network-topology checks — node membership, publisher/subscriber presence, cmd/info and actuator/sensor topics, and `sensor_publish_hz` agreeing with the published sensor topics. |
| `test_rpc.py` | Round-trip of the channel RPC state server/client over a real portal socket (push actuator commands, pull sensor values). |
| `test_episode_reset.py` | Verifies simulated water-channel state is reset between episodes. |
| `test_channel_publisher.py` | `ChannelPublisher` without a TinyROS network: one generated callback per actuator topic, received values reaching the simulator and the episodic log, unready sensors withholding their publish, unregistered topics rejected, and the per-instance loggers resolved from the central pair with a component-logger fallback. |
| `test_coupling.py` | Sim actuator/torque-sensor backends couple to the channel only via `settings.CHANNEL_RPC`, and stay self-contained when it is unset. |
| `test_wake_coupled_pipeline.py` | The setup_v1 sim chain end to end: `ActuatorSimMyActuator` -> `ChannelStateServer(wake_coupled_drag_law)` -> `TorqueSensorSim` over the RPC coupling, with per-team subset pushes recovering the closed-form upstream advantage and `reset_episode` re-warming the law. |
| `test_scheduler.py` | Physics and sensor clocks are independent under incommensurate 30/7 Hz publication rates, and missed physics ticks are dropped without catch-up bursts. |
| `test_full_pipeline.py` | End-to-end multi-process pipeline: gating on actuator readiness, per-topic publish rates, payload routing, stop-signal termination. |
| `test_resonant_pipeline.py` | The resonant law driven through the real `launch_sim_water_channel` + TinyROS path, pinning the law's time base (one clock advance per channel tick); marked `run_explicitly`. |

## `test_wake_mode.py` — coverage

The law integrates the minimal wake model of Terpin & D'Andrea 2026
(Example 2.1): a complex shedding-mode amplitude `a` with
`da = (-lambda - beta*<u^2> + j*omega_s) a dt + u_env dt + sigma_w dW`,
normalized drag `|a|^2`, and two noisy observation channels (`drag`, `flow`).
Every test is anchored to a closed form of that model, so the tests fail if
the discretization, the noise scaling or the forcing convention drifts.

Like the other step-clocked laws, the wake law derives its time base from
`update_hz`. The launcher uses that same value for its independent physics
clock and advances exactly once per physics tick (see `test_scheduler.py` and
`test_resonant_pipeline.py` for the scheduler and pipeline guarantees).

| Test | Contract |
|---|---|
| `test_resonant_tone_reaches_closed_form_amplitude` | Noise-free resonant tone: `\|a\|` converges to `A/lambda_A` and the time-averaged drag to `A^2/lambda_A^2`, with `lambda_A = lambda + beta*A^2/2`. |
| `test_zero_input_stationary_drag_matches_theory` | Zero input: the long-run average drag equals `sigma_w^2/(2*lambda)` and the mean amplitude is ~0 (stationary law of the OU mode). |
| `test_forcing_and_transition_match_exact_discretization` | One and two steps from a deterministic start reproduce `Gamma*(2u)` and `phi*a + Gamma*(2u)` exactly (exact zero-order-hold step, analytic-signal factor 2). |
| `test_process_noise_per_component_std` | The per-step increment's per-component std equals `sigma_w*sqrt((1-exp(-2*lambda_A*h))/(4*lambda_A))` — the circular-noise factor 4, the model's easiest scaling to get wrong. |
| `test_stationary_init_per_component_std` | The initial draw is stationary: per-component std `sigma_w/sqrt(4*lambda)`. |
| `test_drag_statistics_are_phase_blind` | With zero input, drag statistics are invariant to `omega_s` (distributional, not pathwise, in the lab frame). |
| `test_u_max_scales_the_physical_input` | `u_max` scales the normalized command: halving the command while doubling `u_max` replays the same run bit for bit. |
| `test_out_of_range_command_stays_well_defined` | Commands outside `[-1, 1]` (the actuator layer's job to clamp) still produce finite outputs, never NaNs. |
| `test_deceptive_transient_dips_then_recovers` | The paper's signature (Prop. 2.2): switching a resonant tone on from stationarity makes the ensemble-mean drag change dip **below** zero before rising above it, with a single crossing near `T*`. |
| `test_law_is_deterministic_and_state_round_trips` | Same seed + same inputs give identical outputs, and the law state survives `copy.deepcopy` (the channel copies it every call). |
| `test_contract_tolerates_missing_actuator_values` | `None`/absent actuator values are tolerated (treated as `u = 0`), and the returned sensor dict has exactly the channel's topics from step 0 on. |
| `test_sensor_topics_are_configurable` | The published names follow `drag_key`/`flow_key`. |
| `test_sensors_survive_the_channel_rpc` | Both channels cross the RPC boundary as a plain float and a `float64` `(2,)` array — the mode is complex internally, nothing complex reaches the wire. |
| `test_invalid_parameters_raise` | Nonsense parameters (`lambda <= 0`, `beta < 0`, `u_max <= 0`, ...) raise `ValueError` instead of silently producing garbage. |

Full documentation of the model itself is tracked in issue #56.
