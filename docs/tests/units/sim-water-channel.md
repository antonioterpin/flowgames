# Simulated water channel tests

`tests/units/sim_water_channel/` covers the simulated water channel: the
`UpdateStateFn` laws that stand in for the physics, plus the plumbing that
carries their outputs to the rest of the stack (RPC coupling and the
multi-process TinyROS pipeline).

## Laws (pure functions, fast)

| File | What it tests |
|---|---|
| `test_resonant_law.py` | `resonant_drag_law`'s known optimum: the matched-filter torque peaks for a sinusoid at `resonant_freq_hz`, scores ~0 off-resonance and for a constant command, and is maximal at maximum amplitude. |
| `test_factored_law.py` | `factored_drag_law`'s torque factoring into amplitude gain x frequency sign: the published torque (after the sensor's configured `ScaleFilter`) is maximal at (full amplitude, `f_low`) and minimal at (full amplitude, `f_high`), asserted against independently-derived values. |
| `test_wake_coupled_law.py` | `wake_coupled_drag_law`'s closed-form equilibria: solo optima at (full speed, band edge), the geometric team sum, the upstream advantage (`+sigma` in 1v1), block and interleaved team-vs-team values, propeller band shift and quadratic inflow drag, and the fail-fast validation (flow order, shielding range, identity-free payloads). |
| `test_foil_chain.py` | End-to-end, over `settings.CHANNEL_RPC`: the simulated KSTX06plus pushes the foil's shape to a channel server running `foil_force`, and the load cell node, built off hardware by its own factory, reads the forces through the simulated load cell. With fixed coefficients, the neutral foil's exact forces from startup, then the forces scaled by the chord as every joint bends 3 deg; with NeuralFoil (the `sim-foil` extra), +3 deg on every joint lifts and -3 deg pushes down through the whole chain |
| `test_foil_force.py` | `foil_force_law`, the simulated foil's shape to the load cell's `[lift, drag]` in mN: with fixed coefficients, force = coefficient x 1/2 rho U^2 x span x chord exactly, the area following each pose's chord and the force the speed squared, lift's sign and each channel's gain applied, under the topic set; the model given the pushed coordinates and the Reynolds number of the pose's chord; the neutral foil before the twin's first push; no new computation while the foil is still; a missing or bad setting, or a missing NeuralFoil, logged once with no forces, a failing model keeping the last forces, low confidence logged at most once a second, none of them raising; `shape_forces`, one shape's forces outside the channel for an offline search: the law's very numbers, sign and gains included, with the model's confidence, raising rather than logging on a bad setting, a payload that is not a shape or a non-finite coefficient; and, with the `sim-foil` extra, NeuralFoil on the foil's own shapes: positive joint angles lift, negative ones push down |
| `test_law_registry.py` | The `LAWS` registry and `get_law`, the name-keyed entry point a YAML/subprocess run selects a law through: every documented name resolves to its function, and an unknown one raises listing the alternatives. |

## Plumbing

| File | What it tests |
|---|---|
| `test_input_checks.py` | `input_checks` rejects every malformed launcher/node input: argument types, required and optional config keys, field values (non-empty strings, episode number, publish rates), and the network-topology checks -- node membership, publisher/subscriber presence, cmd/info and actuator/sensor topics, and `sensor_publish_hz` agreeing with the published sensor topics. |
| `test_rpc.py` | Round-trip of the channel RPC state server/client over a real portal socket (push actuator commands, pull sensor values). |
| `test_episode_reset.py` | Verifies simulated water-channel state is reset between episodes. |
| `test_channel_publisher.py` | `ChannelPublisher` without a TinyROS network: one generated callback per actuator topic, received values reaching the simulator and the episodic log, unready sensors withholding their publish, unregistered topics rejected, and the per-instance loggers resolved from the central pair with a component-logger fallback. |
| `test_coupling.py` | Sim actuator/torque-sensor backends couple to the channel only via `settings.CHANNEL_RPC`, and stay self-contained when it is unset. |
| `test_wake_coupled_pipeline.py` | The setup_v1 sim chain end to end: `ActuatorSimMyActuator` -> `ChannelStateServer(wake_coupled_drag_law)` -> `TorqueSensorSim` over the RPC coupling, with per-team subset pushes recovering the closed-form upstream advantage and `reset_episode` re-warming the law. |
| `test_scheduler.py` | Physics and sensor clocks are independent under incommensurate publication rates, and missed physics ticks are dropped without catch-up bursts. |
| `test_full_pipeline.py` | End-to-end multi-process pipeline: gating on actuator readiness, per-topic publish rates, payload routing, stop-signal termination. |
| `test_resonant_pipeline.py` | The resonant law driven through the real `launch_sim_water_channel` + TinyROS path, pinning the law's time base (one clock advance per channel tick); marked `run_explicitly`. |

## Quieting

| File | What it tests |
|---|---|
| `test_quieting.py` | A seeded channel advances exactly one held-command interval, resets deterministically, rejects stale or invalid actions, and exports continuous material trajectories; discarded solvers release their compiled state, and live solvers reuse step compilation. |

| `test_channel_tracking.py` | Modal decay and displacement integration, pressure-driven equilibrium, no-slip boundaries, force-profile normalization, actuator lag, seeded target switching, and command/particle alignment. |
