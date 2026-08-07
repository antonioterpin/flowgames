# Experiments unit tests

`tests/units/experiments/` covers the experiment-orchestration code in
`src/experiments/` (not the hardware it drives).

| File | Covers |
|------|--------|
| `test_data_collection.py` | `collect_torque_reference` (the reset-time torque baseline): sliding-window eviction, the stability timer, and the ready transition, driven through the real state with a mocked clock. |
| `test_open_loop_evaluator_return.py` | The subprocess evaluator returns when the trial process exits, not at pipe EOF: trials that leave behind a pipe-holding child (mimicking the detached goggles host mid-W&B-sync) still hand back their marker scores promptly, single and back-to-back. Trial ports are drawn from below the kernel's ephemeral range, distinct within a trial and skipping ports something else holds, so outbound-connection churn cannot steal them in the allocation-to-bind window. |
| `test_open_loop_sim_end_to_end.py` | Each grid trial drives the real `ActuatorSim` -> `ChannelStateServer(resonant_drag_law)` -> `TorqueSensorSim` chain over `settings.CHANNEL_RPC`; the GridSolver still selects the resonant frequency through the real coupling. |
| `test_open_loop_clock_wiring.py` | Setup-v1 clock wiring: `build_base_configs` emits the clock block and stamps `clock_topic` into every sine agent, `_build_agents_config` requires the topic in every team's obs spec, and `_resolve_clock` merges per-trial rate/scale overrides while rejecting topic overrides. |
| `test_open_loop_report.py` | The end-of-run console summary (`common/report.py`): the winner line with its parameters, direction-aware ranking, constant parameters dropped and the shared dotted prefix stripped, the row cap pointing at `trials.jsonl`, per-outer-point best responses with the outer winner marked in bilevel runs, and failure counts by status. |
| `test_open_loop_topic_hz.py` | The open-loop `topic_hz` session override: it moves every publisher, the clock tick, and the viewer's pull rate together; a device's `measure_hz` and an agent's `command_hz` survive it; a config named by path is loaded so the override reaches the same components on either backend; `None` keeps every configured rate; a non-positive rate fails fast. |
| `test_open_loop_sim_channel.py` | The setups' shared sim water-channel coupling (`common/sim_channel.py`): `maybe_start_channel`'s gating and env-var handshake, the `geometry` fold-in (and that the clock block contributes nothing), the sim-clean vs hardware torque config, setup_v1's sim wiring (0 torque reference, `reset_simulation` first, no calibration wait), and each v1 preset's common `geometry` block covering exactly its motors without config.yaml key collisions. |
| `test_open_loop_viewer.py` | `viewer=true` on an open-loop trial: both setups' panels only name topics their environment holds (a measurement it subscribes to, or an action it caches), setup_v1's motor panels follow the actuator's motor order, and the trial registers the viewer as an agent that is async on obs and actions even when the setup is synchronized -- and registers nothing when the flag is off. |
| `test_open_loop_solvers.py` | Every registered solver finds a known optimum: GridSolver single-team on the resonant benchmark's (freq, amp) grid (objective = `resonant_drag_law` directly, no per-trial subprocess) and with two competing teams, OptunaSolver on the resonant benchmark, and GridXOptunaSolver / NestedOptunaSolver on synthetic bilevel objectives. |
| `test_resonance_reward.py` | `make_resonance_reward` peaks exactly at the resonant frequency, scores ~0 off-resonance, is linear in amplitude, and reads each team's own speed topic. |
| `test_sine_agent.py` | `launch_sine_agent` against a scripted agent server: clock-gated mode steps only on complete deliveries with a fresh tick and samples at the published simulated time, constant teams publish `bias + amp` per tick, run_done exits cleanly, the wall-clock mode still acts on every ready poll, and parameter validation raises before any RPC traffic. |
| `test_sine_spec.py` | `SineSpec` / `parse_sine`: the shared open-loop sine fields (amp, bias, freq_hz) and the `\|amp\| + \|bias\| <= 1` normalization rule shared by setup_v0 and setup_v1. |
| `test_solver_debug_presets.py` | Both setups ship a `solver/grid_debug.yaml` that runs against their own default `teams` preset with no extra overrides, dispatches to the grid solver, and enumerates a handful of trials drawn from the dense `grid.yaml`. |
| `test_team_config_presets.py` | Every shipped `teams/*.yaml` preset resolves through `teams_from_config` and stays within the sine norm, so a bad preset fails here instead of crashing every trial subprocess at run time. |
| `test_viewer_demo_rate_stress.py` | Integration (opt-in): spawns the real sim demo in both configurations -- plain 20 Hz and `--topic-hz 100 --ground-truth-flow` -- and asserts every rate badge reaches 95% of its demand, the guard for pacing drift starving the vision publishers. |
| `test_viewer_demo_v1_layout.py` | The setup-v1 demo's motor layout is config-driven: for any active cylinder count the MyActuator node, the sine agent's per-motor parameters, and the generated viewer panels all agree with `configs/motors.yaml`, and out-of-range counts are rejected. |
| `test_viewer_demo_topic_hz.py` | The viewer demo's `--topic-hz` rate-stress wiring, both setups: every publisher follows the requested rate, the configured flow estimator stays in place unless `--ground-truth-flow` swaps in the sim camera's zero-latency known flow, and the viewer pull rate gains the freshness headroom (1.6x) the protocol needs. In setup v1 the single pipeline rate (`configs/rates.yaml`, sim-tunable via `FLOWGAMES_SIM_HZ`) also paces the sine agent's command loop. |
| `test_viewer_demo_capture_and_timing.py` | The demos' `--log-full-s` capture flag (one CLI period arms the camera node's image AND flow full-payload streams in both setups; absent/zero leaves it off; v0's torque and Maxon nodes log so their `dt_pub` cadences exist at all) and the `--timing-test` self-check: the per-setup expected-period maps cover every publisher at the configured (or `--topic-hz`) rates, and the check fails a median off its period, a series missing from the log, and a publisher that stalled mid-run (clean median, too few samples), while skipping malformed and non-metric log lines. |
| `test_viewer_demo_cleanup.py` | Viewer-demo process-tree cleanup (shared env assembly). |
| `test_viewer_demo_ports.py` | Serial-port allocation across the viewer-demo setups: no two components book the same `/dev/tty*` path, and a component holding a hard-coded port also resolves its device by USB identity, so a replug cannot make two nodes race for it. |
| `test_wandb_ownership.py` | Neither shared driver (`run_flowgames_experiment`, `run_trial`) attaches a W&B handler of its own: each hands the environment its run identity and extras through `env_config`, so a run has exactly one handler and one W&B run. |

## Replay

`tests/units/experiments/replay/` mirrors `src/experiments/replay/`.

| File | Covers |
|------|--------|
| `test_loader.py` | `load_trajectory`: which source maps onto which motors (fixed-rate `.npz`/`.csv`, per-event CSV), motor selection and ordering, and every input the loader rejects. |
| `test_trajectory.py` | `ReplayTrajectory` temporization: fixed-rate indexing and hold-past-end, per-motor event advance, `duration` / `is_exhausted`, direct `from_dense` construction. |
| `test_launcher.py` | `launch_replay_agent`'s episode loop against a scripted fake RPC client: polling gaps, episode boundaries, and trajectory-clock re-anchoring only after `episode_done`. All three `on_exhausted` modes, including `loop`'s re-anchor at the moment of exhaustion. |

The solvers are pure orchestration (they shell out to `run_one` via an
injected `Evaluator`), so the solver tests use fake evaluators or the
sim coupling and never touch hardware.

## Coverage notes

- The solver **registry** (`SOLVERS` / `SOLVER_CONFIGS` name consistency,
  `IMPLEMENTED_SOLVERS` subset, the Optuna* scaffolds raising
  `NotImplementedError`) and the GridSolver's bookkeeping contracts
  (deterministic trial ids, per-trial `extra` status in the JSONL log,
  `direction` handling) are genuinely untested.
