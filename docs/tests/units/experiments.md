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
| `test_sim_channel.py` | The shared simulation-channel helpers (`experiments/shared/sim_channel.py`): server gating and env-var handshake, geometry folding, sim-clean vs hardware torque config, setup_v1 reset wiring, and preset geometry coverage. |
| `test_isolated_run.py` | The shared isolated dispatcher (`experiments/shared/isolated_run.py`): a job's Goggles socket keeps the caller's path when it fits and falls back to the runtime directory when suffixing it would exceed the kernel's `sun_path`; the child's output is relayed to the console line by line while also being captured into the result; both `SIGTERM` and Ctrl-C tear down the child's process group and exit as terminated/interrupted instead of orphaning the tree or printing a traceback; `timeout_s` kills a hung child's group and reports it (raising `TimeoutExpired` only under `check`); `check=False` returns a failed child's exit status and captured stdout as data with its group still swept; a caller-built env reaches the child verbatim; and `kill_process_group` escalates to SIGKILL only after the configured grace. |
| `test_open_loop_evaluator_teardown.py` | A dispatcher signal never orphans the detached trial group (the evaluator delegates to the isolated dispatcher): SIGTERM and Ctrl-C during the trial wait kill the trial's process group and exit as terminated/interrupted (handler installed before the spawn, restored after), a trial that dies non-zero still gets its group swept, and every path removes the trial's PID-registry record. |
| `test_experiment_lifecycle.py` | `run_flowgames_experiment` (the replay/drag lifecycle): SIGTERM unwinds through the ordered teardown (`request_shutdown` then the `force_kill_spawned` sweep, goggles last) instead of dying with the component tree orphaned, the teardown is guarded against a second Ctrl-C, both signal handlers are restored, and the run registers itself in the PID registry for post-crash recovery. |
| `test_open_loop_viewer.py` | `viewer=true` on an open-loop trial: both setups' panels only name topics their environment holds (a measurement it subscribes to, or an action it caches), setup_v1's motor panels follow the actuator's motor order, and the trial registers the viewer as an agent that is async on obs and actions even when the setup is synchronized -- and registers nothing when the flag is off. |
| `test_open_loop_solvers.py` | Every registered solver finds a known optimum: GridSolver single-team on the resonant benchmark's (freq, amp) grid (objective = `resonant_drag_law` directly, no per-trial subprocess) and with two competing teams, OptunaSolver on the resonant benchmark, and GridXOptunaSolver / NestedOptunaSolver on synthetic bilevel objectives. |
| `test_resonance_reward.py` | `make_resonance_reward` peaks exactly at the resonant frequency, scores ~0 off-resonance, is linear in amplitude, and reads each team's own speed topic. |
| `test_sine_agent.py` | `launch_sine_agent` against a scripted agent server: clock-gated mode steps only on complete deliveries with a fresh tick and samples at the published simulated time, constant teams publish `bias + amp` per tick, run_done exits cleanly, the wall-clock mode still acts on every ready poll, and parameter validation raises before any RPC traffic. |
| `test_sine_spec.py` | `SineSpec` / `parse_sine`: the shared experiment sine fields (amp, bias, freq_hz) and the `\|amp\| + \|bias\| <= 1` normalization rule. |
| `test_solver_debug_presets.py` | Both setups provide a `solver/grid_debug.yaml` that runs against their own default `teams` preset with no extra overrides, dispatches to the grid solver, and enumerates a handful of trials drawn from the dense `grid.yaml`. |
| `test_team_config_presets.py` | Every `teams/*.yaml` preset resolves through `teams_from_config` and stays within the sine norm, so a bad preset fails here instead of crashing every trial subprocess at run time. |
| `test_viewer_demo_rate_stress.py` | Opt-in integration test that runs the simulated demo at its default rate and with `topic_hz=100 ground_truth_flow=true`. It verifies that each reported topic rate reaches the requested rate within the test's tolerance, detecting pacing drift in the vision publishers. |
| `test_viewer_demo_v1_layout.py` | The setup-v1 demo's motor layout is config-driven: for any active cylinder count the MyActuator node, the sine agent's per-motor parameters, and the generated viewer panels all agree with `configs/motors.yaml`, and out-of-range counts are rejected. |
| `test_viewer_demo_topic_hz.py` | Viewer-demo topic-rate configuration: publishers use the requested rate, ground-truth flow selection bypasses the configured estimator, the composed config leaves the sim camera's pacing to the launcher, and the viewer pull rate gains the freshness headroom the protocol needs. In setup v1 the single pipeline rate also paces the sine agent's command loop. Also the clock pacing the assembler applies: every commanding agent is gated on the environment clock and the clock ticks at their fastest command rate, the asynchronous viewer is left free-running, and a demo whose agents declare no command rate is rejected. |

| `test_viewer_demo_capture_and_timing.py` | Full-payload capture wiring and the timing self-check: the per-setup expected-period maps cover every publisher at the configured rates, and the check rejects cadence mismatches, missing series, and stalled publishers. |
| `test_viewer_demo_cleanup.py` | Viewer-demo process-tree cleanup (shared env assembly), and the run-artifact publication: with the `FLOWGAMES_USE_WANDB` opt-in the run directory uploads byte-exact as a `viewer-demo-run` artifact delivered synchronously before goggles closes, and nothing publishes without the opt-in or without a run directory. |
| `test_viewer_demo_ports.py` | Serial-port allocation across the viewer-demo setups: no two components book the same `/dev/tty*` path, and a component holding a hard-coded port also resolves its device by USB identity, so a replug cannot make two nodes race for it. |
| `test_viewer_demo_scaling.py` | Setup-v0 composition: building the specs under either backend setting produces identical configs, each node config carries the hardware fields and the `sim_config` adjunct side by side, `topic_hz` writes every rate, real-key overrides (`+vision....`) land on the components unchanged, the publish flags/`ground_truth_flow`/`log_full_s` are config edits, the sine amplitude normalizes by the configured Maxon cap, published shapes stay unset (they follow what the camera and estimator deliver), plus viewer wiring, pixelated rendering, Hydra composition, run naming, and per-job process isolation. |

| `test_wandb_ownership.py` | Neither shared driver (`run_flowgames_experiment`, `run_trial`) attaches a W&B handler of its own: each hands the environment its run identity and extras through `env_config`, so a run has exactly one handler and one W&B run. |

## Replay

`tests/units/experiments/replay/` mirrors `src/experiments/replay/`.

| File | Covers |
|------|--------|
| `test_loader.py` | `load_trajectory`: which source maps onto which motors (fixed-rate `.npz`/`.csv`, per-event CSV), motor selection and ordering, and every input the loader rejects. |
| `test_config_template.py` | The setup-v0 replay config template: the documented overrides compose without Hydra's `+` prefix, a group with a null `trajectory_path` is not replayed, and a set path enables the group with the declared motor names and positions. |
| `test_trajectory.py` | `ReplayTrajectory` temporization: fixed-rate indexing and hold-past-end, per-motor event advance, `duration` / `is_exhausted`, direct `from_dense` construction. |
| `test_launcher.py` | `launch_replay_agent`'s episode loop against a scripted fake RPC client: polling gaps, episode boundaries, and trajectory-clock re-anchoring only after `episode_done`. All three `on_exhausted` modes, including `loop`'s re-anchor at the moment of exhaustion. |
| `test_run_dispatch.py` | The replay entry points dispatch through the shared isolated dispatcher: each setup targets its own `run_one` module with a SIGTERM-to-SIGKILL grace covering the environment's 120 s per-process shutdown joins, and each `run_one` wires the resolved config (specs, episode counts, W&B extras) into `run_replay`. |

The solvers are pure orchestration (they shell out to `run_one` via an
injected `Evaluator`), so the solver tests use fake evaluators or the
sim coupling and never touch hardware.

## Coverage notes

- The solver **registry** (`SOLVERS` / `SOLVER_CONFIGS` name consistency,
  `IMPLEMENTED_SOLVERS` subset, the Optuna* scaffolds raising
  `NotImplementedError`) and the GridSolver's bookkeeping contracts
  (deterministic trial ids, per-trial `extra` status in the JSONL log,
  `direction` handling) are genuinely untested.
