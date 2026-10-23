# Diagnostics and manual tests

Besides the unit tests in `tests/units/`, the `tests/` tree carries
diagnostics and long-running tests that a plain `pytest` run must *not*
execute: they open serial ports, drive motors, arm the laser, or run for
minutes.

## The `test_*.py` naming contract

All of `tests/` sits inside pytest's `testpaths = ["tests"]`
(`pyproject.toml`), so nothing "lives outside pytest discovery". What
keeps the diagnostics uncollected is purely the filename convention:
pytest only collects files matching `test_*.py`, and no diagnostic
script uses that prefix.

Renaming any script under `tests/hw_diagnostics/`,
`tests/sim_diagnostics/`, or
`tests/node_validation/` to `test_*.py` would make every plain `pytest`
run import it -- and, for the hardware diagnostics, open serial ports.
Keep diagnostic entry points *without* the `test_` prefix; conversely,
anything named `test_*.py` must be safe to collect everywhere. Long,
disruptive, or timing-sensitive tests opt out via a marker instead:
`run_explicitly` for `tests/soak/`, `benchmark` for
[`tests/benchmarks/`](benchmarks.md).

## `tests/hw_diagnostics/` -- manual hardware diagnostics

Interactive scripts to exercise one physical subsystem at a time.
Documented in detail under [hardware diagnostics](../hw_diagnostics/index.md)
and used throughout the [manual testing procedure](../guides/manual-testing.md).
Machine-local values (serials, calibration, ports) come from a git-ignored
`local.yaml` at the repository root, layered over the committed configs -- see
[local configuration](../hw_diagnostics/local-config.md).

The implementations and defaults are checkout tools. Installed
[command shorthands](../hw_diagnostics/index.md#command-shorthands) replace
the long module invocations and delegate to the same diagnostic modules.

| Entry point | What it is |
|---|---|
| `flowgames-torque` | GSV3 torque sensor CLI: raw/filtered streams, latency, outlier scans, reset-cycle soak ([docs](../hw_diagnostics/torque-sensor.md)) |
| `flowgames-apisqueen` | Apisqueen propellers: sinusoidal/constant speed profiles over serial ([docs](../hw_diagnostics/apisqueen-actuation.md)) |
| `flowgames-maxon` | Maxon EPOS2 cylinder: functional sinusoid tracking ([docs](../hw_diagnostics/maxon-actuation.md)) |
| `flowgames-maxon-benchmark` | Maxon command/feedback latency benchmark with W&B spike logging |
| `flowgames-myactuator-test` | MyActuator CAN motors via the production driver ([docs](../hw_diagnostics/myactuator.md)) |
| `flowgames-myactuator-benchmark` | CAN command/feedback API timing benchmark |
| `flowgames-vision` | Basler camera + laser PIV diagnostic: image pairs, live flow dashboard, laser stop ([docs](../hw_diagnostics/vision.md)) |
| `flowgames-gsv-amplifiers`, `flowgames-detect-torque`, `flowgames-detect-laser` | USB identity and serial-port discovery; detection commands can optionally patch a supplied config |
| `python -m tests.hw_diagnostics.multielementwing.protocol_bringup` | Multielementwing setup: raw serial-protocol bring-up on the Teensy data port. It checks `HELLO_ACK`, the telemetry stream, an infeasible and a feasible `SET_TARGET` and a `TARE`, with its values from `configs/multielementwing.yaml`; `--list-ports` finds the data port ([tests](units/hw-diagnostics.md)) |
| `python -m tests.hw_diagnostics.multielementwing.actuator_bench` | Multielementwing setup: runs the actuator driver on the setup. It records the telemetry, checks a feasible and an infeasible target, moves to the feasible one and back, and streams a sinusoidal angle-of-attack sweep between two `MOVE_TO`s. It then connects again with the home pose, the bands and the tare of the config's `bands` section, and sends every narrowed coordinate to both ends of its band. Each block that moves the setup asks first, and `--no-motion` runs only the checks ([tests](units/hw-diagnostics.md)) |

The dashboard and low-level CAN utility also ship console commands and
carry ordinary unit tests that run on every `pytest` invocation:

| Entry point | What it is |
|---|---|
| `flowgames-dashboard` (or `./dashboard.sh`) | Flask web dashboard running + monitoring every enabled node ([docs](../hw_diagnostics/dashboard.md), [tests](units/dashboard.md)); its committed configs stay in `tests/hw_diagnostics/configs/` |
| `flowgames-myactuator` | Low-level CAN provisioning CLI: read/set motor IDs, emergency stop ([docs](../hw_diagnostics/myactuator.md)) |

## `tests/sim_diagnostics/` -- simulation-mode diagnostics

Headless, file-based diagnostics that need no hardware (run with
`FLOWGAMES_SIM=true` where applicable).

| Entry point | What it is |
|---|---|
| `python -m tests.sim_diagnostics.vision_flow` | Sim-mode PIV verification: synthetic particle-image pair from a known flow field, reconstruction with the flowgym estimator, artifacts + metrics under `results/` |
| `python -m tests.sim_diagnostics.preallocation_benchmark` | Finds the smallest GPU preallocation that keeps the vision flow loop stable (Hydra multirun over resolution x fraction) |
| `python -m tests.sim_diagnostics.wakeup_latency_probe` | Measures OS sleep-wakeup overshoot -- the hard floor on every pacing loop's jitter (see [realtime guide](../guides/realtime.md)) |

## `tests/node_validation/` -- node-level validation

Multi-process validation of production launchers over TinyROS, run
manually (not collected, same naming contract). Unlike the diagnostics
above, these **gate**: the entry point exits non-zero on failure, so a
run can be wired into a release check instead of only printing counts.

| Entry point | What it is |
|---|---|
| `python -m tests.node_validation.vision_launcher.run` | Two-node camera validation: a command node monitors the vision node created by `launch_camera` (images, flow, seeding density) and exercises its lifecycle |

`vision_launcher.run` exits `1` when the camera node never reports ready,
when any monitored stream delivers fewer than `--min-messages` messages
or when the worker process outlives its join timeout;
`0` otherwise. Raise the bar for a longer run:

```bash
python -m tests.node_validation.vision_launcher.run \
    --duration 60 --min-messages 100
```

## `tests/soak/` -- soak tests

Long-running stability tests for the sim pipeline. These *are* named
`test_*.py` and are collected, but carry the `run_explicitly` marker so
they are skipped unless selected:

```bash
uv run pytest tests/soak -m run_explicitly --no-cov
```

| File | What it is |
|---|---|
| `test_pipeline_soak.py` | Episodic (repeated bounded episodes with gaps) and continuing (one long episode) runs of the full setup-v1 demo in a subprocess: clean completion, no errors, flat memory, no pipeline death |
| `_soak_demo.py` | Subprocess entry for the soak tests: the setup-v1 demo with episode knobs (underscore-prefixed, so not collected) |
