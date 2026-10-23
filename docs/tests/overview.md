# Test overview

Test structure mirrors `src/flowgames/` so you can find tests by module path.

## Directory structure

```
tests/
  units/                    Pure unit tests (no network, no processes)
    test_*.py               Core library modules (utils, settings, logging,
                            USB, Component base)
    actuation/              Cross-backend actuator contracts, config
                            validation, actuation controller
      hw/                   MyActuator CAN driver (protocol, config, fake-bus
                            runtime, bus and channel discovery)
      shared/               Code shared by actuator backends (the online
                            trajectory generator)
      sim/                  Simulated actuator commands, the KSTX06plus
                            foil geometry
    agents/                 Agent configuration types (AgentsConfig.make)
    aux_nodes/
      filter_bank/          Filter bank launcher and publisher behavior
    environment/            Env config validation, state/types, autowiring
      fsm/                  Finite state machine transitions and thread safety
      wrappers/             Gym wrapper API contract
    dashboard/              Dashboard web app (motor auto-detection, lifecycle)
    experiments/            Experiment orchestration (solvers, rewards, presets)
      replay/               Trajectory loading, temporization, replay launcher
    hw_diagnostics/         Diagnostics tooling (harness, local config,
                            detect-port, vision diagnostic)
    loadcell/               Lift/drag load cell config, factory, publisher,
                            launcher
      hw/                   CAN protocol, driver and operator tool (node 108)
    torque/                 Sensor config, publisher, launcher
      hw/                   Hardware torque sensor (GSV3)
      sim/                  Simulated torque sensor and read loop
    vision/                 Camera factory, config, and image publisher pipeline
      hw/                   Camera driver logic that needs no camera
    viewer/                 Viewer numeric-series stream helpers
    sim_water_channel/      Channel laws, RPC coupling, multi-process pipeline
  repo/                     Repository-hygiene guards (mirror no package)
  benchmarks/               Timing budgets (benchmark marker)
  node_validation/          Node-level validation scripts (manual)
  sim_diagnostics/          Simulation diagnostics (manual, headless)
  hw_diagnostics/           Manual hardware diagnostic scripts
  soak/                     Long-running soak / stability tests (run_explicitly)
  support/                  Shared test helpers and fixtures
```

Under `units/`, a test's folder is the source package it covers, so
`src/flowgames/aux_nodes/filter_bank/` is tested by
`tests/units/aux_nodes/filter_bank/` and nowhere else. `repo/` and
`benchmarks/` are the deliberate exceptions: one checks the repository
rather than a package, the other asserts a timing budget rather than a
behavior.

The diagnostics folders (`hw_diagnostics/`, `sim_diagnostics/`,
`node_validation/`) sit inside pytest's `testpaths` but are never
collected because their files do not match `test_*.py` -- see
[diagnostics and manual tests](diagnostics.md) for that naming contract
and each script's entry point.

## Running tests

Run tests from the project root using `uv run pytest`:

```bash
# All unit tests
uv run pytest tests/units/

# A specific subsystem
uv run pytest tests/units/environment/fsm/

# Multi-process pipeline tests (slower, requires free ports)
uv run pytest tests/units/sim_water_channel/

# Everything
uv run pytest
```

## Test categories

**Unit tests** (`tests/units/`) are fast, isolated, and test single elements (no network, no multi-processes).

**Multi-process tests** (e.g. `tests/units/sim_water_channel/`, `tests/units/environment/`) test realistic interactions between multiple processes.

**Benchmarks** (`tests/benchmarks/`) assert a timing budget and are skipped unless selected with `-m benchmark` -- see [benchmarks.md](benchmarks.md).

**Diagnostics and manual tests** (`tests/hw_diagnostics/`, `tests/sim_diagnostics/`, `tests/node_validation/`, `tests/soak/`) are run explicitly -- see [diagnostics.md](diagnostics.md).
