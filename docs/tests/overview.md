# Test overview

Test structure mirrors `src/flowgames/` so you can find tests by module path.

## Directory structure

```
tests/
  units/                    Pure unit tests (no network, no processes)
    test_*.py               Core library modules (utils, settings, logging,
                            USB, Component base, replay, docs-extras guard)
    actuation/              Cross-backend actuator contracts and config validation
      hw/                   MyActuator CAN driver (protocol, config, mocked bus)
      sim/                  Simulated actuator commands and controller logic
    environment/            Env config validation, state/types, autowiring
      fsm/                  Finite state machine transitions and thread safety
      wrappers/             Gym wrapper API contract
    dashboard/              Dashboard web app (motor auto-detection, lifecycle)
    experiments/            Experiment orchestration (solvers, rewards, presets)
    filter_bank/            Filter bank launcher and publisher behavior
    hw_diagnostics/         Diagnostics tooling (harness, local config,
                            detect-port, vision diagnostic)
    torque/
      hw/                   Hardware torque sensor (GSV3)
      sim/                  Simulated torque sensor and publisher
    vision/                 Camera factory, config, and image publisher pipeline
    viewer/                 Viewer numeric-series stream helpers
    sim_water_channel/      Channel laws, RPC coupling, multi-process pipeline
  node_validation/          Node-level validation scripts (manual)
  sim_diagnostics/          Simulation diagnostics (manual, headless)
  hw_diagnostics/           Manual hardware diagnostic scripts
  soak/                     Long-running soak / stability tests (run_explicitly)
  support/                  Shared test helpers and fixtures
```

The diagnostics folders (`hw_diagnostics/`, `sim_diagnostics/`,
`node_validation/`) sit inside pytest's `testpaths` but are never
collected because their files do not match `test_*.py` — see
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

**Diagnostics and manual tests** (`tests/hw_diagnostics/`, `tests/sim_diagnostics/`, `tests/node_validation/`, `tests/soak/`) are run explicitly — see [diagnostics.md](diagnostics.md).
