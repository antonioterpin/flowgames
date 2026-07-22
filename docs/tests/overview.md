# Test overview

Test structure mirrors `src/flowgames/` so you can find tests by module path.

## Directory structure

```
tests/
  units/                    Pure unit tests (no network, no processes)
    actuation/
      hw/                   Hardware actuator drivers (MyActuator, Maxon, Apisqueen)
      sim/                  Simulated actuator commands and controller logic
    environment/
      fsm/                  Finite state machine transitions and thread safety
      wrappers/             Gym/Gymnasium wrapper API contracts
    filter_bank/            Filter bank launcher and publisher behavior
    torque/
      hw/                   Hardware torque sensor (GSV3)
      sim/                  Simulated torque sensor and publisher
    vision/                 Camera factory, config, and image publisher pipeline
    sim_water_channel/      Full multi-process pipeline (actuators -> channel -> sensors)
  node_validation/          Node-level validation tests
  sim_diagnostics/          Simulation diagnostics
  hw_diagnostics/           Manual hardware diagnostic scripts
  soak/                     Long-running soak / stability tests
  support/                  Shared test helpers and fixtures
```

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
