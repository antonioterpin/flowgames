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
    aux_nodes/
      filter_bank/          Filter bank launcher and publisher behavior
    torque/
      hw/                   Hardware torque sensor (GSV3)
      sim/                  Simulated torque sensor and publisher
    vision/
      sim/                  Camera factory and image publisher pipeline
    sim_water_channel/      Full pipeline (actuators -> channel -> sensors)
  integrations/             Multi-process tests with real message passing
    environment/            Environment lifecycle, cleanup, stress
    fsm/                    FSM transitions through real environment wiring
  hw_diagnostics/           Manual hardware diagnostic scripts
```

## Running tests

Run tests from the project root using `uv run pytest`:

```bash
# All unit tests
uv run pytest tests/units/

# A specific subsystem
uv run pytest tests/units/environment/fsm/

# Integration tests (slower, requires free ports)
uv run pytest tests/integrations/

# Everything
uv run pytest
```

## Test categories

**Unit tests** (`tests/units/`) are fast, isolated, and test single elements (no network, no multi-processes).

**Integration tests** (`tests/integrations/`) test realistic interactions between multiple processes.
