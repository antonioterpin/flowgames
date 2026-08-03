# Actuation tests

## Cross-backend tests

Files at `tests/units/actuation/` cover contracts shared by every
actuator backend.

| File | What it tests |
|---|---|
| `test_actuator_contract.py` | Actuator API contract across backends: normalized-range guard (NaN/inf), empty-dict contract, `ActuatorSim` key-aligned feedback, unknown-config-key warning, public re-exports |
| `test_actuator_launcher.py` | Actuator-launcher configuration contracts |
| `test_config_validation.py` | Every concrete config chains the base `ActuatorConfig` validation (subclass `__post_init__` used to silently bypass it); Maxon config rejects values that previously only blew up on the bench |

## Hardware actuation tests

| File | What it tests |
|---|---|
| `test_myactuator_protocol.py` | CAN message serialization/deserialization, arbitration IDs, bitrate enum |
| `test_myactuator_config.py` | Parameter validation, coercion (lists to tuples), range checks |
| `test_myactuator_actuator.py` | Runtime behavior with mocked CAN bus, command routing, feedback, scaling |
| `test_myactuator_hardware.py` | Live device smoke tests (auto-skipped without Kvaser hardware) |

**Note:** `test_myactuator_hardware.py` requires Kvaser CAN interface and MyActuator device. Skipped automatically when unavailable.

## Simulation tests

| File | What it tests |
|---|---|
| `test_actuator_commands.py` | Simulated actuator command semantics, initial feedback shape, round-trip dict commands, defensive copying, stop() clearing, range enforcement |
| `test_controller.py` | ActuationController state machine and retry logic, command forwarding, retry on failure, clean shutdown, post-stop command handling |
