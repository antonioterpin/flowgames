# Actuation Tests

## Hardware Actuation Tests

| File | What it tests |
|---|---|
| `test_myactuator_protocol.py` | CAN message serialization/deserialization, arbitration IDs, bitrate enum |
| `test_myactuator_config.py` | Parameter validation, coercion (lists to tuples), range checks |
| `test_myactuator_actuator.py` | Runtime behavior with mocked CAN bus, command routing, feedback, scaling |
| `test_myactuator_hardware.py` | Live device smoke tests (auto-skipped without Kvaser hardware) |

**Note:** `test_myactuator_hardware.py` requires Kvaser CAN interface and MyActuator device. Skipped automatically when unavailable.

## Simulation Tests

| File | What it tests |
|---|---|
| `test_actuator_commands.py` | Simulated actuator command semantics, initial feedback shape, round-trip dict commands, defensive copying, stop() clearing, range enforcement |
| `test_controller.py` | ActuationController state machine and retry logic, command forwarding, retry on failure, clean shutdown, post-stop command handling |
