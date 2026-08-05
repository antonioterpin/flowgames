# Actuation tests

## Cross-backend tests

Files at `tests/units/actuation/` cover contracts shared by every
actuator backend.

| File | What it tests |
|---|---|
| `test_actuator_contract.py` | Actuator API contract across backends: normalized-range guard (NaN/inf), empty-dict contract, `ActuatorSim` key-aligned feedback, unknown-config-key warning, public re-exports |
| `test_actuator_launcher.py` | Actuator-launcher configuration contracts |
| `test_config_validation.py` | Every concrete config chains the base `ActuatorConfig` validation (subclass `__post_init__` used to silently bypass it); Maxon config rejects values that previously only blew up on the bench |
| `test_controller.py` | ActuationController state machine and retry logic, command forwarding, retry on failure, clean shutdown, post-stop command handling; the `_on_cmd` command path — `set_actuators` payload validation, unknown-command rejection, commands dropped while stopping, and the `try/finally` that restores the configured actuation mode after a temporary switch even when the command raises; `_to_actuation_command` normalizing int-keyed, decimal-string-keyed and positional array commands, and rejecting a key that names no motor |

## Hardware actuation tests

<<<<<<< HEAD
`tests/units/actuation/hw/` covers the hardware backends: the MyActuator
CAN driver, the Maxon EPOS driver and the Apisqueen serial driver. The
MyActuator tests (all but the live smoke tests) run against the fake
canlib stack in `tests/support/fake_canlib.py`, wired in by
`hw/conftest.py`; the Maxon and Apisqueen tests mock the EPOS library
and the serial port respectively.
=======
`tests/units/actuation/hw/` covers the three hardware drivers. All but
the live smoke tests run against a fake vendor layer, so no device is
needed: `tests/support/fake_canlib.py` for the MyActuator CAN driver
(wired in by `hw/conftest.py`), `tests/support/fake_epos.py` for the
Maxon EPOS command library, and
`tests/support/fake_apisqueen_serial.py` for the Apisqueen serial
controller. The latter two answer their protocol rather than replaying
bytes, so a test asserts the value that reached the wire.
>>>>>>> 7b68a68 (test: drive the Maxon and Apisqueen drivers on fake vendor layers)

| File | What it tests |
|---|---|
| `test_myactuator_protocol.py` | CAN message serialization/deserialization, arbitration IDs, bitrate enum |
| `test_myactuator_config.py` | Parameter validation, coercion (lists to tuples), range checks |
| `test_myactuator_actuator.py` | One actuator's runtime on a fake bus: command routing and exact payloads, the RX thread, staleness-aware feedback, malformed frames, real-vs-timeout read errors, `wait=True`, lifecycle/close; `set_mode` accepting only `speed`, `stop()` zeroing every motor, `_send_emergency_stop`'s per-motor 0x81 frames and its abort-on-first-failure contract, `_flush_tx` on a backend without `writeSync`, and the construction guards (missing canlib, non-speed mode) |
| `test_myactuator_scan_bus.py` | `scan_bus` motor auto-detection: re-probing firmware that ignores the first probe, error-frame filtering, read faults at either read site, channel release, and dead-bus vs quiet-bus classification when nothing replies |
| `test_myactuator_discovery.py` | `detect_channel` ordering (physical before virtual) and `diagnose_missing_channels`: socketcan conflict, unbound adapter, canlib/linuxcan skew, no Kvaser hardware, missing canlib |
| `test_myactuator_cli_commands.py` | Speed CLI validation, resend pacing, feedback monitoring, per-motor stop frames and bounded stop acknowledgements without physical CAN hardware |
| `test_myactuator_hardware.py` | Live device smoke tests (auto-skipped without Kvaser hardware) |
<<<<<<< HEAD
| `test_maxon_actuator.py` | Hardware-free normalized speed/current/position dispatch, physical-unit tolerances, optional waits and bounded wait timeout; against a mocked EPOS library: construction, `setup`'s port resolution and open-failure handling, the velocity outlier filter, device-error listing, and every path logging through the per-instance loggers |
| `test_apisqueen_actuator.py` | The Apisqueen JSON-over-serial protocol against a mocked port: the connection handshake and its failure path, feedback parsing (rpm, missing rpm, bad JSON), the command round-trip (success, statusless, malformed, rejected), the speed-only mode gate, `stop()` zeroing every motor, and every path logging through the per-instance loggers |
=======
| `test_maxon_actuator.py` | Hardware-free normalized speed/current/position dispatch, physical-unit tolerances, optional waits and bounded wait timeout |
| `test_maxon_hardware.py` | The EPOS driver on a fake command library: setup resolving the port the library reports over the tty-derived hint, opening, fault clearing and enabling; the activation call each mode makes; normalized commands scaled and clipped to integer RPM and mA; feedback read from the device; `wait=True` converging and timing out; `stop()` commanding zero while `close()` disables and releases. Missing library, no device, and a refused open each fail with their own error. |
| `test_apisqueen_actuator.py` | The Apisqueen driver on a fake serial controller: the JSON `set`/`get` protocol, commands scaled by `max_actuation_speed` and clipped to `[-1, 1]`, uncommanded motors holding their previous value, feedback read from the reply, and `stop()` zeroing every motor. A failed status, an unparseable reply, a reply with no status, and a closed port are each rejected rather than treated as success. |
>>>>>>> 7b68a68 (test: drive the Maxon and Apisqueen drivers on fake vendor layers)

**Note:** `test_myactuator_hardware.py` requires a Kvaser CAN interface
and a MyActuator device. It is auto-marked `live_hw` and skipped unless
`FLOWGAMES_RUN_HW_TESTS=1` is set or `-m live_hw` is selected.

## Simulation tests

| File | What it tests |
|---|---|
| `test_actuator_commands.py` | Simulated actuator command semantics, initial feedback shape, round-trip dict commands, defensive copying, stop() clearing, range enforcement |
| `sim/test_sim_backends.py` | The per-model sim backends stand in for their hardware: Maxon's single-motor feedback and three accepted modes, Apisqueen's `n_actuators` array and speed-only mode, and MyActuator's CAN-id addressing -- positional keys remapped through `motor_ids`, out-of-range positions dropped, and feedback reported in RPM per motor. |
