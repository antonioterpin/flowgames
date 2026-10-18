# Actuation tests

## Cross-backend tests

Files at `tests/units/actuation/` cover contracts shared by every
actuator backend.

| File | What it tests |
|---|---|
| `test_actuator_contract.py` | Actuator API contract across backends: normalized-range guard (NaN/inf), empty-dict contract, `ActuatorSim` key-aligned feedback, unknown-config-key warning, public re-exports, every model in `ACTUATOR_MODELS` resolving to classes `flowgames.actuation.hw` exports and every model in `SIM_ACTUATOR_MODELS` to a class `flowgames.actuation.sim` exports, the KSTX06plus simulated by its own twin, and a three-joint KSTX06plus YAML dict loading its typed config |
| `test_actuator_launcher.py` | Actuator-launcher configuration contracts, including Kvaser channel detection for KSTX06plus |
| `test_config_validation.py` | Every concrete config chains the base `ActuatorConfig` validation from its own `__post_init__`; the Maxon config rejects invalid parameter values at construction time |
| `test_controller.py` | ActuationController state machine and retry logic, command forwarding, retry on failure, clean shutdown, post-stop command handling; the `_on_cmd` command path -- `set_actuators` payload validation, unknown-command rejection, commands dropped while stopping, and the `try/finally` that restores the configured actuation mode after a temporary switch even when the command raises; `_to_actuation_command` normalizing int-keyed, decimal-string-keyed and positional array commands, and rejecting a key that names no motor |

## Hardware actuation tests

`tests/units/actuation/hw/` covers the hardware backends: the MyActuator
and KSTX06plus CAN drivers, the Maxon EPOS driver and the Apisqueen serial
driver. The MyActuator tests (all but the live smoke tests) run against the
fake canlib stack in `tests/support/fake_canlib.py`, wired in by
`hw/conftest.py`, which also gives every test its own CAN bus lock
directory; the KSTX06plus driver tests run against
`tests/support/fake_kstx06plus.py`, a fake channel whose joints answer like
the joint firmware, and which can play another sender commanding a joint. The Apisqueen tests mock the serial port. The Maxon
tests mock the EPOS library for its unit-level paths and drive the whole
driver against `tests/support/fake_epos.py`, an ideal controller that
answers the `VCS_*` protocol so a commanded value reads back.

| File | What it tests |
|---|---|
| `test_myactuator_protocol.py` | CAN message serialization/deserialization, arbitration IDs |
| `test_kstx06plus_actuator.py` | The KSTX06plus driver on a fake joint bus: startup sending `_DIAG_` to every joint, then `_ACTIVE_` to each followed at once by an `_SA_` at its measured angle (recovering a joint left active by a crash) and refusing, with no joint left active, when a joint is silent, does not answer or will not activate; 29-bit unpadded command frames; every joint held where it stood until first commanded; setpoints streamed every 10 ms tick, ramping from each joint's measured angle to its target within that joint's own velocity and acceleration limits, the target scaled by its `max_angle_deg` and signed by its `joint_signs`, with unlisted joints keeping their targets and a key naming no joint raising; bounded `wait=True`, which waits for the ramp to land; feedback in geometric degrees, NaN once stale, untouched by load-cell or other drivers' frames (the load cell driver's commands included), truncated `_AA_` frames or unknown reply codes, surviving read errors; `_OC_` and refused setpoints latching a fault that makes every `apply()` raise while `_E0_` does not; the bus guard: the run lock on the configured channel, taken before the channel opens and held until `close()`, refusing to start while an operator tool holds it and released by a failed startup or a channel that will not open; the operator lock instead for the operator tool, refused during a run; and another sender's `_SA_`, `_DIAG_`, `_HS_` or `_ACTIVE_` to a joint, or to the broadcast address, latching a fault that names it (the first such command, shown raw when it has no tag, never replaced by the refusals that follow), failing startup when heard during it; `stop()` landing every setpoint exactly on neutral before `_DIAG_` and ending the stream, bounded by a stuck joint and unaffected by a fault; `close()` as the emergency `_DIAG_` sweep, idempotent and surviving a dead channel; discovery and construction guards |
| `test_kstx06plus_config.py` | The KSTX06plus config: position mode by default and only; `joint_nodes` and `joint_signs` required with no default; YAML lists and bitrate strings coerced; a scalar angle, velocity or acceleration limit broadcast to every joint, each defaulting to its ceiling; the +/-5 deg travel ceiling and the 0.6 rad/s and 0.8 rad/s^2 dynamic ceilings pinned, which per-joint limits may narrow but not widen; and rejection of every value that could address the wrong node or move unsafely (other modes, negative channel, unknown bitrate, empty/duplicate/out-of-range nodes, wrong-length or non-unit signs, non-positive, non-finite, over-ceiling or wrong-length angle, velocity and acceleration limits, non-positive timeouts and tolerance) |
| `test_kstx06plus_protocol.py` | The KSTX06plus joint CAN protocol, from the firmware spec: 29-bit IDs as `(type << 24) \| (node << 16)` for nodes 101-107, three distinct IDs per joint, ID parsing ignoring bits 15-0 and rejecting out-of-range nodes and non-29-bit IDs; the `_SA_` setpoint as the tag plus a little-endian float32 in degrees, refusing non-finite angles; `_ACTIVE_`, `_DIAG_`, `_HS_` and `_PARAM_` sent unpadded; the operator tool's settings messages, from the firmware's source: `_CANID_` plus the address byte (0 to 254, refusing 255, the broadcast address, before anything is sent) and `_CAN_` plus the bitrate code (125k to 1M only), the 18 keys of a complete `_PARAM_` dump, and `_MT_`, the motor test, never defined; `_AA_` telemetry decoded (the spec's -3.0 deg example) and rejected when malformed, and the raw ADC count of `_TP_` (uncalibrated) and `_ADC_` (assembly mode) decoded and rejected when malformed; the reply codes `_OK_`, `_ACK_`, `_E0_`, `_E1_`, `_E2_`, `_OC_` decoded, and unknown or padded replies rejected |
| `test_myactuator_config.py` | Parameter validation, coercion (lists to tuples), range checks |
| `test_myactuator_actuator.py` | One actuator's runtime on a fake bus: command routing and exact payloads, the RX thread, staleness-aware feedback, malformed frames, real-vs-timeout read errors, `wait=True`, lifecycle/close; `set_mode` accepting only `speed`, `stop()` zeroing every motor, `_send_emergency_stop`'s per-motor 0x81 frames and its abort-on-first-failure contract, `_flush_tx` on a backend without `writeSync`, the run lock on the configured channel, held until `close()`, refusing to start while an operator tool holds it, and released, with the channel closed, by a channel that will not go bus-on; the watchdog: another sender's speed or stop command to one of its motors, or anything on 0x300 where motor IDs are read and set, latching a fault that names it and makes every `apply()` raise (the first such command reported), while another actuator's motors are ignored and `stop()` and feedback keep working after the fault; and the construction guards (missing canlib, non-speed mode) |
| `test_myactuator_scan_bus.py` | `scan_bus` motor auto-detection: re-probing firmware that ignores the first probe, error-frame filtering, read faults at either read site, channel release, and dead-bus vs quiet-bus classification when nothing replies; the operator lock: a scan refused during a run (raising, sending nothing), keeping a run off the channel while it probes, and released after the scan or a channel that will not open |
| `test_myactuator_discovery.py` | `detect_channel` running the shared `flowgames.can` discovery on the driver's canlib: physical channels listed before virtual ones (the diagnosis itself is in `test_can.py`) |
| `test_myactuator_cli_commands.py` | Speed CLI validation, resend pacing, feedback monitoring, per-motor stop frames and bounded stop acknowledgements without physical CAN hardware; the CLI bus's operator lock: keeping a run off the channel while open, refused during a run, released with the channel closed when the channel will not go bus-on, and a refusal ending the CLI with one error line and exit code 1 |
| `test_myactuator_hardware.py` | Live device smoke tests (auto-skipped without Kvaser hardware) |
| `test_maxon_actuator.py` | Hardware-free normalized speed/current/position dispatch, physical-unit tolerances, optional waits and bounded wait timeout; against a mocked EPOS library: construction, `setup`'s port resolution and open-failure handling, the velocity outlier filter, device-error listing, and every path logging through the per-instance loggers |
| `test_apisqueen_actuator.py` | The Apisqueen JSON-over-serial protocol against a mocked port: the connection handshake and its failure path, feedback parsing (rpm, missing rpm, bad JSON), the command round-trip (success, statusless, malformed, rejected), the speed-only mode gate, `stop()` zeroing every motor, and every path logging through the per-instance loggers |
| `test_maxon_hardware.py` | The EPOS driver on a fake command library: setup resolving the port the library reports over the tty-derived hint, opening, fault clearing and enabling; the activation call each mode makes; normalized commands scaled and clipped to integer RPM and mA; feedback read from the device; `wait=True` converging and timing out; `stop()` commanding zero while `close()` disables and releases. Missing library, no device, and a refused open each fail with their own error. |

**Note:** `test_myactuator_hardware.py` requires a Kvaser CAN interface
and a MyActuator device. It is auto-marked `live_hw` and skipped unless
`FLOWGAMES_RUN_HW_TESTS=1` is set or `-m live_hw` is selected.

## Simulation tests

| File | What it tests |
|---|---|
| `test_actuator_commands.py` | Simulated actuator command semantics, initial feedback shape, round-trip dict commands, defensive copying, stop() clearing, range enforcement |
| `test_units.py` | The shared command/feedback unit convention (`flowgames.actuation.units`): `overlay_scales` on the native and normalized axes, cap validation, and the guard that every sim speed backend (Maxon, MyActuator) reports feedback in the hardware unit (RPM) so the scales hold on both backends without branching (issue #173). |
| `sim/test_sim_backends.py` | The per-model sim backends stand in for their hardware: Maxon's single-motor feedback in RPM (with repeat-read stability) and three accepted modes, Apisqueen's `n_actuators` array and speed-only mode, and MyActuator's CAN-id addressing -- positional keys remapped through `motor_ids`, out-of-range positions dropped, and feedback reported in RPM per motor. |
| `sim/test_channel_payload.py` | The payload a sim actuator pushes to the water channel: the base id-sorted value list, and MyActuator's override -- the complete physical output (RPM keyed by CAN id) so a team's subset push cannot erase the other teams' motors -- through both `_channel_payload` and the real RPC coupling. |
| `sim/test_kstx06plus_foil.py` | The simulated KSTX06plus's foil geometry: seven joint angles to the chord, the span and 101 unit-chord profile points, matching the reference shapes pose by pose (in `tests/support/kstx06plus_foil_reference.py`); the setup's 125 mm neutral chord; the skin's 86 mm span; the profile closing at (1, 0); and anything but seven finite angles refused |
| `sim/test_kstx06plus_actuator.py` | The simulated KSTX06plus twin: at rest on neutral before any command; a command settling on `u * max_angle_deg` geometric degrees (positional or node-keyed); each joint ramping within its own velocity and acceleration limits; a key naming no joint raising; a bounded `wait=True`; a `joint_signs` unlike the foil's mounting, or a joint count other than seven, refused; position mode only. Through a real in-process channel server: the neutral foil pushed first, one push per tick while moving and none while still, each push the foil geometry at its joint angles, and `stop()` ramping back to neutral then going quiet; uncoupled, it moves and pushes nothing |

## Shared actuation tests

Files at `tests/units/actuation/shared/` cover code that several actuator
backends share. It is pure arithmetic, so no hardware or fake bus is needed.

| File | What it tests |
|---|---|
| `shared/test_trajectory.py` | The online trajectory generator, one joint at a time: random target streams never break the velocity or acceleration limit, at several agent rates and tick lengths; the setpoint never leaves the range of the targets it was given; a fixed target is reached exactly, never passed, and held; a target change mid-move keeps velocity continuous and ends exactly on the new target; from rest, a fixed target follows the LSPB triangle or trapezoid; zero, negative or non-finite limits are refused |
