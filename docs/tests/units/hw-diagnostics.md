# Hardware-diagnostics tooling tests

`tests/units/hw_diagnostics/` holds ordinary unit tests for the
hardware-diagnostics *tooling* shared by the manual scripts in
`tests/hw_diagnostics/` (see
[diagnostics and manual tests](../diagnostics.md)). These run on every
`pytest` invocation and need no hardware. The dashboard's tests live in
[`tests/units/dashboard/`](dashboard.md), mirroring
`src/flowgames/dashboard/`.

| File | What it tests |
|---|---|
| `test_harness.py` | The harness's full-series data recording: `log_series` emits one histogram event carrying every sample, persists the verbatim array, and never replays per-sample scalars |
| `test_local_config.py` | The machine-local config overlay ([docs](../../hw_diagnostics/local-config.md)): deep-merge semantics, null-sentinel handling, the load-time error for unset local keys, and that `local.yaml.example` covers every sentinel in the committed configs |
| `test_detect_port_utils.py` | The detect-port tooling's `patch_config_port` helper: rewrites the consumer's actual port key, preserves header comments, and rejects unsupported extensions |
| `test_gsv_amplifier_listing.py` | The GSV amplifier listing (`detect_port.gsv_amplifiers`, the `local.yaml` serial-discovery step): `list_amplifiers` pins the amplifier's USB identity, `detect_port` stays its ports-only view, the script prints one `serial data-port` line per amplifier and fails loudly when none is connected |
| `test_vision.py` | Optional dependencies in the vision hardware diagnostic |
| `test_multielementwing_actuator_bench.py` | Tests the multielementwing actuator bench script without hardware. Its helpers record each telemetry tick once, keep the feasible target inside the coordinate range, start the sweep check with the safe pose, measure how far and how many ticks the applied angle trails the target, and leave frames with an ADC error out of the force ranges. Its settings come from the committed `configs/multielementwing.yaml`, whose top-level values build the driver config with no unknown key, and whose port comes from the same `local.yaml` section as the node's. The `bands` section builds a valid driver config, and only coordinates with a band narrower than [0, 1] are visited. On the fake Teensy the bands block moves home before it tares, reaches both ends of every band and ends at home, and a band end the firmware refuses fails without being sent. A whole run against the fake Teensy passes every block and ends at the home pose, while `--no-motion`, a declined question or a refused sweep pose sends no target at all. |
| `test_multielementwing_bringup.py` | Tests the multielementwing bring-up script without hardware, using a fake data port, a fake clock and the values of the committed `configs/multielementwing.yaml`, whose stream arguments are the actuator's. The link gives each command a new sequence number, matches every reply to its command, keeps the telemetry that arrives while it waits, and sends a keepalive `PING` when it has been quiet for a quarter of the watchdog time. A setup that never answers or a serial error is reported as a failed check instead of crashing the script, while a single empty read is ignored and only empty reads lasting over a second count as an error. The stream statistics separate the Teensy's tick rate from lost frames. |

The harness tests also exercise both MyActuator diagnostic entry points
with fake devices: CAN channel selection, rejection of invalid timing and
sinusoid values, and peak-speed limits before motion.
