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

The harness tests also exercise both MyActuator diagnostic entry points
with fake devices: CAN channel selection, rejection of invalid timing and
sinusoid values, and peak-speed limits before motion.
