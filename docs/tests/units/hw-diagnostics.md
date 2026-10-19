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
| `test_vision.py` | Optional dependencies in the vision hardware diagnostic |
| `test_multielementwing_bringup.py` | Tests the multielementwing bring-up script without hardware, using a fake data port and a fake clock. The link gives each command a new sequence number, matches every reply to its command, keeps the telemetry that arrives while it waits, and sends a keepalive `PING` when it has been quiet for a quarter of the watchdog time. A setup that never answers or a serial error is reported as a failed check instead of crashing the script, while a single empty read is ignored and only empty reads lasting over a second count as an error. The stream statistics separate the Teensy's tick rate from lost frames. |
