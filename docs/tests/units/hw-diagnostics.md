# Hardware-diagnostics tooling tests

`tests/units/hw_diagnostics/` holds ordinary unit tests for the
hardware-diagnostics *tooling* — chiefly the
[diagnostics dashboard](../../hw_diagnostics/dashboard.md). Unlike the
manual scripts in `tests/hw_diagnostics/` (see
[diagnostics and manual tests](../diagnostics.md)), these run on every
`pytest` invocation and need no hardware.

| File | What it tests |
|---|---|
| `test_dashboard_autodetect.py` | Startup CAN motor auto-detection: a bus scan decides the myactuator motor set (label responders, add unlisted ones, hide silent ones); empty/failed scans hide the actuator without taking the web server down |
| `test_dashboard_dynamic.py` | Dashboard lifecycle and hide-what-is-not-detected behavior: `_build_layout` drops empty actuators, `_start_workers` reports `missing`, and `Worker.run` classifies setup failures as `missing` but post-setup failures as `error` |
| `test_local_config.py` | The machine-local config overlay ([docs](../../hw_diagnostics/local-config.md)): deep-merge semantics, null-sentinel handling, the load-time error for unset local keys, and that `local.yaml.example` covers every sentinel in the committed configs |
| `test_vision.py` | Optional dependencies in the vision hardware diagnostic |
