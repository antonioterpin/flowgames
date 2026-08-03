# Dashboard tests

`tests/units/dashboard/` covers the
[flowgames dashboard](../../hw_diagnostics/dashboard.md) web app
(`src/flowgames/dashboard/`).

| File | What it tests |
|---|---|
| `test_dashboard_autodetect.py` | Startup CAN motor auto-detection: a bus scan decides the myactuator motor set (label responders, add unlisted ones, hide silent ones); empty/failed scans hide the actuator without taking the web server down |
| `test_dashboard_dynamic.py` | Dashboard lifecycle and hide-what-is-not-detected behavior: `_build_layout` drops empty actuators, `_start_workers` reports `missing`, and `Worker.run` classifies setup failures as `missing` but post-setup failures as `error` |
