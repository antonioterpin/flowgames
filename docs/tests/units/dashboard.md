# Dashboard tests

`tests/units/dashboard/` covers the
[flowgames dashboard](../../hw_diagnostics/dashboard.md) web app
(`src/flowgames/dashboard/`).

| File | What it tests |
|---|---|
| `test_dashboard_autodetect.py` | Startup CAN motor auto-detection: a bus scan decides the myactuator motor set (label responders, add unlisted ones, hide silent ones); empty/failed scans hide the actuator without taking the web server down |
| `test_dashboard_layout.py` | What renders: `_build_layout` drops actuators with no motors, buckets the rest into the configured id-range groups (leftovers land in "other", empty groups are dropped), and passes the scan's hidden ids through for the panel note |
| `test_dashboard_workers.py` | What runs and what it reports: `_start_workers` spawns nothing for a motorless actuator and reports `missing` with the reason, `Worker.run` classifies setup failures as `missing` (frontend hides them) but post-setup failures as `error` (hardware that broke stays visible), every worker loop refuses to run before setup, the actuator worker plots feedback in native units through the shared `flowgames.actuation.units` scales without re-scaling by the motor max (issue #173), the app's W&B handler attaches only under the `FLOWGAMES_USE_WANDB` opt-in (to the configured project on the `flowgames` scope), the torque/actuator workers stream their samples as goggles metrics in the component naming convention (`torque_raw`, per-motor `commanded_speed`/`measured_speed`, loop intervals under `timing/`), the camera worker's `log_full_s` capture arms then fires once per period and emits the raw arrays through goggles (the pair as image events, the flow as a vector field, session clock stamped), the app attaches the session's local storage handler under `results/dashboard/<session>/`, the shutdown path registers that directory as a `dashboard-session` W&B artifact (path-mapping payload, only under the opt-in and only when the log exists), the `--log-full-s` flag sets both capture streams for one session (0 disables, absent keeps the config, no camera section is left alone), a loop's pacer sleeps the remainder of its period rather than a full period after the work (so the configured rate is reachable) and drops missed slots after an overrun, an actuator on hardware resolves its detected CAN channel or port into the config instead of keeping the configured default, two threads of one worker dispatch their steps in order (an inverted step is dropped by the handlers and its event lost), and a sim end-to-end run produces the composite, the display timings, and the capture events |

Together these are the three layers that keep absent hardware from ever
showing up as a dead panel.
