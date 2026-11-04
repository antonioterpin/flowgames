# Dashboard tests

`tests/units/dashboard/` covers the
[flowgames dashboard](../../hw_diagnostics/dashboard.md) web app
(`src/flowgames/dashboard/`).

| File | What it tests |
|---|---|
| `test_dashboard_autodetect.py` | Startup CAN motor auto-detection: a bus scan decides the myactuator motor set (label responders, add unlisted ones, hide silent ones); empty/failed scans leave the actuator out of the environment without taking the web server down; in sim `detect_nodes` probes nothing |
| `test_dashboard_layout.py` | What renders: `_build_layout` drops actuators with no motors, buckets the rest into the configured id-range groups (leftovers land in "other", empty groups are dropped), and passes the scan's hidden ids through for the panel note |
| `test_dashboard_wiring.py` | What runs: `build_plan` turns the detected config into the env's component/agent specs -- one torque node per resolved sensor (publish + log at the dashboard rate, sim paced gently), actuator nodes addressed by id or by count with feedback logging on, one command agent per actuator on its own RPC port with normalized caps from the native max and the `max_command` ceiling, the camera node on the production launcher config (estimator-derived flow shape, sim camera with a known flow, `log_full_s` pass-through), the observer's obs spec covering every plotted topic, and undetected/disabled nodes left out with their reason |
| `test_dashboard_agent.py` | The actuator-driving agent: `set_command` replaces one motor's sinusoid (unknown motors refused, negative amplitude/frequency floored), `zero_all` zeroes everything, the sampled command clamps to the cap instead of silently rescaling, the loop publishes actions at full rate while polling lifecycle separately and exits cleanly on `run_done`, and the command server is released even on a contract failure |
| `test_dashboard_poller.py` | The observer: only FRESH topics enter the plots (a re-polled value is not a sample), feedback rows carry the action echo converted to native units, NaN feedback becomes `null` before the JSON layer, feedback-less actuators plot their command echo, the composite uses the latest pair/flow but is capped at the UI rate, env lifecycle states map onto the UI badges (`ready` -> ok, `fatal` -> error with the message), and rate badges come from env-side arrival-count deltas |
| `test_dashboard_state.py` | Dashboard state retention, incremental cursor/history behavior, and bounded plot history |
| `test_dashboard_app.py` | The web app's own duties: slider values normalize by the motor's native max before the push to the actuator's agent (unknown actuators/motors refused, a dead agent surfaces as `ok: false` instead of an exception), the stop endpoint fans `zero_all` over every agent, `/api/state` serves NaN-free snapshots, pre-env statuses seed off/missing/starting, a failed env setup lands as an error badge on every spec'd node (the poller never starts), the session artifact publishes only under the W&B opt-in with the session directory as payload, teardown runs artifact -> env close -> reap -> logging shutdown exactly once, and `--log-full-s` arms both capture streams for one session |

Together these are the layers that keep absent hardware from ever showing
up as a dead panel, and that keep the dashboard's data plane identical to
the demos' (the environment's own nodes, logging, and RPC agents).
