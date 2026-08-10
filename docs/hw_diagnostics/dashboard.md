# FlowGames dashboard

A config-driven web dashboard over the **FlowGamesEnvironment**: it detects
what is connected, instantiates the same environment the demos and
experiments run -- every detected node (torque sensors, actuators, camera) in
its own process with its production launcher -- and serves a single-page UI:
sliding-window torque plots, per-motor sinusoid controls with an overlaid
commanded-vs-feedback plot, a live camera + flow stream, and a measured
topic rate and status badge per component.

It is an application: the code lives in `src/flowgames/dashboard/` (a sibling
of the `flowgames.viewer` Flask app), its committed configs live with the
diagnostics family in `tests/hw_diagnostics/configs/`, and it is the
all-in-one successor to the individual diagnostic scripts -- use it to drive
and watch the whole setup at once.

Architecturally the dashboard adds nothing to the data plane: the web app
polls the env as an async, non-acting observer agent at the configured UI
rate, while component publishers and W&B logging keep their independent full
rates. The expensive camera composite is also rendered only at the UI rate.
Each actuator is driven by its own agent process on the env's action RPC
plane -- a sine agent whose bias /
amplitude / frequency are set live over the agent's command RPC by the
page's sliders instead of fixed in config. Timing series, logging, and the
W&B run all come from the environment and its component nodes, so a
dashboard session has the same properties (and the same metric names) as a
demo run -- in sim, the behavior is identical.

The dashboard is **dynamic**: every node is enabled in the default config,
and whatever is not detected at startup simply does not show up. Detection
runs *before* the environment is wired: an absent node (Maxon unreachable, a
torque amplifier unplugged) is left out of the env, the frontend hides its
panel -- per-sensor card for torque -- and lists it in a compact "not
detected" strip at the top, with the reason on hover. A node that passes
detection but breaks afterwards is a real fault: the environment fails fast
and every node badge reports the error. Detection happens at startup -- after
replugging something, restart the dashboard.

## What this tests

- The full environment stack running concurrently -- each node in its own
  process, orchestrated exactly as in the demos and experiments.
- Live torque readings (one sliding-window plot per sensor).
- Per-motor sinusoid tracking on the CAN/EPOS motors (commanded vs feedback).
- Camera acquisition + flow estimation (image / flow magnitude / vorticity).
- That each node holds its configured publish rate (shown per component).

## Running

From the repository root:

```bash
./dashboard.sh          # default port 4321
./dashboard.sh 8000     # custom port
```

This is a shim over
[`scripts/afc-dashboard/run-dashboard.sh`](../../scripts/afc-dashboard/run-dashboard.sh)
-- one launcher for both layouts: it resolves the repo (checkout or guest
install), arbitrates the port (stops your own stale run; refuses to touch
someone else's), sets `GOGGLES_SOCKET`, and uses the repo `.venv` (falling
back to `uv run`). To give a guest user a read-only, run-only install with
the same launcher (`~/run-dashboard.sh`), see
[`scripts/afc-dashboard/install-afc-dashboard.sh`](../../scripts/afc-dashboard/install-afc-dashboard.sh).

The equivalent manual invocation:

```bash
# hardware
GOGGLES_SOCKET=/run/user/$(id -u)/gg-dash.sock TMPDIR=$HOME/uvtmp \
  uv run --extra dev python -m flowgames.dashboard.app \
  --config tests/hw_diagnostics/configs/dashboard.yaml --port 4321
```

Then open <http://localhost:4321> on the host machine. The server binds
`0.0.0.0`, so from another machine -- e.g. over **Tailscale** -- use the host's
IP instead of `localhost`: `http://<host-ip>:4321`. Tailscale addresses are in
the `100.x.y.z` range; find the host's with `tailscale ip -4`.

To run **without hardware**, set the simulation flag -- every node uses its sim
backend (simulated torque/actuators, a synthetic camera, no laser):

```bash
FLOWGAMES_SIM=true GOGGLES_SOCKET=/run/user/$(id -u)/gg-dash.sock \
  TMPDIR=$HOME/uvtmp uv run --extra dev python -m \
  flowgames.dashboard.app \
  --config tests/hw_diagnostics/configs/dashboard.yaml --port 4321
```

Arguments: `--config` (path to the layout YAML), `--host` (default `0.0.0.0`),
`--port` (default `8000`).

W&B is opt-in (same flag as the viewer demos): set
`FLOWGAMES_USE_WANDB=true` and the **environment** attaches its W&B
handler, exactly as in a demo run -- the dashboard adds no handler of its
own. The series are the component nodes' own: each actuator's
`command_speed` / `measured_speed` (native units) and
`timing/<node>/dt_pub_feedback_s`, each torque sensor's `torque_filtered`
and `timing/<node>/dt_pub_torque_s`, the camera's
`timing/camera/dt_pub_img_s` / `dt_pub_flow_s` / `flow_compute_time_s`,
the env's `timing/dt_on_<topic>_s` arrival intervals, the
hardware-failure logs, and -- when `log_full_s` is configured -- the
periodic PIV pairs and flow estimates. The environment does not recompute
`measurements/camera_images_*` or `measurements/camera_flow_*`: those global
array reductions duplicate camera-owned diagnostics and add work directly to
the subscription callback. Scalar torque/feedback/actions and all timing and
transport metrics remain complete. Independently of W&B, every
session leaves a local goggles log under `results/dashboard/<session>/`
(metrics as JSONL, captured payloads as media files). On shutdown that
directory is additionally uploaded byte-exact as a `dashboard-session`
W&B artifact, so the session's data can be pulled back from W&B for
postprocessing. The run identity is the session itself: the experiment is
`dashboard`, the training run is the session's start date and time, and
`backend` records hardware vs sim -- enough to find and compare manual
sessions when analyzing the data later. Without the flag the dashboard
is a live diagnostics page only, judged in the browser and the
terminal.


For the dashboard session identified by `training_run=<session>`, the artifact
is attached to the scope run named exactly `run-flowgames.dashboard` (not
`run-flowgames.episode0.dashboard`). After graceful Ctrl-C, open that run's
**Artifacts / Logged artifacts** and select `dashboard-<session>:v0` (type
`dashboard-session`). Periodic camera renderings are in the separate
`run-flowgames.episode0.camera` scope run. The session stamp matches
`results/dashboard/<session>/`.


To see what a session recorded, run the inspector from the directory the
session wrote to:

```bash
uv run python scripts/inspect_dashboard_session.py            # newest
uv run python scripts/inspect_dashboard_session.py --session results/dashboard/<session>
```

It prints the captured payload counts, each `timing/` series with its
median and 95th percentile, and each scope's step sequence. A step
number that never appears is an emission the goggles handlers dropped
(they drop any step arriving below the highest one seen on that scope),
so it is data missing from both the session log and W&B; the script
exits non-zero when it finds one.

```{note}
Stop the server with `Ctrl-C` (or `kill`, i.e. `SIGTERM`). Either triggers
the environment's graceful shutdown -- every node process is stopped and
joined so its teardown runs (motors zeroed, laser disabled), then a
force-kill sweep guarantees nothing orphans. A hard `kill -9` (`SIGKILL`)
skips that, leaving motors spinning / the laser lit, so avoid it.
```

## Configuration

The dashboard is entirely driven by a YAML layout file
(`tests/hw_diagnostics/configs/dashboard.yaml`). Each section can be turned
off with `enabled: false`; every enabled (and detected) node becomes one
component of the environment, in its own process. The component configs it
points at (`torque_sensor.yaml`, `myactuator.yaml`, …) are the same ones the
standalone diagnostics use. Each section's `sampling_hz` applies identically on
hardware and in simulation; change the YAML value to override it.

Machine-local values (the torque amplifier serials, the calibration
homography, port pins) are **not** in these committed files: they come from
the git-ignored overlay `local.yaml`, layered
over every config the dashboard loads. On a fresh install, set that up first -- see
[local configuration](local-config.md); a node whose local values are
still unset reports `missing` with the fix in its not-detected entry and the
server terminal.

### Top level

| key              | meaning                                                  |
| ---------------- | -------------------------------------------------------- |
| `title`          | Page title.                                              |
| `pull_hz`        | The in-process observer's env pull rate (Hz).              |
| `ui_hz`          | Browser refresh and camera-composite render rate (Hz).     |
| `window_seconds` | Sliding-window time span shared by **all** plots.        |

The CLI `--topic-hz N` overrides torque, every actuator feedback/command
loop, and both camera streams for one session on either backend. Without it,
the YAML `sampling_hz` values apply.

### `torque`

```yaml
torque:
  enabled: true
  sampling_hz: 30             # hardware and simulation publish rate
  sensors:                # one card + plot per entry; add as many as you have
    - name: torque_1
      config: src/experiments/shared/configs/torque_sensor.yaml
      serial: "25456341"  # pin by USB serial (stable across replug)
    - name: torque_2
      config: src/experiments/shared/configs/torque_sensor.yaml
      serial: "24364234"
```

- `sampling_hz` -- the publish rate of each torque node on either backend.
  The sensor itself samples at the node config's `measure_hz` (1000 Hz on
  hardware) with the configured filter chain -- the same production torque
  node the experiments run.
- `sensors` -- one entry per amplifier, each its own env component. Resolve
  each amplifier one of three ways (checked in order): `port: /dev/ttyUSBx`
  pins an exact tty (not stable across replug), `serial: "…"` pins by USB
  serial number (stable -- preferred), `detect_port: true` assigns amplifiers
  by slot order (fragile if the order swaps). A sensor that cannot be
  resolved reports `missing`, its card is hidden, and the env runs without
  it. Readings are shown raw (N·m).

### `actuators`

A list; each entry is one actuator and its motors.

```yaml
actuators:
  - name: myactuator                  # maxon | apisqueen | myactuator
    enabled: true
    config: tests/hw_diagnostics/configs/myactuator.yaml
    detect_channel: true              # CAN channel (myactuator); else
                                      # detect_port
    sampling_hz: 30                       # hardware and simulation loop
    groups:                           # optional id-range sub-sections
      - {label: "cylinders", motor_label: "cylinder", min: 1, max: 18}
    motors:
      - {id: 1, label: "cylinder 1"}  # id is the CAN/EPOS node id
```

- `detect_channel` / `detect_port` -- auto-resolve the CAN channel (myactuator)
  or serial port (maxon, apisqueen). For maxon the picked tty is only a hint;
  the real EPOS port is resolved from the library.
- `groups` *(optional)* -- split the panel into sub-sections by motor id range;
  each entry `{label, motor_label, min, max}` renders one titled section and
  motors whose id falls outside every range land in a trailing "other" section
  (empty sections are hidden, ids sort within their section). This composes
  with `detect_motors`: whatever the scan finds is bucketed by id, so the
  myactuator convention -- ids 1-18 cylinders, 19-24 propellers, 25-30 seeding
  device, above 30 other -- holds no matter which motors are powered.
  Actuators without `groups` keep the single flat grid.
- `detect_motors` *(optional, myactuator only)* -- scan the CAN bus at startup
  and let it decide the motor set: the `motors` entries label the ids that
  reply, ids that reply without an entry get a card labeled from their group's
  `motor_label` (`motor <id>` when no group matches), and
  configured ids that do not reply are hidden (the panel notes them) so the
  dashboard runs with the motors that are actually present. Two probe passes
  guard against a transient miss. A failed or empty scan hides the whole
  actuator -- nothing detected, nothing shown -- with the reason in the
  not-detected strip and, for bus faults, a checklist in the server log (see
  [MyActuator troubleshooting](myactuator.md#troubleshooting-linux)). Skipped
  in simulation.
- `sampling_hz` -- the actuator's command and feedback rate: its dashboard agent
  publishes one action per period on the env's action plane, and the node
  publishes feedback at the same rate.
- `motors` -- one card each. For the CAN/EPOS motors `id` is the device node id;
  for a positional ESC (apisqueen) it is the 0-based index. Each card exposes
  independent `bias` / `amplitude` / `freq` inputs; the slider values are
  pushed over the agent's command RPC and the motor tracks
  `clip(bias + amplitude·sin(2π·freq·t))` clamped to its max.
- `max_command` *(optional)* -- a safety ceiling on the commanded value (in the
  actuator's native units). It bounds both the clamp and the UI scale, e.g.
  `0.25` limits the apisqueen propellers to a quarter throttle. The command is
  normalized by the actuator's own max, not this cap.
- `feedback` *(optional, default `true`)* -- set `false` for actuators whose
  feedback unit differs from their command (the apisqueen ESC reports RPM but
  is commanded a throttle fraction), so the plot shows the command only instead
  of a meaningless overlay.

### `camera`

```yaml
camera:
  enabled: true
  config: src/experiments/shared/configs/camera_optolution.yaml
  flow_estimator: tests/hw_diagnostics/configs/flow_estimator.yaml
  detect_port: true       # laser (hardware only)
  sampling_hz: 30             # hardware and simulation publish rate
  sim_config:             # used under FLOWGAMES_SIM=true (CameraSim, no laser)
    image_shape: [256, 256]
    seeding_density_range: [0.02, 0.04]
    diameter_ranges: [[2, 4]]
    intensity_ranges: [[120, 255]]
```

- `config` / `flow_estimator` -- the camera and flow-estimator configs (shared
  with the vision diagnostic).
- `detect_port` -- auto-detect the laser serial port (hardware only).
- `sampling_hz` -- the camera node's publish rate for both streams (the image
  pair and the flow estimate); the composite re-renders on each fresh flow.
  Acquisition stays decoupled inside the node (its grab worker drains the
  camera at the sensor's own pace); the camera badge shows the published
  image rate.
- `sim_config` -- synthetic-camera parameters used only under `FLOWGAMES_SIM`.
- `log_full_s` *(optional)* -- periodic full-payload capture of the PIV
  pair and the flow estimate, seconds per stream (e.g.
  `{image: 10.0, flow: 10.0}`), handled by the environment's camera node
  itself. Due captures are emitted through goggles:
  the pair as image events (`camera/image1`, `camera/image2`), the flow
  as a vector field (`camera/flow`). The session's local storage
  persists them under `results/dashboard/<session>/` -- images as files,
  the flow as raw `.npy` -- for postprocessing, and with the W&B opt-in
  the run shows the renderings and receives the session directory as an
  artifact on shutdown. The `<session>` stamp equals the run's
  `training_run`, so files and run correlate. Off by default;
  `--log-full-s <seconds>` sets both streams for one session without
  touching the config (`0` disables).

## Notes

- **Status vocabulary** per node: `online` (green) once the env reports the
  component ready, `starting` while it comes up, `error: …` (a detected node
  failed -- the env fails fast and the badge carries the reason), `off`
  (disabled in config or terminated), and `missing` (not detected at startup
  -- the panel is hidden and the node appears in the "not detected" strip,
  reason on hover). Node lifecycle also prints to the server terminal
  (the env's `ready` / `fatal` component reports).
- **Stop all** zeroes every motor command immediately.
- The camera stream shows three panels: grayscale image, flow magnitude, and
  vorticity.
```
