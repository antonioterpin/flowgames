# FlowGames dashboard

A config-driven web dashboard that runs every enabled node (torque sensors,
actuators, camera) in its own background thread and serves a single-page UI:
sliding-window torque plots, per-motor sinusoid controls with an overlaid
commanded-vs-feedback plot, a live camera + flow stream, and a measured loop
frequency and status badge per component.

It is a shipped app: the code lives in `src/flowgames/dashboard/` (a sibling
of the `flowgames.viewer` Flask app), its committed configs live with the
diagnostics family in `tests/hw_diagnostics/configs/`, and it is the
all-in-one successor to the individual diagnostic scripts — use it to drive
and watch the whole setup at once.

The dashboard is **dynamic**: every node is enabled in the default config,
and whatever is not detected at startup simply does not show up. A node whose
worker fails setup (Maxon unreachable, a torque amplifier unplugged, no
camera) reports `missing`; the frontend hides its panel — per-sensor card for
torque — and lists it in a compact "not detected" strip at the top, with the
reason on hover. A node that breaks **after** being online keeps its panel
with a red `error` badge: hardware that was there and died must stay visible,
only hardware that was never there disappears. Detection happens at startup —
after replugging something, restart the dashboard.

## What this tests

- All sensors and actuators running concurrently, each in its own worker.
- Live torque readings (one sliding-window plot per sensor).
- Per-motor sinusoid tracking on the CAN/EPOS motors (commanded vs feedback).
- Camera acquisition + flow estimation (image / flow magnitude / vorticity).
- That each loop holds its target rate (shown per component).

## Running

From the repository root:

```bash
./dashboard.sh          # default port 4321
./dashboard.sh 8000     # custom port
```

This is a shim over
[`scripts/afc-dashboard/run-dashboard.sh`](../../scripts/afc-dashboard/run-dashboard.sh)
— one launcher for both layouts: it resolves the repo (checkout or guest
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
`0.0.0.0`, so from another machine — e.g. over **Tailscale** — use the host's
IP instead of `localhost`: `http://<host-ip>:4321`. Tailscale addresses are in
the `100.x.y.z` range; find the host's with `tailscale ip -4`.

To run **without hardware**, set the simulation flag — every node uses its sim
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
`FLOWGAMES_USE_WANDB=true` to also stream the session to the
`FLOWGAMES_WANDB_PROJECT` project. The series follow the component
naming convention: per-motor `commanded_speed` / `measured_speed`
(native units) under the actuator node, each torque sensor's
`torque_raw`, per-node loop intervals under `timing/<node>/dt_loop_s`,
the hardware-failure logs, and -- when `log_full_s` is configured --
the periodic PIV pairs and flow estimates. Independently of W&B, every
session leaves a local goggles log under `results/dashboard/<session>/`
(metrics as JSONL, captured payloads as media files). On shutdown that
directory is additionally uploaded byte-exact as a `dashboard-session`
W&B artifact, so the session's data can be pulled back from W&B for
postprocessing. The run identity is the session
itself: the experiment is `dashboard`, the training run is the
session's start date and time, the metrics carry `node_id: dashboard`
with the `episodes` type (the component-logger convention), and
`backend` records hardware vs sim -- enough to find and compare manual
sessions when analyzing the data later. Without the flag the dashboard
is a live diagnostics page only, judged in the browser and the
terminal.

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
Stop the server with `Ctrl-C` (or `kill`, i.e. `SIGTERM`). Either triggers a
graceful shutdown that stops **and joins** every worker so its teardown runs —
motors are zeroed and the laser is disabled. A hard `kill -9` (`SIGKILL`) skips
that, leaving motors spinning / the laser lit, so avoid it.
```

## Configuration

The dashboard is entirely driven by a YAML layout file
(`tests/hw_diagnostics/configs/dashboard.yaml`). Each section can be turned
off with
`enabled: false`; every enabled node is started in its own worker. The
component configs it points at (`torque_sensor.yaml`, `myactuator.yaml`, …) are
the same ones the standalone diagnostics use.

Machine-local values (the torque amplifier serials, the calibration
homography, port pins) are **not** in these committed files: they come from
the git-ignored overlay `tests/hw_diagnostics/configs/local.yaml`, layered
over every config the dashboard loads. On a fresh install, set that up first -- see
[local configuration](local-config.md); a node whose local values are
still unset reports `missing` with the fix in its not-detected entry and the
server terminal.

### Top level

| key              | meaning                                                  |
| ---------------- | -------------------------------------------------------- |
| `title`          | Page title.                                              |
| `poll_hz`        | How often the browser polls `/api/state` (Hz).           |
| `window_seconds` | Sliding-window time span shared by **all** plots.        |

### `torque`

```yaml
torque:
  enabled: true
  rate_hz: 50             # sensor read rate
  sensors:                # one card + plot per entry; add as many as you have
    - name: torque_1
      config: tests/hw_diagnostics/configs/torque_sensor.yaml
      serial: "25456341"  # pin by USB serial (stable across replug)
    - name: torque_2
      config: tests/hw_diagnostics/configs/torque_sensor.yaml
      serial: "24364234"
```

- `rate_hz` — the display read rate. The worker sets the GSV stream to this
  rate (not the config's 1000 Hz) and drains the serial buffer each cycle, so
  it never backs up and freezes; a stalled stream auto-resyncs.
- `sensors` — one entry per amplifier. Resolve each amplifier one of three
  ways (checked in order): `port: /dev/ttyUSBx` pins an exact tty (not stable
  across replug), `serial: "…"` pins by USB serial number (stable —
  preferred), `detect_port: true` assigns amplifiers by slot order (fragile
  if the order swaps). A sensor that cannot be resolved reports `missing` and
  its card is hidden. Readings are shown raw (N·m).

### `actuators`

A list; each entry is one actuator and its motors.

```yaml
actuators:
  - name: myactuator                  # maxon | apisqueen | myactuator
    enabled: true
    config: tests/hw_diagnostics/configs/myactuator.yaml
    detect_channel: true              # CAN channel (myactuator); else
                                      # detect_port
    rate_hz: 30                       # command/feedback loop rate
    groups:                           # optional id-range sub-sections
      - {label: "cylinders", motor_label: "cylinder", min: 1, max: 18}
    motors:
      - {id: 1, label: "cylinder 1"}  # id is the CAN/EPOS node id
```

- `detect_channel` / `detect_port` — auto-resolve the CAN channel (myactuator)
  or serial port (maxon, apisqueen). For maxon the picked tty is only a hint;
  the real EPOS port is resolved from the library.
- `groups` *(optional)* — split the panel into sub-sections by motor id range;
  each entry `{label, motor_label, min, max}` renders one titled section and
  motors whose id falls outside every range land in a trailing "other" section
  (empty sections are hidden, ids sort within their section). This composes
  with `detect_motors`: whatever the scan finds is bucketed by id, so the
  myactuator convention — ids 1–18 cylinders, 19–24 propellers, 25–30 seeding
  device, above 30 other — holds no matter which motors are powered.
  Actuators without `groups` keep the single flat grid.
- `detect_motors` *(optional, myactuator only)* — scan the CAN bus at startup
  and let it decide the motor set: the `motors` entries label the ids that
  reply, ids that reply without an entry get a card labeled from their group's
  `motor_label` (`motor <id>` when no group matches), and
  configured ids that do not reply are hidden (the panel notes them) so the
  dashboard runs with the motors that are actually present. Two probe passes
  guard against a transient miss. A failed or empty scan hides the whole
  actuator — nothing detected, nothing shown — with the reason in the
  not-detected strip and, for bus faults, a checklist in the server log (see
  [MyActuator troubleshooting](myactuator.md#troubleshooting-linux)). Skipped
  in simulation.
- `rate_hz` — how fast the worker applies the command and reads feedback.
- `motors` — one card each. For the CAN/EPOS motors `id` is the device node id;
  for a positional ESC (apisqueen) it is the 0-based index. Each card exposes
  independent `bias` / `amplitude` / `freq` inputs and the motor tracks
  `clip(bias + amplitude·sin(2π·freq·t))` clamped to its max.
- `max_command` *(optional)* — a safety ceiling on the commanded value (in the
  actuator's native units). It bounds both the clamp and the UI scale, e.g.
  `0.25` limits the apisqueen propellers to a quarter throttle. The command is
  normalized by the actuator's own max, not this cap.
- `feedback` *(optional, default `true`)* — set `false` for actuators whose
  feedback unit differs from their command (the apisqueen ESC reports RPM but
  is commanded a throttle fraction), so the plot shows the command only instead
  of a meaningless overlay.

### `camera`

```yaml
camera:
  enabled: true
  config: tests/hw_diagnostics/configs/vision.yaml
  flow_estimator: tests/hw_diagnostics/configs/flow_estimator.yaml
  detect_port: true       # laser (hardware only)
  rate_hz: 5              # flow-estimate / display rate
  sim_config:             # used under FLOWGAMES_SIM=true (CameraSim, no laser)
    image_shape: [256, 256]
    seeding_density_range: [0.02, 0.04]
    diameter_ranges: [[2, 4]]
    intensity_ranges: [[120, 255]]
```

- `config` / `flow_estimator` — the camera and flow-estimator configs (shared
  with the vision diagnostic).
- `detect_port` — auto-detect the laser serial port (hardware only).
- `rate_hz` — the **display** rate (flow estimate + JPEG). Acquisition is
  separate: a dedicated grab thread drains the camera as fast as it delivers
  frames, so the buffer never overflows and drops frames; the displayed
  acquisition rate (the camera badge) tells you whether it is keeping up.
- `sim_config` — synthetic-camera parameters used only under `FLOWGAMES_SIM`.
- `log_full_s` *(optional)* — periodic full-payload capture of the PIV
  pair and the flow estimate, seconds per stream (e.g.
  `{image: 10.0, flow: 10.0}`), the `log_full_s` convention of the
  environment's camera node. Due captures are emitted through goggles:
  the pair as image events (`camera/image1`, `camera/image2`), the flow
  as a vector field (`camera/flow`). The session's local storage
  persists them under `results/dashboard/<session>/` — images as files,
  the flow as raw `.npy` — for postprocessing, and with the W&B opt-in
  the run shows the renderings and receives the session directory as an
  artifact on shutdown. The `<session>` stamp equals the run's
  `training_run`, so files and run correlate. Off by default;
  `--log-full-s <seconds>` sets both streams for one session without
  touching the config (`0` disables).

## Notes

- **Status vocabulary** per node: `online` (green), `starting`, `warn: …`
  (transient trouble, stays visible), `error: …` (broke after being online,
  stays visible with a red badge), and `missing` (not detected at setup — the
  panel is hidden and the node appears in the "not detected" strip, reason on
  hover). Worker startup also prints to the server terminal
  (`[dashboard] <node>: online` / `NOT DETECTED (…)`).
- **Stop all** zeroes every motor command immediately.
- The camera stream shows three panels: grayscale image, flow magnitude, and
  vorticity.
```
