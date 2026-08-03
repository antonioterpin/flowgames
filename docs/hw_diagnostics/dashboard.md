# FlowGames dashboard

A config-driven web dashboard that runs every enabled node (torque sensors,
actuators, camera) in its own background thread and serves a single-page UI:
sliding-window torque plots, per-motor sinusoid controls with an overlaid
commanded-vs-feedback plot, a live camera + flow stream, and a measured loop
frequency and status badge per component.

It lives in `tests/hw_diagnostics/dashboard/` and is the all-in-one successor
to the individual diagnostic scripts — use it to drive and watch the whole
setup at once.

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
  uv run --extra dev python -m tests.hw_diagnostics.dashboard.app \
  --config tests/hw_diagnostics/dashboard/configs/dashboard.yaml --port 4321
```

Then open <http://localhost:4321> on the host machine. The server binds
`127.0.0.1` by default; reaching it from another machine — e.g. over
**Tailscale** — requires binding the network explicitly with a token
(`--host 0.0.0.0 --token <secret>`), then using the host's IP instead of
`localhost`: `http://<host-ip>:4321`. Tailscale addresses are in the
`100.x.y.z` range; find the host's with `tailscale ip -4`. The launcher
scripts (`./dashboard.sh`, `~/run-dashboard.sh`) do the bind + token setup
automatically — see [Security](#security).

To run **without hardware**, set the simulation flag — every node uses its sim
backend (simulated torque/actuators, a synthetic camera, no laser):

```bash
FLOWGAMES_SIM=true GOGGLES_SOCKET=/run/user/$(id -u)/gg-dash.sock \
  TMPDIR=$HOME/uvtmp uv run --extra dev python -m \
  tests.hw_diagnostics.dashboard.app \
  --config tests/hw_diagnostics/dashboard/configs/dashboard.yaml --port 4321
```

Arguments: `--config` (path to the layout YAML), `--host` (default
`127.0.0.1`; a non-loopback bind requires a token), `--port` (default
`8000`), `--token` (shared secret for the motor-command routes; falls back
to the `FLOWGAMES_DASHBOARD_TOKEN` environment variable, the flag winning
when both are set).

```{note}
Stop the server with `Ctrl-C` (or `kill`, i.e. `SIGTERM`). Either triggers a
graceful shutdown that stops **and joins** every worker so its teardown runs —
motors are zeroed and the laser is disabled. A hard `kill -9` (`SIGKILL`) skips
that, leaving motors spinning / the laser lit, so avoid it.
```

## Security

The mutating routes (`POST /api/actuators/<name>/<id>`, `POST /api/stop`)
spin physical motors, so network exposure is opt-in and token-guarded:

- **Loopback by default.** The server binds `127.0.0.1`; binding anything
  else requires passing `--host` explicitly.
- **Token on the mutating routes.** Configure a shared secret with
  `--token` or `FLOWGAMES_DASHBOARD_TOKEN` (the flag wins). Requests must
  then send `Authorization: Bearer <token>` or `X-Dashboard-Token:
  <token>`; the GET routes (page, `/api/state`, camera stream) stay open.
  With no token configured, a **non-loopback bind refuses to start**; a
  loopback bind runs tokenless (the local single-user case).
- **The served page embeds the token**, so the browser UI needs no manual
  setup — which also means anyone who can *load* the page can command the
  rig. The token defends against cross-site request forgery and stray
  scripts on the network, not against a hostile peer who can reach the
  port: control reachability itself (e.g. Tailscale ACLs).
- `run-dashboard.sh` (and its `./dashboard.sh` shim) binds `0.0.0.0` for
  Tailscale use and supplies `FLOWGAMES_DASHBOARD_TOKEN` — your value if
  set, else a fresh random token per run — via the environment, so it
  never appears in `ps` output.
- **Development server.** The dashboard runs on Flask's built-in Werkzeug
  server (no TLS, not hardened). It is a diagnostic tool for a trusted
  tailnet, not something to expose to an untrusted network.

## Configuration

The dashboard is entirely driven by a YAML layout file
(`configs/dashboard.yaml`). Each section can be turned off with
`enabled: false`; every enabled node is started in its own worker. The
component configs it points at (`torque_sensor.yaml`, `myactuator.yaml`, …) are
the same ones the standalone diagnostics use.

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
    detect_channel: true              # CAN channel (myactuator); else detect_port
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
