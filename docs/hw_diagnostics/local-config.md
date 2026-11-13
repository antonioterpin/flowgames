# Local configuration (local.yaml)

The committed diagnostics configs describe the *hardware family* (protocols,
rates, safety limits); everything that identifies *your* tabletop water
channel and the machine driving it -- amplifier serial numbers, the camera
calibration homography, serial-port assignments, vendor library paths --
lives in one git-ignored overlay file:

```
local.yaml     # your machine, never committed
local.yaml.example  # committed template
```

Every diagnostic (and the [dashboard](dashboard.md)) loads its config through
`load_local_config` in `tests/hw_diagnostics/_harness.py`, which layers the
overlay on top of the committed file. In the committed configs those
machine-local keys are `null` sentinels; a script that needs one and finds it
unset fails at load time with:

```
Local value 'camera_optolution.camera_config.laser_port' for this tabletop water
channel is not set. Copy local.yaml.example (repository root) to
local.yaml and fill it in -- see docs/hw_diagnostics/local-config.md.
```

(In the dashboard, an unset local key shows the same message in the node's
"not detected" entry and the server terminal instead of taking the server
down.)

## Fresh-install walkthrough

1. **Copy the template** (from the repo root):

   ```bash
   cp local.yaml.example local.yaml
   ```

2. **Walk the components below in order** -- the same order as the
   per-component checks in §1 of the
   [manual testing procedure](../guides/manual-testing.md) -- and fill in
   each value with its discovery command. Every discovery command is a
   checked-in diagnostic entry point, and each section states what the
   command touches: most only enumerate USB identities (no port is
   opened), the laser detection probes candidate ports with a command,
   and the calibration drives the camera + laser. Values for hardware
   your setup does not have can stay at the placeholder -- they are only
   validated when something actually consumes them.

3. **Verify without hardware.** Run the dashboard under
   `FLOWGAMES_SIM=true` (see [dashboard](dashboard.md)) and confirm every
   filled-in value is picked up before anything physical is powered.

The example file carries the same guidance as per-key comments, so the
template is self-describing.

## Torque sensors -- GSV-3USB amplifiers

Component doc: [torque sensor](torque-sensor.md).

| Key | What it is |
| --- | --- |
| `dashboard.torque.sensors[*].serial` | USB serial number pinning each amplifier to its named sensor entry (stable across replug, unlike `/dev/ttyUSB*`) |
| `torque_sensor.port` | Fallback data port for the standalone torque diagnostic, used only without `--detect-port`/`--port` |

List the connected amplifiers -- one `serial data-port` line each;
enumeration only, it never opens a port:

```bash
uv run --no-sync flowgames-gsv-amplifiers
```

Repeat one `sensors` entry per amplifier (lists are replaced whole, see
[layering semantics](#layering-semantics)). Which physical sensor is which
serial is decided by the two-sensor liveness check in §1.1 of the manual:
load one sensor and watch which column moves. Prefer `--detect-port` at run
time over pinning `torque_sensor.port` -- tty numbering is not stable
across replug (`uv run --no-sync flowgames-detect-torque` if you fill it in anyway;
that detection also only enumerates).

## Cylinder motor -- Maxon EPOS2 (setup v0)

Component doc: [Maxon cylinder actuation](maxon-actuation.md).

| Key | What it is |
| --- | --- |
| `maxon.epos_library_path` | Absolute path to Maxon's proprietary EPOS Command Library |

Install the vendor library with
`sudo scripts/install-epos-library.sh EPOS-Linux-Library-En.zip` (it
prints this key's value; details in the component doc), or find an
existing install with:

```bash
ls /opt/EposCmdLib_*/lib/x86_64/libEposCmd.so.*
```

Without the library, every setup-v0 Maxon run fails at load time; a machine
that only drives the CAN setup can leave this at the placeholder.

## Propellers -- Apisqueen ESC (setup v0)

Component doc: [Apisqueen actuation](apisqueen-actuation.md).

| Key | What it is |
| --- | --- |
| `apisqueen.port` | Serial port of the ESC (an STM32 virtual COM port) |

```bash
ls /dev/ttyACM*
```

Or leave it to the diagnostic's `--detect-port`, which resolves the port by
USB identity.

## CAN motors -- MyActuator (setup v1)

Component doc: [MyActuator CAN motors](myactuator.md).

**No required `local.yaml` key.** Enumerate adapters without sending CAN
frames:

```bash
uv run --no-sync flowgames-myactuator channels
```

The dashboard and diagnostics with `--detect-channel` choose the first
physical adapter. This does not probe motors. For multiple adapters, pin
the intended channel and disable automatic channel selection in the caller:

See the [configuration source](../../local.yaml.example) for the current fields and settings.

Motor IDs belong to the experiment configs. The CLI `scan` command and
dashboard startup scan discover responsive IDs using zero-speed commands;
use an idle bus with no other motor controller. `read-id` and `set-id`
are provisioning tools that require a single powered motor.

Follow the [component walkthrough](myactuator.md#first-checks-and-expected-results)
for adapter, motor-inventory, and motion checks. If no adapter enumerates,
follow its driver checks before installing or rebinding system drivers.

## Foil joints -- KSTX06plus (setup v1)

The `kstx06plus` section supplies machine defaults for the foil actuator.
See [CAN channels](can-channels.md) for channel selection and
[foil preflight](foil-preflight.md) for operating checks.

| Key | Meaning |
| --- | --- |
| `max_angle_deg` | Joint travel in degrees: a scalar or one value per configured joint. Values must be positive and within `JOINT_ANGLE_LIMIT_DEG`. |
| `wall_limit_mm` | Maximum lateral displacement of the final link tip. A configured limit must be positive and within `WALL_LIMIT_CEILING_MM`. Targets beyond it are scaled uniformly toward neutral. |

Defaults are defined in `src/experiments/shared/configs/kstx06plus.yaml` and
`ActuatorConfigKstx06Plus`. The limit applies at every joint range and requires
all foil joints. It checks clearance at each target pose.

A foil-control run can override these defaults with `+foil.max_angle_deg=`
and `+foil.wall_limit_mm=`. An explicit `+foil.wall_limit_mm=null` disables the
constraint for that run; a null in the local overlay leaves the shared
default in place. Invalid settings fail before the processes start.

## Multielement wing -- Teensy data port

The bench scripts and the node with `detect_port: false` use the same
machine-local data port. Keep this separate from the Teensy's other USB
serial interface.

| Key | What it is | How to discover it |
| --- | --- | --- |
| `multielementwing.port` | Data port of the multielementwing setup's Teensy, the second of its two USB serial ports; the bench scripts use it, and the multielementwing node with `detect_port: false` | `uv run python -m tests.hw_diagnostics.multielementwing.protocol_bringup --list-ports`; or pass `--port` to the diagnostics |

List the available data ports, or pass `--port` directly to either bench
script:

```bash
uv run python -m tests.hw_diagnostics.multielementwing.protocol_bringup --list-ports
```

## Camera + laser -- PIV vision

Component doc: [vision](vision.md).

| Key | What it is |
| --- | --- |
| `camera_optolution.camera_config.laser_port` | Serial port of the PIV laser |
| `camera_optolution.camera_config.homography` | Image-rectification matrix from the AprilTag camera calibration |
| `camera_optolution.camera_config.camera_id` | Model or serial of the PIV camera when several Basler cameras are attached (unset: the first one listed) |
| `camera_optolution.camera_config.gain` | Camera gain in dB, fixed with auto gain off (unset: the camera keeps its current gain); a value outside the camera's range refuses to start |
| `camera_optolution.camera_config.illumination` | `led` when an LED on the camera's Line1/Line2 replaces the laser (with `triggered_mode: false`); see [vision](vision.md#led-in-place-of-the-laser) |

The laser port is normally resolved at launch (the dashboard sets
`detect_port: true`; the vision diagnostic takes `--detect-port`). To pin it
instead, `uv run --no-sync flowgames-detect-laser` --
**this detection probes candidate ports by sending a laser command**, so run
it only when nothing else owns the serial ports.

The homography comes from the calibration workflow, which **drives the
camera and the laser** (print the AprilTag board first; see "Vision --
camera + laser" in the manual):

```bash
uv run --no-sync flowgames-calibrate
```

It writes `homography` -- and the matching `offset_x`/`offset_y`,
`image_width`/`image_height` crop and `rectified_width`/`rectified_height`
output dimensions -- into
`src/flowgames/vision/optolution/calibration/vision.yaml`; copy these fields
together into `camera_optolution.camera_config` here. Alternatively, run
`uv run --no-sync flowgames-calibrate --apply-local` to update that section
in the existing `local.yaml` (or `FLOWGAMES_LOCAL_CONFIG` override).

## Layering semantics

- **One section per config.** Each top-level `local.yaml` section is named
  after the config it overlays: `camera_optolution` -> the shared camera file,
  `dashboard` -> `configs/dashboard.yaml`, and so on. For
  dashboard sub-configs the section is the config file's stem, so a custom
  `config:` path named `maxon.yaml` still picks up the `maxon` section. The
  node-validation camera config
  (`tests/node_validation/vision_launcher/configs/vision.yaml`) shares the
  `camera_optolution` section.
- **Deep merge.** Nested dicts merge key by key; scalars and **lists are
  replaced whole** (to change one torque sensor entry, repeat the full
  `sensors` list).
- **`null` means unset.** After the merge, keys whose value is still `null`
  are dropped, so consumers see them as absent -- and the ones they require
  fail with the error above.
- **The overlay applies to the loaded base file**, including when a diagnostic
  selects that file with `--config`.
- **Experiment component overrides apply last.**
  `load_shared_config(name, overrides=component_settings)` merges a component's
  explicit settings after the shared file and local overlay. Components in
  one experiment can select different channels, even when they use the same
  device type. Explicit null overrides are preserved for settings that accept
  them. See [CAN channels](can-channels.md#runs-and-operator-tools).

The merge rules and the template are pinned by
`tests/units/hw_diagnostics/test_local_config.py`; in particular, every
`null` sentinel in a committed config must have a filled-in counterpart in
`local.yaml.example`, so the template cannot drift from the configs.
