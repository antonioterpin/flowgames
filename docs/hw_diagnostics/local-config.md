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

2. **Discover each value** with the command listed in the table below (all
   are read-only except the calibration, which drives the camera + laser)
   and fill it into `local.yaml`. Values for hardware your setup does not
   have can stay at the placeholder -- they are only validated when
   something actually consumes them.

3. **Done.** Run the diagnostics or `./dashboard.sh` as usual; to check a
   value is picked up without touching hardware, run the dashboard under
   `FLOWGAMES_SIM=true` first.

## Keys

| Key | What it is | How to discover it |
| --- | --- | --- |
| `dashboard.torque.sensors[*].serial` | USB serial number pinning each GSV-3USB torque amplifier (stable across replug, unlike `/dev/ttyUSB*`) | List the connected amplifiers -- see the snippet below the table |
| `camera_optolution.camera_config.laser_port` | Serial port of the PIV laser | `uv run python -m tests.hw_diagnostics.detect_port.laser`; or skip it and pass `--detect-port` to the vision diagnostic (the dashboard already sets `detect_port: true`) |
| `camera_optolution.camera_config.homography` | Image-rectification matrix from the AprilTag camera calibration | `uv run --extra dev python -m flowgames.vision.hw.calibration.calibration` (see the [manual testing procedure](../guides/manual-testing.md), "Vision -- camera + laser"); copy the `homography` it writes into `src/flowgames/vision/hw/calibration/vision.yaml`, along with `offset_x/y` + `image_width/height` if your crop differs from the committed defaults |
| `maxon.epos_library_path` | Absolute path to Maxon's proprietary EPOS Command Library | Install it per [Maxon cylinder actuation](maxon-actuation.md), then `ls /opt/EposCmdLib_*/lib/x86_64/libEposCmd.so.*` |
| `torque_sensor.port` | Fallback data port for the standalone torque diagnostic, used only without `--detect-port`/`--port` | `uv run python -m tests.hw_diagnostics.detect_port.torque_sensor` (prefer `--detect-port` at run time; tty numbering is not stable across replug) |
| `apisqueen.port` | Serial port of the Apisqueen ESC | `ls /dev/ttyACM*` (an STM32 virtual COM port); or pass `--detect-port` to the diagnostic |
| `multielementwing.port` | Data port of the multielementwing setup's Teensy, the second of its two USB serial ports; the bench scripts use it, and the multielementwing node with `detect_port: false` | `uv run python -m tests.hw_diagnostics.multielementwing.protocol_bringup --list-ports`; or pass `--port` to the diagnostics |

List the GSV amplifier serials (one `serial data-port` line per connected
amplifier; enumeration only, it never opens a port):

```bash
uv run python -c "
from flowgames.usb import find_devices
for p in find_devices(vid=0x0403, pid=0x6010, description_contains='GSV'):
    print(p.serial_number, p.device)"
```

The example file carries the same guidance as per-key comments, so the
template is self-describing.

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
- **The overlay always applies**, including when a script is run with an
  explicit `--config`: the local values belong to the machine, not to the
  chosen base config, and the overlay wins on conflict.

The merge rules and the template are pinned by
`tests/units/hw_diagnostics/test_local_config.py`; in particular, every
`null` sentinel in a committed config must have a filled-in counterpart in
`local.yaml.example`, so the template cannot drift from the configs.
