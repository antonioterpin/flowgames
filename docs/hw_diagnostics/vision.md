# Vision system (PIV)

Hardware diagnostics for the Basler (`OptolutionCamera`) PIV system with laser
illumination: drive the laser, grab image pairs, run a live flow + seeding
dashboard, and calibrate the crop/homography.

---

## Setup (Linux)

The PIV system has two devices to provision: the Basler camera (USB3) and the
laser controller (USB-serial).

### Basler camera -- USB permissions

`pypylon` bundles the pylon runtime but does **not** install udev rules, so by
default the camera's USB node is owned `root:root` and `pypylon` enumerates
**0 devices** even though `lsusb` shows the camera. Install a udev rule that
grants access to the `plugdev` group (Basler's vendor id is `2676`):

```bash
echo 'SUBSYSTEM=="usb", ATTR{idVendor}=="2676", MODE="0664", GROUP="plugdev"' \
    | sudo tee /etc/udev/rules.d/69-basler-cameras.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
# then unplug/replug the camera so the rule applies to a fresh node
```

Verify with:

```bash
uv run python -c "from pypylon import pylon; \
    print(len(pylon.TlFactory.GetInstance().EnumerateDevices()), 'camera(s)')"
```

### Laser -- serial permissions and port

The laser controller is a USB-serial device (Silicon Labs CP2104, vid:pid
`10c4:ea60`) owned by the `dialout` group. Add your user to it once
(`sudo usermod -aG dialout "$USER"`, then log out and back in), or prefix a
one-off command with `sg dialout -c '<command>'`.

`--detect-port` resolves the laser by its USB identity (it does **not** open or
fire the laser while detecting). Without it, `laser_port` must be set in the
git-ignored `local.yaml` ([local configuration](local-config.md)); the
committed `configs/vision.yaml` carries a `null` sentinel, and the port number
is not stable across replug anyway.

---

## Diagnostic: `tests.hw_diagnostics.vision`

One tool drives the camera + laser. Every mode accepts `--detect-port`.

### Grab mode (default) -- capture pairs / focus

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run python -m tests.hw_diagnostics.vision \
    --store-viz 10 --detect-port
```

Drives the laser and stores `N` image pairs to `results/viz/debug_vision/`.
Lightweight (cv2 only, no jax/matplotlib) -- good for checking focus.

### Flow mode -- live flow + seeding dashboard

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run --extra dev python -m tests.hw_diagnostics.vision \
    --flow --detect-port
```

Runs the `ImagePublisher` (flow + seeding on the GPU) and overwrites a labeled
composite each loop in `results/viz/hw_vision_flow_debug/`: `image_latest.png`
and `dashboard_latest.png` (image | flow heatmap | vorticity + quiver). Needs
the `dev` extra (matplotlib); GPU is used for the flow estimator.

### Stop the laser

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run python -m tests.hw_diagnostics.vision \
    --stop --detect-port
```

| Flag | Effect |
|---|---|
| `--detect-port` | resolve the laser by USB identity; never fires it |
| `--store-viz N` | grab mode: store N image pairs to `results/` |
| `--flow` | live flow + seeding dashboard |
| `--config PATH` | vision config YAML (defaults to the copy next to the script) |
| `--stop` | stop the laser and exit |

A `None` image is a **fault**, not normal buffering: the camera could not
deliver a frame in time, which means the USB3 cable bandwidth or the
processing loop is too slow. It should not happen -- investigate (cable,
bandwidth, loop rate) rather than ignore it.

---

## Calibration

`flowgames.vision.hw.calibration.calibration` finds the crop and rectifying
homography from a printed AprilTag board -- one tag per corner, family
`tag36h11` (print `apriltags/AprilTag_13mm.pdf`). It uses `pupil-apriltags`
(prebuilt wheels).

```bash
uv run --extra dev python -m flowgames.vision.hw.calibration.calibration \
    --store-viz
```

- Captures the **full sensor** at a long exposure (calibration config has
  `image_width/height: null`, `frame_rate: 1`) so the whole board is visible.
- Crops to each tag's **innermost** corner (the inner rectangle bounded by the
  four tags).
- Writes `offset_x/y`, `image_width/height`, and `homography` to the
  calibration `vision.yaml`, and saves a 5-panel result to
  `results/calibration/`. Copy the `homography` (and the crop, if it
  changed) into your machine's `local.yaml`
  ([local configuration](local-config.md)).
- All four tags, with their white borders, must be fully inside the frame, or
  detection fails with "Could not detect exactly 4 AprilTags" (check the
  `results/calibration/error*.png` it saves).
