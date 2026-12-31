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

`--detect-port` filters USB ports by manufacturer, then opens candidates
and sends a DISABLE command to identify the laser; it never fires it. Without it, `laser_port` must be set in the
git-ignored `local.yaml` ([local configuration](local-config.md)); the
committed `configs/vision.yaml` carries a `null` sentinel, and the port number
is not stable across replug anyway.

### Several cameras -- pick the PIV one

With more than one Basler camera attached, the driver would open whichever
pypylon lists first. Name the PIV camera by model or serial in `local.yaml`
(`camera_optolution.camera_config.camera_id`); the experiments, this
diagnostic and the calibration all open that one, and a `camera_id` that
matches nothing refuses to start. List what is attached:

```bash
uv run --no-sync python -c "from pypylon import pylon; \
    [print(d.GetModelName(), d.GetSerialNumber()) \
     for d in pylon.TlFactory.GetInstance().EnumerateDevices()]"
```

### LED in place of the laser

An LED strobe wired to the camera's Line1 (flash A) and Line2 (flash B)
can replace the laser, with everything downstream unchanged. Set, in
`local.yaml` under `camera_optolution.camera_config`:

```yaml
illumination: led
triggered_mode: false
camera_id: "40666719" # the daA1440-220um, if another camera is attached
```

The camera then free-runs at `frame_rate` and fires the LED itself, on every
other frame: flash A ends as frame A's exposure closes and flash B follows
`laser_interf` µs later, inside frame B -- where the laser's pulse pair fell.
Each pulse is `led_pulse_us` long (default 1000); a longer pulse gives
more light and more motion blur, and `gain` (dB, also in `local.yaml`)
brightens the image without either. The timers are the
counter/timer flash sync of the PIV toolchain (`repo_PIV`,
`apps/02_acquisition.py`), so the pulse separation is set in the camera and
does not jitter. Frames still pair as consecutive grabs; the stream starts
on frame A. A `laser_interf` that would move a pulse out of its frame is
refused at startup.

---

## Diagnostic: `flowgames-vision`

One tool drives the camera + laser. Every mode accepts `--detect-port`.

### Grab mode (default) -- capture pairs / focus

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run --no-sync flowgames-vision \
    --store-viz 10 --detect-port
```

Drives the laser and stores `N` image pairs to `results/viz/debug_vision/`.
Lightweight (cv2 only, no jax/matplotlib) -- good for checking focus.

### Flow mode -- live flow + seeding dashboard

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run --no-sync flowgames-vision \
    --flow --detect-port
```

Runs the `ImagePublisher` (flow + seeding on the GPU) and overwrites a labeled
composite each loop in `results/viz/hw_vision_flow_debug/`: `image_latest.png`
and `dashboard_latest.png` (image | flow heatmap | vorticity + quiver). Needs
the `dev` extra (matplotlib); GPU is used for the flow estimator.

### Seeding mode -- visible particle density

```bash
uv run --no-sync flowgames-vision \
    --seeding --detect-port --pairs 30 --background-sigma 8 \
    --peak-window 5 --threshold 10 --store-viz
```

Captures 30 pairs by default using the configured camera geometry and uncapped
Mono8 frames. The fluidic pinball paper's detector finds local intensity maxima
in a 5 x 5 pixel window above a Gaussian background (sigma 8 pixels). The
reference implementation uses a contrast threshold of the greater of 10
grayscale levels and five robust noise standard deviations (estimated from
the median absolute deviation). Each 8-connected peak plateau counts once.

The diagnostic divides each frame's particle count by its pixel count, averages
the two frame densities per pair, and reports the median and the 25th and 75th
percentiles across pairs in particles per pixel. This measures visible
particle images. With `--store-viz`, both frames of each pair are saved with
green circles marking detected particles in a timestamped directory under
`results/viz/hw_vision_seeding_debug/`. Omit the flag to skip image saving.

### Preview mode -- inspect image preprocessing

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run --no-sync flowgames-vision \
    --preview --detect-port --estimator-config path/to/estimator.yaml
```

Open the logged URL to compare the rectified camera image with the output of
`config.preprocess`. The preview requires a calibrated homography and
triggered Mono8 acquisition. The page refreshes about four times per second
and shows pixel statistics and histograms. Click either image to zoom.
Use `--reference PATH` to add a grayscale reference and `--display-gain`
to adjust the browser display.

The server defaults to `127.0.0.1:8797`. Forward the port over SSH for remote
access. Use `--host` and `--port` to override the address. Snapshots go to
`results/piv_live_filter_preview/` by default or to `--output-dir PATH`.
Each snapshot contains `_rectified.png`, `_preprocessed_display.png`, and
`_preprocessed.npy`. Stop the diagnostic with Ctrl+C or SIGTERM.

### Stop the laser

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run --no-sync flowgames-vision \
    --stop --detect-port
```

| Flag | Effect |
|---|---|
| `--detect-port` | probe candidate USB ports with DISABLE; never fires it (ignored with `illumination: led`) |
| `--store-viz N` | grab or seeding mode: store N image pairs to `results/` |
| `--store-viz` | seeding mode: store all captured pairs with particle overlays |
| `--seeding` | estimate visible particle density |
| `--flow` | live flow + seeding dashboard |
| `--preview` | compare rectified and preprocessed images in a browser |
| `--config PATH` | vision config YAML (defaults to the copy next to the script) |
| `--stop` | stop the laser and exit |

A `None` image is a **fault**, not normal buffering: the camera could not
deliver a frame in time, which means the USB3 cable bandwidth or the
processing loop is too slow. It should not happen -- investigate (cable,
bandwidth, loop rate) rather than ignore it.

---

## Calibration

`flowgames.vision.optolution.calibration.calibration` finds the crop and rectifying
homography from a printed AprilTag board -- one tag per corner, family
`tag36h11` (print `src/flowgames/vision/optolution/calibration/apriltags/AprilTag_13mm.pdf`). It uses `pupil-apriltags`
(prebuilt wheels).

```bash
uv run --no-sync flowgames-calibrate \
    --store-viz
```

By default, the output uses each tag's innermost corner. To include more
water horizontally, use the outer horizontal corners while retaining the
inner vertical edges:

```bash
uv run --no-sync flowgames-calibrate --outer-x --store-viz
```

This includes the tags' widths on the left and right. All four tags must
still decode in one frame. Extra crop margins apply after corner selection.

To remove more from the edges, set extra margins in pixels:

```bash
uv run --no-sync flowgames-calibrate --store-viz --crop-x 20 --crop-y 12
```

`--crop-x` removes 20 pixels from each of the left and right edges;
`--crop-y` removes 12 from each of the top and bottom edges. Both default to
zero and round up to multiples of 4 to preserve the existing output-size
convention. Margins are measured in rectified pixels and preserve the
rectification scale. Calibration inverse-projects the desired output into
the sensor, adds a bilinear interpolation margin, and rounds the hardware
ROI outward to the camera's supported offsets and dimensions. Only pixels
inside this ROI are transmitted by the camera. Sensor and output dimensions
can differ, particularly under perspective distortion.

Calibration plots always show the base area selected from the tag corners
in green and the final cropped output in orange. The orange outline accounts
for rectification and extra crop margins, including perspective distortion.

The saved `image_width/height` describe the hardware ROI;
`rectified_width/height` describe the returned image. Null rectified sizes
retain the sensor dimensions for older configurations. Explicit zero offsets
mean the sensor's left/top edge; omitted or null offsets center the ROI.
Margins that remove the entire output,
geometry outside the sensor, and unsupported aligned ROIs are rejected before
saving. At the sensor boundary, interpolation uses the existing border fill;
cropping cannot recover pixels outside the physical sensor.

- Captures the **full sensor** at a long exposure (calibration config has
  `image_width/height: null`, `frame_rate: 1`) so the whole board is visible.
- Crops to each tag's **innermost** corner (the inner rectangle bounded by the
  four tags).
Calibration saves the computed geometry to
`src/flowgames/vision/optolution/calibration/vision.yaml`.
To apply it, copy `homography`, `offset_x`, `offset_y`,
`image_width`, `image_height`, `rectified_width`, and
`rectified_height` into `camera_optolution.camera_config` in your
runtime configuration (typically `local.yaml`).
The `rectified_*` fields are optional for older calibrations.
- Calibration tries up to three frames, requiring all four tags in one
  frame before saving. Set `--attempts N` to change the limit, or
  `--attempts 1` for a single capture. Failed attempts leave the saved
  calibration unchanged.
- If full-frame detection misses tags, calibration retries square candidates
  with a virtual white margin. This supports narrow white borders on dark
  mounts while retaining the original image coordinates.
- All four tags, with their white borders, must be fully inside the frame, or
  detection fails with "Could not detect exactly 4 AprilTags" (check the
  `results/calibration/error*.png` it saves).
