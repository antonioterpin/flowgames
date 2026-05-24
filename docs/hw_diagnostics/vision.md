# Vision system (PIV)

Direct hardware test for the OptolutionCamera PIV system with laser illumination. Controls the laser, captures flow images, and optionally visualizes or stores the data.

---

## Setup (Linux)

The PIV system has two devices to provision: the Basler camera (USB3) and the
laser controller (USB-serial).

### Basler camera — USB permissions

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

### Laser — serial permissions and port

The laser controller is a USB-serial device (Silicon Labs CP2104, vid:pid
`10c4:ea60`) owned by the `dialout` group. Add your user to it once
(`sudo usermod -aG dialout "$USER"`, then log out and back in), or prefix a
one-off command with `sg dialout -c '<command>'`.

`--detect-port` resolves the laser by its USB identity (it does **not** open or
fire the laser while detecting). The `laser_port` in `configs/vision.yaml` is a
fallback; the port number is not stable across replug.

---

## What this tests

- Laser on/off control and status
- Camera frame capture and buffering
- Image quality and timing
- Real-time visualization (optional)
- Image persistence to disk (optional)

## Notes

When visualization is enabled, it's normal to occasionally see `None` images due to buffering delays as the camera buffer fills up. This is expected behavior.

## Usage examples

### Start the system with real-time visualization

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run python -m \
    tests.hw_diagnostics.vision.vision --visualize
```

### Capture and store 10 frames to disk

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run python -m \
    tests.hw_diagnostics.vision.vision --store-viz 10
```

### Auto-detect laser port

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run python -m \
    tests.hw_diagnostics.vision.vision --detect-port
```

### Stop the laser

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run python -m \
    tests.hw_diagnostics.vision.vision --stop
```


## Parameters

- `--visualize`: Enable real-time matplotlib visualization
- `--store-viz N`: Capture and store N frames to disk
- `--detect-port`: Auto-detect the laser serial port by USB identity (CP2104 `10c4:ea60`); does not open or fire the laser while detecting
- `--stop`: Stop the laser and exit

---

## Flow debugging

Computes optical flow between consecutive camera images, visualizes flow fields with
vorticity overlays, and measures seeding density. Runs at ~2 Hz with real-time GUI
or file-based remote viewing.

### What this tests

- Optical flow estimation between consecutive frames
- Flow field visualization (vorticity + quiver overlay)
- Seeding density computation
- Image preprocessing pipeline
- Real-time flow diagnostics at low latency

### Usage examples

#### Real-time GUI visualization

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8374.sock uv run python -m \
    tests.hw_diagnostics.vision.vision_flow_debug
```

#### File-based remote viewing (no GUI)

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8374.sock uv run python -m \
    tests.hw_diagnostics.vision.vision_flow_debug --save-files
```

### Parameters

- `--save-files`: Disable GUI and continuously overwrite diagnostic files in `results/viz/hw_vision_flow_debug/`

### Output files (when using --save-files)

- `image_latest_1.png` / `image_latest_2.png`: Raw camera frames (t and t+1)
- `preprocessed_latest_1.png` / `preprocessed_latest_2.png`: Preprocessed frames
- `flow_latest.png`: Optical flow magnitude as heatmap (blue=low, red=high)
- `viz_latest.png`: Flow visualization with vorticity background and quiver overlay
- `dashboard_latest.png`: Combined dashboard with all panels and metrics

### Flow debugging notes

- **Loop frequency**: Runs at ~2 Hz to allow image capture, preprocessing, and flow estimation without blocking.
- **Vorticity visualization**: The quiver overlay shows local flow velocity; the heatmap background shows computed vorticity (curl of flow field).
- **Flow magnitude limits**: Flow values exceeding a maximum radius (2.5 by default) trigger a warning to check flow estimator output.
- **GUI mode**: Interactively visualizes 5 panels: raw images, preprocessed frames, flow heatmap, and flow visualization.
- **Seeding density**: Indicates the density of tracked features; lower values may indicate poor image quality or insufficient texture.
