# Camera acquisition and PIV

A run can use a PIV camera and a network recording camera at the same time.
Each is a separate process with its own camera configuration, node name,
command topic, and port. Both use `launch_camera`, with a backend selected
independently for each process.

| Role | Suggested node name | Acquisition and output |
| --- | --- | --- |
| PIV camera | `piv_camera` | Paired particle images and an estimated flow field; typically the laser-triggered Optolution camera. |
| Network recording camera | `network_camera` | Single images or episode video from its own stream; no flow estimator is required. |

`camera_model` selects the hardware backend for one camera instance. The
`flowgames.vision` package provides acquisition and image processing.
Drag-control and quieting name their PIV node and configuration section
`vision`, with topics such as `vision.flow`.

## Tutorial: how to configure publishing and logging

This launcher runs camera acquisition and computes image/flow/seeding streams. The scheduling is controlled by per-stream `sampling_hz` frequencies.

### Rules

- `sampling_hz` is a dict keyed by `image`, `flow`, `seeding_density`.
- `publish` is a dict of booleans per stream (network output).
- `log` is a dict of booleans per stream (metrics output).
- `log_full_s` is a dict with optional periods in seconds for full payload logging of `image` and `flow`.
- For image and flow, `log` means min/mean/max statistics.
- A stream is considered active if it is either published or logged. Active streams must have a frequency specified in `sampling_hz`.
- Stream sampling and full-payload logging use bounded reset-on-wake pacing: a
  late cycle processes one current frame, drops missed slots, and resumes one
  period later without a recovery burst.

### Config keys used by this launcher

#### Required
These are the keys in `REQUIRED_CONFIG_KEYS` (`src/flowgames/vision/utils.py`); `input_checks` raises `ValueError` listing any that are missing.

- `name` (str): TinyROS node name. Used to look up publisher topics.
- `command_topic` (str): Command topic for start/stop/episode commands.
- `info_topic` (str): Node lifecycle/status topic.
- `sampling_hz` (dict[str, float]): Per-stream sampling frequencies in Hz. Each stream is scheduled independently according to its frequency. A stream must appear here if it is either published or logged.
- `camera_config` (dict): Backend camera parameters (`camera_model`, resolution, `triggered_mode`, ...).
  - On hardware with the Optolution camera this is also where the laser keys live: `laser_port`, `laser_name`, `laser_baud_rate`, `laser_freq`, `laser_ener_percent`, `laser_interf`, `detect_laser_port`.
  - In simulation the laser keys are not required.
  - On hardware with a camera on the network (`camera_model: network`) the
    block carries its stream's keys instead: `url`, `timeout_s`, `skip_s`,
    `reconnect_s` and `video_dir` (see
    [A camera on the network](#network-cameras)).
  - Every key in this block must be a field of the model's config class
    (`CameraConfig`, `TriggeredCameraConfig` for Optolution, or
    `NetworkCameraConfig` for a camera on the network);
    `get_camera_config_from_dict` drops anything else and logs a warning
    naming the known fields, so a typo leaves the default in force rather
    than raising.
- `first_episode_number` (int): First episode index for the episodic logger.
  - The launcher accesses this key directly; a missing key raises `KeyError` at startup.

#### Optional
- `publish` (dict[str, bool]): Per-stream publish flags. For `image` and `flow`, publishing sends the full image pair or flow tensor. For `seeding_density`, the payload value itself is published.
- `log` (dict[str, bool]): Per-stream log flags. For `image` and `flow`, logging records per-channel summary statistics (min/mean/max). For `seeding_density`, the payload value itself is logged.
- `log_full_s` (dict[str, float | None]): Full payload logging periods in seconds for `image` and `flow`. When enabled, the full tensor is logged periodically in addition to the statistics recorded by `log`.
  - The interval is checked after the corresponding stream has been computed and logged, so the effective logging time depends on the stream's `sampling_hz`. As a result, the actual logging time may be slightly larger than the configured period and is aligned with the stream sampling schedule.
  - After a stall, one current payload is logged and the deadline is re-anchored
    one full interval after completion. Overdue full tensors are never replayed.
  - Use `null` / `None` to disable full payload logging.
- `log_full_wandb` (bool, default true): Whether the full payloads also reach W&B. False emits them on the `flowgames_payloads` scope tree (`flowgames.logging.PAYLOAD_SCOPE`), which is recorded by the run's local storage handler (`experiments.shared.run_storage`).
- `image_topic` / `flow_topic` / `seeding_density_topic`: Output topics for published streams.
- `first_image_pair_timeout_s` (float): Maximum time to wait for the first
  frames before reporting `fatal` (default `60.0`). The wait also exits on
  shutdown and fails immediately if the acquisition worker dies. Terminal
  diagnostics include worker liveness and the last acquisition/start error;
  cleanup calls `gg.finish()` so startup logs are flushed.
- `first_image_optional` (bool, default false): Allow startup to complete
  after a camera timeout or worker failure. The node logs the reason and
  uses frames as they become available.
- `frames_per_grab` (int, default 2): Select paired acquisition for flow and seeding-density estimation, or single-frame acquisition for image logging.
- `log_full_at_s` (dict, `image` only): A time into each episode, in
  seconds, at which one full image is logged, besides any periodic
  `log_full_s`. The first fresh frame acquired at or after it is logged,
  named by the episode, so a run's storage keeps it as
  `images/<name>/0007.<format>` (a pair's frames as `0007_image1` and
  `0007_image2`). For a pair, both frames must meet the deadline. `null`
  disables it.
- `log_full_format` (str, default `png`): The full images' file format:
  `png`, `jpg` or `jpeg`.

### Example configuration

```python
config = {
    "name": "piv_camera",                  # node name in the network
    "command_topic": "piv_camera.command",  # start/stop/episode commands
    "info_topic": "system.info",            # node lifecycle/status topic
    "first_episode_number": 0,              # first episode for the logger
    "first_image_pair_timeout_s": 60.0,     # bounded startup wait
    "camera_config": {                      # backend camera parameters
        "camera_model": "optolution",
        "image_width": 512,
        "image_height": 512,
        # True on the triggered hardware camera, which also carries the
        # laser_* keys here
        "triggered_mode": False,
    },
    "sampling_hz": {
        "image": 20.0,                      # image acquisition rate
        "flow": 30.0,                       # flow computation rate
        "seeding_density": 5.0,             # seeding computation rate
    },
    "publish": {
        "image": True,                      # publish pair to image_topic
        "flow": True,                       # publish tensor to flow_topic
        "seeding_density": False,           # publish to its own topic
    },
    "log": {
        "image": True,                      # log image min/mean/max
        "flow": True,                       # log flow x/y min/mean/max
        "seeding_density": True,            # log seeding density payload
    },
    "log_full_s": {
        "image": 1.0,                       # full payload every 1 s (None
                                            # to disable)
        "flow": None,                       # full flow payload disabled
    },
    "log_full_wandb": True,                 # also send payloads to W&B
    "image_topic": "piv_camera.images",     # output topic for images
    "flow_topic": "piv_camera.flow",        # output topic for flow
    # output topic for seeding density
    "seeding_density_topic": "piv_camera.seeding_density",
}
```

## Network cameras

For the network recording process, set `camera_config.camera_model: network`
to read a video stream through
FFmpeg. The [shared model configuration](../../../src/experiments/shared/configs/camera_network.yaml)
contains the stream URL, frame size, decoding rate, connection timeout and
reconnect delay. Override machine defaults in `local.yaml`; experiments can
also provide component settings.

Each network camera uses one connection for image decoding and optional recording.
This supports cameras that allow only one viewer. Hardware capture requires
FFmpeg with support for the stream protocol; video clipping also requires
FFprobe. Simulation uses the model's `sim_config`.

Use `frames_per_grab: 1` for single-image capture. `log_full_at_s: {image: <seconds>}` saves an image once per
episode, after the specified time. `log_full_format: jpg` selects JPEG.
`first_image_optional: true` lets a run continue if startup receives no
frame; later acquisition attempts can reconnect. Image files are named by
episode under `images/<node>/`.

For video, set `camera_config.video_dir`. The camera records the stream
by copying its encoded packets, and cuts each episode into `<episode>.mp4` in the
background. Clip boundaries depend on stream keyframes and buffering; they
are not frame-accurate episode timestamps. If the stream reconnects during
an episode, its clip contains only the first connection and a warning is
logged. Temporary recordings are removed when the camera closes.

Decoder and clipping settings belong to each `NetworkCameraConfig` instance:

| Setting | Default | Meaning |
| --- | --- | --- |
| `ffmpeg`, `ffprobe` | `ffmpeg`, `ffprobe` | Executable names or paths. |
| `probe_size_bytes` | `500000` | Maximum input probe size in bytes; at least 32. |
| `analyze_duration_s` | `0.5` | Input analysis duration in seconds. |
| `stop_timeout_s` | `2.0` | Wait after asking the decoder to stop, before killing it. |
| `clip_flush_s` | `2.0` | Delay before cutting an episode from the ongoing recording. |
| `clip_timeout_s` | `60.0` | Timeout for each metadata probe and clip extraction. |

### Using both cameras in one run

Compose each process independently. The PIV builder selects an estimator
and its output topics; paired acquisition (`frames_per_grab: 2`) is its
shared default. The network recording builder selects an episode capture
mode, image time and video destination.

`overrides` on the PIV builder deep-merges optional launcher settings over
the composed defaults, such as `sampling_hz` or nested `camera_config`
settings. `camera_config` on the network builder contains backend settings,
such as the stream URL and frame rate. These component settings take
precedence over the shared configuration and `local.yaml`.

```python
from experiments.shared.node_configs import (
    load_network_camera_config,
    load_piv_camera_config,
)

process_configs = {
    "piv_camera": {
        "type": "camera",
        "launch_fn_name": "launch_camera",
        "config": load_piv_camera_config(
            estimator="dis_jax",
            image_topic="piv_camera.images",
            flow_topic="piv_camera.flow",
        ),
    },
    "network_camera": {
        "type": "camera",
        "launch_fn_name": "launch_camera",
        "config": load_network_camera_config(
            mode="image",
            capture_at_s=30.0,
            video_dir="",
            camera_config={"url": "srt://camera-b:8500"},
        ),
    },
}
command_topics = {
    "piv_camera": "piv_camera.command",
    "network_camera": "network_camera.command",
}
```

Register both nodes on distinct ports in the run's network configuration.
Connect each command topic from the environment to that node's `on_cmd`,
and each node's `system.info` back to the environment's `on_info`. Declare
`piv_camera.images` and `piv_camera.flow` as PIV publishers and connect their
consumers. Include both entries in the environment's `command_topics` so
both cameras receive the same episode lifecycle. Image mode also requires
the run's payload storage handler. Each camera process owns its backend;
the two configurations are not alternatives in a single process.

### In foil_control

Set `network_camera.mode=image` or `network_camera.mode=video` to enable the
`network_camera` recording node. Image mode uses `network_camera.capture_at_s`
and requires local storage. This experiment measures forces through the
load cell; it does not require a PIV camera. Other experiments can compose
both camera roles as shown above.
Video clips go to `videos/network_camera/` within the run directory.

```bash
uv run python -m experiments.foil_control.setup_v1.run \
    agent=beacon_ldmax network_camera.mode=image
```

Override a particular camera independently of `local.yaml`, for example:

```bash
uv run python -m experiments.foil_control.setup_v1.run \
    agent=beacon_ldmax network_camera.mode=video \
    '+network_camera.camera_config.url=srt://camera-b:8500'
```

Capture scheduling follows `network_camera.camera_config.frame_rate` when supplied,
or the shared model's rate otherwise. See the model file for other settings.

## Source

[`src/flowgames/vision/camera_launcher.py`](https://github.com/antonioterpin/flowgames/blob/main/src/flowgames/vision/camera_launcher.py)

## Optional density mask and flow agreement

`flow_diagnostics` adds companion arrays for each **published flow pair**:

```yaml
flow_diagnostics:
  density_topic: /camera/flow_support
  correlation_topic: /camera/flow_correlation
  support:
    threshold: 12.0
    sigma: 5.0
    border: 24
  correlation:
    window_size: 15
    min_variance: 0.000001
```

Declare the selected topics as publishers for the camera node in the TinyROS
network configuration. Omit either topic to skip that computation; omit the
whole block to preserve the existing behavior. Companions follow the flow
sampling rate, require flow publication, and use the same image pair. They do
not have independent `sampling_hz`, `publish`, or `log` entries. The existing
scalar `seeding_density` stream is unchanged.

The density topic carries a float32 `(flow_height, flow_width)` array in [0, 1].
FlowGym thresholds the Gaussian-smoothed pair mean, excludes the source-pixel
border, and bilinearly samples support at flow-grid cell centers without
antialiasing. This is interpolated **image support**, not calibrated particle
count, area coverage, or estimator confidence. Constant bright images can have
full support. Thresholds use the image intensity units **after the flow
estimator's preprocessing**, so adjust 12.0 if preprocessing rescales 0..255
images to 0..1.

The correlation topic carries a float32 `(flow_height, flow_width, 2)` array:
channel 0 is candidate-warp local zero-mean normalized correlation in [-1, 1];
channel 1 is validity (0 or 1). Use channel 1 when scoring: invalid correlation
is encoded as zero. Low-texture, nonfinite, and out-of-frame windows are invalid.
This is image agreement along the supplied flow, not independent peak search,
peak ambiguity, endpoint error, or ground truth.

Both routines use the estimator's actual preprocessing, including cropping
and resizing. The field must retain `(dx, dy)` in **preprocessed-image pixels
per image pair**, even when the published vector grid is smaller. Do not enable
correlation on quantized or otherwise unit-transformed output. For the simulator's
`ground_truth` shortcut, keep `flow_input_height/width` at camera dimensions.

These diagnostics run on the CPU and add preprocessing/transfers and computation
only when enabled. They consume time outside the estimator timing and are included
in `publish_flow_fn_time_s`; account for this overhead separately when choosing an
estimation budget. Shared implementations live in
`flowgym.flow.diagnostics`, so offline particle-rich scoring can use the exact
same support definition and a threshold such as `support > 0.99`.
