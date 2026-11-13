# Camera launcher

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
  - Every key in this block must be a field of the model's config class
    (`CameraConfig`, or `TriggeredCameraConfig` for Optolution);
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
- `log_full_wandb` (bool): Whether the full payloads also reach W&B. False emits them on the `flowgames_payloads` scope tree (`flowgames.logging.PAYLOAD_SCOPE`), which is recorded by the run's local storage handler (`experiments.shared.run_storage`).
- `video` (dict, optional): Per-episode PIV video (`flowgames.vision.episode_video`). With `enabled`, the camera worker keeps every `decimation`-th camera frame (default 2, frame A of each pair) of an episode in memory and, when the episode stops, encodes them with FFmpeg into `<dir>/<episode>.mp4`, downscaled by `scale` (default 0.5), then frees them. `dir` is set by the experiment.
- `image_topic` / `flow_topic` / `seeding_density_topic`: Output topics for published streams.
- `first_image_pair_timeout_s` (float): Maximum time to wait for the first
  valid pair before reporting `fatal`. The wait also exits on
  shutdown and fails immediately if the acquisition worker dies. Terminal
  diagnostics include worker liveness and the last acquisition/start error;
  cleanup calls `gg.finish()` so startup logs are flushed.

### Example configuration

See the [configuration source](../../../src/experiments/shared/configs/camera_optolution.yaml) for the current fields and settings.

## Source

[`src/flowgames/vision/camera_launcher.py`](https://github.com/antonioterpin/flowgames/blob/main/src/flowgames/vision/camera_launcher.py)

## Optional density mask and flow agreement

`flow_diagnostics` adds companion arrays for each **published flow pair**:

See the [configuration source](../../../src/experiments/shared/configs/camera_optolution.yaml) for the current fields and settings.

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
