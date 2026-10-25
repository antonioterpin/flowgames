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
  - Not in `REQUIRED_CONFIG_KEYS`, but hard-indexed by the launcher, so omitting it raises `KeyError` at startup rather than the `ValueError` above.

#### Optional
- `publish` (dict[str, bool]): Per-stream publish flags. For `image` and `flow`, publishing records summary statistics (min/mean/max) for each channel rather than the full payload. For `seeding_density`, the payload value itself is published.
- `log` (dict[str, bool]): Per-stream log flags. For `image` and `flow`, logging records summary statistics (min/mean/max) for each channel rather than the full payload. For `seeding_density`, the payload value itself is logged.
- `log_full_s` (dict[str, float | None]): Full payload logging periods in seconds for `image` and `flow`. When enabled, the full tensor is logged periodically in addition to the statistics recorded by `log`.
  - The interval is checked after the corresponding stream has been computed and logged, so the effective logging time depends on the stream's `sampling_hz`. As a result, the actual logging time may be slightly larger than the configured period and is aligned with the stream sampling schedule.
  - After a stall, one current payload is logged and the deadline is re-anchored
    one full interval after completion. Overdue full tensors are never replayed.
  - Use `null` / `None` to disable full payload logging.
- `log_full_wandb` (bool, default true): Whether the full payloads also reach W&B. False emits them on the `flowgames_payloads` scope tree (`flowgames.logging.PAYLOAD_SCOPE`), which only handlers attached to it record -- a run's local storage (`experiments.shared.run_storage`) does, the environment's W&B handler does not.
- `image_topic` / `flow_topic` / `seeding_density_topic`: Output topics for published streams.
- `first_image_pair_timeout_s` (float): Maximum time to wait for the first
  valid pair before reporting `fatal` (default `60.0`). The wait also exits on
  shutdown and fails immediately if the acquisition worker dies. Terminal
  diagnostics include worker liveness and the last acquisition/start error;
  cleanup calls `gg.finish()` so startup logs are flushed.

### Example configuration

```python
config = {
    "name": "flowgames.vision.publisher",   # required launcher name
    "command_topic": "vision.command",      # start/stop/episode commands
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
    "image_topic": "vision.images",         # output topic for images
    "flow_topic": "vision.flow",            # output topic for flow
    # output topic for seeding density
    "seeding_density_topic": "vision.seeding_density",
}
```

## Source

[`src/flowgames/vision/camera_launcher.py`](https://github.com/antonioterpin/flowgames/blob/main/src/flowgames/vision/camera_launcher.py)
