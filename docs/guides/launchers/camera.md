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
- `first_episode_number` (int): First episode index for the episodic logger.
  - Not in `REQUIRED_CONFIG_KEYS`, but hard-indexed by the launcher, so omitting it raises `KeyError` at startup rather than the `ValueError` above.

#### Optional
- `publish` (dict[str, bool]): Per-stream publish flags. For `image` and `flow`, publishing records summary statistics (min/mean/max) for each channel rather than the full payload. For `seeding_density`, the payload value itself is published.
- `log` (dict[str, bool]): Per-stream log flags. For `image` and `flow`, logging records summary statistics (min/mean/max) for each channel rather than the full payload. For `seeding_density`, the payload value itself is logged.
- `log_full_s` (dict[str, float | None]): Full payload logging periods in seconds for `image` and `flow`. When enabled, the full tensor is logged periodically in addition to the statistics recorded by `log`.
  - The interval is checked after the corresponding stream has been computed and logged, so the effective logging time depends on the stream's `sampling_hz`. As a result, the actual logging time may be slightly larger than the configured period and is aligned with the stream sampling schedule.
  - Use `null` / `None` to disable full payload logging.
- `image_topic` / `flow_topic` / `seeding_density_topic`: Output topics for published streams.

### Example configuration

```python
config = {
    "name": "flowgames.vision.publisher",          # required launcher name
    "command_topic": "vision.command",             # command topic for
                                                   # start/stop/episode commands
    "info_topic": "system.info",                   # node lifecycle/status topic
    "first_episode_number": 0,                     # first episode index for
                                                   # the episodic logger
    "camera_config": {                             # backend camera parameters
        "camera_model": "optolution",
        "image_width": 512,
        "image_height": 512,
        "triggered_mode": False,                   # True on the triggered
                                                   # hardware camera, which
                                                   # also carries the laser_*
                                                   # keys here
    },
    "sampling_hz": {
        "image": 20.0,                             # image acquisition/publish-log rate
        "flow": 30.0,                              # flow computation/publish-log rate
        "seeding_density": 5.0,                    # seeding computation/publish-log rate
    },
    "publish": {
        "image": True,                             # publish image pair to image_topic
        "flow": True,                              # publish flow tensor to flow_topic
        "seeding_density": False,                  # publish seeding density to
                                                   # seeding_density_topic
    },
    "log": {
        "image": True,                             # log image min/mean/max
        "flow": True,                              # log flow x/y min/mean/max
        "seeding_density": True,                   # log seeding density payload
    },
    "log_full_s": {
        "image": 1.0,                              # full image payload logging every 1 second
                                                   # (None to disable)
        "flow": None,                              # full flow payload logging disabled
    },
    "image_topic": "vision.images",                # output topic for images
    "flow_topic": "vision.flow",                   # output topic for flow
    "seeding_density_topic": "vision.seeding_density",  # output topic for seeding density
}
```

## Source

[`src/flowgames/vision/camera_launcher.py`](https://github.com/antonioterpin/flowgames/blob/main/src/flowgames/vision/camera_launcher.py)
