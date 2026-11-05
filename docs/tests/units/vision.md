# Vision System Tests

Located under `tests/units/vision/`.

| File | What it tests |
|---|---|
| `optolution/test_calibration_cli.py` | Calibration entry point with a fake camera: help avoids device access, captured geometry is saved as reloadable YAML, optional plots are displayed or saved, and a missing target leaves calibration unchanged. |
| `test_camera_base.py` | `CameraConfig` validation and the `get_camera` factory/singleton (sim mode via `CameraSim`). |
| `test_camera_config.py` | Camera config dispatch: on hardware `get_camera_config_from_dict` picks the model's class (`TriggeredCameraConfig` for the Optolution, `NetworkCameraConfig` for a camera on the network) and validates its fields; in simulation the same dict parses as the base `CameraConfig`, so hardware-only fields are neither validated nor warned about; a typo'd key warns naming the key, declared fields stay silent. |
| `test_flow_diagnostics.py` | Opt-in support and candidate-warp correlation use the preprocessed image domain and exact flow grid, skip disabled work, publish explicit validity, and validate parameters and network topics before startup. |
| `test_image_publisher.py` | Camera acquisition, image and flow shapes, estimator configuration, worker recovery, and episode callbacks. |
| `test_camera_sim_pacing.py` | `CameraSim` paces pairs on an absolute period grid: the long-run rate holds the configured `frame_rate` even when every sleep overshoots (a minimum-interval pace drifts slower and starves absolute-grid publishers). |
| `test_camera_sim_ground_truth.py` | `CameraSim.ground_truth_flow`: returns the field the frames are generated from, as one stable object per `set_flow_field` (the zero-latency estimator caches by identity), and raises before any field is set. |
| `test_camera_sim_geometry.py` | `CameraSim` acquisition geometry: without explicit values the camera derives a particle field `scene_scale` times its frame with the window centred, a frame window inside the field is grabbed at its full configured shape, and a window the generator would clamp is rejected at construction naming the axis. |
| `test_camera_launcher.py` | Stream pacing, payload logging, image formats, scheduled episode capture, and simulated camera configuration. |
| `test_camera_episode_capture.py` | Episode capture uses acquisition timestamps: delayed processing and pre-episode buffers cannot make an early frame eligible. |
| `test_camera_launcher_readiness.py` | Startup readiness, timeout, worker failure, shutdown, and optional capture. |
| `test_camera_input_checks.py` | `input_checks` rejects every malformed launcher config it guards: argument and required-key shape, the node's wiring in the network config, the scalar settings (`first_image_optional` a boolean among them), the publish/log toggle tables, per-stream topics and rates, `frames_per_grab` (1 or 2; 1 refused with flow, seeding density or a published image stream, which need pairs), `log_full_at_s` (`image` only, null or a time of 0 or more; on its own it keeps the image stream active) and `log_full_format` (png, jpg, jpeg), and the flow, seeding, image and JAX settings. The checks are ordered, so each case pins the message that order produces. |
| `optolution/hw/test_optolution.py` | `OptolutionCamera._build_laser`: a laser exists only in triggered mode, `detect_laser_port` resolves the port at build time, and a missing laser raises. The driver is imported through `importorskip` (vendor SDK) and the laser is faked, so no device is touched. |
| `network/hw/test_network.py` | `NetworkCamera` (`camera_model: network`), which reads a camera's video stream through one ffmpeg connection, against a stand-in for ffmpeg: the command (a 0.5 s read-ahead, wall-clock timestamps kept as they come, URL, `frame_rate`, frame size, greyscale raw frames on a pipe; with a `video_dir`, a second output copying the stream into a Matroska recording) and the defaults (10 s `timeout_s`, 1 s `skip_s`); frames within `skip_s` of a connection's first dropped; each grab reads the next frame and one connection serves them all (none before `start()` or a grab, none more on a second start); a stream that fails (ffmpeg's message as the reason), stops mid frame or stalls past `timeout_s` raises `ConnectionError`, and the next grab reconnects no sooner than `reconnect_s` after the close; `close()` ends a waiting grab (a read cut off by it raises `ConnectionError`), kills an ffmpeg that ignores being stopped, and no grab reconnects after it; a missing ffmpeg is refused when built. Episode videos, the cutting stubbed: one recording per connection; an episode cut from the one it began in as `<video_dir>/0007.mp4` when it stops, or at close if open; nothing cut without an episode or a `video_dir`; recordings deleted at close, clips kept; a failed cut, no recording yet or a reconnect mid episode warned about. With the real ffmpeg (skipped without it), against a test pattern streamed live on a local UDP port: frames decoded, and a 2 s episode recorded and kept as `0007.mp4`; `_cut_clip` cuts by wall clock and raises with the reason for an unreadable recording, a span before it, or a clip it cannot write. A config it cannot use is refused naming the field; `get_camera` builds it from the registry. |

| `network/test_network_settings.py` | Independent decoder executables, probe limits, shutdown bounds, recording flush delays and clipping timeouts for multiple camera instances; unavailable recording start times fail without invoking clipping. |

## Coverage notes

- **Hardware drivers** (`OptolutionCamera`, `NetworkCamera`, `Laser`): live under
  the camera model packages. The parts that run without a camera
  attached are covered by the model-specific unit tests; anything needing the
  device is exercised through the hardware diagnostics
  (`tests/hw_diagnostics/vision.py`).
- **End-to-end PIV** (camera node over TinyROS) is covered by the
  node-validation script `tests/node_validation/vision_launcher/`, which
  exits non-zero when a monitored stream stays silent.
- A sim PIV reconstruction (simulated camera -> flowgym estimator) is
  exercised by `tests/sim_diagnostics/vision_flow.py`.
- The estimator's **real-time budget** is a timing
  assertion, not a unit test, and lives in
  [`tests/benchmarks/`](../benchmarks.md).

## Material particle exposures

| File | What it tests |
|---|---|
| `test_camera_sim_particles.py` | `CameraSim` exposes externally advected particles as grayscale frames, wraps periodic boundaries, preserves image geometry, switches between particle and flow input, releases exposures on close, allows closed rendered cameras to be collected, and reuses particle-render compilation for live cameras. |
| `test_flow_estimators.py` | Shared FlowGym setup respects preprocessing and output geometry; independent pairs do not inherit previous estimates. |
| `test_timestamped_flow.py` | Episode-stamped primary flow preserves physical units, rejects pre-episode packets, uses a distinct wired topic, and gives each camera stream its own frame cursor. |
