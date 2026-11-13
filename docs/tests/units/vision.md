# Vision System Tests

Located under `tests/units/vision/`.

| File | What it tests |
|---|---|
| `optolution/test_calibration_cli.py` | Calibration CLI, perspective ROI equivalence, output dimensions, capture retries, and local configuration updates that preserve unrelated settings. |
| `optolution/test_calibration_detection.py` | Real tag detection on synthetic images: narrow-border recovery retains source coordinates, and incomplete or extra tags are rejected. |
| `test_camera_base.py` | `CameraConfig` validation and the `get_camera` factory/singleton (sim mode via `CameraSim`). |
| `test_camera_config.py` | Camera config dispatch: on hardware `get_camera_config_from_dict` picks the model's class (`TriggeredCameraConfig` for the Optolution) and validates its laser fields; in simulation the same dict parses as the base `CameraConfig`, so hardware-only fields are neither validated nor warned about; a typo'd key warns naming the key, declared fields stay silent. |
| `test_episode_video.py` | `EpisodeVideo`: decimation counts camera frames (2 keeps frame A of each pair), frames outside an episode are ignored, the buffer stops at its memory cap with one warning, and invalid settings or missing FFmpeg refuse to start; with real FFmpeg, stopping encodes a downscaled `<episode>.mp4` at the decimated rate and frees the buffer, `close()` saves an open clip, float frames stay one video frame each, a failed encode leaves no file, and an empty episode writes nothing. |
| `test_flow_diagnostics.py` | Opt-in support and candidate-warp correlation use the preprocessed image domain and exact flow grid, skip disabled work, publish explicit validity, and validate parameters and network topics before startup. |
| `test_image_publisher.py` | `ImagePublisher` wiring in isolation -- image-pair handling, flow/seeding guards and shapes -- with the camera, laser, estimators and TinyROS mocked. The published flow grid derives from the config, else the estimator's final resize, else the camera's frame. A routing estimator's (ART of PIV) router scores for the last flow are exposed as its logits; other estimators expose none. Also `_camera_read_loop`: a grabbed pair reaching the buffer and bumping the frame sequence, a failed grab warned about and retried rather than fatal, grab errors during shutdown staying silent, and a pair with a missing image dropped instead of published. The PIV video: each grabbed pair is teed to it, episode commands open and close its clips, the `video` config builds it (30 fps from a 60 fps camera at decimation 2) or refuses it without `video.dir`, and `stop()` saves the open clip. |
| `test_camera_sim_pacing.py` | `CameraSim` paces pairs on an absolute period grid: the long-run rate holds the configured `frame_rate` even when every sleep overshoots (a minimum-interval pace drifts slower and starves absolute-grid publishers). |
| `test_camera_sim_ground_truth.py` | `CameraSim.ground_truth_flow`: returns the field the frames are generated from, as one stable object per `set_flow_field` (the zero-latency estimator caches by identity), and raises before any field is set. |
| `test_camera_sim_geometry.py` | `CameraSim` acquisition geometry: without explicit values the camera derives a particle field `scene_scale` times its frame with the window centred, a frame window inside the field is grabbed at its full configured shape, and a window the generator would clamp is rejected at construction naming the axis. |
| `test_camera_launcher.py` | Full-payload logging drops missed deadlines after a stall, logs one current payload, and resumes one full interval later without a burst; every payload of a due set carries the node's `log_full_wandb` choice. The launcher's load-time derivations: an unconfigured simulated camera paces at the image publish rate (an explicit rate wins; a hardware camera is untouched), and estimator input shapes default to the selected camera's frame. |

| `test_camera_launcher_readiness.py` | Deterministic first-image supervision: acquisition-worker death becomes a fatal startup error and shutdown interrupts the pre-ready barrier for cleanup |
| `test_camera_input_checks.py` | `input_checks` rejects every malformed launcher config it guards: argument and required-key shape, the node's wiring in the network config, the scalar settings, the publish/log toggle tables, per-stream topics and rates, and the flow, seeding, image and JAX settings. The checks are ordered, so each case pins the message that order produces. |
| `optolution/hw/test_optolution.py` | `OptolutionCamera._build_laser`: a laser exists only in triggered mode, `detect_laser_port` resolves the port at build time, and a missing laser raises. The driver is imported through `importorskip` (vendor SDK) and the laser is faked, so no device is touched. |

## Coverage notes

- **Hardware drivers** (`OptolutionCamera`, `Laser`): live under
  `src/flowgames/vision/optolution/hw/`. The parts that run without a camera
  attached are covered by `tests/units/vision/optolution/hw/`; anything needing the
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
