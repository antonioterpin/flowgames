# Vision System Tests

Located under `tests/units/vision/`.

| File | What it tests |
|---|---|
| `test_camera_base.py` | `CameraConfig` validation and the `get_camera` factory/singleton (sim mode via `CameraSim`). |
| `test_camera_config.py` | Camera config dispatch: `get_camera_config_from_dict` picks `CameraConfig` vs `TriggeredCameraConfig` by `camera_model`. |
| `test_image_publisher.py` | `ImagePublisher` wiring in isolation — image-pair handling, flow/seeding guards and shapes — with the camera, laser, estimators and TinyROS mocked. |
| `test_flow_estimator_latency.py` | The flow estimate runs under the real-time threshold (3 ms/frame). GPU target; **skipped** on a CPU-only jax install (run with the `cuda13` extra). |
| `hw/test_optolution.py` | `OptolutionCamera._build_laser`: a laser exists only in triggered mode, `detect_laser_port` resolves the port at build time, and a missing laser raises. The driver is imported through `importorskip` (vendor SDK) and the laser is faked, so no device is touched. |

## Coverage notes

- **Hardware drivers** (`OptolutionCamera`, `Laser`): live under
  `src/flowgames/vision/hw/`. The parts that run without a camera
  attached are covered by `tests/units/vision/hw/`; anything needing the
  device is exercised through the hardware diagnostics
  (`tests/hw_diagnostics/vision.py`).
- **End-to-end PIV** (camera node over TinyROS) is covered by the
  node-validation test `tests/node_validation/vision_launcher/`.
- A sim PIV reconstruction (simulated camera → flowgym estimator) is
  exercised by `tests/sim_diagnostics/vision_flow.py`.
