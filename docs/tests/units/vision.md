# Vision System Tests

| File / Folder | What it tests |
|---|---|
| `sim/test_camera_base.py` | Camera model config validation, abstract base class pattern, factory/singleton pattern (get_camera), simulation mode with CameraSim |

## Coverage notes

- **Image publisher pipeline**: covered by integration tests rather than unit tests.
- **Hardware camera drivers** (`EconCamera`, `Optolution`, `Laser`): live under `src/flowgames/vision/hw/` and are exercised through the hardware diagnostics rather than unit tests.
