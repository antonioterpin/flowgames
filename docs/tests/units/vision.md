# Vision System Tests

| File / Folder | What it tests |
|---|---|
| `sim/test_camera_base.py` | Camera model config validation, abstract base class pattern, factory/singleton pattern (get_camera), simulation mode with CameraSim |

## Coverage notes

- **Image publisher pipeline**: Currently out of scope for unit tests; tested in integration tests
- **Hardware camera drivers**: Covered separately in `src/flowgames/vision/hw/` (EconCamera, Optolution, Laser) — unit tests not yet implemented
