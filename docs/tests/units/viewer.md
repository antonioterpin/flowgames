# Viewer tests

`tests/units/viewer/` covers the flowgames viewer subsystem.

| File | What it tests |
|---|---|
| `test_streams.py` | `flowgames.viewer.streams` numeric-series helpers: scalar/action/feedback extraction from payloads (including bad-payload handling) and `StreamConfig` validation and topic union. |
| `test_transforms.py` | `flowgames.viewer.transforms`, the one copy of the flow visualizations both diagnostics import: array (not figure) outputs, the fixed-`maxrad` heatmap scale the hardware dashboard needs to stay stable across frames, and the `vorticity_clip=None` auto-scale. |
