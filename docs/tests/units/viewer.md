# Viewer tests

`tests/units/viewer/` covers the flowgames viewer subsystem.

| File | What it tests |
|---|---|
| `test_streams.py` | `flowgames.viewer.streams` numeric-series helpers: scalar/feedback extraction from payloads (including bad-payload handling) and `StreamConfig` validation and topic union. |
| `test_viewer_config.py` | The three builders between the viewer's YAML and the running page: `build_stream_config` resolving transforms by name and rejecting a typo, `_series_specs` flattening panels into `<panel>/<label>` keys with their extraction settings, and `_build_layout` defaulting the frontend's fields and cycling the series palette. The layout's keys are checked against the specs the buffer stores under, since a mismatch draws an empty plot. |
| `test_transforms.py` | `flowgames.viewer.transforms`, the one copy of the flow visualizations both diagnostics import: array (not figure) outputs, the fixed-`maxrad` heatmap scale the hardware dashboard needs to stay stable across frames, and the `vorticity_clip=None` auto-scale. |
