# Viewer tests

`tests/units/viewer/` covers the flowgames viewer subsystem.

| File | What it tests |
|---|---|
| `test_streams.py` | `flowgames.viewer.streams` numeric-series helpers: scalar/action/feedback extraction from payloads (including bad-payload handling) and `StreamConfig` validation and topic union. |
