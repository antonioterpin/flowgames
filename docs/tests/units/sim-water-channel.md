# Simulated water channel tests

`tests/units/sim_water_channel/` covers the simulated water channel: the
`UpdateStateFn` laws that stand in for the physics, plus the plumbing that
carries their outputs to the rest of the stack (RPC coupling and the
multi-process TinyROS pipeline).

## Laws (pure functions, fast)

| File | What it tests |
|---|---|
| `test_resonant_law.py` | `resonant_drag_law`'s known optimum: the matched-filter torque peaks for a sinusoid at `resonant_freq_hz`, scores ~0 off-resonance and for a constant command, and is maximal at maximum amplitude. |
| `test_factored_law.py` | `factored_drag_law`'s torque factoring into amplitude gain x frequency sign: the published torque (after the sensor's `ScaleFilter` of -1) is maximal at (full amplitude, `f_low`) and minimal at (full amplitude, `f_high`), asserted against independently-derived values. |

## Plumbing

| File | What it tests |
|---|---|
| `test_rpc.py` | Round-trip of the channel RPC state server/client over a real portal socket (push actuator commands, pull sensor values). |
| `test_coupling.py` | Sim actuator/torque-sensor backends couple to the channel only via `settings.CHANNEL_RPC`, and stay self-contained when it is unset. |
| `test_full_pipeline.py` | End-to-end multi-process pipeline: gating on actuator readiness, per-topic publish rates, payload routing, stop-signal termination. |
| `test_resonant_pipeline.py` | The resonant law driven through the real `launch_sim_water_channel` + TinyROS path, pinning the law's time base (one clock advance per channel tick); marked `run_explicitly`. |
