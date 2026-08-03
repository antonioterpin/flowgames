# Unit tests

```{toctree}
:maxdepth: 2
:hidden:

core
environment
environment-fsm
actuation
torque-sensor
vision
experiments
sim-water-channel
viewer
dashboard
filter-bank
hw-diagnostics
```

| Subsystem | Document |
|-----------|----------|
| [Core](core.md) | Shared library modules: utils, settings, logging, USB discovery, Component base, replay agent/launcher, docs-extras guard |
| [Environment](environment.md) | Config validation, state/types, thread safety, sim-channel autowiring, Gym wrapper |
| [FSM — Finite State Machine](environment-fsm.md) | Detailed FSM behavior, per-agent async modes, full cycles, thread safety |
| [Actuation](actuation.md) | Cross-backend contracts, CAN protocol, device drivers, hardware smoke tests |
| [Torque Sensor](torque-sensor.md) | GSV3 hardware sensor, simulated sensor, publisher |
| [Vision](vision.md) | Camera configuration, factory pattern, singleton behavior |
| [Experiments](experiments.md) | Data collection, open-loop solvers end-to-end, sine spec, team presets, viewer-demo cleanup |
| [Simulated Water Channel](sim-water-channel.md) | Channel laws (resonant, factored, wake mode), RPC coupling, multi-process pipeline |
| [Viewer](viewer.md) | Numeric-series stream helpers |
| [Dashboard](dashboard.md) | Dashboard web app (motor auto-detection, lifecycle, hide-what-is-not-detected) |
| [Filter Bank](filter-bank.md) | Filter-bank launcher and publisher |
| [Hardware Diagnostics Tooling](hw-diagnostics.md) | Diagnostics harness, machine-local config overlay, detect-port helpers, vision diagnostic imports |
