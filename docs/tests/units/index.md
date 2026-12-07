# Unit tests

```{toctree}
:maxdepth: 2
:hidden:

core
geometry
agents
environment
environment-fsm
actuation
torque-sensor
loadcell
vision
recording
experiments
sim-water-channel
viewer
run-viewer
dashboard
aux-nodes
hw-diagnostics
```

Every folder here mirrors the package it covers, so a test's location is
derivable from the module path it exercises -- see
[the testing standard](../../standards/testing.md).

| Subsystem | Document |
|-----------|----------|
| [Core](core.md) | Shared library modules: utils, settings, logging, USB discovery, Component base |
| [Geometry](geometry.md) | Boundary estimation for multidimensional point clouds |
| [Agents](agents.md) | Agent configuration types and the `AgentsConfig.make` builder |
| [Environment](environment.md) | Config validation, state/types, thread safety, sim-channel autowiring, Gym wrapper |
| [FSM -- Finite State Machine](environment-fsm.md) | Detailed FSM behavior, per-agent async modes, full cycles, thread safety |
| [Actuation](actuation.md) | Cross-backend contracts, CAN protocol, device drivers, bus and channel discovery, hardware smoke tests |
| [Torque Sensor](torque-sensor.md) | Sensor config, publisher and launcher, GSV3 hardware sensor, simulated sensor |
| [Load Cell](loadcell.md) | Lift/drag load cell config, factory, publisher and launcher, CAN protocol, driver and operator tool |
| [Vision](vision.md) | Camera configuration, factory pattern, image publisher, laser-triggered driver |
| [Recording](recording.md) | Episode snapshots, packet video recording, simulation, reconnection, and clip recovery |
| [Experiments](experiments.md) | Data collection, open-loop solvers end-to-end, sine spec, team presets, viewer-demo cleanup, trajectory replay |
| [Simulated Water Channel](sim-water-channel.md) | Channel laws (resonant, factored, wake-coupled), RPC coupling, multi-process pipeline |
| [Viewer](viewer.md) | Numeric-series stream helpers |
| [Run viewer](run-viewer.md) | Reading run logs, chart binning, media, trials and the HTTP server |
| [Dashboard](dashboard.md) | Dashboard web app (motor auto-detection, lifecycle, hide-what-is-not-detected) |
| [Auxiliary Nodes](aux-nodes.md) | Filter-bank launcher and publisher |
| [Hardware Diagnostics Tooling](hw-diagnostics.md) | Diagnostics harness, machine-local config overlay, detect-port helpers, vision diagnostic imports |

Repository-hygiene guards mirror no package and therefore live outside
`tests/units/` -- see [repository guards](../repo.md).
