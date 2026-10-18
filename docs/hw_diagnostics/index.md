# Hardware diagnostics

Manual testing scripts for individual components (actuators, sensors, cameras, etc.). Use these to verify that each subsystem works correctly in isolation **before** running full end-to-end experiments.

**When to use:** Bring up new hardware, debug communication issues, or verify a component after maintenance.

**On a fresh install**, first create the machine-local config overlay -- the values identifying your tabletop water channel and the machine driving it (device serials, calibration, port assignments) live in a git-ignored `local.yaml`, not in the committed configs: see [local configuration](local-config.md).

```{toctree}
:maxdepth: 1

local-config
dashboard
apisqueen-actuation
maxon-actuation
myactuator
kstx06plus-operator
load-cell
load-cell-operator
torque-sensor
vision
```
