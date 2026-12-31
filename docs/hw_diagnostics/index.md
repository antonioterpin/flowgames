# Hardware diagnostics

Manual testing scripts for individual components (actuators, sensors, cameras, etc.). Use these to verify that each subsystem works correctly in isolation **before** running full end-to-end experiments.

**When to use:** Bring up new hardware, debug communication issues, or verify a component after maintenance.

**On a fresh install**, first create the machine-local config overlay -- the values identifying your tabletop water channel and the machine driving it (device serials, calibration, port assignments) live in a git-ignored `local.yaml`, not in the committed configs: see [local configuration](local-config.md).

## Command shorthands

`uv sync` installs these executable names from `[project.scripts]` in
`pyproject.toml`. Run them from the checkout with
`uv run --no-sync <command> ...`; `--no-sync` preserves the environment's
installed extras. Every command accepts `--help` without accessing hardware.

If the environment was installed before these aliases were added, refresh
just FlowGames without changing its dependencies:

```bash
uv pip install --no-deps --editable .
uv run --no-sync flowgames-torque --help
```

| Command | Purpose and effect |
|---|---|
| `flowgames-gsv-amplifiers` | List torque amplifier serial numbers and data ports; opens no port. |
| `flowgames-detect-torque` | Find the first torque data port; `--config` also rewrites the supplied YAML/JSON file. |
| `flowgames-detect-laser` | Probe candidate serial ports to identify the laser; `--config` also rewrites the supplied YAML/JSON file. |
| `flowgames-torque` | Stream, record, or diagnose torque measurements; opens the sensor. |
| `flowgames-myactuator` | Low-level CAN provisioning, speed, and stop commands; see [their effects](myactuator.md). |
| `flowgames-myactuator-test` | Drive the selected CAN motors with the production driver and configured speed limits. |
| `flowgames-myactuator-benchmark` | Drive selected CAN motors and measure command/feedback call timing. |
| `flowgames-maxon` | Drive the Maxon motor with a sinusoidal speed command. |
| `flowgames-maxon-benchmark` | Drive the Maxon motor and measure timing. |
| `flowgames-apisqueen` | Drive the selected propellers with a sinusoidal or constant command. |
| `flowgames-vision` | Capture images, estimate flow or visible particle density, or stop the laser. |
| `flowgames-calibrate` | Capture the calibration target and rewrite `src/flowgames/vision/optolution/calibration/vision.yaml`; requires the `dev` extra. |
| `flowgames-dashboard` | Start the web dashboard and its enabled hardware nodes. |
| `flowgames-pids` | List tracked processes or stop them with an explicit cleanup subcommand. |

The aliases forward the same arguments to the existing commands. For example:

```bash
uv run --no-sync flowgames-torque raw --detect-port
# Equivalent module invocation:
uv run --no-sync python -m tests.hw_diagnostics.torque_sensor raw --detect-port
```

The hardware diagnostic shortcuts require an editable checkout installation:
their implementations and supporting configs live in `tests/hw_diagnostics/`
and `src/experiments/shared/configs/`. A wheel-only installation reports how
to install the checkout. Existing `python -m tests.hw_diagnostics.…` commands
continue to work with the same arguments, configs, and `local.yaml` overlay.

```{toctree}
:maxdepth: 1

local-config
can-channels
dashboard
apisqueen-actuation
maxon-actuation
myactuator
kstx06plus-operator
load-cell
load-cell-operator
foil-preflight
torque-sensor
vision
```
