# Integration V0: open-loop data collection

Collects synchronized actuation and sensor data during open-loop sinusoidal
control. Enables torque sensing and command-loop latency profiling in separate
threads without disrupting the main control loop.

## What this tests

- Propeller (Apisqueen) at constant speed
- Cylinder (Maxon) with sinusoidal velocity profile
- Optional torque sensor feedback (threaded)
- Optional command-loop latency statistics
- Synchronized multi-actuator control at ~30 Hz

## Usage examples

### Basic: command only (no feedback, no latency)

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8374.sock uv run python -m \
    tests.hw_diagnostics.integration_v0.collect_data_sinusoid_open_loop \
    --propeller 0.25 --freq 1.0 --ampl 150
```

### With torque feedback

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8374.sock uv run python -m \
    tests.hw_diagnostics.integration_v0.collect_data_sinusoid_open_loop \
    --propeller 0.25 --freq 1.0 --ampl 150 --torque
```

### With latency measurement

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8374.sock uv run python -m \
    tests.hw_diagnostics.integration_v0.collect_data_sinusoid_open_loop \
    --propeller 0.25 --freq 1.0 --ampl 150 --latency
```

### All three

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8374.sock uv run python -m \
    tests.hw_diagnostics.integration_v0.collect_data_sinusoid_open_loop \
    --propeller 0.25 --freq 1.0 --ampl 150 --torque --latency
```

## Parameters

- `--propeller SPEED`: Propeller speed in normalized units ([-1, 1])
- `--freq HZ`: Cylinder sinusoidal frequency in Hz
- `--ampl RPM`: Cylinder sinusoidal amplitude in RPM
- `--wait-time SECONDS`: Time to wait after setting propeller before starting cylinder (default: 10 s)
- `--torque`: Enable threaded torque sensor reading
- `--latency`: Measure and report command-loop latency statistics
- `--max-measurements N`: Max iterations before stopping (when using latency)

## Notes

- **Torque thread**: When `--torque` is enabled, a separate daemon thread continuously reads the torque sensor without blocking the command loop.
- **Latency profiling**: When `--latency` is enabled, the script tracks the actual command period and prints statistics on shutdown (Ctrl+C).
- **Propeller startup**: The propeller runs for `--wait-time` seconds before the cylinder starts, allowing the system to stabilize.
