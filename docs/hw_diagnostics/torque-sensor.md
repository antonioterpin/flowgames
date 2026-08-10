# Torque sensor (GSV3)

Direct hardware test for the Transmetra TD50 torque sensor with GSV3 amplifier. Multiple modes for inspecting, recording, and stress-testing the sensor with various analysis tools.

## What this tests

- Raw torque sensor readings and filtering
- Sensor latency and timing consistency
- Outlier detection and statistics
- Long-duration stability (soak tests)
- CSV recording and data persistence

## Setup (Linux)

The GSV-3USB amplifier is a USB-serial device owned by the `dialout` group.
Add your user to it once, then log out and back in:

```bash
sudo usermod -aG dialout "$USER"
# log out and back in (or reboot) for the group change to take effect
```

This same `dialout` membership is required by every USB-serial device in
FlowGames (laser, Apisqueen). To run a single command without re-logging in,
prefix it with `sg dialout -c '<command>'`.

## Sensor selection and multiple sensors

Each GSV-3USB amplifier is an FTDI FT2232 that exposes **two** serial
interfaces; the measurement stream is on interface 0. The diagnostic resolves
this for you:

- `--detect-port` — auto-detect by USB identity (vid:pid `0403:6010`),
  returning one data port per physical amplifier. Use this instead of relying
  on a fixed `/dev/ttyUSB*`, which is not stable across replug.
- `--port /dev/ttyUSBx` — target one specific port explicitly.
- `--all` — open **every** detected amplifier and stream raw readings from all
  of them at once, tagged by port (supported with the `raw` mode). A silent
  amplifier shows `None` while a live one shows values, so this is the quickest
  way to confirm which physical sensors are actually streaming:

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run python -m \
    tests.hw_diagnostics.torque_sensor raw --all
```

The fallback `port` used when neither `--detect-port` nor `--port` is given
comes from the shared `src/experiments/shared/configs/torque_sensor.yaml`;
the git-ignored `local.yaml` overrides it per machine
([local configuration](local-config.md)).

## Basic usage

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run python -m \
    tests.hw_diagnostics.torque_sensor <mode> [options]
```

> [!NOTE]
> goggles routes a user's logs through a single shared per-user socket.
> When running more than one instance at once (e.g. one per sensor), give
> each its own `GOGGLES_SOCKET=/run/user/$UID/gg-<unique>.sock` to avoid
> log cross-talk.

## Modes

### raw

Stream raw torque measurements continuously (no filtering). Add
`--datarate {1,10,50,100,500,1000}` to set the sensor rate (overriding the
config `measure_hz`); this flag also works for `filtered` and `raw-filtered`.

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run python -m \
    tests.hw_diagnostics.torque_sensor raw --datarate 50
```

### filtered

Stream filtered torque measurements

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run python -m \
    tests.hw_diagnostics.torque_sensor filtered
```

### raw-filtered

Print both raw and filtered values side-by-side

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run python -m \
    tests.hw_diagnostics.torque_sensor raw-filtered
```

### delay

Measure read latency statistics and classify into histogram ranges to identify timing issues.

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run python -m \
    tests.hw_diagnostics.torque_sensor delay \
    --total-measurements 20000 --verbose
```

### outliers-threshold

Detect measurements exceeding an absolute threshold.

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run python -m \
    tests.hw_diagnostics.torque_sensor outliers-threshold \
    --threshold 0.15
```

### outliers-statistics

Rolling-buffer sigma-based outlier analysis.

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run python -m \
    tests.hw_diagnostics.torque_sensor outliers-statistics \
    --buffer-size 1000 --total-measurements 15000
```

### reset-cycle

Long-duration soak test: Repeatedly connect → configure → start → sample → stop → close for stress testing.

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run python -m \
    tests.hw_diagnostics.torque_sensor reset-cycle \
    --hours 12 --period 3600 --sample-seconds 60 --datarate 1000
```

Disable W&B logging:

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run python -m \
    tests.hw_diagnostics.torque_sensor reset-cycle \
    --hours 12 --period 3600 --sample-seconds 60 --datarate 1000 --no-wandb
```

### record

Record measurements to CSV (raw and/or filtered).

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run python -m \
    tests.hw_diagnostics.torque_sensor record \
    --store --verbose --show-filtered --store-filtered
```

## Common options

- `--verbose`: Print detailed diagnostics
- `--show-filtered`: Display filtered values
- `--store`: Write data to CSV file
- `--no-wandb`: Disable W&B logging

---

## Notes

- Press Ctrl+C to stop most modes gracefully
- CSV files are written in buffered chunks for performance
