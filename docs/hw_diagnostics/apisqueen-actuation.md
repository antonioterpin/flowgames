# Apisqueen propeller actuation

Direct hardware test for the Apisqueen propellers. This tool tests the 3 Apisqueen propellers via serial communication, commanding them with sinusoidal or constant speed profiles.

## What this tests

- Serial communication to Apisqueen
- Sinusoidal command generation

---

## Setup (Linux)

The Apisqueen controller is a USB-serial device owned by the `dialout` group.
Add your user to it once (`sudo usermod -aG dialout "$USER"`, then log out and
back in), or prefix a one-off command with `sg dialout -c '<command>'`.

The controller enumerates as an STM32 ST-Link virtual COM port (vid:pid
`0483:374b`). **Prefer `--detect-port`**: it resolves the controller by that
USB identity rather than a fixed `/dev/ttyACM*`. The port number is not stable
and other devices may share the bus (e.g. an ESP32 debug unit also appears as
`/dev/ttyACMx` and streams unrelated CSV telemetry — pointing the driver at it
yields "Unexpected response from the serial port"). The fallback `port`
comes from the shared `src/experiments/shared/configs/apisqueen.yaml`; the
git-ignored `local.yaml` overrides it per machine
([local configuration](local-config.md)).

---

## Usage examples

### Constant speed (no oscillation)

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8344.sock uv run python -m \
    tests.hw_diagnostics.actuation_apisqueen \
    --freq 0.0 --ampl 0.0 --bias 0.235
```

### Sinusoidal at 1.0 Hz

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8344.sock uv run python -m \
    tests.hw_diagnostics.actuation_apisqueen \
    --freq 1.0 --ampl 0.01 --bias 0.235
```

### Sinusoidal at 0.5 Hz

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8344.sock uv run python -m \
    tests.hw_diagnostics.actuation_apisqueen \
    --freq 0.5 --ampl 0.005 --bias 0.235
```

### Auto-detect serial port

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8344.sock uv run python -m \
    tests.hw_diagnostics.actuation_apisqueen \
    --freq 0.0 --ampl 0.0 --bias 0.235 --detect-port
```

## Parameters

- `--freq`: Frequency of sinusoid in Hz (0.0 for constant speed)
- `--ampl`: Amplitude of sinusoid (normalized speed, 0.0–1.0)
- `--bias`: Mean/center speed (normalized speed, 0.0–1.0); used as constant speed when freq = 0.0
- `--detect-port`: Auto-detect the serial port instead of using the default

---

## Command details
