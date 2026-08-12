# Maxon cylinder actuation

Direct hardware test for the Maxon EPOS2 cylinder motor control. This tool tests the single Maxon motor via serial EPOS protocol, commanding it with sinusoidal or constant speed profiles and reading feedback.

## Driver setup

The Maxon EPOS2 is driven through Maxon's proprietary **EPOS Command Library**, loaded at
runtime via `ctypes`. It is **not** on PyPI and must be installed on the host -- the actuator
raises `FileNotFoundError` at construction if the shared library is missing. The library
path is machine-local: set `maxon.epos_library_path` in the git-ignored
`local.yaml` (see
[local configuration](local-config.md)). The installer's target is:

```
/opt/EposCmdLib_6.8.1.0/lib/x86_64/libEposCmd.so.6.8.1.0
```

### Linux

**One command**, after the download in step 1 (the EULA makes the
download itself manual): it wraps steps 2-3 below and prints the
`maxon.epos_library_path` value to copy into `local.yaml`:

```bash
sudo scripts/install-epos-library.sh EPOS-Linux-Library-En.zip
```

The by-hand equivalent:

1. **Download the EPOS Linux Library** (version 6.8.1.0, ARM/Intel 32/64-bit) from
   <https://www.maxongroup.com> → *Downloads* → search "EPOS Command Library". You get
   `EPOS-Linux-Library-En.zip` (~8 MB). Accept Maxon's EULA.

2. **Extract and run the bundled installer from inside the extracted directory.** The
   installer uses relative paths, so running it from anywhere else silently skips the file
   copies (while still creating dangling `/usr/lib` symlinks):

    ```bash
    unzip EPOS-Linux-Library-En.zip -d epos       # no unzip? see note below
    cd epos/EPOS_Linux_Library
    sudo bash install.sh
    ```

    This copies the libraries to `/opt/EposCmdLib_6.8.1.0/`, creates the
    `/usr/lib/libEposCmd.so` and `/usr/lib/libftd2xx.so` symlinks, and installs the FTDI
    udev rules so the USB adapter is accessible.

3. **Join the `dialout` group** so the FTDI serial device is readable, then log out/in:

    ```bash
    sudo usermod -aG dialout $USER
    ```

4. **Verify** the library loads and the motor is reachable:

    ```bash
    uv run python -c "from ctypes import CDLL; \
        CDLL('/opt/EposCmdLib_6.8.1.0/lib/x86_64/libEposCmd.so.6.8.1.0'); print('EPOS lib OK')"
    ```

> [!NOTE]
> If your host lacks `unzip`, extract with Python instead:
> `python -c "import zipfile; zipfile.ZipFile('EPOS-Linux-Library-En.zip').extractall('epos')"`.

> [!WARNING]
> **Port naming and `--detect-port`.** The EPOS library addresses FTDI adapters by its own
> enumeration index (`USB0`, `USB1`, …), which is **not** the `/dev/ttyUSBn` number. The
> actuator derives the EPOS port name from the configured tty path, so the default
> `port: /dev/ttyUSB0` maps to `USB0` -- and the EPOS library reports a single connected
> EPOS2 as `USB0` even when the cylinder enumerates as a higher `/dev/ttyUSBn` (the
> GSV-3USB torque sensors are also FTDI devices and shift the tty numbering).
> `--detect-port` picks the *tty path* of the FTDI device, so it can hand the EPOS library
> an index that doesn't exist and `VCS_OpenDevice` fails with `0x10000008`. **For a single
> EPOS2, omit `--detect-port` and rely on the default `USB0` mapping.**

## What this tests

- Serial EPOS protocol communication
- Motor speed feedback (RPM) and responsiveness
- Sinusoidal command generation and tracking

---

## Usage examples

### Constant speed (no oscillation)

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-4724.sock uv run python -m \
    tests.hw_diagnostics.maxon.actuation_maxon \
    --freq 0.0 --ampl 100
```

### Sinusoidal actuation at 1.0 Hz, 150 RPM amplitude

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-4724.sock uv run python -m \
    tests.hw_diagnostics.maxon.actuation_maxon \
    --freq 1.0 --ampl 150
```

### Higher frequency, larger amplitude

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-4724.sock uv run python -m \
    tests.hw_diagnostics.maxon.actuation_maxon \
    --freq 3.0 --ampl 200
```

## Parameters

- `--freq`: Frequency of sinusoid in Hz (0.0 or negative for constant speed)
- `--ampl`: Amplitude of sinusoid in RPM; when freq ≤ 0, this is the constant speed in RPM
- `--detect-port`: Auto-detect the serial port instead of using the default. See the
  warning under [Driver setup](#driver-setup) -- for a single EPOS2 this is usually **not**
  what you want; prefer the default `USB0` mapping.

---

## Latency benchmarking

The `actuation_maxon_benchmark` tool measures command-loop and feedback-read latency to profile system responsiveness.

### Measurement modes

- `command_delay`: Time required for `actuator.apply(command)` to execute
- `feedback_delay`: Time required for `actuator.get_feedback()` to execute
- `measurement`: Feedback-read latency while optionally commanding in the background

### Usage examples

### Measure command delay (constant value)

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9566.sock uv run python -m \
    tests.hw_diagnostics.maxon.actuation_maxon_benchmark \
    --mode command_delay
```

### Measure command delay with sinusoidal drive

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9566.sock uv run python -m \
    tests.hw_diagnostics.maxon.actuation_maxon_benchmark \
    --mode command_delay \
    --actuation-mode speed \
    --max-value 150 \
    --command-freq 10
```

### Measure feedback delay

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9565.sock uv run python -m \
    tests.hw_diagnostics.maxon.actuation_maxon_benchmark \
    --mode feedback_delay \
    --rpm 150
```

### Measure feedback latency (no commanding)

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9565.sock uv run python -m \
    tests.hw_diagnostics.maxon.actuation_maxon_benchmark \
    --mode measurement
```

### Parameters

- `--mode`: One of `command_delay`, `feedback_delay`, or `measurement` (default: `measurement`)
- `--actuation-mode`: One of `speed`, `current`, or `position` (default: `speed`)
- `--max-value`: Mode-dependent max command value in RPM, mA, or encoder counts (default: 150)
- `--command-profile`: One of `none`, `constant`, or `sinusoid` (default: `none`). `command_delay` uses it in the main loop; `measurement` uses it for the optional background command thread
- `--command-freq`: Frequency of sinusoidal command in Hz (default: 10)
- `--command-rate`: Command send rate in Hz for background measurement mode (default: 30)
- `--rpm`: RPM setpoint for feedback delay measurement (default: 0)
- `--total-measurements`: Number of iterations to record before stopping (default: 15000)
- `--delay`: Delay in seconds between iterations (default: 0)
- `--config`: Path to the Maxon config YAML (default: the copy next to the script)
- `--detect-port`: Detect the port automatically
- `--no-wandb`: Do not attach the W&B handler (console output only)
- `--verbose`: Enable verbose logging
