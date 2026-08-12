# MyActuator CAN bus motors

Direct hardware test for MyActuator motors on the shared CAN bus (1 Mbit/s). Commands one or more motors independently with constant or sinusoidal speed profiles, useful for verifying CAN communication, motor responses, and identifying hardware issues.

## Driver setup

The Python `canlib` package is already declared in `pyproject.toml`, but it requires Kvaser's native drivers to be installed on the host. The shell-quoting examples below show how to set the `GOGGLES_SOCKET` env var on each platform -- everything after `uv run` is identical across OSes.

### Windows

1. **Install the Kvaser drivers and SDK** from <https://kvaser.com/download/>:
    - *Kvaser Drivers for Windows* (required -- provides `canlib32.dll`).
    - *Kvaser CANlib SDK* (recommended -- ships diagnostic tools like `canMonitor`).
2. **Plug in the Kvaser interface** (e.g. Leaf Light, USBcan) and verify it appears in *Kvaser Hardware* (Start menu) with a non-negative channel index.
3. **Sync the Python environment** from the repo root:

    ```powershell
    uv sync
    ```

4. **Sanity-check the bus** with the auto-detect flag -- it enumerates channels and tries each until a motor replies:

    ```powershell
    $env:GOGGLES_SOCKET = "$env:TEMP\gg-9374.sock"
    uv run python -m tests.hw_diagnostics.myactuator.actuation_myactuator `
        --motor 1=60 --detect-channel --seconds 5
    ```

    If you hit `ImportError: canlib` or `canERR_NOTFOUND`, the Kvaser drivers are missing or the device isn't enumerated -- reinstall and re-plug before re-running.

In the examples below, replace the Linux `GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run ...` prefix with `$env:GOGGLES_SOCKET="$env:TEMP\gg-9374.sock"; uv run ...` (PowerShell) or `set GOGGLES_SOCKET=%TEMP%\gg-9374.sock && uv run ...` (cmd).

### Linux

Kvaser ships official open-source drivers (`kvaser-linuxcan`) and a userspace `canlib` shared library that the Python `canlib` package binds to.

**One command** (wraps steps 1-2 below: downloads the current linuxcan,
installs the build prerequisites, registers the kernel module with DKMS,
installs the CANlib SDK, and finishes with
`fix-kvaser-driver.sh --persist` so linuxcan -- not the in-kernel
`kvaser_usb` driver -- owns the adapter from now on; pass a downloaded
tarball as the argument to skip the download):

```bash
sudo scripts/install-kvaser-driver.sh
```

The by-hand equivalent:

1. **Install build prerequisites** (Debian/Ubuntu). Include `dkms` so the
    driver auto-rebuilds on kernel upgrades (strongly recommended -- see the
    warning below):

    ```bash
    sudo apt-get install dkms build-essential linux-headers-$(uname -r) \
        pkg-config
    ```

2. **Install Kvaser's Linux driver + CANlib SDK** from <https://kvaser.com/linux-drivers-and-sdk/>.

    **Recommended -- DKMS install** (rebuilds automatically after every
    kernel upgrade):

    ```bash
    tar xzf linuxcan.tar.gz && cd linuxcan
    make dkms
    sudo make dkms_install     # registers linuxcan with DKMS + builds it
    sudo modprobe mhydra

    # CANlib userspace SDK (provides libcanlib.so + listChannels)
    cd canlib && make && sudo make install && sudo ldconfig
    ```

    **Alternative -- plain build** (simpler, but you must redo it by hand
    after *every* kernel upgrade):

    ```bash
    tar xzf linuxcan.tar.gz && cd linuxcan
    make && sudo make install && sudo modprobe mhydra
    cd canlib && make && sudo make install && sudo ldconfig
    ```

    Either way this builds Kvaser's **proprietary linuxcan kernel
    modules** (`mhydra` for Leaf v2/v3, U100 and other Hydra-generation
    devices; `leaf` for older Leaf Light; plus `usbcanII`, `pciefd`,
    `virtualcan`) **and** `libcanlib.so` under `/usr/lib`.

    > [!IMPORTANT]
    > `canlib` binds to these linuxcan modules -- **not** to the mainline
    > SocketCAN `kvaser_usb` driver. Installing only `libcanlib.so`
    > (e.g. as a transitive dependency) is **not enough**: with no
    > linuxcan kernel module loaded, `canlib.getNumberOfChannels()`
    > returns `0` and `detect_port()` finds nothing, so the hardware test
    > silently skips with *"No Kvaser CAN channel detected"* even though
    > `lsusb` shows the device. You must build the `linuxcan` kernel
    > modules (above) and load one (`sudo modprobe mhydra`).

    > [!WARNING]
    > **A plain `make install` builds only for the *running* kernel.**
    > After an `apt` kernel upgrade and reboot, the `mhydra` module no
    > longer exists for the new kernel, so a previously-working Kvaser
    > setup starts reporting `0` channels and the hardware test skips
    > again. Check with `lsmod | grep mhydra` (empty) and
    > `ls /lib/modules/$(uname -r)/ -R | grep mhydra` (missing). Fixes:
    > re-run the plain build against the new kernel, **or** use the DKMS
    > install above so it rebuilds automatically. DKMS is why, e.g., your
    > NVIDIA module survives kernel bumps -- do the same for linuxcan.

3. **Plug in the Kvaser interface** and verify it enumerates. All three
    must agree -- the USB device, a loaded linuxcan module, and a non-zero
    `canlib` channel count:

    ```bash
    lsusb | grep -i kvaser                 # USB device present
    lsmod | grep -E 'mhydra|leaf|kvaser'   # linuxcan module loaded
    /usr/sbin/listChannels                 # ships with the SDK
    # canlib's own view (this is what detect_port uses):
    uv run python -c "from canlib import canlib; \
        print('channels:', canlib.getNumberOfChannels())"
    ```

    If `lsusb` shows the Leaf but `lsmod` is empty and
    `getNumberOfChannels()` prints `0`, the linuxcan driver is not loaded
    (`libcanlib.so` alone does not provide channels). Try
    `sudo modprobe mhydra`; if that fails with *"Module mhydra not
    found"*, the module was never built for the running kernel -- almost
    always because the kernel was upgraded after a plain (non-DKMS)
    install (see the kernel-upgrade warning in step 2). Rebuild it for the
    current kernel, or reinstall via DKMS.

    If `lsusb` shows the Leaf **and** `mhydra` is loaded but the channel
    count is still `0`, the adapter is almost certainly claimed by the
    in-kernel SocketCAN driver instead of linuxcan -- see
    [Troubleshooting](#adapter-present-but-canlib-sees-0-channels).

4. **Sync the Python environment and sanity-check the bus**:

    ```bash
    uv sync
    GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
        tests.hw_diagnostics.myactuator.actuation_myactuator \
        --motor 1=60 --detect-channel --seconds 5
    ```

    If `listChannels` shows the device but the Python script raises a permissions error, your user isn't in the group that owns `/dev/kvaser_usb*` -- add yourself (typically `dialout` or `plugdev`) and log out/in.

### macOS

> **Warning:** Kvaser does **not** ship a macOS driver. The `canlib` Python package will install but cannot open a channel, so any hardware test that touches the bus will fail at runtime. Use Windows or Linux for hardware-in-the-loop testing. Pure-software tests that fake the bus (every `tests/units/actuation/hw/test_myactuator_*.py` except `test_myactuator_hardware.py`) still run on macOS -- `test_myactuator_hardware.py` is auto-skipped when no Kvaser device is detected.

## Troubleshooting (Linux)

The driver and the dashboard log these failures with the fix attached (an
ERROR from the `flowgames.actuation.hw.myactuator` logger); this section is
the long-form version.

### Adapter present but canlib sees 0 channels

Two driver stacks exist for Kvaser USB adapters and they **conflict**: the
mainline SocketCAN `kvaser_usb` module (ships with the kernel) and Kvaser's
linuxcan `mhydra` module (the one `canlib` binds to). Whichever loads first
claims the device -- after a reboot or a replug the in-kernel one usually
wins, and `canlib.getNumberOfChannels()` returns `0` even though `lsusb`
shows the adapter and `lsmod` shows `mhydra` loaded.

Check which driver holds the adapter, and fix it:

```bash
# Which driver is bound? (vendor 0bfd = Kvaser)
for d in /sys/bus/usb/devices/*; do
  [ "$(cat $d/idVendor 2>/dev/null)" = "0bfd" ] && \
    ls -l $d/*:*/driver | sed 's/.*-> //'
done

sudo scripts/fix-kvaser-driver.sh            # rebind to mhydra now
sudo scripts/fix-kvaser-driver.sh --persist  # + blacklist kvaser_usb so the
                                             #   fix survives reboots/replugs
```

`detect_port()` / `scan_bus()` diagnose this state themselves (adapter on
USB, zero channels) and ERROR-log the same fix, so a dashboard or experiment
run tells you what to do instead of silently showing no motors.

### Scan finds no motors

`ActuatorMyActuator.scan_bus` -- used by the dashboard's `detect_motors` and
by `--detect-channel` -- classifies a silent scan from bus evidence and logs
the verdict:

- **"CAN bus fault … no probe was ever acknowledged"** (ERROR) -- the bus is
  electrically dead. On CAN, *any* powered, correctly wired node
  acknowledges every valid frame regardless of protocol, so this cannot be
  explained by wrong ids or idle motors. Check, in order: CAN_H/CAN_L
  continuity (and polarity) between the Kvaser and the motor chain, the
  120 Ω termination at **both** bus ends, the common ground, and that every
  node runs at the same bitrate (default 1M). Kvaser DB9 pinout: pin 7 =
  CAN_H, pin 2 = CAN_L, pin 3 = GND.
- **"bus is alive … but no MyActuator replied"** (WARNING) -- frames are
  acknowledged, so the wiring is fine; the powered nodes just are not
  (reachable) MyActuator motors -- ids outside the scanned range, or a
  different CAN device on the bus.

## What this tests

- CAN bus communication on channel 0 at 1 Mbit/s
- Individual motor speed commands and feedback (RPM)
- Per-motor sinusoidal or constant speed profiles
- Multiple motors operating simultaneously

---

## Motor specification format

Each `--motor` argument follows:

```
--motor ID=BIAS_RPM[:AMPL_RPM[:FREQ_HZ]]
```

Where:
- `ID`: CAN motor ID
- `BIAS_RPM`: Constant speed, or mean of sinusoid (RPM)
- `AMPL_RPM`: Half-amplitude of sinusoid (RPM, default 0.0 → constant speed)
- `FREQ_HZ`: Sinusoid frequency in Hz (default 0.0 → constant speed)

## Usage examples

### Multiple motors at constant speeds for 10 seconds

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    tests.hw_diagnostics.myactuator.actuation_myactuator \
    --motor 31=60 --motor 32=150 --motor 30=0:150:1.0 --seconds 10
```

### Two motors: forward and reverse

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    tests.hw_diagnostics.myactuator.actuation_myactuator \
    --motor 1=60 --motor 2=-60
```

### Single motor with sinusoidal command


```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    tests.hw_diagnostics.myactuator.actuation_myactuator \
    --motor 1=0:80:1.0 --seconds 20
```

### Three motors with different sinusoids

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    tests.hw_diagnostics.myactuator.actuation_myactuator \
    --motor 1=50 --motor 2=0:80:2.0 --motor 3=-30:20:0.5 --seconds 30
```

### Run indefinitely (Ctrl+C to stop)

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    tests.hw_diagnostics.myactuator.actuation_myactuator \
    --motor 1=60 --seconds 0
```

### Auto-detect Kvaser CAN channel

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    tests.hw_diagnostics.myactuator.actuation_myactuator \
    --motor 1=60 --detect-channel
```

## Parameters

- `--motor ID=SPEC`: Motor specification (repeatable; can specify multiple motors)
- `--seconds N`: Duration in seconds (0 = run indefinitely until Ctrl+C)
- `--detect-channel`: Auto-detect the Kvaser CAN channel

---

## MyActuator CAN CLI

Lower-level CLI for direct motor control, CAN ID configuration, and debugging. Conservative multi-motor strategy: refreshes setpoints periodically, repeats initial commands, inserts delays between writes, and flushes TX after each write.

It is a provisioning tool (its `set-id` permanently rewrites motor
firmware CAN IDs), living next to the protocol it wraps in
`src/flowgames/actuation/hw/myactuator/cli/`. Besides `python -m
flowgames.actuation.hw.myactuator.cli` shown below, an installed
environment also exposes it as the `flowgames-myactuator` console script.

### Commands

#### Read CAN ID of connected motor

Reads the CAN ID of the only motor powered on the bus.

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    flowgames.actuation.hw.myactuator.cli read-id
```

#### Set CAN ID

Sets the CAN ID of the only powered motor on the bus. **Warning: only one motor should be powered**.

```bash
# Set motor CAN ID to 11
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    flowgames.actuation.hw.myactuator.cli set-id 11

# Set and verify
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    flowgames.actuation.hw.myactuator.cli set-id 11 --verify
```

#### Run motors at constant speed

Send speed commands to one or more motors for a fixed duration.

```bash
# Run two motors for 10 seconds, then stop
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    flowgames.actuation.hw.myactuator.cli \
    speed --motor 31=200 --motor 32=500 --seconds 10

# Monitor motor replies while running
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    flowgames.actuation.hw.myactuator.cli \
    speed --motor 31=200 --motor 32=500 --seconds 10 --monitor

# Send once and keep running (no automatic stop)
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    flowgames.actuation.hw.myactuator.cli \
    speed --motor 31=200 --motor 32=500 --seconds 0 --no-stop --send-rate-hz 0
```

#### Stop motors

Send stop command to one or more motors.

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    flowgames.actuation.hw.myactuator.cli \
    stop --motor-id 31 --motor-id 32
```

### CLI Parameters

**Common options:**
- `--channel N`: Kvaser channel index (default: 0)
- `--bitrate RATE`: CAN bitrate (1M, 500K, 250K, 125K, etc.; default: 1M)

**speed command:**
- `--motor ID=SPEED_RPM`: Motor ID and target speed in RPM (repeatable)
- `--seconds N`: Duration before stopping (0 = send-once mode)
- `--send-rate-hz N`: Re-send commands at this rate (0 = send-once)
- `--startup-burst N`: Repeat initial command batch N times (default: 3)
- `--inter-frame-delay-ms N`: Delay between writes to different motors (default: 2.0 ms)
- `--monitor`: Log motor replies while running
- `--no-stop`: Do not send stop command at the end
- `--read-timeout-ms N`: CAN read timeout (default: 50 ms)
- `--stop-ack-timeout N`: Wait time for stop acknowledgements (default: 1.0 s)
