# MyActuator CAN bus motors

MyActuator motors share a Kvaser CAN bus, normally at 1 Mbit/s. Enumerate
adapters first, inventory motors on an idle bus, then run an explicitly
chosen motion test. Changing CAN IDs is a separate provisioning operation.

## First checks and expected results

Use the environment provisioned for this machine. `uv run --no-sync`
uses that environment without syncing it. If provisioning is needed,
choose **one** CUDA variant:

```bash
# CUDA 12 (this machine)
uv sync --extra dev --extra cuda12
```

```bash
# CUDA 13 alternative, on a compatible machine
uv sync --extra dev --extra cuda13
```

Add `--extra stable-baselines3` to the chosen sync to run the optional
PPO/SB3 tests. Keep the selected extras on subsequent syncs; a bare
`uv sync` can remove them.

### 1. Enumerate Kvaser channels — no motor commands

```bash
uv run --no-sync flowgames-myactuator channels
```

**Expected:** `Physical Kvaser channel indices: ...`, exit `0`.
This enumerates CANlib metadata without opening a channel or sending CAN
frames. Virtual channels cannot reach physical motors and are excluded.
Adapter discovery does not prove communication with any motor. No physical
channels gives exit `1`, even if virtual channels exist; use the driver
checks below.

Choose the physical channel wired to this assembly. With multiple
adapters, do not assume channel `0`. Global CLI options `--channel` and
`--bitrate` must appear **before** the subcommand.

### 2. Inventory motors — zero-speed commands on an idle bus

Stop other motor controllers first and prepare the assembly to receive
zero-speed setpoints. Replace `0` with the verified channel:

```bash
uv run --no-sync flowgames-myactuator --channel 0 scan
```

**Expected:** `Responding motor IDs: ...`, exit `0`. This probes IDs 1–32
with repeated zero-speed A2 commands and collects replies. It changes
setpoints and can stop a running motor; it is not passive monitoring.
It does not reprogram CAN IDs. An empty result exits `1`; the logs report
channel-open failures and silent-bus evidence. Restrict candidates with
repeated `--motor-id N` options after `scan`.

For one idle L-4010-C expected at ID **21**, try the default rate first,
then the alternative if necessary:

```bash
uv run --no-sync flowgames-myactuator --channel 0 --bitrate 1M scan --motor-id 21
uv run --no-sync flowgames-myactuator --channel 0 --bitrate 500K scan --motor-id 21
```

The manufacturer's [L-series downloads](https://www.myactuator.com/downloads-lseries)
include *Motor Motion Protocol V4.2*, which specifies 1 Mbit/s by default
and 500 kbit/s as the other configurable CAN rate. `--bitrate` changes the
Kvaser adapter's rate for that invocation; it does not change the motor's
stored configuration. Success prints `Responding motor IDs: 21`. At this
ID, the documented standard CAN command address is `0x155` and the reply
address is `0x255`.

Record the IDs and establish which physical motor each represents before
motion. Duplicate physical IDs cannot be distinguished by this scan;
isolate motors when investigating address collisions.

### 3. Run one selected motor — commands motion

This example assumes the scan found motor `1` and 60 RPM is appropriate
for its attached mechanism. Substitute the verified ID and suitable speed:

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-myactuator.sock uv run --no-sync flowgames-myactuator-test \
    --motor 1=60 --seconds 5 --detect-channel --no-wandb
```

**Expected:** fresh feedback tracks the requested RPM, only the selected
motor moves, and it stops after five seconds. Missing/stale feedback is
not a successful test. The production diagnostic checks configured speed
limits and attempts to stop and close on exit. `--no-wandb` keeps this
check in the console.

`--detect-channel` selects the first physical adapter. It does **not**
try channels until a motor replies. For multiple adapters, omit that flag
and pin `myactuator.channel` in `local.yaml`; see
[local configuration](local-config.md). No MyActuator local key is required
when automatic selection is appropriate.

## Driver setup

The Python `canlib` package is already declared in `pyproject.toml`, but it requires Kvaser's native drivers to be installed on the host. The shell-quoting examples below show how to set the `GOGGLES_SOCKET` env var on each platform -- everything after `uv run` is identical across OSes.

### Windows

1. **Install the Kvaser drivers and SDK** from <https://kvaser.com/download/>:
    - *Kvaser Drivers for Windows* (required -- provides `canlib32.dll`).
    - *Kvaser CANlib SDK* (recommended -- ships diagnostic tools like `canMonitor`).
2. **Plug in the Kvaser interface** (e.g. Leaf Light, USBcan) and verify it appears in *Kvaser Hardware* (Start menu) with a non-negative channel index.
3. Provision the environment with the chosen extras from the walkthrough above.
4. Enumerate adapters without commanding motors:

    ```powershell
    uv run --no-sync flowgames-myactuator channels
    ```

    If you hit `ImportError: canlib` or `canERR_NOTFOUND`, the Kvaser drivers are missing or the device isn't enumerated -- reinstall and re-plug before re-running.

In the examples below, replace the Linux `GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run ...` prefix with `$env:GOGGLES_SOCKET="$env:TEMP\gg-9374.sock"; uv run ...` (PowerShell) or `set GOGGLES_SOCKET=%TEMP%\gg-9374.sock && uv run ...` (cmd).

### Linux

Kvaser ships official open-source drivers (`kvaser-linuxcan`) and a userspace `canlib` shared library that the Python `canlib` package binds to.

**Install or repair the driver** (wraps steps 1-2 below: downloads linuxcan,
installs the build prerequisites, registers the kernel module with DKMS,
installs the CANlib SDK, and finishes with
`fix-kvaser-driver.sh --persist` so linuxcan -- not the in-kernel
`kvaser_usb` driver -- owns the adapter from now on; pass a downloaded
tarball as the argument to skip the download).

Stop CAN applications, then run the installer and verify discovery from the
repository root:

```bash
sudo scripts/install-kvaser-driver.sh
uv run --no-sync flowgames-myactuator channels
```

**Expected:** both commands exit `0`, and discovery prints
`Physical Kvaser channel indices: ...`. If only virtual channels exist,
discovery exits `1`; continue with [Linux troubleshooting](#troubleshooting-linux).

The installer unloads the Kvaser stack, backs up existing Kvaser module
files for the running kernel under
`/var/backups/flowgames-linuxcan.*`, and installs a consistent DKMS build.
This also repairs stale uncompressed `.ko` files shadowing newer compressed
modules. Other drivers and other kernels' module files are left alone by
the backup step. Backups survive installation failures; the installer prints
their location so the previous files remain recoverable.

Success requires one installed file per Kvaser module, matching release
versions, and loaded modules matching the installed builds. A busy driver,
failed build, or version mismatch exits with an error. The final `channels`
check enumerates physical adapters without sending motor commands.

For a fresh installation, the manual steps are below. Use the script above
for upgrades so existing module files are backed up and verified.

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

    Either way this builds Kvaser's **linuxcan kernel
    modules** (`mhydra` for Leaf v2/v3, U100 and other Hydra-generation
    devices; `leaf` for older Leaf Light; plus `usbcanII`, `pciefd`,
    `virtualcan`) **and** `libcanlib.so` under `/usr/lib`.

    > [!IMPORTANT]
    > `canlib` binds to these linuxcan modules -- **not** to the mainline
    > SocketCAN `kvaser_usb` driver. Installing only `libcanlib.so`
    > (e.g. as a transitive dependency) is **not enough**: with no
    > linuxcan kernel module loaded, `canlib.getNumberOfChannels()`
    > returns `0` and `detect_channel()` finds nothing, so the hardware test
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
    must agree -- the USB device, a loaded physical linuxcan driver, and a
    physical `canlib` channel:

    ```bash
    lsusb | grep -i kvaser                 # USB device present
    lsmod | grep -E 'mhydra|leaf|kvaser'   # linuxcan module loaded
    /usr/sbin/listChannels                 # ships with the SDK
    # Physical channels only; a raw CANlib count also includes virtual ones.
    uv run --no-sync flowgames-myactuator channels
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

4. **Verify Python sees the adapter**, using the provisioned environment:

    ```bash
    uv run --no-sync flowgames-myactuator channels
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

`detect_channel()` / `scan_bus()` diagnose this state themselves (adapter on
USB, no physical channels) and ERROR-log the same fix, including when
virtual channels exist.

### Channels exist but opening one fails with `Specified device not found (-3)`

CANlib includes virtual channels in `getNumberOfChannels()`. Two channels
named `Kvaser Virtual CAN` do not mean that the Leaf adapter is available.
Opening a virtual channel without `ACCEPT_VIRTUAL` produces `-3`; adding
that flag cannot connect it to physical motors. See
[Kvaser's virtual-channel example](https://kvaser.com/developer-blog/kvaser-canlib-and-python-part-1-initial-setup/).

The `channels` command excludes virtual channels, and `scan` identifies a
selected virtual channel before attempting to open it. If the USB adapter
is present, check its driver binding as above. If `modprobe mhydra` fails,
inspect the module versions and kernel log:

```bash
cat /sys/module/kvcommon/version
modinfo -F version mhydra
modinfo -n mhydra
journalctl -k -b --no-pager -g 'mhydra|kvcommon|Unknown symbol' -n 40
```

`disagrees about version of symbol` / `Unknown symbol` can indicate mixed
linuxcan module versions. On the issue #216 machine, `kvcommon` was loaded
at 8.53, while `modprobe` selected an old 8.52 `mhydra.ko` alongside the
installed 8.53 `mhydra.ko.zst`. All eight linuxcan modules had these duplicate
files in `/lib/modules/$(uname -r)/updates/dkms/`.

For that condition, stop CAN applications and run from the repository root
(optionally pass a downloaded linuxcan tarball to the installer):

```bash
sudo scripts/install-kvaser-driver.sh
uv run --no-sync flowgames-myactuator channels
```

The installer backs up the old module files **outside**
`/lib/modules`, installs the new stack, refreshes module lookup, and checks
the loaded build identities. Both commands must exit `0`; select the
physical index reported by `channels` before scanning an idle bus.

### Scan finds no motors

`ActuatorMyActuator.scan_bus` -- used by the dashboard's `detect_motors` and
by the CLI `scan` subcommand -- classifies a silent scan from bus evidence and logs
the verdict:

- **"CAN bus fault … no probe was ever acknowledged"** (ERROR) -- the
  transmit queue did not drain before the timeout. This does not count
  individual ACKs; error frames and an error-state controller status provide
  additional evidence of a CAN communication fault. An active CAN node
  acknowledges correctly received frames regardless of the addressed motor
  ID, so a wrong motor ID alone does not explain failed transmission.
  Check, in order: CAN_H/CAN_L
  continuity (and polarity) between the Kvaser and the motor chain, the
  120 Ω termination at **both** bus ends, the common ground, and that every
  node runs at the same bitrate (default 1M). Kvaser DB9 pinout: pin 7 =
  CAN_H, pin 2 = CAN_L, pin 3 = GND.
- **"bus is alive … but no MyActuator replied"** (WARNING) -- frames are
  acknowledged, so at least one node acknowledges traffic. That does not
  prove every motor or connection is healthy. Possible causes include
  unreachable MyActuator motors -- ids outside the scanned range, or a
  different CAN device on the bus.

With motor power off and the Kvaser's DB9 disconnected, approximately
60 Ω between the cable's CAN_H and CAN_L is consistent with two 120 Ω
terminators in parallel. It does not establish H/L polarity or continuity
all the way to the motor's transceiver. See Kvaser's
[termination check](https://kvaser.com/developer-blog/how-to-test-your-can-termination-works-correctly/).

If an L-4010-C still fails at both supported rates, power-cycle the motor
before retrying at 1M and inspect its green status LED. The *MC Series
Brushless Servo Driver Manual*, available from the same L-series downloads
page, describes steady green as normal, slow flashing as a warning, and
fast flashing as a serious error. Correct supply voltage and termination
alone do not establish that the motor's controller is running normally.

## Production-driver motion diagnostic

The production driver sends motor commands and stop frames without an
additional sleep between motors. The old 2 ms delay added 8 ms per
four-motor batch while holding the lock needed to process feedback.
[Issue #309](https://github.com/antonioterpin/flowgames/issues/309) reports
15,929 feedback timeouts with that delay and zero without it in two
600-second, four-motor runs at 1 Mbit/s and 30 Hz. This is evidence for that
setup, not a timing guarantee for every bus configuration.

**Migration:** remove `inter_frame_delay_s` from production-driver YAML,
machine-local overrides, and `ActuatorConfigMyActuator(...)` calls, including
entries set to zero. Direct constructor calls no longer accept the keyword;
the YAML/config-dict loader ignores it as an unknown field. The separate
`scan_bus(inter_frame_delay_s=...)` discovery option and low-level CLI
`--inter-frame-delay-ms` option remain available for diagnostic pacing;
they do not configure the production driver's command loop.

The driver holds the shared CAN run lock for its lifetime. Scanning and
low-level CLI commands take the operator lock and refuse to open a channel
already in use. If the driver receives another sender's motion or ID-change
command, its watchdog rejects subsequent motion commands in every control
mode. Feedback and `stop()` remain available after this fault; close the
conflicting controller before restarting the driver.

Each `get_feedback()` call sends read-only `0x9C` requests for speed/current
or `0x92` requests for position to all motors and waits up to
`read_timeout_ms` for fresh feedback. If any motor fails to respond, the read
raises a timeout; the shared actuator interface logs
a warning and returns cached feedback. Before the first successful
measurement, MyActuator raises an error rather than returning an empty
array.

Select `--mode speed` (default), `current`, or `position`. Commands and
feedback use RPM, mA, or revolutions (position feedback modulo one turn).
Each repeated `--motor` uses `ID=BIAS[:AMPL[:FREQ_HZ]]`. A motor's
command is `bias + amplitude * sin(2*pi*frequency*time)`; omitted amplitude
and frequency default to zero. IDs must be unique integers in 1–32. All
values must be finite and peaks must fit the configured mode limits.

Examples assume IDs 1 and 2 have been verified and the selected speeds are
appropriate for the assembly:

```bash
# Two motors at opposite constant speeds for five seconds.
GOGGLES_SOCKET=/run/user/$UID/gg-myactuator.sock uv run --no-sync flowgames-myactuator-test \
    --motor 1=60 --motor 2=-60 --seconds 5 --detect-channel --no-wandb

# One motor oscillating between -60 and +60 RPM at 1 Hz.
GOGGLES_SOCKET=/run/user/$UID/gg-myactuator.sock uv run --no-sync flowgames-myactuator-test \
    --motor 1=0:60:1 --seconds 10 --detect-channel --no-wandb
```

| Option | Meaning |
| --- | --- |
| `--mode MODE` | `speed` (default), `current`, or `position` |
| `--motor ID=SPEC` | Repeated motor reference/sinusoid specification |
| `--seconds N` | Duration, default 10; `0` runs until interrupted |
| `--rate-hz N` | Positive command cadence, default 30 Hz |
| `--detect-channel` | Override the configured channel with the first physical adapter |
| `--config PATH` | Diagnostic base config; machine-local overlay still applies |
| `--no-wandb` | Console output only |

## Low-level CAN CLI

`uv run --no-sync flowgames-myactuator` and
`uv run --no-sync python -m flowgames.actuation.hw.myactuator.cli` are
equivalent entry points. Use `--help` or `<subcommand> --help` to inspect
arguments without opening a CAN channel. `--channel N` defaults to `0` and
`--bitrate RATE` defaults to `1M`; both precede the subcommand.

### Optional provisioning: read one isolated motor's ID

Power only the motor being provisioned. `read-id` queries shared
configuration address `0x300`; multiple powered motors can reply on that
same address. It is not an inventory command for an assembled bus.

```bash
uv run --no-sync flowgames-myactuator --channel 0 read-id
```

**Expected:** a decoded CAN ID and exit `0`; no reply gives exit `1`.
Use `scan` for inventory of an idle multi-motor bus.

### Optional provisioning: assign a new ID

`set-id` permanently changes the address. It belongs only in deliberate
provisioning, not routine testing. Isolate the intended motor and choose
its planned ID first: the shared-address write can assign the same ID to
multiple motors if they are powered together.

```bash
# Only when deliberately assigning ID 11 to the sole powered motor.
uv run --no-sync flowgames-myactuator --channel 0 set-id 11 --verify
```

**Expected:** acknowledgement and matching readback, exit `0`. A missing
or mismatched response gives exit `1`.

### Bounded speed commands

The low-level CLI uses RPM directly and does not load production-driver
speed limits. Prefer the production diagnostic above for routine motion
checks. Example for a verified motor and appropriate speed:

```bash
uv run --no-sync flowgames-myactuator --channel 0 \
    speed --motor 1=60 --seconds 5 --monitor
```

Every motor receives a stop attempt after completion. Ctrl-C, SIGTERM,
and Python exceptions also attempt stopping. `--no-stop` suppresses only
the stop after normal completion. It is an advanced option that leaves
motors running when the process exits; it is not part of this walkthrough.
Cleanup cannot run after SIGKILL or loss of power.

**Expected:** requested speed feedback, then stop acknowledgements.
Unconfirmed stops return a nonzero exit status. An acknowledgement confirms
receipt, not a measured stationary shaft; verify physical stopping.

| Option | Meaning |
| --- | --- |
| `--motor ID=RPM` | Unique motor ID and finite target RPM; repeatable |
| `--seconds N` | Default 10; `0` sends the startup burst, then stops unless `--no-stop` |
| `--send-rate-hz N` | Default 20; `0` sends only the startup burst |
| `--startup-burst N` | Initial command repetitions, default 3 |
| `--inter-frame-delay-ms N` | Delay between motor writes, default 2 |
| `--monitor` | Log feedback during the command |
| `--read-timeout-ms N` | Positive read timeout, default 50 |
| `--stop-ack-timeout N` | Positive acknowledgement budget, default 1 second |

### Stop verified motor IDs

```bash
uv run --no-sync flowgames-myactuator --channel 0 \
    stop --motor-id 1 --motor-id 2
```

Every listed motor gets an attempt even if an earlier write fails. Exit
`0` requires successful writes and acknowledgements from all listed motors;
otherwise exit `1`. The stop command must use the same channel and IDs as
the motion command.

## Latency benchmark

The benchmark uses the same `--mode` and `--motor ID=BIAS[:AMPL[:FREQ]]`
as the motion diagnostic and commands motion:

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-myactuator.sock uv run --no-sync flowgames-myactuator-benchmark \
    --motor 1=60 --seconds 10 --rate-hz 30 --detect-channel --no-wandb
```

It measures `apply()` and `get_feedback()` call durations, including status
requests and the feedback wait. It does **not** measure per-motor CAN
request/reply round trips: the RX thread receives replies asynchronously.
The old `--rpm`, `--motor-id`, and `--feedback-timeout-ms`
benchmark options are unsupported. Duration and rate must be finite and
positive. Unlike the actuation diagnostic, `--seconds 0` is rejected.
