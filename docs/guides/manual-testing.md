# 🔧 Manual testing and installation

Install the machine, verify each hardware component in isolation, and know
where to look when something misbehaves. Run these from the repo root, in
the listed order--early steps have smaller blast radius, later steps assume
the earlier ones passed:

- **[§0 Installation](#0-installation-v0v1)**--software environment,
  vendor drivers (Kvaser CAN, Maxon EPOS), then the machine's
  `local.yaml` identity.
- **[§1 Per-component checks](#1-per-component-hardware-checks)**--each
  subsystem alone, smallest blast radius.
- **[§2 Integrated check](#2-integrated-hardware-check-v0)** and
  **[§3 end-to-end experiments](#3-end-to-end-experiments)**--everything
  together.
- **[§4 When something fails](#4-when-something-fails)** and
  **[resource management and cleanup](#resource-management-and-cleanup)**
  --diagnosis and recovery, including after a crash or `kill -9`.

For the **end-to-end regression protocol** -- the viewer demos, the
dashboard, and the open-loop optimization, one command set for simulation
and hardware -- go to the [testing protocol](testing-protocol.md); this
page is its prerequisite.

> [!NOTE]
> For **manual testing of individual components** (actuators, sensors, cameras, etc.), see [Hardware Diagnostics](../hw_diagnostics/index.md). Those scripts let you test each subsystem in isolation without running a full experiment. There are also integrated demos available and remote streaming features.

```{toctree}
:maxdepth: 2
:hidden:

../hw_diagnostics/index
```

Each command is tagged with the setup(s) it applies to:

- **[v0]**--legacy serial setup (Maxon EPOS2 cylinder + Apisqueen ESC)
- **[v1]**--CAN setup (MyActuator motors on Kvaser; cylinders 1-6 and
  propellers 19-20)

Sections that carry both tags apply identically to either setup.

> [!NOTE]
> **Logging isolation**: goggles routes a user's logs through a single shared per-user socket, so running two of these commands at once makes their logs cross-talk (and one drops with a broken-pipe warning when the other exits). Give each concurrent process its own socket with `GOGGLES_SOCKET=/run/user/$UID/gg-<unique>.sock`; the path only needs to be unique per running process.

---

## 0. Installation **[v0][v1]**

Three steps, in order: provision the software environment (0.1),
install the vendor drivers your setup's actuators need (0.2), then
teach the checkout which physical machine it is driving (0.3).
Simulation needs only 0.1: prepend `FLOWGAMES_SIM=true` to experiment
commands. Direct hardware diagnostics in §1 still access hardware.

### 0.1 Software environment

Before touching any hardware, make sure the purely-software checks pass.
If these fail, do not move on--hardware checks will be noisy and
misleading.

```bash
# 1. Provision env; choose the CUDA extra supported by the machine.
uv sync --extra dev --extra cuda12
# Alternative for CUDA 13: uv sync --extra dev --extra cuda13
# Add --extra stable-baselines3 to exercise the optional SB3 tests.

# 2. Default automated tests; live hardware and integrations are opt-in.
uv run --no-sync pytest

# 3. Quality gates
UV_NO_SYNC=1 uv run --no-sync pre-commit run --all-files
UV_NO_SYNC=1 uv run --no-sync pre-commit run --hook-stage pre-push --all-files
```

**Expected:** all commands exit `0`. `pytest` should pick up
`tests/units/` (including the multi-process suites under
`tests/units/{environment,sim_water_channel}/`)--but *not* the manual
diagnostics under `tests/hw_diagnostics/`. They have no `test_*.py` names
and run only when invoked as commands. See
[diagnostics and manual tests](../tests/diagnostics.md).
If pytest fails before you touch the hardware, fix that first.

The installed [command shorthands](../hw_diagnostics/index.md#command-shorthands)
below accept the same arguments as the older `python -m` commands.

### 0.2 Vendor drivers

`uv sync` installs the core Python dependencies; PPO/SAC also need
`uv sync --extra stable-baselines3`, and NeuralFoil needs `--extra sim-foil`. Two actuator stacks
also need **system-level vendor software** that is not on PyPI. Install
the ones your setup uses before the first hardware run--without them
the drivers fail at construction (`ImportError: canlib`, `canERR_NOTFOUND`,
or `FileNotFoundError` for the EPOS library):

**[v1] Kvaser CAN driver + SDK** (MyActuator motors). The Python
`canlib` package binds to Kvaser's linuxcan kernel module and
`libcanlib.so`; one command downloads and installs both (DKMS, so the
module survives kernel upgrades) and hands the adapter to linuxcan,
blacklisting the conflicting in-kernel `kvaser_usb` driver. Stop CAN
applications, then install or repair the driver and verify discovery from
the repository root:

```bash
sudo scripts/install-kvaser-driver.sh
uv run --no-sync flowgames-myactuator channels
```

**Expected:** both commands exit `0`, and discovery prints
`Physical Kvaser channel indices: ...`. Virtual channels alone are not a
successful hardware check. Use the reported physical index for the scan in
[§1.4](#14-myactuator-can-motors-v1).

Manual steps and Windows are in
[MyActuator driver setup](../hw_diagnostics/myactuator.md#driver-setup);
`sudo scripts/fix-kvaser-driver.sh --persist` remains the standalone
remedy if an adapter ever lands on the wrong driver again.

**[v0] Maxon EPOS Command Library** (EPOS2 cylinder). Download
`EPOS-Linux-Library-En.zip` from
[maxongroup.com](https://www.maxongroup.com) (*Downloads* -> search
"EPOS Command Library"; the EULA step is manual by design), then:

```bash
sudo scripts/install-epos-library.sh EPOS-Linux-Library-En.zip
```

The script prints the `maxon.epos_library_path` value to copy into
`local.yaml` (0.3 below). Manual steps are in
[Maxon driver setup](../hw_diagnostics/maxon-actuation.md#driver-setup).

Both scripts are software-only: they install packages, kernel modules,
libraries, and udev rules, and never command a motor.

### 0.3 Hardware identity (`local.yaml`)

The diagnostics and experiments read the values identifying *your*
tabletop water channel and the machine driving it (device serials, the
calibration homography, port pins) from a git-ignored `local.yaml`
overlay at the repo root. Set it up once before the first hardware run:

```bash
cp local.yaml.example local.yaml
```

then follow the [local configuration](../hw_diagnostics/local-config.md)
walkthrough--it is the hardware installation entry point, organized
component by component in the same order as §1 below, with a checked-in
discovery command for every value. Simulation needs none of this.

### 0.4 End-to-end regression protocol

The [testing protocol](testing-protocol.md) runs the viewer demos, the
dashboard, and the open-loop optimization of both setups with one
command set for both backends -- prepend `FLOWGAMES_SIM=true` for
simulation, with callouts for the sim-only stress levers and designed
optima. Run the sim pass on every checkout before plugging in anything;
the hardware pass additionally assumes §1 below is clean.

---

## 1. Per-component hardware checks

Work component by component with **no other actuator powered**. Each
check owns one subsystem so the blame surface is small when something
misbehaves.

> **When you pass `--detect-port` / `--detect-channel`**, the script
> logs the auto-discovered port (or Kvaser channel) on startup--look
> for a line like `Detected ... on port: /dev/ttyUSBN`. Note it down
> and update the matching field in the shared hardware config so the
> experiment entry points in §3 pick up the same device without
> relying on auto-detect (the experiment `run.py` scripts load the
> config verbatim and do not re-scan). Relevant fields are called out
> per component below.

### 1.1 Torque sensor **[v0][v1]**

Bring up the GSV3 amplifier and sanity-check the signal chain.

```bash
# a. Raw stream (add --datarate {1,10,50,100,500,1000} to pick the rate,
#    e.g. --datarate 50 for a human-readable stream)
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run --no-sync flowgames-torque raw --detect-port

# b. Filtered stream (exercises the filter pipeline the env uses)
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run --no-sync flowgames-torque filtered --detect-port

# c. Side-by-side raw vs filtered
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run --no-sync flowgames-torque raw-filtered --detect-port

# d. Read-latency distribution (do this before trusting any training run)
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run --no-sync flowgames-torque delay \
    --total-measurements 20000 --verbose

# e. Absolute-threshold outlier scan (channel at rest)
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run --no-sync flowgames-torque outliers-threshold --threshold 0.15 \
    --detect-port

# f. Rolling-sigma outlier scan
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run --no-sync flowgames-torque outliers-statistics \
    --buffer-size 1000 --total-measurements 15000 --detect-port
```

**Update config:** copy the detected port into
[`src/experiments/shared/configs/torque_sensor.yaml`](../../src/experiments/shared/configs/torque_sensor.yaml)
under `port:`.

**What to check:**
- `raw`/`filtered`: values drift around zero when the channel is still, and
  the filtered signal is visibly smoother than the raw stream.
- `delay`: most reads return in microseconds (they drain bytes already
  buffered by the FTDI driver), so the histogram concentrates in the
  `< 0.3 ms` bucket. Expect a periodic tail near the FTDI `latency_timer`
  (16 ms by default), so a few percent of reads land in the `>= 10 ms`
  bucket even on a healthy, idle sensor -- that tail is the USB latency
  timer, not contention. For lower worst-case latency (e.g. closed-loop
  control), drop the timer per device and re-measure:
  `echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSBN/latency_timer`.
  A tail that *grows under load* does point to contention or starvation.
- `outliers-threshold` and `outliers-statistics`: with the channel idle,
  outliers beyond +/- 0.15 Nm (or >= 3 sigma) should be a tiny fraction of
  samples. Large counts indicate grounding, shielding, or amplifier
  issues.

Optional long soak (run overnight before important experiments):

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run --no-sync flowgames-torque reset-cycle \
    --hours 12 --period 3600 --sample-seconds 60 --datarate 1000 \
    --detect-port
```

**Expected:** every cycle reports `stop_ok=True close_ok=True err=None`,
`effective_hz` near the target datarate, and `meas_nan` near zero.

#### Two torque sensors

Each GSV-3USB amplifier is one physical device with two serial
interfaces; `detect_port` returns the data interface of each, one per
amplifier (deduplicated by USB serial number), so two sensors resolve
to two ports. Each runs independently on its own serial connection.

```bash
# a. Identify which port belongs to which sensor (read-only; no port is
#    opened). Note the serial-number -> data-port mapping; /dev/ttyUSBN
#    numbering is NOT stable across replug, so map by serial number.
GOGGLES_SOCKET=/run/user/$UID/gg-detect.sock uv run --no-sync flowgames-gsv-amplifiers

# b. Both sensors live in one process (liveness): load one and confirm
#    only its column moves.
GOGGLES_SOCKET=/run/user/$UID/gg-all.sock uv run --no-sync flowgames-torque raw --all

# c. Parallel throughput (mirrors deployment: one node/process per
#    sensor). Run in TWO terminals, each with its OWN GOGGLES_SOCKET.
GOGGLES_SOCKET=/run/user/$UID/gg-a.sock uv run --no-sync flowgames-torque delay --port /dev/ttyUSB0   # terminal A
GOGGLES_SOCKET=/run/user/$UID/gg-b.sock uv run --no-sync flowgames-torque delay --port /dev/ttyUSB4   # terminal B
```

**What to check:**
- `raw --all`: both ports stream simultaneously, and loading one sensor
  moves only its column.
- parallel `delay`: each process holds its expected rate with a latency
  profile no worse than the single-sensor run -- running both in
  parallel should not degrade either.

### 1.2 Cylinder actuator--Maxon EPOS2 **[v0]**

There are **two** Maxon diagnostics, testing different things -- run both:

- **`actuation_maxon`** (*functional*): drives the motor at a constant/sinusoid
  speed and prints `target` vs `feedback` RPM each loop. Verifies the motor
  **spins and feedback tracks the command** (encoder + serial link).
- **`actuation_maxon_benchmark`** (*latency*): measures `apply()` time
  (`command_delay`) and the apply -> feedback round-trip (`feedback_delay`), and
  logs per-measurement **delay spikes to W&B**. Verifies timing stays under the
  ~33 ms control period.

**a. Functional -- sinusoid tracking**

```bash
# Zero command (safe start--should spin up then hold)
GOGGLES_SOCKET=/run/user/$UID/gg-4724.sock uv run --no-sync flowgames-maxon \
    --freq 0.0 --ampl 0.0 --detect-port

# Slow sinusoid
GOGGLES_SOCKET=/run/user/$UID/gg-4724.sock uv run --no-sync flowgames-maxon \
    --freq 1.0 --ampl 150 --detect-port

# Faster sinusoid
GOGGLES_SOCKET=/run/user/$UID/gg-4724.sock uv run --no-sync flowgames-maxon \
    --freq 3.0 --ampl 200 --detect-port
```

**Update config:** copy the detected port into
[`src/experiments/shared/configs/maxon.yaml`](../../src/experiments/shared/configs/maxon.yaml)
under `port:`.

**What to check:**
- `cmd_freq` holds around 30 Hz (the script's control loop rate).
- `feedback` RPM tracks `target` RPM closely--small lag is fine, a
  persistent offset or zero feedback means the encoder or serial link is
  wrong.
- No `SerialException` messages.

Latency benchmarks (run before merging changes to actuation code):

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9566.sock uv run --no-sync flowgames-maxon-benchmark --mode command_delay

GOGGLES_SOCKET=/run/user/$UID/gg-9565.sock uv run --no-sync flowgames-maxon-benchmark \
    --mode feedback_delay --rpm 150
```

**Expected:** command and feedback delays stay well under the 33 ms
control period. Regressions in these numbers should block merges to the
actuation stack.

### 1.3 Propellers--Apisqueen **[v0]**

```bash
# a. Dead bias (idle thrust, no oscillation)
GOGGLES_SOCKET=/run/user/$UID/gg-8344.sock uv run --no-sync flowgames-apisqueen \
   --freq 0.0 --ampl 0.0 --bias 0.235 --detect-port

# b. Slow oscillation around the idle bias
GOGGLES_SOCKET=/run/user/$UID/gg-8344.sock uv run --no-sync flowgames-apisqueen \
   --freq 0.5 --ampl 0.005 --bias 0.235 --detect-port

# c. Faster oscillation
GOGGLES_SOCKET=/run/user/$UID/gg-8344.sock uv run --no-sync flowgames-apisqueen \
   --freq 1.0 --ampl 0.01 --bias 0.235 --detect-port
```

**Update config:** copy the detected port into
[`src/experiments/shared/configs/apisqueen.yaml`](../../src/experiments/shared/configs/apisqueen.yaml)
under `port:`.

**What to check:**
- All three propellers spin, at visibly the same speed.
- `cmd_freq` holds near 30 Hz.
- `target` stays within `[0, MAX_SPEED=0.25]`. The script's safety clip
  will refuse anything larger.

### 1.4 MyActuator CAN motors **[v1]**

First enumerate adapters, then inventory motor IDs on an idle bus:

```bash
# a. Adapter metadata only: no CAN frames.
uv run --no-sync flowgames-myactuator channels

# b. Sends zero-speed commands to IDs 1–32; stop other controllers first.
# Replace 0 with the verified channel index.
uv run --no-sync flowgames-myactuator --channel 0 scan

# c. Stop selected, verified motor IDs; extend the list as needed.
uv run --no-sync flowgames-myactuator --channel 0 \
    stop --motor-id 19 --motor-id 20
```

Expect a channel list, then a list of responding motor IDs. Verify which
physical motor each ID represents before motion. `read-id` and `set-id`
are separate [single-motor provisioning operations](../hw_diagnostics/myactuator.md#optional-provisioning-read-one-isolated-motors-id),
not routine tests for the assembled bus.

Actuation via the production driver (same path the experiments use):

```bash
# d. Single cylinder at constant 150 RPM for 10 s
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run --no-sync flowgames-myactuator-test \
   --motor 1=150 --seconds 10 --detect-channel

# e. Two cylinders, opposite directions
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run --no-sync flowgames-myactuator-test \
   --motor 1=150 --motor 2=-150 --seconds 10 --detect-channel

# f. Sinusoid tracking: cylinders 1-3 oscillating +-150 RPM
#    (mean 0, amplitude 150), a different frequency per motor (0.5 / 1 / 2 Hz)
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run --no-sync flowgames-myactuator-test \
   --motor 1=0:150:0.5 --motor 2=0:150:1.0 --motor 3=0:150:2.0 \
   --seconds 30 --detect-channel

# g. Propellers 19-20 at 200 RPM (constant, and sinusoid 0-200 @ 0.5 Hz)
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run --no-sync flowgames-myactuator-test \
   --motor 19=200 --motor 20=200 --seconds 10 \
   --detect-channel
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run --no-sync flowgames-myactuator-test \
   --motor 19=100:100:0.5 --motor 20=100:100:0.5 \
   --seconds 30 --detect-channel
```

`--detect-channel` picks the first physical adapter, without probing
motors. For a specific adapter, omit the flag and set `myactuator.channel`
in `local.yaml`. Use the verified motor IDs; the examples assume cylinders
1–3 and propellers 19–20.

**What to check:**
- The CLI prints per-motor `target -> feedback` columns with the
  feedback tracking target for every addressed motor.
- `loop_freq_hz` stays close to `--rate-hz` (default 30 Hz).
- The script's startup guard refuses peaks above each motor's
  `max_actuation_speed`--this confirms the config-driven safety limit
  is live.
- No motor on the bus that was *not* listed in `--motor` should move
  (catches CAN-ID collisions early).

The latency benchmark commands motion and measures `apply()` and
`get_feedback()` durations, including status requests and the feedback wait.
It does not measure CAN request/reply round-trip latency.

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9566.sock uv run --no-sync flowgames-myactuator-benchmark \
    --motor 1=60 --motor 2=60 --motor 3=60 \
    --seconds 10 --rate-hz 30 --detect-channel --no-wandb
```

See [MyActuator diagnostics](../hw_diagnostics/myactuator.md) for expected
results, channel selection, and the different `--seconds 0` behaviors.

### 1.5 Vision--camera + laser **[v0][v1]**

One tool, `flowgames-vision`; every mode resolves the laser with
`--detect-port` (no manual `laser_port` editing needed).

```bash
# a. Grab + store 10 image pairs (laser on; lightweight, headless)
GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run --no-sync flowgames-vision \
    --store-viz 10 --detect-port

# b. Live flow + seeding dashboard (GPU; overwrites a composite each loop)
GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run --no-sync flowgames-vision \
    --flow --detect-port

# c. Always turn the laser back off when done
GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run --no-sync flowgames-vision \
    --stop --detect-port

# d. Calibrate the crop + homography (print the board first):
# src/flowgames/vision/optolution/calibration/apriltags/AprilTag_13mm.pdf
uv run --no-sync flowgames-calibrate \
    --store-viz
```

**What to check:**
- (a) PNG pairs land under `results/viz/debug_vision/`; `FPS` stays near the
  camera rate. `None image` warnings should **not** appear -- a `None` means
  the USB3 cable or the code can't keep up; fix that rather than tolerate it.
- (b) `results/viz/hw_vision_flow_debug/dashboard_latest.png` updates each
  loop; the flow reacts when you agitate the channel (or run the propellers
  from §1.3 / §1.4 in another terminal)--a static field is a bug. The console
  logs `seeding_density` and `max_flow`.
- (d) detects exactly 4 tags (all fully in frame, borders included) and writes
  `offset_x/y`, `image_width/height`, `homography` into the calibration
  `vision.yaml` plus a 5-panel image in `results/calibration/`. Copy the
  `homography` (and the crop, if it changed) into your machine's `local.yaml`
  ([local configuration](../hw_diagnostics/local-config.md)) so the
  vision diagnostics and the dashboard use it.

> [!WARNING]
> **Laser safety requirement**: the laser must not remain armed when nobody is watching. Modes (a) and (b) disarm it on every exit path they can intercept--clean exit, Ctrl-C, and the error path alike--so (c) is the recovery after an *abrupt* exit (`kill -9`, a driver segfault, a dropped session): see [resource management and cleanup](#resource-management-and-cleanup). Run it, and confirm the laser is off, before walking away.

---

## 2. Integrated hardware check **[v0]**

Only run this after §1 is clean. There is no longer a single combined
driver script--instead, verify the whole tabletop water channel by running the individual
[hardware diagnostics](../hw_diagnostics/index.md) together and watching
them interact:

- Drive the cylinder and the propellers at the same time by launching
  the Maxon (§1.2, `flowgames-maxon`) and
  Apisqueen (§1.3, `flowgames-apisqueen`)
  diagnostics in parallel, with the laser armed via the vision
  diagnostic (§1.5, `flowgames-vision`).
- Read the torque sensor concurrently (§1.1,
  `flowgames-torque`) and confirm the filtered torque
  clearly responds to the Maxon sinusoid (a few percent of full scale
  is enough).

For a single live view of every subsystem at once, use the diagnostics
dashboard (see [dashboard](../hw_diagnostics/dashboard.md)):

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-dash.sock TMPDIR=$HOME/uvtmp \
    uv run --no-sync flowgames-dashboard --port 4321
```

The startup CAN scan decides the motor set: whatever is not detected is
hidden in the web UI, so a missing motor shows up here before it fails
an experiment.

**What to check:**
- All actuators running in harmony and the laser on.
- The filtered torque signal clearly tracks the cylinder motion.
- Command-loop timing stays tight around the 30 Hz target; a wide tail
  means one node's I/O is bleeding into another's command loop.

---

## 3. End-to-end experiments

Finally, run the actual experiment entry points against hardware. If you
are unsure, run each of them first in simulation--just prepend
`FLOWGAMES_SIM=true`. The commands below assume real hardware.

> [!NOTE]
> For a sequenced, step-by-step pass over the viewer demos, the
> dashboard, and the open-loop optimization -- with per-step
> expectations, budgets, and safety checks on both backends -- follow the
> [testing protocol](testing-protocol.md). The commands below are the
> reference list; the protocol is the procedure.

### 3.1 Replay (open-loop, safest)--run first

The replay experiments only play back a trajectory, so they isolate
"does the env lifecycle work on hardware?" from "does the agent
behave?".

```bash
# [v0] replay only the cylinder
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.replay.setup_v0.run \
    motor.trajectory_path=trajectories/cyl.csv motor.rate_hz=30.0

# [v0] replay only the propellers (per-event timestamps)
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.replay.setup_v0.run \
    props.trajectory_path=trajectories/props_events.csv \
    props.rate_hz=null

# [v0] replay both groups
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.replay.setup_v0.run \
    props.trajectory_path=trajectories/props.npz props.rate_hz=30.0 \
    motor.trajectory_path=trajectories/cyl.npz motor.rate_hz=30.0

# [v1] replay the default v1 motor set (propellers 19-20 + cylinder 1)
#      at 30 Hz
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.replay.setup_v1.run \
    spec.trajectory_path=trajectories/run.csv spec.rate_hz=30.0

# [v1] drive only the cylinder (CAN id 1)
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.replay.setup_v1.run \
    'spec.motors=[{id: 1, name: cyl_0, max_rpm: 150.0}]' \
    spec.trajectory_path=trajectories/cyl_only.csv spec.rate_hz=30.0
```

**What to check:**
- Hydra creates `results/experiments/replay_v0/<timestamp>/` (or
  `replay_v1/...`). The run dir contains the resolved config and the
  run logs.
- W&B run config records `has_prop`/`has_motor` (v0) or motor count and
  ids (v1), plus `rate_hz` and `on_exhausted`.
- Motors stop when the trajectory is exhausted (`on_exhausted=stop` is
  the default). Use `on_exhausted=hold` or `loop` to confirm those
  branches too if you touched the replay agent.

### 3.2 Open-loop optimization (sine sweeps)

> [!NOTE]
> **Torque port:** use the FT2232 `.0` data interface (e.g. `/dev/ttyUSB0`),
> not `.1`. The torque serial port needs `dialout` access -- prefix with
> `sg dialout -c '…'` if your user isn't in that group yet.
>
> **Overriding the grid for a non-`cyl` team preset:** `solver=grid` carries a
> `solver.params` keyed for the `cyl` team, so a plain `solver.params={…}`
> override fails (`Key 'cyl' is not in struct` / merge). Delete then re-add it,
> and point `objective_team` at the team you optimize:
> `~solver.params '+solver.params={…}' solver.objective_team=team_reducer`.

```bash
# [v0] motor-only grid (replaces legacy open_loop_grid)
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.open_loop_optimization.setup_v0.run teams=motor_only

# [v0] motor + propeller grid with explicit frequency list
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.open_loop_optimization.setup_v0.run teams=motor_and_prop \
    'solver.params={teams.motor.sine.amp:[1.0],teams.motor.sine.freq_hz:[0.0,1.0,3.0]}'

# [v0] sim sweep with the browser viewer on http://localhost:9925/
FLOWGAMES_SIM=true GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.open_loop_optimization.setup_v0.run teams=motor_and_prop \
    solver=grid_debug viewer=true

# [v1] single cylinder team, 2-trial debug grid (wiring check)
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.open_loop_optimization.setup_v1.run \
    teams=cyl1_solo solver=grid_debug

# [v1] single cylinder team, dense grid
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.open_loop_optimization.setup_v1.run \
    teams=cyl1_solo solver=grid

# [v1] intra-cylinder adversarial (bimatrix NE payoff)
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.open_loop_optimization.setup_v1.run \
    teams=cyl3_vs_cyl3 solver=grid solver.objective_team=team_reducer \
    '~solver.params' \
    '+solver.params={teams.reducer.sine.freq_hz:[0,1,3,5],teams.increaser.sine.freq_hz:[0,1,3,5]}'

# [v1] cylinders vs propellers (external adversary), with the browser viewer
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.open_loop_optimization.setup_v1.run \
    teams=cyl3_vs_prop3 solver=grid viewer=true
```

**What to check:**
- Each trial runs in an isolated subprocess. A trial crash must not
  leave motors spinning or W&B runs open.
- Every trial prints a
  `__FLOWGAMES_TEAM_SCORES__ {"team_*": ..., ...}` marker on stdout.
- The grid solver writes `trials.jsonl` under the Hydra run dir with
  one `{trial_id, params, scores}` line per point.
- Each trial appears in W&B tagged with `experiment`, `trial_id`, and
  the team preset name.
- With `viewer=true`, <http://localhost:9925/> plots every panel at the
  component rate (~30 Hz) while a trial runs; the page empties at each
  trial boundary and refills when the next trial's viewer starts.
- In simulation, the same sweeps have designed optima with closed-form
  values -- run them as the sim callouts of
  [testing protocol](testing-protocol.md) steps 7-10 and compare the
  scores there before trusting a hardware sweep's plumbing.

### 3.3 Closed-loop drag control (run last--uses RL)

The drag-control entry points are `experiments.drag_control.setup_v0.run`
and `experiments.drag_control.setup_v1.run`. Commands and configuration are
documented in
[`setup_v0/drag_control.md`](../experiments/setup_v0/drag_control.md)
and [`setup_v1/drag_control.md`](../experiments/setup_v1/drag_control.md).

Two reminders for that session:

- `nvidia-smi` before launching--pick a free GPU and export
  `CUDA_VISIBLE_DEVICES` accordingly (project rule).
- `agent=ppo` requires the `stable-baselines3` extra
  (`uv sync --extra dev --extra stable-baselines3`, pulls `torch`);
  other agents import their dependencies lazily.

---

## 4. When something fails

1. Check `results/experiments/.../<timestamp>/` for the resolved Hydra
   config and logs--most issues are configuration drift.
2. Re-run the smallest per-component check from §1 that exercises the
   failing subsystem in isolation.
3. If the env lifecycle is suspect, drop to `FLOWGAMES_SIM=true` and
   confirm the same command passes in simulation--that isolates
   software from hardware.
4. Consult the per-experiment documentation for deeper context:
  [`setup_v0/drag_control.md`](../experiments/setup_v0/drag_control.md),
  [`setup_v1/drag_control.md`](../experiments/setup_v1/drag_control.md),
  [`setup_v0/open_loop_optimization.md`](../experiments/setup_v0/open_loop_optimization.md),
  [`setup_v1/open_loop_optimization.md`](../experiments/setup_v1/open_loop_optimization.md),
  [`setup_v0/replay.md`](../experiments/setup_v0/replay.md),
  [`setup_v1/replay.md`](../experiments/setup_v1/replay.md).
5. If anything crashed or you had to kill a process, walk
   [resource management and cleanup](#resource-management-and-cleanup)
   below before re-running--orphaned processes and hardware left in its
   last commanded state make every subsequent diagnosis noisy.

---

## Resource management and cleanup

A run that is allowed to unwind cleans up after itself--there is nothing
to do by hand between two normal tests. Ctrl-C, `kill` (`SIGTERM`) and an
unhandled exception all leave through the same teardown:

- Every long-running entry point (viewer demos, dashboard, viewer, the
  replay/experiment lifecycle, the open-loop sweep dispatcher) maps
  `SIGTERM` onto Ctrl-C and then *ignores* further signals while tearing
  down, so an impatient second Ctrl-C cannot cut the teardown short.
  This matters more than it looks: the component processes are killed
  by Python cleanup (`atexit`), which a default `SIGTERM` death skips
  entirely--without the mapping, a plain `kill` orphans the whole tree.
- The replay experiments, the setup-v0 viewer demo, and every open-loop
  trial run through one shared isolated dispatcher
  ([`isolated_run.py`](../../src/experiments/shared/isolated_run.py)):
  the actual run executes detached (`start_new_session`), so the
  terminal's Ctrl-C never reaches it, and the dispatcher answers its own
  interruption by reaping the child's whole process group--SIGTERM
  first, with a grace sized to the child's legitimate teardown (180 s
  for replay's per-process joins and W&B sync, 60 s for the demo), then
  SIGKILL. One implementation, one set of guarantees, for single runs
  (strict, raising) and sweeps (per-trial timeout, failures returned as
  data so the sweep continues) alike.
- [`FlowGamesEnvironment.close()`](../../src/flowgames/environment/env.py)
  drains in-flight RPCs, publishes `stop` to every component, joins the
  processes, and force-kills whatever is left--no node survives its
  environment ([shutdown sequence](architecture/environment.md#7--shutdown)).
- The drivers put the hardware in a safe state as they close:
  `ActuatorMyActuator.close()` emergency-stops every motor, bus-offs and
  releases the Kvaser channel; `ActuatorMaxon.close()` commands zero
  velocity and disables the power stage (under a *bounded* lock wait, so a
  hung control call cannot leave the motor spinning); `Laser.close()`
  disables the laser before releasing its serial port.
- Each open-loop optimization trial runs in its own process group, reaped
  with `SIGTERM` then `SIGKILL`
  ([`isolated_run.py`](../../src/experiments/shared/isolated_run.py)), so a
  crashed or hanging trial cannot outlive the sweep.
- Every per-component diagnostic in §1 stops and closes its device in a
  `finally`, including on the error path.

> [!WARNING]
> **After an abrupt exit, verify by hand.** None of the above runs when a
> process dies without unwinding: `kill -9` (`SIGKILL`), the OOM killer, a
> segfault inside a vendor driver (pylon / Kvaser / EPOS), a dropped
> terminal or SSH session (`SIGHUP`), or power loss. Then the hardware
> stays in its last commanded state--motors at their last setpoint, laser
> armed--and the process's resources stay claimed until the kernel reaps
> them. Orphaned processes can:
> - Exhaust GPU memory and block subsequent runs
> - Hold serial ports / CAN channels and cause device-in-use errors
> - Occupy ports and create `Address already in use` failures
> - Leave hardware in an unsafe state (e.g., motors spinning, laser armed)
>
> So: stop runs with Ctrl-C or `kill` and let them finish unwinding. Reach
> for `kill -9` only when a process ignores `SIGTERM`, and then walk the
> recovery below before the next test.

### The PID registry

Every process FlowGames launches leaves a trace for exactly this case
([`flowgames/pids.py`](../../src/flowgames/pids.py)): entry points
register themselves at startup, the environment registers every
component/agent process it spawns, and the sweep dispatchers register
each trial's process group. The record (pid, name, command line, and
the kernel *starttime* that guards against PID reuse) lives in
`~/.cache/flowgames/pids/` (`FLOWGAMES_PID_DIR` overrides) and is
removed only when the exit is confirmed--so whatever survives an abrupt
teardown is, by construction, listed there:

```bash
# What did the last crash leave behind? (default action: list)
scripts/reap_orphans.sh

# Reap the survivors: SIGTERM (their own teardown runs), then SIGKILL
scripts/reap_orphans.sh kill --yes

# Drop records of processes that are already dead
scripts/reap_orphans.sh clean
```

`scripts/reap_orphans.sh` is a thin wrapper over
`uv run --no-sync flowgames-pids`; both accept the same subcommands.
Safety class: **software-only**--it signals only registry-recorded
processes and never commands hardware, so after a kill the devices may
still be in their last commanded state. Finish with the hardware
recovery commands below.

### Check resource status

After any abrupt exit (and before walking away from the machine), run:

```bash
# GPU memory and process list
nvidia-smi

# All python processes running
ps aux | grep python

# All processes using /dev/ttyUSB* (serial ports)
lsof /dev/ttyUSB* 2>/dev/null || echo "No serial ports in use"

# Network sockets in TIME_WAIT or LISTEN state (occupied ports)
ss -tuln | grep -E ':(89|90|91|92|93|94)[0-9]{2}|:(8274|8344|8374|4724|9374|9564|9566|9565|4321|9925|2222)'
```

### Manual cleanup

Clear the orphans first: the recovery commands further down need the CAN
channel and the serial ports those processes are still holding.

```bash
# 1. Reap what the registry knows about (SIGTERM first, so their own
#    teardown -- motors zeroed, laser disabled -- still runs)
scripts/reap_orphans.sh kill --yes

# 2. Fallback for anything the registry missed (e.g. a process from a
#    checkout that predates it): ask every leftover to unwind
pkill -u $USER python

# 3. Only for what survives that: kill by PID (from ps aux output)
kill -9 <PID>
```

Then put the hardware back in a safe state--`kill -9` freed the handles
but left the devices commanded:

```bash
# a. Emergency-stop the CAN motors (list the ids that were running; add
#    --channel N if your Kvaser is not channel 0) [v1]
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run --no-sync flowgames-myactuator \
    stop --motor-id 1 --motor-id 19 --motor-id 20

# b. Disarm the laser [v0][v1]
GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run --no-sync flowgames-vision --stop --detect-port
```

A [v0] Maxon cylinder has no equivalent one-shot stop: re-run the §1.2
functional diagnostic with `--freq 0.0 --ampl 0.0` and Ctrl-C it, which
takes the same `close()` path (zero velocity, then disable).

**Best practice:** stop experiments with Ctrl-C (or `kill`) and let the
teardown finish. After a hang or a crash, check `nvidia-smi` and `ps aux`
immediately, clean up as above, then re-run the check commands to confirm
the machine is idle before the next test.
