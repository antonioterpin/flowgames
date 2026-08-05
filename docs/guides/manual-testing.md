# 🔧 Manual testing procedure

End-to-end smoke checklist for verifying that the full FlowGames software stack is healthy against a physical rig. Run these from the repo root, in the listed order--early steps have smaller blast radius, later steps assume the earlier ones passed.

> [!NOTE]
> For **manual testing of individual components** (actuators, sensors, cameras, etc.), see [Hardware Diagnostics](../hw_diagnostics/index.md). Those scripts let you test each subsystem in isolation without running a full experiment. There are also integrated demos available and remote streaming features.

> [!NOTE]
> **Fresh install**: the diagnostics read the values identifying your tabletop water channel and the machine driving it (device serials, calibration homography, port pins) from a git-ignored `tests/hw_diagnostics/configs/local.yaml`. Set it up once before the first hardware run -- see [local configuration](../hw_diagnostics/local-config.md).

```{toctree}
:maxdepth: 2
:hidden:

../hw_diagnostics/index
```

Each command is tagged with the setup(s) it applies to:

- **[v0]**--legacy serial rig (Maxon EPOS2 cylinder + Apisqueen ESC)
- **[v1]**--CAN rig (MyActuator motors on Kvaser)

Sections that carry both tags apply identically to either rig.

> [!NOTE]
> **Logging isolation**: goggles routes a user's logs through a single shared per-user socket, so running two of these commands at once makes their logs cross-talk (and one drops with a broken-pipe warning when the other exits). Give each concurrent process its own socket with `GOGGLES_SOCKET=/run/user/$UID/gg-<unique>.sock`; the path only needs to be unique per running process.

---

## Resource management and cleanup

> [!WARNING]
> **Critical cleanup required**: After running any multiprocess code, you must verify that all resources have been released before starting the next test. Orphaned processes can:
> - Exhaust GPU memory and block subsequent runs
> - Hold serial ports / CAN channels and cause device-in-use errors
> - Occupy ports and create `Address already in use` failures
> - Leave hardware in an unsafe state (e.g., motors spinning, laser armed)

### Check resource status

To check the status of these resources, run:

```bash
# GPU memory and process list
nvidia-smi

# All python processes running
ps aux | grep python

# All processes using /dev/ttyUSB* (serial ports)
lsof /dev/ttyUSB* 2>/dev/null || echo "No serial ports in use"

# Network sockets in TIME_WAIT or LISTEN state (occupied ports)
ss -tuln | grep -E ':(89|90|91|92|93|94)[0-9]{2}|:(8274|8344|8374|4724|9374|9564|9566|9565)'
```

### Manual cleanup

If processes or resources linger:

```bash
# Kill all python processes in the current user's session
pkill -u $USER python

# Kill specific process by PID (from ps aux output)
kill -9 <PID>

# Force-close a serial port connection (if it shows in lsof)
# Note: only do this if no process is actively using it
# First identify the PID holding it, then kill that process
```

**Best practice:** Always Ctrl-C cleanly to stop experiments. If a process hangs
or crashes, check `nvidia-smi` and `ps aux` immediately, then clean up with `pkill`
or `kill -9` before moving to the next test. Run the check commands again to confirm
the rig is idle before proceeding.

---

## 0. Prerequisites **[v0][v1]**

Before touching any hardware, make sure the purely-software checks pass.
If these fail, do not move on--hardware checks will be noisy and
misleading.

```bash
# 1. Provision env (dev + CUDA where available; use cuda12 for CUDA 12)
uv sync --extra dev --extra cuda13

# 2. Full automated test suite (unit + integrations + sim end-to-end)
uv run pytest

# 3. Quality gates
uv run pre-commit run --all-files
uv run pre-commit run --hook-stage push --all-files
```

**Expected:** all three commands exit `0`. `pytest` should pick up
`tests/units/` (including the multi-process suites under
`tests/units/{environment,sim_water_channel}/`)--but *not* the manual
diagnostics in `tests/hw_diagnostics/`. Those *are* inside pytest's
`testpaths = ["tests"]`; the only thing keeping them uncollected is that
none of their files match the `test_*.py` filename pattern. That naming
convention is load-bearing: renaming a diagnostic to `test_*.py` would
make every plain `pytest` run import it and open serial ports (see
[diagnostics and manual tests](../tests/diagnostics.md)). If pytest
fails before you touch the rig, fix that first.

### 0.1 Simulation smoke run **[v0][v1]**

Before plugging in anything, confirm the full pipeline runs end-to-end in
simulation using the same entry points you will use on hardware:

> [!NOTE]
> **`agent=ppo` requires the `stable-baselines3` extra**, which is not part of
> the §0 provisioning command. Install it with
> `uv sync --extra dev --extra stable-baselines3` (pulls `torch`). Other agents
> (e.g. `agent=dreamer`) do not need it — agent dependencies are imported
> lazily, so each agent only pulls its own.
>
> [!NOTE]
> **The simulated camera (`CameraSim`, synthpix) needs a `sim_config` under
> `camera_config` plus a flow-field source feeding it.** Supply both in the
> vision config for any sim run that uses the camera. The laser, actuators, and
> torque sensor have sim counterparts that swap in automatically.

```bash
# v0
FLOWGAMES_SIM=true GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.drag_control.setup_v0.run agent=ppo

# v1
FLOWGAMES_SIM=true GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.drag_control.setup_v1.run agent=ppo
```

**Expected:** process boots, Hydra resolves the config, FlowGames spins up
the simulated environment, PPO starts training, per-episode reward / score
prints stream to the console and to W&B. Ctrl-C to stop. This confirms
the Hydra composition and the env lifecycle before any hardware is at
risk.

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
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run python -m \
    tests.hw_diagnostics.torque_sensor raw --detect-port

# b. Filtered stream (exercises the filter pipeline the env uses)
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run python -m \
    tests.hw_diagnostics.torque_sensor filtered --detect-port

# c. Side-by-side raw vs filtered
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run python -m \
    tests.hw_diagnostics.torque_sensor raw-filtered --detect-port

# d. Read-latency distribution (do this before trusting any training run)
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run python -m \
    tests.hw_diagnostics.torque_sensor delay \
    --total-measurements 20000 --verbose

# e. Absolute-threshold outlier scan (resting rig)
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run python -m \
    tests.hw_diagnostics.torque_sensor outliers-threshold --threshold 0.15

# f. Rolling-sigma outlier scan
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run python -m \
    tests.hw_diagnostics.torque_sensor outliers-statistics \
    --buffer-size 1000 --total-measurements 15000
```

**Update config:** copy the detected port into
[`src/experiments/shared/configs/torque_sensor.yaml`](../../src/experiments/shared/configs/torque_sensor.yaml)
under `port:`.

**What to check:**
- `raw`/`filtered`: values drift around zero when the rig is still, and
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
- `outliers-threshold` and `outliers-statistics`: with the rig idle,
  outliers beyond +/- 0.15 Nm (or >= 3 sigma) should be a tiny fraction of
  samples. Large counts indicate grounding, shielding, or amplifier
  issues.

Optional long soak (run overnight before important experiments):

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9564.sock uv run python -m \
    tests.hw_diagnostics.torque_sensor reset-cycle \
    --hours 12 --period 3600 --sample-seconds 60 --datarate 1000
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
GOGGLES_SOCKET=/run/user/$UID/gg-detect.sock uv run python -c \
    "from flowgames.usb import list_usb_serial_ports, group_by_device; \
     [print(sn, '->', [p.device for p in g]) for sn, g in \
      group_by_device(list_usb_serial_ports( \
        vid=0x0403, pid=0x6010, description_contains='GSV')).items()]"

# b. Both sensors live in one process (liveness): load one and confirm
#    only its column moves.
GOGGLES_SOCKET=/run/user/$UID/gg-all.sock uv run python -m \
    tests.hw_diagnostics.torque_sensor raw --all

# c. Parallel throughput (mirrors deployment: one node/process per
#    sensor). Run in TWO terminals, each with its OWN GOGGLES_SOCKET.
GOGGLES_SOCKET=/run/user/$UID/gg-a.sock uv run python -m \
    tests.hw_diagnostics.torque_sensor delay --port /dev/ttyUSB0   # terminal A
GOGGLES_SOCKET=/run/user/$UID/gg-b.sock uv run python -m \
    tests.hw_diagnostics.torque_sensor delay --port /dev/ttyUSB4   # terminal B
```

**What to check:**
- `raw --all`: both ports stream simultaneously, and loading one sensor
  moves only its column.
- parallel `delay`: each process holds its expected rate with a latency
  profile no worse than the single-sensor run -- running both in
  parallel should not degrade either.

### 1.2 Cylinder actuator--Maxon EPOS2 **[v0]**

There are **two** Maxon diagnostics, testing different things — run both:

- **`actuation_maxon`** (*functional*): drives the motor at a constant/sinusoid
  speed and prints `target` vs `feedback` RPM each loop. Verifies the motor
  **spins and feedback tracks the command** (encoder + serial link).
- **`actuation_maxon_benchmark`** (*latency*): measures `apply()` time
  (`command_delay`) and the apply→feedback round-trip (`feedback_delay`), and
  logs per-measurement **delay spikes to W&B**. Verifies timing stays under the
  ~33 ms control period.

**a. Functional — sinusoid tracking**

```bash
# Zero command (safe start--should spin up then hold)
GOGGLES_SOCKET=/run/user/$UID/gg-4724.sock uv run python -m \
    tests.hw_diagnostics.maxon.actuation_maxon \
    --freq 0.0 --ampl 0.0 --detect-port

# Slow sinusoid
GOGGLES_SOCKET=/run/user/$UID/gg-4724.sock uv run python -m \
    tests.hw_diagnostics.maxon.actuation_maxon \
    --freq 1.0 --ampl 150 --detect-port

# Faster sinusoid
GOGGLES_SOCKET=/run/user/$UID/gg-4724.sock uv run python -m \
    tests.hw_diagnostics.maxon.actuation_maxon \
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

Latency benchmarks (run before shipping changes to actuation code):

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9566.sock uv run python -m \
    tests.hw_diagnostics.maxon.actuation_maxon_benchmark --mode command_delay

GOGGLES_SOCKET=/run/user/$UID/gg-9565.sock uv run python -m \
    tests.hw_diagnostics.maxon.actuation_maxon_benchmark \
    --mode feedback_delay --rpm 150
```

**Expected:** command and feedback delays stay well under the 33 ms
control period. Regressions in these numbers should block merges to the
actuation stack.

### 1.3 Propellers--Apisqueen **[v0]**

```bash
# a. Dead bias (idle thrust, no oscillation)
GOGGLES_SOCKET=/run/user/$UID/gg-8344.sock uv run python -m \
    tests.hw_diagnostics.actuation_apisqueen \
   --freq 0.0 --ampl 0.0 --bias 0.235 --detect-port

# b. Slow oscillation around the idle bias
GOGGLES_SOCKET=/run/user/$UID/gg-8344.sock uv run python -m \
    tests.hw_diagnostics.actuation_apisqueen \
   --freq 0.5 --ampl 0.005 --bias 0.235 --detect-port

# c. Faster oscillation
GOGGLES_SOCKET=/run/user/$UID/gg-8344.sock uv run python -m \
    tests.hw_diagnostics.actuation_apisqueen \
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

Low-level CAN connectivity and CAN-ID management:

```bash
# a. Read the CAN ID of the only motor on the bus
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    flowgames.actuation.hw.myactuator.cli read-id

# b. Re-address a motor (use only when a single motor is on the bus)
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    flowgames.actuation.hw.myactuator.cli set-id 11

# c. Emergency stop (two motors shown, extend as needed)
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    flowgames.actuation.hw.myactuator.cli \
    stop --motor-id 19 --motor-id 20
```

Actuation via the production driver (same path the experiments use):

```bash
# d. Single cylinder at constant 150 RPM for 10 s
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    tests.hw_diagnostics.myactuator.actuation_myactuator \
   --motor 1=150 --seconds 10 --detect-channel

# e. Two cylinders, opposite directions
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    tests.hw_diagnostics.myactuator.actuation_myactuator \
   --motor 1=150 --motor 2=-150 --seconds 10 --detect-channel

# f. Sinusoid tracking: cylinders 1-3 oscillating +-150 RPM
#    (mean 0, amplitude 150), a different frequency per motor (0.5 / 1 / 2 Hz)
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    tests.hw_diagnostics.myactuator.actuation_myactuator \
   --motor 1=0:150:0.5 --motor 2=0:150:1.0 --motor 3=0:150:2.0 \
   --seconds 30 --detect-channel

# g. Propellers 19-20 at 200 RPM (constant, and sinusoid 0-200 @ 0.5 Hz)
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    tests.hw_diagnostics.myactuator.actuation_myactuator \
   --motor 19=200 --motor 20=200 --seconds 10 \
   --detect-channel
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    tests.hw_diagnostics.myactuator.actuation_myactuator \
   --motor 19=100:100:0.5 --motor 20=100:100:0.5 \
   --seconds 30 --detect-channel
```

**Update config:** copy the detected Kvaser channel into
[`src/experiments/shared/configs/myactuator.yaml`](../../src/experiments/shared/configs/myactuator.yaml)
under `channel:`.

**What to check:**
- The CLI prints per-motor `target -> feedback` columns with the
  feedback tracking target for every addressed motor.
- `loop_freq_hz` stays close to `--rate-hz` (default 30 Hz).
- The script's startup guard refuses peaks above each motor's
  `max_actuation_speed`--this confirms the config-driven safety limit
  is live.
- No motor on the bus that was *not* listed in `--motor` should move
  (catches CAN-ID collisions early).

Latency benchmark (all motors on the bus) — like the Maxon benchmark (§1.2),
but measures per-motor latencies across every motor sharing the CAN channel
and logs per-measurement delay spikes to W&B:

- `command_delay` — time for `apply()` to write all motors' command frames.
- `feedback_delay` — per-motor command→reply round-trip (one W&B series per
  motor; motors silent past `--feedback-timeout-ms` are counted as misses).

```bash
# command-write latency for the cylinders (motors 1-3 at 150 RPM)
GOGGLES_SOCKET=/run/user/$UID/gg-9374.sock uv run python -m \
    tests.hw_diagnostics.myactuator.actuation_myactuator_benchmark \
    --mode command_delay --rpm 150 \
    --motor-id 1 --motor-id 2 --motor-id 3 --detect-channel

# per-motor feedback round-trip for the propellers (motors 19-20 at 200 RPM)
GOGGLES_SOCKET=/run/user/$UID/gg-9365.sock uv run python -m \
    tests.hw_diagnostics.myactuator.actuation_myactuator_benchmark \
    --mode feedback_delay --rpm 200 \
    --motor-id 19 --motor-id 20 --detect-channel
```

### 1.5 Vision--camera + laser **[v0][v1]**

One tool, `tests.hw_diagnostics.vision`; every mode resolves the laser with
`--detect-port` (no manual `laser_port` editing needed).

```bash
# a. Grab + store 10 image pairs (laser on; lightweight, headless)
GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run python -m tests.hw_diagnostics.vision \
    --store-viz 10 --detect-port

# b. Live flow + seeding dashboard (GPU; overwrites a composite each loop)
GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run --extra dev python -m tests.hw_diagnostics.vision \
    --flow --detect-port

# c. Always turn the laser back off when done
GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run python -m tests.hw_diagnostics.vision \
    --stop --detect-port

# d. Calibrate the crop + homography (print apriltags/AprilTag_13mm.pdf first)
uv run --extra dev python -m flowgames.vision.hw.calibration.calibration \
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
> **Laser safety requirement**: Always re-run (c) (or let the script exit cleanly) before walking away. Laser must not remain armed when nobody is watching.

---

## 2. Integrated hardware check **[v0]**

Only run this after §1 is clean. There is no longer a single combined
driver script--instead, verify the whole rig by running the individual
[hardware diagnostics](../hw_diagnostics/index.md) together and watching
them interact:

- Drive the cylinder and the propellers at the same time by launching
  the Maxon (§1.2, `tests.hw_diagnostics.maxon.actuation_maxon`) and
  Apisqueen (§1.3, `tests.hw_diagnostics.actuation_apisqueen`)
  diagnostics in parallel, with the laser armed via the vision
  diagnostic (§1.5, `tests.hw_diagnostics.vision`).
- Read the torque sensor concurrently (§1.1,
  `tests.hw_diagnostics.torque_sensor`) and confirm the filtered torque
  clearly responds to the Maxon sinusoid (a few percent of full scale
  is enough).

For a single live view of every subsystem at once, use the diagnostics
dashboard (see [dashboard](../hw_diagnostics/dashboard.md)):

```bash
uv run --extra dev python -m flowgames.dashboard.app
```

**What to check:**
- All actuators running in harmony and the laser on.
- The filtered torque signal clearly tracks the cylinder motion.
- Command-loop timing stays tight around the 30 Hz target; a wide tail
  means one node's I/O is bleeding into another's command loop.

---

## 3. End-to-end experiments

Finally, run the actual experiment entry points against hardware. If you
are unsure, run each of them first in simulation--just prepend
`FLOWGAMES_SIM=true` (see §0.1). The commands below assume real
hardware.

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

# [v1] replay the default v1 motor set at 30 Hz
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
  goggles/W&B logs.
- W&B run config records `has_prop`/`has_motor` (v0) or motor count and
  ids (v1), plus `rate_hz` and `on_exhausted`.
- Motors stop when the trajectory is exhausted (`on_exhausted=stop` is
  the default). Use `on_exhausted=hold` or `loop` to confirm those
  branches too if you touched the replay agent.

### 3.2 Open-loop optimization (sine sweeps)

> [!NOTE]
> **Torque port:** use the FT2232 `.0` data interface (e.g. `/dev/ttyUSB0`),
> not `.1`. The torque serial port needs `dialout` access — prefix with
> `sg dialout -c '…'` if your user isn't in that group yet.
>
> **Overriding the grid for a non-`cyl` team preset:** `solver=grid` ships a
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

### 3.3 Closed-loop drag control (run last--uses RL)

```bash
# [v0] PPO with flow-field observations
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock CUDA_VISIBLE_DEVICES=0 uv run python -m \
    experiments.drag_control.setup_v0.run agent=ppo

# [v0] Dreamer without flow field
GOGGLES_SOCKET=/run/user/$UID/gg-9473.sock uv run python -m \
    experiments.drag_control.setup_v0.run agent=dreamer

# [v0] Multirun over reward modes
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.drag_control.setup_v0.run --multirun \
    agent=ppo mode=drag_reduction,drag_increase

# [v1] PPO, default 1 cylinder + 3 propellers
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock CUDA_VISIBLE_DEVICES=0 uv run python -m \
    experiments.drag_control.setup_v1.run agent=ppo

# [v1] Dreamer + flow field, 3 cylinders
GOGGLES_SOCKET=/run/user/$UID/gg-9473.sock uv run python -m \
    experiments.drag_control.setup_v1.run \
    agent=dreamer cylinders=three agent.flow=true

# [v1] Multirun over reward modes
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.drag_control.setup_v1.run --multirun \
    agent=ppo mode=drag_reduction,drag_increase
```

**What to check:**
- `nvidia-smi` before launching--pick a free GPU and export
  `CUDA_VISIBLE_DEVICES` accordingly (project rule).
- Results land in `results/experiments/drag_control_v0/<timestamp>/` or
  `results/experiments/drag_control/<timestamp>/` (v1). Multirun adds a
  `multirun_<timestamp>/<job>` layer.
- Logged signals stream to W&B and goggles: per-episode reward and
  score, per-cylinder command and measured speed (RPM), filtered
  torque, and flow-field estimates when `agent.flow=true`.
- In `drag_reduction` mode, rewards should trend upward as |drag|
  shrinks; `drag_increase` flips the sign. If the reward is flat, the
  reward function is not reading the topic you think it is--check
  `reward_fns.py`.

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
