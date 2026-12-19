# ⚙️ Subsystems and nodes

This guide covers all the hardware components, utility nodes, and simulation subsystems that plug into FlowGames. They all share the same architecture: an abstract interface, concrete implementations, and a TinyROS node that integrates everything into the communication bus.

**What you'll find here**: Actuation, vision, torque sensing, filter banks, remote streaming, and the physics simulator. These are the building blocks you'll encounter when extending FlowGames or debugging experiments.

**Related:** [overview](overview.md) | [environment](environment.md) | [experiments](../../experiments/index.md)

---

## 🎯 The pattern (hardware components)

Device integrations live within a component family. Shared interfaces and
runtime wiring stay at the family root; the device's hardware and simulation
backends share its configuration and mechanics:

```text
<family>/
  <interface>.py      # Common component contract
  config.py           # Family settings, when shared across integrations
  factory.py          # Backend selection (cameras use camera.py)
  publisher.py        # Or controller.py: node wrapping the component
  <launcher>.py       # Process launcher
  <integration>/
    config.py         # Device or assembly settings
    timing.py         # Example: shared backend-independent device behavior
    hw/
      <driver>.py
      cli/            # Device operator tools, when present
    sim/
      <simulator>.py  # Only when behavior depends on this device
```

Reusable simulation implementations live at family scope: `actuation/ideal.py`,
`vision/synthetic.py`, `torque/simulation.py` and `loadcell/simulation.py`.
An integration can represent a device (`gsv3`), an assembly
(`multielementwing`) or the existing CAN load-cell implementation (`loadcell/can`).
See [component modules](../../standards/code-organization.md#component-modules)
for ownership and import boundaries.

**Key ideas**:

- **Factory pattern**: Functions like `get_actuator()` check `settings.RUN_ON_HARDWARE` and return either a hardware driver or simulation stand-in
- **Normalization**: Commands stay in `[-1, 1]` at the interface; drivers handle conversion to physical units
- **TinyROS integration**: Every subsystem runs as a separate process and communicates via RPC

> [!NOTE]
> **No import-time hardware dependency**: The factory function (`get_actuator`, `get_camera`, `get_torque_sensor`) checks `settings.RUN_ON_HARDWARE` and either dynamically imports the hardware driver or returns the simulation implementation.

> [!WARNING]
> **Normalization invariant for actuation**: All commands must be in `[-1, 1]`. `Actuator.apply()` enforces this. Rescaling to physical units is done inside the hardware driver.

---

## ⚡ Hardware components

These are the real physical subsystems that interact with the water channel.

### 🔌 Actuation

Controls motors, propellers, and cylinder drives.

**Interface** (`actuator.py`):

| Method | What it does |
|---|---|
| `apply(command)` | Send normalized commands in `[-1, 1]` as `dict[motor_id, value]`; unlisted motors are unchanged |
| `get_feedback()` | Read current state (speed / current / position) |
| `detect_port()` | Scan for available serial/CAN ports |
| `stop()` | Safe shutdown and cleanup |
| `set_mode(mode)` | Switch between `"speed"`, `"current"`, `"position"` |

**Actuator models** (drivers in `<model>/hw/`, simulation in `<model>/sim/`):

| Driver | Protocol | Modes | Use case |
|---|---|---|---|
| `apisqueen/` | JSON over UART | Speed | Brushless ESC-controlled propellers (free-stream flow) |
| `maxon/` | EPOS2 | Speed, position, current | Precision servo motors for cylinder angular position |
| `myactuator/` | CAN bus (Kvaser `canlib`) | Speed, current, position | CAN-bus actuators for cylinder control |
| `kstx06plus/` | CAN bus (Kvaser `canlib`) | Position | Coupled foil joints with shared geometry and motion limits |
| `multielementwing/` | Binary serial protocol to a Teensy over USB | Position | The multielementwing setup: 12 servos set the position and angle of four elements, and 8 load cells measure their lift and drag |

The multielementwing is one actuator for the whole setup. A command holds the 12 coordinates `x1 y1 t1` ... `x4 y4 t4` (indices 0-11, each in `[-1, 1]`): the position `x`, `y` and the angle `t` of elements 1 to 4. The driver maps each command linearly onto the band `[coord_min, coord_max]` of its coordinate, which is the whole range `[0, 1]` unless the config sets a narrower one. With `home_pose` set, the node moves the setup there when it starts. With `tare_on_start` enabled, it then waits `tare_settle_s` before taring the load cells. Each feedback sample is one array of 25 values with the applied pose and the load cells together, in the order of `FEEDBACK_NAMES` in `multielementwing/feedback.py`:

| Index | Name | Content |
|---|---|---|
| 0-11 | `x1 y1 t1` ... `x4 y4 t4` | Applied pose, normalized to `[0, 1]` |
| 12-19 | `L1 D1` ... `L4 D4` | Lift and drag of each element in the firmware's force units, after the force filter; NaN when `adc_error` is 1 |
| 20 | `target_refused` | 1 when the firmware refused the last target the driver sent, else 0 |
| 21 | `moving` | 1 while the pose has not reached the target |
| 22 | `path_blocked` | 1 when this tick's step was infeasible |
| 23 | `adc_error` | 1 when this tick's forces are invalid |
| 24 | `last_status` | Status code of the last command |

`src/experiments/shared/configs/multielementwing.yaml` starts the node with port detection and publishes this feedback at 50 Hz, one sample per control tick.

`filter_configs` sets the filter chain for the forces, and the shared YAML selects a moving average. The driver filters every telemetry sample as it arrives, so the window counts control ticks at any `sampling_hz`. Pose and flags are those of the newest sample. A sample with an ADC error or a nonfinite force stays out of the window and is published as it arrived. The ACK of a `TARE` or `MOVE_TO` restarts the window, so the next average holds only samples taken after it. While a filter is configured, every raw sample of an episode is logged as `<node name>/raw_forces`. An empty list publishes the raw forces. The simulated node has no forces and ignores the filter.

The KSTX06plus foil reports one geometric angle per joint,
with NaN for stale telemetry. Its actuator configuration owns joint limits,
target-pose clearance and the over-current policy.

`on_overcurrent: stop` latches a fault and starts a bounded return to neutral,
then brakes the joints. `on_overcurrent: continue` logs and counts trips while
the firmware handles recovery; exceeding `max_overcurrent_trips` on any joint
still latches a fault. Counters stay in the driver, so the feedback shape is
unchanged. Over-current trips originate in the hardware driver.

When `wall_limit_mm` is configured, both KSTX06plus backends correct target
poses to satisfy the final link tip's lateral limit. The default
`wall_violation: scale` multiplies each geometric joint angle by the same
factor. Set `wall_violation: project` to minimize squared Euclidean distance
from the requested pose, subject to clearance and per-joint travel limits.
Both methods leave feasible targets unchanged. `wall_limit_mm: null` disables
the tip constraint.

Projection starts from a feasible scaled pose and finds a local solution
with bounded optimization. Failed solves, infeasible results and corrections
worse than the feasible starting pose fall back to that scaled pose, keeping
the run active while respecting joint limits and tip clearance. Partial
commands include existing targets before correction; `wait=True` waits for
corrected targets.
These constraints apply to the final link tip at each target pose.

During an episode, projection logs `<name>/wall_correction_deg`; scaling logs
`<name>/wall_scale`. Select the method for an individual foil component with
`+foil.wall_violation=project`, or set a machine default in `local.yaml`:

See the [configuration source](../../../src/experiments/shared/configs/kstx06plus.yaml) for the current fields and settings.

From rest, the moving joints advance by the same fraction of their remaining
travel and reach their targets together. The common rate is limited by each
joint's velocity, acceleration and braking distance. Both backends use the
same trajectory update and scale each streamed pose to keep the final link
tip within the wall limit, including after a target changes during motion.

Each actuator integration uses the same configuration on hardware and in
simulation. `models.py` registers the hardware and optional device-specific
simulator; `factory.py` selects the backend. The multielementwing uses the
shared ideal simulator to echo commanded values for wiring checks.

The simulated KSTX06plus sends the foil's chord, span and profile at each
updated pose to the water channel. Both backends use the same joint limits,
pose constraints, trajectory update and `timing.py` setpoint period. The
configuration also validates mounting signs so commanded and measured angles use the same
geometric convention.

---

### 📷 Vision

Captures images and publishes camera frames, seeding density, and flow-field estimates. Also manages laser illumination.

+ **Abstract interface** (`camera.py`): `grab_image()`, `close()` (returns `np.ndarray | None`). Initialization and lifecycle control handled via `__init__()` and `close()`.

**Configuration**: `CameraConfig` (model, buffer size, frame rate, resolution, ROI, homography matrix, pixel format, trigger mode, sim config path).

**Acquisition models**:

| Driver | Description |
|---|---|
| `optolution/hw/camera.py` | GenICam/PyPylon industrial GigE camera (primary PIV camera) |
| `optolution/hw/laser.py` | serial (USB) laser sheet control (on/off, safety interlock) |
| `optolution/calibration/` | AprilTag-based calibration (via the `pupil_apriltags` library): captures calibration images, computes camera intrinsics and a top-down homography |

**Simulation** (`synthetic.py`): generates synthetic particle-image velocimetry (PIV) frames for a given flow field using the [`synthpix`](https://github.com/antonioterpin/synthpix) library.

**Flow field & seeding estimation**: Vision also handles seeding density estimation and flow-field estimation pipelines, including GPU selection and memory allocation for optimal inference performance.

---

### 🔩 Torque sensing

Reads and publishes torque/drag measurements from the cylinders.

**Interface** (`torque_sensor.py`): `read_measurement()` → float, `set_zero()` (tare), `set_datarate(hz)`, `stop()`.

**Hardware** (`gsv3/hw/sensor.py`): GSV-3 strain-gauge amplifier over RS-232 at 38400 baud, continuous streaming mode.

**In simulation** (`torque/simulation.py`): Reads torque from the simulated
water channel or generates a configurable sinusoid around injected torque.
This measurement backend is shared at the family root; it does not emulate
the GSV-3 serial protocol.

---

### ⚖️ Lift/drag load cell

Reads lift and drag, in mN at 100 Hz, from the load cell under the KSTX06plus foil: a node (108) on the joints' CAN bus.

**Interface** (`load_cell.py`): `read()` → `[lift, drag]` in mN, `tare()`, `close()`; `LoadCellConfig` holds the node's fields, driver's arguments, filter chain and `tare_at_startup`. The publisher records raw readings before filtering through its episode logger. **Factory** (`factory.py`): `get_load_cell` builds the CAN driver on hardware and the simulated load cell otherwise.

**Node** (`publisher.py`): `LoadCellPublisher` turns the driver's readings into the latest good filtered `[lift, drag]`, never NaN: a reading with a NaN is skipped and the last good value held. Its health check ends the run on a driver fault or on no good reading for `max_hold_s`. A `tare` command pauses publishing, tares, resets the filter and publishes the first post-tare value before `ready()`, so the next episode starts on the new zero.

**Launcher** (`load_cell_launcher.py`): `launch_load_cell` runs the node for a whole run, publishing and logging `[lift, drag]` every `1/sampling_hz` after a startup tare; every failure, from a busy bus to a node gone silent, ends in `fatal` with its reason. See the [load cell launcher guide](../launchers/load-cell.md).

**Hardware** (`loadcell/can/protocol.py`): the CAN byte layout for telemetry and for the commands FlowGames sends: tare, the guided calibration with a proof mass, the sign flips, the parameter dump, the node address and the bitrate. The amplifier's settings and raw mode are left to the firmware's own tools.

**Driver** (`loadcell/can/hw/load_cell.py`): `CanLoadCell` keeps the latest `[lift, drag]` from a read thread and tares on request, returning once the new zero has settled; readings are NaN when stale and around a tare. Like every CAN driver it holds the run lock on its channel (`flowgames.can.CanBusLock`), and a command to node 108 that it did not send stops the run. Built with the operator lock instead, it also serves the operator tool: any command and its `_OK_`/`_E1_`/`_E2_`, the calibration's `_CAL_` pushes, and the parameter dump.

**In simulation** (`loadcell/simulation.py`): `SimLoadCell` reads the simulated water channel's `loadcell` topic at 100 Hz and hands each `[lift, drag]`, plus optional noise, to the node; a tare does nothing. The channel's `foil_force` law turns the simulated KSTX06plus's shape into those forces with NeuralFoil, the optional `sim-foil` extra.

**Operator tool** (`loadcell/can/hw/cli/`): `python -m flowgames.loadcell.can.hw.cli <command>` for the jobs that need a person at the setup, never during a run (it takes the operator lock): `tare`, `signs`, `params`, `watch` (live readings, then each channel's mean and spread, for the setup checks), `calibrate --proof-mass <grams>`, the guided calibration, prompting at each step in the node's operator texts, and `set-node` and `set-bitrate` to commission a node, each confirmed by typing the value again.

---

## 🛠️ Utility nodes

These aren't tied to physical hardware--they transform data, manage filtering, or enable remote monitoring.

### 📊 Filter bank

**What it does**: Subscribes to an agent's actions, applies a stateful filter, and publishes the result back. Agents observe their own action after it has passed through the configured filter.

**Use cases**: Return action unchanged, integrate over actions, apply transformations.

**Location**: `aux_nodes/filter_bank/`

---

### 📡 Remote streaming

**What it does**: Keeps the latest frame per named stream and serves frames over HTTP. The viewer runs as an observation-only agent and reads the environment through `get_obs`. See [viewer demo](../../experiments/setup_v0/viewer_demo.md#the-viewer-is-an-agent).

**Location**: `viewer/`

**Key class**: `TopicStreamBuffer` -- manages multiple named streams, each mapping to a topic with optional transformations. The viewer owns this in-memory buffer.

---

## 🌊 Physics simulator

**What it does**: `SimWaterChannel` is a TinyNode that subscribes to actuator outputs and publishes simulated physical quantities. In simulation mode, the environment can launch it automatically and wire it to the configured components.

**Architecture role**:

- **Pluggable physics**: The water channel calls an experiment-provided `update_state_fn` every cycle, so the simulator can use analytical models, lookup tables, or learned surrogates.
- **Component wiring**: Components declare `sim_connections`; the environment uses those declarations to build the TinyROS topology between simulated actuators, sensors, and the water channel.
- **Hardware parity**: Simulated components use the same process/node pattern as hardware components, so agents and experiments can stay mostly unchanged between hardware and simulation runs.

**Location**: `src/flowgames/sim_water_channel/`

For setup, configuration examples, connection fields, launch instructions, and troubleshooting, see the [simulation guide](../simulation.md).

---

## 🚀 Adding a new driver

Follow this checklist:

1. Create `src/flowgames/<family>/<integration>/` using the established device
   or assembly name.
2. Add `config.py` with a frozen dataclass, extending the family's base config
   where one exists. Export configuration from the integration's `__init__.py`
   without importing the driver.
3. Put the driver in a named module under `hw/`. Reuse a family simulator when
   it models the required behavior; otherwise add a named module under `sim/`.
   Keep mechanics and timing used by both backends at the integration root.
4. Wire backend selection into the family. Actuators register in
   `actuation/models.py`; cameras register their driver in `vision/config.py`
   and their configuration class in `vision/camera.py`. Torque and load-cell
   factories currently select one hardware integration directly.
5. Add diagnostic scripts under `tests/hw_diagnostics/` and unit tests for
   the integration, configuration, backend selection and shared behavior.
6. Verify configuration and simulation in a fresh process with hardware
   imports blocked; hardware selection must load only the selected driver.
