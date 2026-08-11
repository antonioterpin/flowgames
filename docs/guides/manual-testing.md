# 🔧 Manual testing procedure

End-to-end smoke checklist for verifying that the full FlowGames software stack is healthy against the physical tabletop water channel. Run these from the repo root, in the listed order--early steps have smaller blast radius, later steps assume the earlier ones passed.

> [!NOTE]
> For **manual testing of individual components** (actuators, sensors, cameras, etc.), see [Hardware Diagnostics](../hw_diagnostics/index.md). Those scripts let you test each subsystem in isolation without running a full experiment. There are also integrated demos available and remote streaming features.

> [!NOTE]
> **Fresh install**: the diagnostics read the values identifying your tabletop water channel and the machine driving it (device serials, calibration homography, port pins) from a git-ignored `local.yaml`. Set it up once before the first hardware run -- see [local configuration](../hw_diagnostics/local-config.md).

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
ss -tuln | grep -E ':(89|90|91|92|93|94)[0-9]{2}|:(8274|8344|8374|4724|9374|9564|9566|9565|4321|9925|2222)'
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
the machine is idle before proceeding.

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
convention decides what runs: renaming a diagnostic to `test_*.py` would
make every plain `pytest` run import it and open serial ports (see
[diagnostics and manual tests](../tests/diagnostics.md)). If pytest
fails before you touch the hardware, fix that first.

### 0.1 Simulation regression protocol **[v0][v1]**

> [!NOTE]
> This section validates the stack in **simulation**. Its hardware
> counterpart -- the same entry points with the hardware backend, judged
> by hardware-appropriate criteria -- is the
> [hardware testing protocol](hardware-testing.md), which assumes this
> section is green on the same checkout.

Before plugging in anything, run the stack end-to-end in simulation with
the same entry points you will use on hardware. The nine steps below
cover the viewer demos, the dashboard, and the open-loop optimization of
both setups, on three axes: frequencies (including 100 Hz stress),
messages and logs, and optimization results against the sim laws'
designed optima (the simulated water channel gives every sweep and game
a closed-form solution to check the solver output against -- see the
[setup-v1 experiment doc](../experiments/setup_v1/open_loop_optimization.md)).

Run the steps sequentially (the browser viewer always uses port 9925).
Every command carries its own goggles socket and logs to the dedicated
`flowgames-simtest` W&B project, so the whole protocol is one clean run
group to inspect. Every command carries `FLOWGAMES_USE_WANDB=true`: it
activates W&B where it is opt-in (the viewer demos and the dashboard),
and it is redundant but harmless for the open-loop trials, whose
environment attaches its W&B run unconditionally;
`FLOWGAMES_WANDB_PROJECT` routes every run to the protocol project. The
demos additionally always write a local JSONL under
`results/viewer_demo/<run>/`.


**Finding the W&B artifact.** For the dashboard session identified by
`training_run=<session>`, open its scope run named exactly
`run-flowgames.dashboard`--not `run-flowgames.episode0.dashboard` and not the
camera run. After graceful Ctrl-C, its **Artifacts / Logged artifacts** page
contains `dashboard-<session>:v0` (type `dashboard-session`). The camera
renderings live separately in `run-flowgames.episode0.camera`. The session
stamp matches `results/dashboard/<session>/`.
Viewer-demo runs are instead found with
`experiment=viewer_demo_v0` (v0) or `viewer_demo_v1` (v1) and their timestamp
`training_run`; after a graceful stop their run directory is uploaded the
same way, as a `viewer-demo-<run>` artifact (type `viewer-demo-run`), and
the raw files also remain under `results/viewer_demo/<run>/`.

> [!NOTE]
> **The simulated camera (`CameraSim`, synthpix) needs a `sim_config` under
> `camera_config` plus a flow-field source feeding it.** Supply both in the
> vision config for any custom sim run that uses the camera (the viewer
> demos provide theirs). The laser, actuators, and torque sensor have sim
> counterparts that swap in automatically.

**Checks common to every step:**

- All nodes print `ready`; no `ERROR` / `subprocess_failed` lines.
- Each episode starts with `reset_simulation` and ~2 s of ≈0 torque (the
  matched-filter window filling) before the torque locks to the designed
  value.
- Per-trial scores appear in the terminal
  (`__FLOWGAMES_TEAM_SCORES__`), in
  `results/experiments/<job>/<timestamp>/trials.jsonl`, and as one W&B
  run per trial (solver + trial id tags).
- In W&B (`flowgames-simtest`): the runs appear per step, per-team
  rewards stream per episode, and the `timing/*` metrics sit at the
  configured rates (e.g. `dt_pub` ≈ 1/rate with no drift).

#### Step 1 -- viewer demo v0: pipeline rate stress at 100 Hz

```bash
FLOWGAMES_SIM=true FLOWGAMES_USE_WANDB=true \
    FLOWGAMES_WANDB_PROJECT=flowgames-simtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-demo0.sock uv run python -m \
    experiments.viewer_demo.setup_v0.run viewer=true topic_hz=100 \
    ground_truth_flow=true
```

`topic_hz=100` runs everything at 100 Hz: every publisher, the environment
clock that gates the sine agents, and the viewer pull rate (raised with the
freshness headroom). `ground_truth_flow=true` bypasses the flow estimator,
limiting this check to publication, transport, and viewer processing.

**Expected:** at <http://localhost:9925> all panels stream smoothly with
no stutter or growing lag, and the sine command and feedback coincide.
Confirm that the W&B run reports the `timing/*` metrics at approximately 100 Hz.
To measure DIS estimator throughput at a 100 Hz requested rate, rerun with
`ground_truth_flow=false`. Check GPU availability with `nvidia-smi` first.

For an automated 30-second rate check, set `timing_test=30` and leave
`viewer=false`. After the run, the command validates each publisher's median
`timing/*/dt_pub_*` period and sample count. It exits with a nonzero status for
a rate mismatch or stalled publisher. Set `log_full_s=2` to capture the PIV
image pair and flow estimate every two seconds. Image files and raw `.npy`
arrays are written under `results/viewer_demo/<run>/` and logged to W&B.

```bash
FLOWGAMES_SIM=true FLOWGAMES_USE_WANDB=true \
    FLOWGAMES_WANDB_PROJECT=flowgames-simtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-demo0.sock uv run python -m \
    experiments.viewer_demo.setup_v0.run topic_hz=100 \
    ground_truth_flow=true timing_test=30 log_full_s=2
```

**Expected:** the report ends with `all series at their configured
rates` (exit 0): `timing/vision/dt_pub_img_s`, `.../dt_pub_flow_s`,
`timing/torque/dt_pub_torque_s`, and `timing/maxon/dt_pub_feedback_s`
all with medians ≈ 10 ms; ~15 captured PIV pairs + flow fields on disk.

To stress payload size as well as rate, scale the vision pipeline: every
shape it runs at is one of the vision node's own config keys (see the
[viewer demo doc](../experiments/setup_v0/viewer_demo.md)). One bounded run
with acquisition, estimation, and both published payloads at 512x512:

```bash
FLOWGAMES_SIM=true FLOWGAMES_USE_WANDB=true \
    FLOWGAMES_WANDB_PROJECT=flowgames-simtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-demo0.sock uv run python -m \
    experiments.viewer_demo.setup_v0.run topic_hz=30 log_full_s=2 \
    'vision.camera_config.sim_config.image_shape=[512,512]' \
    vision.flow_input_height=512 vision.flow_input_width=512 \
    vision.flow_height=512 vision.flow_width=512 \
    timing_test=30
```

**Expected:** exit 0 at the configured rates, and the captured payloads
under `results/viewer_demo/<run>/` are 512x512 PIV pairs and
`(512, 512, 2)` flow fields -- the shapes prove every stage ran at the
override, since no stage rescales another's output in simulation.

#### Step 2 -- viewer demo v1: 6 cylinders + propellers at 100 Hz

```bash
FLOWGAMES_SIM=true FLOWGAMES_USE_WANDB=true \
    FLOWGAMES_WANDB_PROJECT=flowgames-simtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-demo1.sock uv run python -m \
    experiments.viewer_demo.setup_v1.run --viewer --topic-hz 100 --cylinders 6
```

**Expected:** the same stress on the v1 layout -- one CAN node driving
all motors. Six cylinder panels plus the propellers all live at 100 Hz,
ids labeled correctly, commanded/measured overlapping. In W&B:
`timing/myactuator/dt_pub_feedback_s` ≈ 10 ms.

The automated form (same flags as step 1; `--ground-truth-flow` keeps
the 100 Hz flow demand off the estimator so the check judges the
pipeline):

```bash
FLOWGAMES_SIM=true FLOWGAMES_USE_WANDB=true \
    FLOWGAMES_WANDB_PROJECT=flowgames-simtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-demo1.sock uv run python -m \
    experiments.viewer_demo.setup_v1.run --topic-hz 100 --cylinders 6 \
    --ground-truth-flow --timing-test 30 --log-full-s 2
```

**Expected:** exit 0 with `timing/vision/dt_pub_img_s`,
`.../dt_pub_flow_s`, and `timing/myactuator/dt_pub_feedback_s` medians
≈ 10 ms; the captured payloads under `results/viewer_demo/<run>/`.

#### Step 3 -- dashboard in sim

```bash
FLOWGAMES_SIM=true FLOWGAMES_USE_WANDB=true \
    FLOWGAMES_WANDB_PROJECT=flowgames-simtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-dash.sock TMPDIR=$HOME/uvtmp \
    uv run --extra dev python -m flowgames.dashboard.app \
    --config tests/hw_diagnostics/configs/dashboard.yaml --port 4321 \
    --topic-hz 100
```

The dashboard is the environment: it detects what is connected (in sim,
everything), instantiates the same `FlowGamesEnvironment` the demos run
-- every node in its own process with the production launcher -- and
drives the motors through per-actuator agents on the env's action RPC
plane, their sine parameters set live by the page's sliders. Every publisher and
command agent uses the same checked-in 30 Hz configuration on hardware and
in simulation; this test uses the backend-independent `--topic-hz 100`
session override. The dashboard observer and its expensive camera JPEG
composition remain at the configured 10 Hz UI rate; this does not throttle
publishers, command loops, arrival counters, or W&B logging. Command agents
poll lifecycle at 10 Hz instead of requesting unused observations before
every action. The terminal therefore shows the env's component lifecycle
(every node `ready`), exactly as in steps 1-2.

**Expected:** at <http://localhost:4321> every node runs on its sim
backend and is detected (nothing spuriously `missing`), the sim motor
set shows all groups -- cylinders, propellers 19-20, and the seeding
device's two motors (25, 26) -- torque, motor, image, and flow nodes publish at the overridden 100 Hz while the page refreshes at 10 Hz
(20 s window), the sliders command the sim motors and the feedback
traces overlay the commanded value (a value beyond a motor's cap clamps:
e.g. the apisqueen propellers pin at 0.25), no steady-state transport
backpressure warnings appear, and Ctrl-C shuts down
gracefully through the env teardown (processes joined + reaped, no
orphans). In W&B: the session run comes from the environment
(`FLOWGAMES_USE_WANDB=true`, same opt-in as the demos) with the
component nodes' metrics. PIV/flow capture is off in
this variant: no `camera/image*` or `camera/flow` entries appear.

The environment deliberately does not emit duplicate
`measurements/camera_images_*` or `measurements/camera_flow_*` reductions:
the camera component owns its statistics and timing, while `--log-full-s`
owns inspectable payloads. Scalar torque, feedback, actions, timing, and
transport health remain logged sample-for-sample.

To also capture the PIV pairs and the flow estimates, add
`--log-full-s <seconds>` (sets `camera.log_full_s` for both streams;
`0` turns a config-enabled capture off):

```bash
FLOWGAMES_SIM=true FLOWGAMES_USE_WANDB=true \
    FLOWGAMES_WANDB_PROJECT=flowgames-simtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-dash.sock TMPDIR=$HOME/uvtmp \
    uv run --extra dev python -m flowgames.dashboard.app \
    --config tests/hw_diagnostics/configs/dashboard.yaml --port 4321 \
    --topic-hz 100 --log-full-s 2
```

**Expected:** everything above, plus every 2 s the PIV pair and the
flow estimate land in the session's local log under
`results/dashboard/<session>/` (images as files, flow as raw `.npy`),
the W&B run shows the renderings (`camera/image1`, `camera/image2`,
`camera/flow`), and on Ctrl-C the session directory is uploaded as a
`dashboard-session` W&B artifact. Open the session's `run-flowgames.dashboard`, then **Artifacts / Logged
artifacts**, and select `dashboard-<session>:v0`. Camera renderings are in
`run-flowgames.episode0.camera`.

The two runs above are an A/B: the same session with the capture off and
on. Inspect what each one left on disk, from the directory the session
wrote to:

```bash
uv run python scripts/inspect_dashboard_session.py            # newest
uv run python scripts/inspect_dashboard_session.py --session results/dashboard/<session>
```

**Expected -- capture cost.** Logging the payloads must not perturb the
session: the two runs' `timing/camera/dt_pub_img_s` and
`timing/camera/dt_pub_flow_s` medians must agree and the camera badge
must hold its rate. A capture costs one image encode and one array write
per stream per period, so at a period of seconds it is expected to sit in
the noise; a visible shift means the payload path is doing work in the
loop that it should not.

**Expected -- nothing dropped.** The script's step report must say `ok`
for every scope. Every emitter stamps its scope with a step per emission
and the goggles handlers drop any step that arrives below the highest one
they have seen, so a step number missing from inside a scope's range is a
sample that reached neither the session log nor W&B. The captured counts
must match the configured period: about one PIV pair and one flow field
per period of session (the first capture arms one period in), with the
image and flow counts in step with each other.

**Expected -- timings match the configured rates.** These are the same
series the demos log, at the dashboard's configured rates: each torque
node's `timing/torque_N/dt_pub_torque_s` at 20 ms (50 Hz), each
actuator's `timing/<name>/dt_pub_feedback_s` at 33 ms (30 Hz), the
camera's `timing/camera/dt_pub_img_s` and `dt_pub_flow_s` at 200 ms
(5 Hz) with `flow_compute_time_s` well below that period, and the env's
arrival intervals (`timing/dt_on_<topic>_s`) matching the publish rates.
A missing series means a component is not timed; a median above the
configured period means that node cannot keep up (for the camera,
compare `flow_compute_time_s` against the flow period -- without a
CUDA-enabled `jaxlib` the estimator runs on the CPU at ~145 ms, which
leaves the 5 Hz period barely met).

#### Step 4 -- open-loop v0: baseline sweep with designed optimum

```bash
FLOWGAMES_SIM=true FLOWGAMES_USE_WANDB=true \
    FLOWGAMES_WANDB_PROJECT=flowgames-simtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-olo0.sock uv run python -m \
    experiments.open_loop_optimization.setup_v0.run \
    teams=motor_only solver=grid_debug viewer=true
```

**Expected:** two trials (1 Hz vs 3 Hz, full amplitude), ~1 min. The
factored law puts published torque at +1 for 1 Hz and -1 for 3 Hz;
`drag_reduction` is maximized, so **3 Hz must win with score ≈ +1**
(warm-up dilutes toward ~+0.8) and 1 Hz scores ≈ -1. Viewer: the
cylinder sine at the trial frequency, the torque flat at the designed
value after the 2 s warm-up. W&B: one run per trial, tagged with the
solver and trial id.

#### Step 5 -- open-loop v0: propellers move the optimum

```bash
FLOWGAMES_SIM=true FLOWGAMES_USE_WANDB=true \
    FLOWGAMES_WANDB_PROJECT=flowgames-simtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-olo0p.sock uv run python -m \
    experiments.open_loop_optimization.setup_v0.run \
    teams=motor_and_prop teams.prop.sine.bias=0.73 viewer=true \
    'solver.params={teams.motor.sine.amp:[1.0],teams.motor.sine.freq_hz:[2.0,3.0,4.0]}'
```

**Expected:** props raised from their 0.23 neutral to 0.73 shift the
resonance band by +1 Hz to (2, 4), so the **winner must be 4 Hz** (score
≈ +1); 2 Hz ≈ -1, 3 Hz ≈ 0. With the default bias the winner would be
3 Hz -- the argmax moving is the coupling evidence.

#### Step 6 -- open-loop v1: baseline sweep

```bash
FLOWGAMES_SIM=true FLOWGAMES_USE_WANDB=true \
    FLOWGAMES_WANDB_PROJECT=flowgames-simtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-olo1.sock uv run python -m \
    experiments.open_loop_optimization.setup_v1.run \
    teams=cyl1_solo solver=grid_debug viewer=true \
    n_episodes=2 max_steps_per_episode=600
```

**Expected:** two episodes of 20 s each (600 ticks at 30 Hz), so ~40 s of
episode time plus startup, and the same designed optimum as v0: **3 Hz
wins ≈ +1**, 1 Hz ≈ -1. Ticks are real time, so the viewer plays the
sines at their commanded frequency and a simulated second costs a wall
second.

#### Step 7 -- open-loop v1: 100 Hz environment clock stress

```bash
FLOWGAMES_SIM=true FLOWGAMES_USE_WANDB=true \
    FLOWGAMES_WANDB_PROJECT=flowgames-simtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-olo1f.sock uv run python -m \
    experiments.open_loop_optimization.setup_v1.run \
    teams=cyl1_solo solver=grid_debug viewer=true \
    n_episodes=2 max_steps_per_episode=2000 clock.tick_hz=100 \
    '+simulation.sim_params.update_hz=100'
```

**Expected:** real-time 100 Hz -- both team agents step and push at
100 Hz, the channel recomputes ~200x/s (`update_hz=100` sizes the law's
sample buffer for the push rate). **Scores match step 6** (3 Hz ≈ +1):
the optimum is rate-invariant. Judge the stress in W&B `timing/*`: agent
step interval ≈10 ms without drift, torque publish cadence steady,
episodes ending by step budget (20 s), no backpressure warnings.

#### Step 8 -- open-loop v1: adversarial propellers shift the band

```bash
FLOWGAMES_SIM=true FLOWGAMES_USE_WANDB=true \
    FLOWGAMES_WANDB_PROJECT=flowgames-simtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-olo1p.sock uv run python -m \
    experiments.open_loop_optimization.setup_v1.run \
    teams=cyl3_vs_prop3 teams.props.sine.bias=0.5 viewer=true \
    n_episodes=2 max_steps_per_episode=600 \
    'solver.params={teams.cyl.sine.freq_hz:[1.0,2.0,3.0],teams.cyl.sine.max_rpm:[150.0]}'
```

**Expected:** props slowed to half speed shift the band down by 0.95 Hz,
so the reducer's trough moves from 3 Hz to ≈2.05 Hz. **Winner must be
2 Hz with score ≈ +1.6** (three cylinders give the geometric sum 1.75,
minus the 0.125 inflow drag the props buy); 1 Hz ≈ -0.26 and 3 Hz ≈ 0.
The uniform downward offset across all three trials is the props'
quadratic drag term.

#### Step 9 -- open-loop v1: bilevel game, wake-shielding equilibrium

```bash
FLOWGAMES_SIM=true FLOWGAMES_USE_WANDB=true \
    FLOWGAMES_WANDB_PROJECT=flowgames-simtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-olo1n.sock uv run python -m \
    experiments.open_loop_optimization.setup_v1.run \
    teams=cyl3_vs_cyl3 solver=nested_optuna viewer=true \
    solver.n_outer_trials=6 solver.outer_n_startup_trials=3 \
    solver.n_inner_trials=20 solver.inner_n_startup_trials=5 \
    n_episodes=1 max_steps_per_episode=600
```

**Expected:** 120 trials, roughly 40-70 min (one 20 s real-time episode
per trial plus per-trial startup). This is a bounded validation run: it
exercises both startup and model-based TPE phases, but only three outer trials
are model-based and therefore it does not demonstrate convergence. The
equilibrium is
closed-form: reducers (upstream, ids 1-3) at (150 RPM, ~3 Hz),
increasers at (150 RPM, ~1 Hz), value ±1.53. Inner (reducer) trials
converge toward high frequency at max speed with **reducer score ≈
+1.2 to +1.6 and the increaser the mirror negative**; the outer leader's
best point sits near (150 RPM, 1 Hz) yet cannot push its score above
≈ -1.5. The magnitude matters: with no wake shielding the two symmetric
teams would cancel to ≈0, so a clearly nonzero saddle ≈1.5 shows the
shielding working end-to-end through the solver stack. In W&B, filter by
the `solver` tag to separate outer and inner trials.

**Known limits:** v0's agents push at a code-pinned 30 Hz
(`_AGENT_RATE_HZ`), so the 100 Hz stress levers are v1's environment
clock and the demos' `--topic-hz`. Optuna with 24 trials is a rough
search -- expect step 9 within ~0.2-0.3 of the closed-form values, not
exact.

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

# e. Absolute-threshold outlier scan (channel at rest)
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

There are **two** Maxon diagnostics, testing different things -- run both:

- **`actuation_maxon`** (*functional*): drives the motor at a constant/sinusoid
  speed and prints `target` vs `feedback` RPM each loop. Verifies the motor
  **spins and feedback tracks the command** (encoder + serial link).
- **`actuation_maxon_benchmark`** (*latency*): measures `apply()` time
  (`command_delay`) and the apply→feedback round-trip (`feedback_delay`), and
  logs per-measurement **delay spikes to W&B**. Verifies timing stays under the
  ~33 ms control period.

**a. Functional -- sinusoid tracking**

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

Latency benchmarks (run before merging changes to actuation code):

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

Latency benchmark (all motors on the bus) -- like the Maxon benchmark (§1.2),
but measures per-motor latencies across every motor sharing the CAN channel
and logs per-measurement delay spikes to W&B:

- `command_delay` -- time for `apply()` to write all motors' command frames.
- `feedback_delay` -- per-motor command→reply round-trip (one W&B series per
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
driver script--instead, verify the whole tabletop water channel by running the individual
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
GOGGLES_SOCKET=/run/user/$UID/gg-dash.sock TMPDIR=$HOME/uvtmp \
    uv run --extra dev python -m flowgames.dashboard.app --port 4321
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
`FLOWGAMES_SIM=true` (see §0.1). The commands below assume real
hardware.

> [!NOTE]
> For a sequenced, step-by-step pass over the viewer demos, the
> dashboard, and the open-loop optimization on hardware -- with per-step
> expectations, budgets, and safety checks -- follow the
> [hardware testing protocol](hardware-testing.md). The commands below
> are the reference list; the protocol is the procedure.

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
  goggles/W&B logs.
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
  values -- run them as §0.1 steps 4-9 and compare the scores there
  before trusting a hardware sweep's plumbing.

### 3.3 Closed-loop drag control (run last--uses RL)

The drag-control entry points are not in the tree yet:
`src/experiments/drag_control/` currently holds the shared pieces
(`common/`, `config.yaml`, `network.py`) and no `setup_v0`/`setup_v1`
`run.py`. The intended interface and configuration are documented in
[`setup_v0/drag_control.md`](../experiments/setup_v0/drag_control.md)
and [`setup_v1/drag_control.md`](../experiments/setup_v1/drag_control.md);
re-add the run commands here when the entry points land.

Until then, two reminders for that session:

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
