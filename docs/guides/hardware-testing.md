# 🔬 Hardware testing protocol

End-to-end testing protocol for the **hardware** stack: viewer demos,
dashboard, and open-loop optimization (setup v0 and setup v1). It is the
direct hardware counterpart of the
[simulation regression protocol](manual-testing.md) (§0.1 of the manual,
issue #172), which validated the same three entry points in simulation, and
it is deliberately scoped the same way: open loop only. Closed-loop drag
control is out of scope here -- issue #215 is its sim protocol, and its
hardware pass is its own issue once that one holds. Each step below is a
single command plus the behavior to judge.

The sim protocol judged "working" on three axes: frequencies (including
100 Hz stress), messages and logs, and scores against the sim laws'
closed-form optima (see the
[setup-v1 experiment doc](../experiments/setup_v1/open_loop_optimization.md)).
Two of the three change meaning on hardware:

- **Rates are a measurement, not a stress lever.** In sim, `topic_hz=100`
  asks whether the software keeps up. On hardware the question is what the
  GSV3 amplifier, the Maxon and Apisqueen serial links, the shared CAN bus,
  and the camera actually sustain. Each rate step records a ceiling; only a
  *drop below the checked-in configured rate* is a failure.
- **There is no designed optimum.** The sim laws gave every sweep a
  closed-form answer. Hardware replaces that with repeatability (a sweep's
  argmax survives a rerun) and with agreement in *shape* against the sim
  protocol (same ordering, same monotonic trend where the presets match),
  never in absolute value.

The third axis, messages and logs, carries over unchanged.

## What this covers that the sim protocol could not

The open-loop reset path is largely hardware-only code, and the sim
protocol never exercises it:

- `RESET_ENV_SLEEP_S = 60.0 if RUN_ON_HARDWARE else 0.0` (both setups'
  config builders) -- a 60 s flow-settle wait per episode reset that is
  exactly 0 in simulation. It dominates the wall cost of every sweep below.
- The reward is **reference-relative on hardware and absolute in sim**:
  `reference_key=TORQUE_REFERENCE_KEY if RUN_ON_HARDWARE else None`. On
  hardware every episode reset runs `collect_torque_reference`
  (`experiments.shared.data_collection`) and calibrates the torque
  baseline; in sim that stage is skipped entirely because the
  matched-filter law would never settle during a reset.
- The stability bands that gate it are hardware-only constants: setup v0
  uses `window_size=30`, `stable_after=3.0 s`,
  `stability_range=(0.0, 0.095)` on hardware against `(-0.05, 0.05)` with
  `stable_after=1.0` in sim; setup v1 uses `(-0.15, 0.15)`.
- Port and bus discovery: serial ports detected by USB identity at launch,
  the dashboard's startup CAN scan deciding the motor set, the camera's
  calibration crop deciding the acquisition shape, and the laser the
  camera owns and drives.

So a green sim protocol says the composition, the transport, the solver
stack, and the bookkeeping are right. It says nothing about the reset that
hardware runs and sim does not.

## Conventions

Hardware is the default backend: every command below is a sim-protocol
command with `FLOWGAMES_SIM` removed. Run the steps sequentially; the
browser viewer always uses port 9925 and the dashboard 4321. Every command
carries its own goggles socket and logs to a dedicated `flowgames-hwtest`
W&B project, so the protocol is one run group to inspect, and carries
`FLOWGAMES_USE_WANDB=true` (it activates W&B where it is opt-in -- the
demos and the dashboard; it is redundant but harmless for the open-loop
trials, whose environment attaches its run unconditionally).

Before the first run, put the machine in low-latency mode and confirm it
took:

```bash
sudo scripts/experiment_startup.sh
uv run python -m tests.sim_diagnostics.wakeup_latency_probe --seconds 120
```

Sleep overshoots on this machine become inter-publish gaps in every step
below, so measure the machine before judging any rate (see
[real-time tuning](realtime.md)). Run `scripts/experiment_shutdown.sh` when
the session ends. `nvidia-smi` before any step with the camera, and pin
`CUDA_VISIBLE_DEVICES` to a free GPU.

**Budget honestly.** A hardware trial costs
`n_episodes × (episode_seconds + ~63 s reset)`: the 60 s settle plus the
stability window. At the shipped v1 shape (5 × 1800 steps at 30 Hz =
5 × 60 s) that is ~10 min per trial, so `solver=grid` (12 points) is ~2 h
and the 4×4 bimatrix is ~2.7 h. The protocol therefore runs the sweeps at
a **short shape** -- `n_episodes=2 max_steps_per_episode=900` (30 s
episodes, ~3 min per trial) -- and treats the shipped shape as the
production sweep to run once the protocol passes. Every score comparison
below is between runs at the *same* shape.

## Preconditions

- §1 of the [manual testing procedure](manual-testing.md) clean, component
  by component, with no other actuator powered: torque sensor (§1.1),
  Maxon (§1.2), Apisqueen (§1.3), MyActuator CAN (§1.4), camera and laser
  (§1.5).
- `local.yaml` at the repository root populated for this machine (see
  [local configuration](../hw_diagnostics/local-config.md)). Serial ports
  renumber across replugs, so note each `Detected ... on port: /dev/ttyUSBN`
  line at startup and keep the serial-number → port mapping from §1.1a.
- Torque on the FT2232 `.0` data interface, with `dialout` access
  (`sg dialout -c '…'` if the user is not yet in the group).
- **The resting filtered torque must sit inside the band its setup gates
  on**: `(0.0, 0.095)` for open-loop v0, `(-0.15, 0.15)` for v1. Measure
  it with §1.1e/§1.1f (absolute-threshold and rolling-sigma scans at rest)
  and record the noise band -- steps 8 and 9 compare score differences
  against it. A resting value outside the band hangs the reset with no
  config key to change it (see Known limits).
- The team preset's CAN ids are all on the bus: `cyl1_solo` needs 1, 19,
  20; `cyl3_vs_prop3` needs 1-3 + 19, 20; `cyl3_vs_cyl3` needs 1-6 + 19,
  20. Confirm with §1.4a before committing to a multi-hour sweep. For the
  viewer demo, a bus whose ids differ from the checked-in table can be
  driven with `--cylinder-ids`/`--propeller-ids` (step 4); the open-loop
  team presets have no such override, so their ids must match.
- The sim protocol (§0.1) green on this checkout. Every entry point below
  has a sim twin; a failure that reproduces with `FLOWGAMES_SIM=true` is
  not a hardware finding.

**Checks common to every step**

- All nodes print `ready`; no `ERROR` / `subprocess_failed` lines.
- Ctrl-C stops every motor, releases the serial and CAN ports, joins and
  reaps the processes. Nothing left in `ps`, no port held in `lsof`, and
  the laser off (§1.5c) after any step that ran the camera.
- W&B (`flowgames-hwtest`): the run appears, `timing/*` medians sit at the
  configured rates, and on a graceful stop the run directory uploads as
  its artifact (`viewer-demo-<run>`, `dashboard-<session>`).
- The sim-only checks do **not** apply: no `reset_simulation`, no
  matched-filter warm-up, no designed torque value, and no score dilution
  arithmetic.

## Step 1 -- pre-flight: the machine and the components

Not a run: the Conventions block's low-latency setup and latency probe,
then §1 component by component, then the resting-torque band and the CAN
scan from Preconditions. Record the resting filtered torque, its rolling
sigma, and the detected ports and CAN ids in the session notes; steps 7-10
refer back to all three.

## Step 2 -- viewer demo v0: live on hardware

```bash
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-hw-demo0.sock CUDA_VISIBLE_DEVICES=0 \
    uv run python -m experiments.viewer_demo.setup_v0.run viewer=true
```

The same command the sim protocol's step 1 ran, minus `FLOWGAMES_SIM`,
driving the real Maxon cylinder, Apisqueen propellers, GSV3 torque, and
camera. Judge at <http://localhost:9925>: the Maxon commanded and measured
speed overlap, the filtered torque visibly responds to the cylinder
sinusoid (a few percent of full scale is enough -- this is §2's existing
check, now with the demo's own panels), the propellers hold their idle
bias, and the flow panel streams at the vision node's configured rate.
Ctrl-C, then the teardown checks above.

## Step 3 -- viewer demo v0: automated cadence and payload capture

```bash
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-hw-demo0.sock CUDA_VISIBLE_DEVICES=0 \
    uv run python -m experiments.viewer_demo.setup_v0.run \
    timing_test=60 log_full_s=2
```

Judge: the report ends with `all series at their configured rates`
(exit 0) for `timing/vision/dt_pub_img_s`, `.../dt_pub_flow_s`,
`timing/torque/dt_pub_torque_s`, and `timing/maxon/dt_pub_feedback_s`;
`flow_compute_time_s` stays below the flow period; ~30 PIV pairs and flow
fields under `results/viewer_demo/<run>/` and in W&B. This is the first
step whose payloads are real: the images must show the laser sheet on the
seeded channel, not a dark or saturated frame, and the flow field must be
structured rather than noise. A rate mismatch here names the component
that cannot hold its checked-in rate on this machine.

## Step 4 -- viewer demo v1: the CAN motor set

```bash
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-hw-demo1.sock CUDA_VISIBLE_DEVICES=0 \
    uv run python -m experiments.viewer_demo.setup_v1.run --viewer --cylinders <N>

FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-hw-demo1.sock CUDA_VISIBLE_DEVICES=0 \
    uv run python -m experiments.viewer_demo.setup_v1.run --cylinders <N> \
    --timing-test 60 --log-full-s 2
```

`<N>` is the cylinder count actually on the bus. `--cylinders N` drives
the first N ids of the table in `setup_v1/configs/motors.yaml`; when the
scanned ids do not match that table (motors flashed with other addresses,
a partial bench setup), pass the ids themselves instead:

```bash
# e.g. cylinders on CAN ids 4 and 6, propellers on 21 and 22
... uv run python -m experiments.viewer_demo.setup_v1.run \
    --cylinder-ids 4,6 --propeller-ids 21,22 --timing-test 60
```

The sinusoid frequencies are assigned to the given cylinders by position
from the configured table, so an id override never changes the commanded
motion. Judge: one panel per motor with the ids as scanned, commanded and
measured speed overlapping on each, the propellers present, and
`timing/myactuator/dt_pub_feedback_s` at its configured rate for all
N + 2 motors on the single CAN node. All motors share one node, so the
feedback cadence is where bus load shows first; a per-motor tail that
grows with N is the finding to record here, and it is the number step 5
puts a ceiling on.

## Step 5 -- rate ladder: what this hardware sustains

```bash
# v0, one run per rate in {30, 50, 100}
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-hw-rate0.sock CUDA_VISIBLE_DEVICES=0 \
    uv run python -m experiments.viewer_demo.setup_v0.run \
    topic_hz=50 timing_test=30

# v1, same ladder with the real motor count
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-hw-rate1.sock CUDA_VISIBLE_DEVICES=0 \
    uv run python -m experiments.viewer_demo.setup_v1.run --cylinders <N> \
    --topic-hz 50 --timing-test 30
```

`topic_hz` moves every publisher, every command loop, and the environment
clock together, so this is one lever per run. Record, per node, the
highest rate whose medians still hold, and which node gives first.
Expected asymmetry to confirm rather than assume: the GSV3 datarate caps
the torque publisher (§1.1a picks it), the camera caps image and flow,
and CAN arbitration caps the v1 feedback. This ladder is a
characterization of this machine and this wiring -- it produces numbers
to record, and only a node that cannot hold its *checked-in* rate at
`topic_hz=null` is a failure.

`ground_truth_flow` is simulation-only (the vision node rejects it on
hardware) and the acquisition shape comes from the camera's calibration
crop, so the sim protocol's two payload-scaling levers do not exist here.
The post-camera shape keys (`vision.flow_input_*`, `vision.flow_*`) still
apply if the estimator turns out to be the ceiling.

## Step 6 -- dashboard on hardware

```bash
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-hw-dash.sock TMPDIR=$HOME/uvtmp \
    CUDA_VISIBLE_DEVICES=0 uv run --extra dev python -m flowgames.dashboard.app \
    --port 4321
```

The `--config` default is the committed
`tests/hw_diagnostics/configs/dashboard.yaml`. Judge at
<http://localhost:4321>: the startup detection decides the node and motor
set, so **everything connected is present and nothing that is unplugged
appears** -- the scan is the check, and a motor missing here is a wiring
fault caught before it fails a two-hour sweep. Then the sliders drive the
real motors with the feedback traces following and clamping at each
motor's cap, the torque plot tracks the cylinder, the page holds its
10 Hz refresh while the publishers run at their own rates, no
steady-state backpressure warnings appear, and Ctrl-C tears the
environment down through the same path as steps 2-5.

Then the capture A/B, exactly as the sim protocol's step 3 ran it --
rerun with `--log-full-s 2` and inspect what each session left on disk:

```bash
uv run python scripts/inspect_dashboard_session.py            # newest
uv run python scripts/inspect_dashboard_session.py --session results/dashboard/<session>
```

Judge: `ok` for every scope in the step report (a step missing inside a
scope's range is a sample that reached neither the session log nor W&B),
image and flow counts in step with each other and with the configured
period, the two runs' `timing/camera/dt_pub_*` medians agreeing (the
capture must not perturb the session), and the session uploaded as a
`dashboard-<session>` artifact under the run named
`run-flowgames.dashboard`.

## Step 7 -- open-loop v0: plumbing, and the hardware reset path

```bash
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-hw-olo0.sock \
    uv run python -m experiments.open_loop_optimization.setup_v0.run \
    teams=motor_only solver=grid_debug viewer=true \
    n_episodes=2 max_steps_per_episode=900
```

Two trials (1 Hz and 3 Hz at full amplitude), ~7 min at the short shape.
The checked-in v0 default (2 × 300) is sim-sized; the shipped hardware
shape is 5 × 1800.

This is the first step that runs the hardware-only reset. Judge it
explicitly, per episode: the motor is zeroed and the propellers go to
their 0.23 baseline, the 60 s settle elapses, `collect_torque_reference`
accumulates its 30-sample window and marks ready within a few seconds of
stability, and the collected `torque_reference` lands inside
`(0.0, 0.095)` and close to the resting value recorded in step 1. A reset
that never becomes ready is the band failure from Preconditions, not a
hang to wait out.

Then the bookkeeping the sim protocol established: each trial in its own
subprocess, `__FLOWGAMES_TEAM_SCORES__` on stdout, one
`{trial_id, params, scores}` line per point in `trials.jsonl` under the
Hydra run dir, one W&B run per trial tagged with the solver and trial id,
and the viewer page emptying at each trial boundary and refilling when
the next trial's viewer starts. Per-trial wall time should be episode
time plus reset plus startup; a systematic extra tens of seconds is the
startup-overhead regression returning (issue #144).

## Step 8 -- open-loop v0: the propellers, and whether the effect is real

```bash
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-hw-olo0p.sock \
    uv run python -m experiments.open_loop_optimization.setup_v0.run \
    teams=motor_and_prop viewer=true n_episodes=2 max_steps_per_episode=900 \
    'solver.params={teams.motor.sine.amp:[1.0],teams.motor.sine.freq_hz:[1.0,2.0,3.0]}'
```

Three trials with both actuator groups live, then **the same command a
second time, unchanged**, and a third at a raised propeller level
(`teams.prop.sine.bias=0.4` -- normalized against the shared config's
`max_actuation_speed: 1.0`; pick a level the channel tolerates).

In sim this was the coupling check with a designed argmax (sim protocol
step 5). On hardware the judgments are:

- the per-frequency scores separate by more than the resting noise band
  recorded in step 1 -- if they do not, the sweep is measuring the
  sensor, and nothing downstream of it means anything;
- the argmax is **the same across the two identical runs**, and per-trial
  scores agree within that band. This is the hardware replacement for the
  closed-form check;
- the raised propeller level changes the per-frequency scores. Whether it
  moves the argmax the way the sim law predicts is a physical result to
  record, not a pass bar;
- each trial's collected reference is logged and stable across trials; a
  reference that drifts monotonically through the sweep means the channel
  has not settled in 60 s and the settle constant needs revisiting.

## Step 9 -- open-loop v1: single team, debug then dense

```bash
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-hw-olo1.sock \
    uv run python -m experiments.open_loop_optimization.setup_v1.run \
    teams=cyl1_solo solver=grid_debug viewer=true \
    n_episodes=2 max_steps_per_episode=900

FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-hw-olo1g.sock \
    uv run python -m experiments.open_loop_optimization.setup_v1.run \
    teams=cyl1_solo solver=grid viewer=true \
    n_episodes=2 max_steps_per_episode=900
```

The debug pair as the v1 wiring check (cylinder 1 commanded through the
shared MyActuator node while the propellers hold their preset level),
then `solver=grid` -- 4 frequencies × 3 max_rpm = 12 trials, ~40 min at
the short shape and ~2 h at the shipped 5 × 1800. Judge the v1-specific
plumbing: the commanded cylinder moves and the propeller channels hold
their preset speed for the whole sweep, `trials.jsonl` has all 12 lines,
and the score surface over (frequency, rpm) is smooth enough to have a
defensible argmax rather than noise. Record whether the argmax matches
the sim protocol's step 6 optimum in *ordering*; a mismatch is a physical
result, not a bug.

## Step 10 -- open-loop v1: adversarial presets

```bash
# cylinders vs propellers
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-hw-olo1p.sock \
    uv run python -m experiments.open_loop_optimization.setup_v1.run \
    teams=cyl3_vs_prop3 solver=grid viewer=true \
    n_episodes=2 max_steps_per_episode=900

# intra-cylinder bimatrix (needs ids 1-6 on the bus)
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-hw-olo1n.sock \
    uv run python -m experiments.open_loop_optimization.setup_v1.run \
    teams=cyl3_vs_cyl3 solver=grid solver.objective_team=team_reducer \
    '~solver.params' \
    '+solver.params={teams.reducer.sine.freq_hz:[0,1,3,5],teams.increaser.sine.freq_hz:[0,1,3,5]}' \
    n_episodes=2 max_steps_per_episode=900
```

`solver=grid` carries a `cyl`-keyed `solver.params`, so any non-`cyl`
preset needs the delete-then-add form and an explicit `objective_team`
(already noted in §3.2 of the manual). Judge: both teams' scores present
per trial with mirror signs, all three (or six) cylinders active in the
command log, the propellers holding their preset level throughout, and
the payoff matrix not flat -- a 4×4 that collapses to the noise band
everywhere means the two teams cancel and this hardware does not resolve
the interaction at this episode length, which is itself the result to
record. Budget ~50 min at the short shape, ~2.7 h shipped.

## Step 11 -- interrupt and crash safety

On hardware this is a safety property, not a nicety, so it gets its own
step. During a sweep from step 9: Ctrl-C the sweep mid-trial; separately,
`kill -TERM` a single trial subprocess and let the solver continue;
separately, `kill -9` one. After each, judge that every motor is stopped
(not coasting at its last command), the serial and CAN ports are
released, no orphan processes remain, the laser is off, and
`trials.jsonl` plus the W&B runs reflect exactly the trials that
completed. A trial that dies leaving motors spinning is a stop-everything
finding.

## Cross-check against the sim protocol

Close the protocol by re-running the matching sim steps (§0.1 of the
manual) on the same checkout and comparing the *shape*: same per-trial
bookkeeping, same ordering across frequencies where the presets match,
same solver behavior. The sim protocol validates the plumbing and the
solver stack against designed optima; this one decides what the tabletop
water channel actually does, and the two only have to agree on the parts
that are software.

## Coverage this protocol claims

| Axis | Covered | Still uncovered |
|---|---|---|
| Entry points | `viewer_demo` v0/v1, `flowgames.dashboard.app`, `open_loop_optimization` v0/v1 | `replay` (§3.1 of the manual, already documented), `drag_control` (its own issue, after #215) |
| Hardware reset path | 60 s settle, `collect_torque_reference`, both stability bands, reference stability across a sweep (steps 7, 8) | the bands as config keys -- they are constants today (see Known limits) |
| Devices | GSV3 torque, Maxon, Apisqueen, MyActuator CAN (N + 2 motors), camera + laser | multi-torque-sensor layouts (§1.1's two-sensor case) |
| Rates | checked-in rates verified per node (steps 3, 4); ladder to 100 Hz recorded per node (step 5) | a documented per-machine ceiling -- this protocol produces the first one |
| Solvers | `grid_debug`, `grid`, explicit `solver.params` overrides, `objective_team` (steps 7-10) | `optuna`, `nested_optuna`, `grid_x_optuna` -- cost-prohibitive at 60 s settle (see Known limits) |
| Team presets | v0 `motor_only`, `motor_and_prop`; v1 `cyl1_solo`, `cyl3_vs_prop3`, `cyl3_vs_cyl3` | v0 `prop_only`, v1 `cyl6_vs_prop3` |
| Motor layouts | the checked-in id tables, and `--cylinder-ids`/`--propeller-ids` for a bus that differs (step 4) | id overrides for the open-loop team presets |
| Logging | goggles → W&B per node, `trials.jsonl`, run-directory artifacts, dashboard session capture A/B | -- |
| Viewer | on for every run command; live judgment of command/feedback overlap and torque response | flow and image panels judged numerically only, as in sim |
| Safety | Ctrl-C, SIGTERM and SIGKILL of a trial, port and laser release (step 11) | power-loss and E-stop paths (§1.4c has the CAN emergency stop; not exercised inside an experiment) |

## Known limits

- **The reset constants are hard-coded.** `RESET_ENV_SLEEP_S = 60.0`,
  `window_size=30`, `stable_after=3.0`, and the stability ranges live in
  the setups' config builders with no Hydra key. A sensor whose resting
  reading sits outside its setup's band hangs the reset, and the only way
  out is a source edit. Promote them to config keys the moment the
  pre-flight finds this, exactly as issue #215 argues for drag_control's
  `stability_range`.
- **The two setups gate on different bands** for the same physical
  sensor: v0's hardware range is positive-only `(0.0, 0.095)` while v1's
  is symmetric `(-0.15, 0.15)`. The same resting state can pass one and
  hang the other. Worth deciding whether the asymmetry is intentional
  before this protocol becomes routine.
- **Wall cost is dominated by the settle.** Everything is real time and
  every episode reset costs a minute. The short shape is the protocol;
  the shipped shape is the production sweep. `nested_optuna` (120 trials
  in the sim protocol's step 9) would be roughly 12 h on hardware -- out
  of scope here, and a separate decision.
- **No absolute pass bar on any score.** Repeatability, separation
  against the recorded noise band, and ordering are the only score-shaped
  judgments. Anything stated as a number in the sim protocol is a sim
  number.
- **Sim-only levers are absent**: `ground_truth_flow` is rejected by the
  vision node on hardware, and the acquisition shape is a calibration
  result rather than a knob.

## Status and what to record

This protocol is newly drafted (issue #216): the commands are the sim
protocol's entry points with the backend switched, and the expectations
derive from the hardware branches in the config builders rather than from
a completed hardware pass. Two questions stay open until the first full
run:

- Does the rate ladder (step 5) belong in the routine protocol, or is it
  a one-time characterization whose result is recorded per machine and
  re-run only when the wiring changes?
- Should the short episode shape become a checked-in preset, so each step
  is one command with no inline overrides?

Once the steps hold up, fold them into the
[manual testing procedure](manual-testing.md) as the hardware counterpart
of §0.1 -- §2 and §3.2 currently list hardware commands without per-step
expectations -- and record this machine's measured rate ceilings, resting
torque band, and typical reference values alongside them.
