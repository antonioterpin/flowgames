# 🔬 End-to-end testing protocol

One regression protocol for the three experiment entry points -- the viewer
demos, the dashboard, and the open-loop optimization of both setups -- with
**one command set for both backends**. Every command below is written for
hardware, the default backend; to run the same step in simulation, prepend
the flag:

```bash
FLOWGAMES_SIM=true <the same command>
```

Run the protocol in simulation first on every checkout (it is cheap and
touches nothing physical), then on hardware. A failure that reproduces with
`FLOWGAMES_SIM=true` is not a hardware finding. Closed-loop drag control is
out of scope: it has its own protocol issue.

> [!NOTE]
> **Sim-only levers.** A few overrides only exist, or only make sense, in
> simulation, and appear as callouts inside the steps: `topic_hz=100` /
> `--topic-hz 100` as a *stress* lever (on hardware the same knob is a
> *measurement* -- see step 5), `ground_truth_flow=true` /
> `--ground-truth-flow` (bypasses the flow estimator; the vision node
> rejects it on hardware), the acquisition-shape scaling keys (on hardware
> the shape comes from the camera's calibration crop), and the designed
> closed-form optima of the sim laws (see the
> [setup-v1 experiment doc](../experiments/setup_v1/open_loop_optimization.md)).

The protocol judges three axes, two of which change meaning between
backends:

- **Rates.** In sim, running everything at 100 Hz asks whether the software
  keeps up. On hardware the question is what the GSV3 amplifier, the Maxon
  and Apisqueen serial links, the shared CAN bus, and the camera actually
  sustain: each rate step records a ceiling, and only a *drop below the
  checked-in configured rate* is a failure.
- **Scores.** The sim laws give every sweep and game a closed-form answer
  to check the solver output against. Hardware replaces that with
  repeatability (a sweep's argmax survives a rerun) and with agreement in
  *shape* against the sim pass (same ordering, same monotonic trend where
  the presets match), never in absolute value.
- **Messages and logs.** Identical on both backends.

## Conventions

Run the steps sequentially; the browser viewer always uses port 9925 and
the dashboard 4321. Every command carries its own goggles socket
(`GOGGLES_SOCKET=/run/user/$UID/gg-<unique>.sock`) and
`FLOWGAMES_USE_WANDB=true` (it activates W&B where it is opt-in -- the
demos and the dashboard -- and is redundant but harmless for the open-loop
trials, whose environment attaches its run unconditionally). Route the
whole pass to one dedicated W&B project so it is a single run group to
inspect:

- hardware: `FLOWGAMES_WANDB_PROJECT=flowgames-hwtest`
- sim: `FLOWGAMES_WANDB_PROJECT=flowgames-simtest`

The command blocks below spell out the hardware form; the sim form swaps
the project name and prepends `FLOWGAMES_SIM=true`.

**Finding the W&B artifact.** For the dashboard session identified by
`training_run=<session>`, open its scope run named exactly
`run-flowgames.dashboard` -- not `run-flowgames.episode0.dashboard` and not
the camera run. After graceful Ctrl-C, its **Artifacts / Logged artifacts**
page contains `dashboard-<session>:v0` (type `dashboard-session`).
Viewer-demo runs are found with `experiment=viewer_demo_v0` (v0) or
`viewer_demo_v1` (v1) and their timestamp `training_run`; after a graceful
stop their run directory is uploaded the same way, as a `viewer-demo-<run>`
artifact, and the raw files also remain under `results/viewer_demo/<run>/`.

**Hardware machine prep.** Before the first hardware run, put the machine
in low-latency mode and confirm it took:

```bash
sudo scripts/experiment_startup.sh
uv run python -m tests.sim_diagnostics.wakeup_latency_probe --seconds 120
```

Sleep overshoots become inter-publish gaps in every step below, so measure
the machine before judging any rate (see [real-time tuning](realtime.md)).
Run `scripts/experiment_shutdown.sh` when the session ends. `nvidia-smi`
before any step with the camera, and pin `CUDA_VISIBLE_DEVICES` to a free
GPU.

**Budget honestly (hardware).** A hardware trial costs
`n_episodes × (episode_seconds + ~63 s reset)`: the 60 s settle plus the
stability window. At the shipped v1 shape (5 × 1800 steps at 30 Hz) that is
~10 min per trial, so `solver=grid` (12 points) is ~2 h and the 4×4
bimatrix ~2.7 h. The protocol therefore runs the hardware sweeps at a
**short shape** -- `n_episodes=2 max_steps_per_episode=900` (30 s episodes,
~3 min per trial) -- and treats the shipped shape as the production sweep
to run once the protocol passes. Every score comparison is between runs at
the *same* shape. In sim the resets cost nothing and the checked-in shapes
are already sim-sized.

## Preconditions

**Both backends:**

- §0 of the [manual](manual-testing.md) green: environment provisioned,
  `uv run pytest`, both pre-commit stages.

**Simulation:** nothing else. (The simulated camera needs a `sim_config`
under `camera_config` plus a flow-field source -- the demos and the
dashboard provide theirs; only custom runs must supply them.)

**Hardware:**

- The machine installed: `local.yaml` populated component by component --
  [local configuration](../hw_diagnostics/local-config.md) is the
  installation entry point.
- §1 of the [manual](manual-testing.md) clean, component by component,
  with no other actuator powered: torque sensor (§1.1), Maxon (§1.2),
  Apisqueen (§1.3), MyActuator CAN (§1.4), camera and laser (§1.5).
  Torque on the FT2232 `.0` data interface, with `dialout` access.
- **The resting filtered torque inside the band its setup gates on**:
  `(0.0, 0.095)` for open-loop v0, `(-0.15, 0.15)` for v1. Measure it with
  §1.1's resting scans and record the noise band -- steps 8 and 9 compare
  score differences against it. A resting value outside the band hangs the
  reset with no config key to change it (see Known limits).
- The selected team preset's CAN ids on the bus. Read the motor ids in
  `src/experiments/open_loop_optimization/setup_v1/configs/teams/` for
  that preset; these settings include the bench's wiring and direction.
  Confirm with §1.4a before committing to a multi-hour sweep. The viewer
  demo can drive a bus whose ids differ from the checked-in table
  (`--cylinder-ids`/`--propeller-ids`, step 4); the open-loop presets
  cannot.
- The sim pass green on the same checkout.

### What hardware runs that sim does not

The open-loop reset path is largely hardware-only code:

- `RESET_ENV_SLEEP_S = 60.0 if RUN_ON_HARDWARE else 0.0` (both setups'
  config builders) -- a 60 s flow-settle wait per episode reset that is
  exactly 0 in simulation. It dominates the wall cost of every hardware
  sweep.
- The reward is **reference-relative on hardware and absolute in sim**:
  `reference_key=TORQUE_REFERENCE_KEY if RUN_ON_HARDWARE else None`. On
  hardware every episode reset runs `collect_torque_reference`
  (`experiments.shared.data_collection`) and calibrates the torque
  baseline; in sim that stage is skipped because the matched-filter law
  would never settle during a reset.
- The stability bands that gate it are hardware-only constants: setup v0
  uses `window_size=30`, `stable_after=3.0 s`,
  `stability_range=(0.0, 0.095)` on hardware against `(-0.05, 0.05)` with
  `stable_after=1.0` in sim; setup v1 uses `(-0.15, 0.15)`.
- Port and bus discovery: serial ports detected by USB identity at launch,
  the dashboard's startup CAN scan deciding the motor set, the camera's
  calibration crop deciding the acquisition shape, and the laser the
  camera owns and drives.

So a green sim pass says the composition, the transport, the solver stack,
and the bookkeeping are right; steps 7-10 are the first exercise of the
reset that hardware runs and sim does not.

## Checks common to every step

- All nodes print `ready`; no `ERROR` / `subprocess_failed` lines.
- Ctrl-C stops every actuator, releases the serial and CAN ports, joins
  and reaps the processes. On hardware additionally: nothing left in `ps`,
  no port held in `lsof`, the laser off after any step that ran the
  camera.
- W&B (the backend's project): the run appears, `timing/*` medians sit at
  the configured rates, and on a graceful stop the run directory uploads
  as its artifact.
- Per-trial scores appear on stdout (`__FLOWGAMES_TEAM_SCORES__`), in
  `results/experiments/<job>/<timestamp>/trials.jsonl`, and as one W&B run
  per trial (solver + trial id tags).
- **Sim only:** each episode starts with `reset_simulation` and ~2 s of
  ≈0 torque (the matched-filter window filling) before the torque locks to
  the designed value.

## Step 1 -- pre-flight (hardware only)

Not a run: the machine prep from Conventions, then §1 of the manual
component by component, then the resting-torque band and the CAN scan from
Preconditions. Record the resting filtered torque, its rolling sigma, and
the detected ports and CAN ids in the session notes; steps 7-10 refer back
to all three. In sim there is nothing to pre-flight -- start at step 2.

## Step 2 -- viewer demo v0: live

```bash
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-demo0.sock CUDA_VISIBLE_DEVICES=0 \
    uv run python -m experiments.viewer_demo.setup_v0.run viewer=true
```

Judge at <http://localhost:9925>: the Maxon commanded and measured speed
overlap, the filtered torque visibly responds to the cylinder sinusoid (a
few percent of full scale is enough), the propellers hold their idle bias,
and the flow panel streams at the vision node's configured rate. Ctrl-C,
then the common teardown checks.

> [!NOTE]
> **In sim**, make this the pipeline stress: add `topic_hz=100
> ground_truth_flow=true`. `topic_hz=100` runs every publisher, the
> environment clock that gates the sine agents, and the viewer pull at
> 100 Hz; `ground_truth_flow=true` bypasses the flow estimator so the
> check is publication, transport, and viewer processing. All panels must
> stream with no stutter or growing lag and `timing/*` must sit at
> ≈100 Hz. Rerun with `ground_truth_flow=false` to measure estimator
> throughput at the same demand.

## Step 3 -- viewer demo v0: automated cadence and payload capture

```bash
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-demo0.sock CUDA_VISIBLE_DEVICES=0 \
    uv run python -m experiments.viewer_demo.setup_v0.run \
    timing_test=60 log_full_s=2
```

Judge: the report ends with `all series at their configured rates`
(exit 0) for `timing/vision/dt_pub_img_s`, `.../dt_pub_flow_s`,
`timing/torque/dt_pub_torque_s`, and `timing/maxon/dt_pub_feedback_s`;
`flow_compute_time_s` stays below the flow period; ~30 PIV pairs and flow
fields under `results/viewer_demo/<run>/` and in W&B. On hardware the
payloads are real: the images must show the laser sheet on the seeded
channel, not a dark or saturated frame, and the flow field must be
structured rather than noise. A rate mismatch names the component that
cannot hold its checked-in rate on this machine.

> [!NOTE]
> **In sim**, run it at the stress point -- `topic_hz=100
> ground_truth_flow=true timing_test=30 log_full_s=2` -- and expect
> medians ≈ 10 ms. To stress payload size as well as rate, scale the
> vision pipeline through its own config keys (one bounded run with
> acquisition, estimation, and both published payloads at 512×512):
>
> ```
> 'vision.camera_config.sim_config.image_shape=[512,512]' \
> vision.flow_input_height=512 vision.flow_input_width=512 \
> vision.flow_height=512 vision.flow_width=512 timing_test=30
> ```
>
> The captured payload shapes prove every stage ran at the override. The
> acquisition-shape key is sim-only; on hardware the shape comes from the
> calibration crop, and only the post-camera `vision.flow_*` keys apply.

## Step 4 -- viewer demo v1: the CAN motor set

```bash
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-demo1.sock CUDA_VISIBLE_DEVICES=0 \
    uv run python -m experiments.viewer_demo.setup_v1.run --viewer --cylinders <N>

FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-demo1.sock CUDA_VISIBLE_DEVICES=0 \
    uv run python -m experiments.viewer_demo.setup_v1.run --cylinders <N> \
    --timing-test 60 --log-full-s 2
```

`<N>` is the cylinder count actually on the bus. `--cylinders N` drives
the first N ids of the table in `setup_v1/configs/motors.yaml`; when the
scanned ids do not match that table, pass the ids themselves --
`--cylinder-ids 4,6 --propeller-ids 21,22`. The sinusoid frequencies are
assigned by position from the configured table, so an id override never
changes the commanded motion.

Judge: one panel per motor with the ids as scanned, commanded and measured
speed overlapping on each, the propellers present, and
`timing/myactuator/dt_pub_feedback_s` at its configured rate for all N + 2
motors on the single CAN node. All motors share one node, so the feedback
cadence is where bus load shows first; a per-motor tail that grows with N
is the finding to record, and it is the number step 5 puts a ceiling on.

> [!NOTE]
> **In sim**, stress the full layout: `--cylinders 6 --topic-hz 100
> --ground-truth-flow`, expecting all panels live at 100 Hz and feedback
> medians ≈ 10 ms.

## Step 5 -- rate ladder (hardware only)

```bash
# v0, one run per rate in {30, 50, 100}
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-rate0.sock CUDA_VISIBLE_DEVICES=0 \
    uv run python -m experiments.viewer_demo.setup_v0.run \
    topic_hz=50 timing_test=30

# v1, same ladder with the real motor count
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-rate1.sock CUDA_VISIBLE_DEVICES=0 \
    uv run python -m experiments.viewer_demo.setup_v1.run --cylinders <N> \
    --topic-hz 50 --timing-test 30
```

`topic_hz` moves every publisher, every command loop, and the environment
clock together -- one lever per run. Record, per node, the highest rate
whose medians still hold, and which node gives first. Expected asymmetry
to confirm rather than assume: the GSV3 datarate caps the torque publisher
(§1.1 picks it), the camera caps image and flow, and CAN arbitration caps
the v1 feedback. This ladder characterizes this machine and this wiring --
it produces numbers to record, and only a node that cannot hold its
*checked-in* rate at `topic_hz=null` is a failure. In sim the same
question ("does the software keep up?") is already answered by the 100 Hz
callouts of steps 2-4.

## Step 6 -- dashboard

```bash
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-dash.sock TMPDIR=$HOME/uvtmp \
    CUDA_VISIBLE_DEVICES=0 uv run --extra dev python -m flowgames.dashboard.app \
    --port 4321
```

The `--config` default is the committed
`tests/hw_diagnostics/configs/dashboard.yaml`. The dashboard is the
environment: it detects what is connected, instantiates the same
`FlowGamesEnvironment` the demos run, and drives the motors through
per-actuator agents whose sine parameters are set live by the page's
sliders.

Judge at <http://localhost:4321>: the startup detection decides the node
and motor set, so **everything connected is present and nothing that is
unplugged appears** -- the scan is the check, and a motor missing here is
a wiring fault caught before it fails a two-hour sweep. The sliders drive
the motors with the feedback traces following and clamping at each motor's
cap, the torque plot tracks the cylinder, the page holds its 10 Hz refresh
while the publishers run at their own rates, no steady-state backpressure
warnings appear, and Ctrl-C tears the environment down through the same
path as the demos.

Then the capture A/B: rerun with `--log-full-s 2` and inspect what each
session left on disk:

```bash
uv run python scripts/inspect_dashboard_session.py            # newest
uv run python scripts/inspect_dashboard_session.py --session results/dashboard/<session>
```

Judge the A/B on three fronts:

- **Capture cost.** The two runs' `timing/camera/dt_pub_img_s` and
  `dt_pub_flow_s` medians must agree -- the capture must not perturb the
  session. A capture costs one image encode and one array write per
  stream per period; at a period of seconds it sits in the noise.
- **Nothing dropped.** The inspect script's step report says `ok` for
  every scope: a step number missing from inside a scope's range is a
  sample that reached neither the session log nor W&B. Captured counts
  match the configured period, image and flow in step with each other.
- **Timings at the configured rates.** Torque nodes at 50 Hz, actuators
  at 30 Hz, camera image/flow at 5 Hz with `flow_compute_time_s` well
  below the period, and the env's arrival intervals matching the publish
  rates. A missing series means a component is not timed; a median above
  the configured period means that node cannot keep up.

The session uploads as a `dashboard-<session>` artifact under the run
named `run-flowgames.dashboard`.

> [!NOTE]
> **In sim**, everything is detected (nothing spuriously `missing`), the
> motor set shows all groups -- cylinders, propellers 19-20, the seeding
> device's motors (25, 26) -- and `--topic-hz 100` is the stress form:
> publishers at 100 Hz while the page refreshes at 10 Hz. A commanded
> value beyond a motor's cap clamps (the apisqueen propellers pin at
> 0.25).

## Step 7 -- open-loop v0: baseline sweep, and the hardware reset path

```bash
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-olo0.sock \
    uv run python -m experiments.open_loop_optimization.setup_v0.run \
    teams=motor_only solver=grid_debug viewer=true \
    n_episodes=2 max_steps_per_episode=900
```

Two trials (1 Hz and 3 Hz at full amplitude), ~7 min at the hardware short
shape (drop the shape overrides in sim: the checked-in 2 × 300 is
sim-sized and the run takes ~1 min).

**On hardware this is the first exercise of the hardware-only reset.**
Judge it explicitly, per episode: the motor is zeroed and the propellers
go to their 0.23 baseline, the 60 s settle elapses,
`collect_torque_reference` accumulates its 30-sample window and marks
ready within a few seconds of stability, and the collected
`torque_reference` lands inside `(0.0, 0.095)` and close to the resting
value recorded in step 1. A reset that never becomes ready is the band
failure from Preconditions, not a hang to wait out.

Bookkeeping (both backends): each trial in its own subprocess, one
`{trial_id, params, scores}` line per point in `trials.jsonl`, one W&B run
per trial, and the viewer page emptying at each trial boundary and
refilling when the next trial's viewer starts. Per-trial wall time should
be episode time plus reset plus startup; a systematic extra tens of
seconds is the startup-overhead regression returning (issue #144).

> [!NOTE]
> **In sim** the sweep has a designed answer: the factored law puts
> published torque at +1 for 1 Hz and -1 for 3 Hz, and `drag_reduction`
> is maximized, so **3 Hz must win with score ≈ +1** (warm-up dilutes
> toward ~+0.8) and 1 Hz ≈ -1. Viewer: the cylinder sine at the trial
> frequency, the torque flat at the designed value after the 2 s warm-up.

## Step 8 -- open-loop v0: the propellers move the score

```bash
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-olo0p.sock \
    uv run python -m experiments.open_loop_optimization.setup_v0.run \
    teams=motor_and_prop viewer=true n_episodes=2 max_steps_per_episode=900 \
    'solver.params={teams.motor.sine.amp:[1.0],teams.motor.sine.freq_hz:[1.0,2.0,3.0]}'
```

Three trials with both actuator groups live; then **the same command a
second time, unchanged**, and a third at a raised propeller level
(`teams.prop.sine.bias=0.4`, normalized against the shared config's
`max_actuation_speed: 1.0` -- pick a level the channel tolerates). On
hardware the judgments are:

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
  monotonic drift through the sweep means the channel has not settled in
  60 s and the settle constant needs revisiting.

> [!NOTE]
> **In sim** the coupling has a designed argmax: with
> `teams.prop.sine.bias=0.73` and
> `teams.motor.sine.freq_hz:[2.0,3.0,4.0]`, the props raised from their
> 0.23 neutral shift the resonance band by +1 Hz, so **4 Hz must win**
> (score ≈ +1); 2 Hz ≈ -1, 3 Hz ≈ 0. With the default bias the winner
> would be 3 Hz -- the argmax moving is the coupling evidence. No rerun
> or noise-band arithmetic applies.

## Step 9 -- open-loop v1: single team

```bash
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-olo1.sock \
    uv run python -m experiments.open_loop_optimization.setup_v1.run \
    teams=cyl1_solo solver=grid_debug viewer=true \
    n_episodes=2 max_steps_per_episode=900

FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-olo1g.sock \
    uv run python -m experiments.open_loop_optimization.setup_v1.run \
    teams=cyl1_solo solver=grid viewer=true \
    n_episodes=2 max_steps_per_episode=900
```

Use the debug pair as the v1 wiring check: the configured cylinder moves
through the shared MyActuator node while the propellers hold their preset
levels. Then run `solver=grid` -- 4 frequencies × 3 max_rpm = 12 trials, ~40 min at the
hardware short shape and ~2 h at the shipped 5 × 1800. Judge the
v1-specific plumbing: the commanded cylinder moves and the propeller
channels hold their preset speed for the whole sweep, `trials.jsonl` has
all 12 lines, and the score surface over (frequency, rpm) is smooth enough
to have a defensible argmax rather than noise. Record whether the argmax
matches the sim pass in *ordering*; a mismatch is a physical result, not a
bug.

> [!NOTE]
> **In sim**, the debug pair at `n_episodes=2 max_steps_per_episode=600`
> reproduces the v0 optimum -- **3 Hz wins ≈ +1**, 1 Hz ≈ -1 -- since
> ticks are real time (a simulated second costs a wall second). Then the
> sim-only environment-clock stress: rerun the debug pair with
> `max_steps_per_episode=2000 clock.tick_hz=100
> '+simulation.sim_params.update_hz=100'` -- both team agents step and
> push at 100 Hz, the channel recomputes at 100 Hz, and **the scores must
> match the 30 Hz run** (the optimum is rate-invariant). Judge the stress
> in `timing/*`: agent step interval ≈ 10 ms without drift, episodes
> ending by step budget, no backpressure warnings.

## Step 10 -- open-loop v1: adversarial presets

```bash
# cylinders vs propellers
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-olo1p.sock \
    uv run python -m experiments.open_loop_optimization.setup_v1.run \
    teams=cyl3_vs_prop3 solver=grid viewer=true \
    n_episodes=2 max_steps_per_episode=900

# intra-cylinder bimatrix (needs ids 1-6 on the bus)
FLOWGAMES_USE_WANDB=true FLOWGAMES_WANDB_PROJECT=flowgames-hwtest \
    GOGGLES_SOCKET=/run/user/$UID/gg-olo1n.sock \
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
command log, the propellers holding their preset level throughout, and the
payoff matrix not flat -- a 4×4 that collapses to the noise band
everywhere means the two teams cancel and this hardware does not resolve
the interaction at this episode length, which is itself the result to
record. Budget ~50 min at the short shape, ~2.7 h shipped.

> [!NOTE]
> **In sim**, two designed variants replace the matrix judgment:
>
> - *Band shift*: `teams=cyl3_vs_prop3 teams.props.sine.bias=0.5` with
>   `teams.cyl.sine.freq_hz:[1.0,2.0,3.0]` (and `max_rpm:[150.0]`,
>   `n_episodes=2 max_steps_per_episode=600`) -- props at half speed move
>   the reducer's trough down 0.95 Hz, so **2 Hz must win ≈ +1.6** (three
>   cylinders' geometric sum 1.75 minus the 0.125 inflow drag); 1 Hz
>   ≈ -0.26, 3 Hz ≈ 0.
> - *Bilevel game* (sim only -- ~12 h on hardware): `teams=cyl3_vs_cyl3
>   solver=nested_optuna solver.n_outer_trials=6
>   solver.outer_n_startup_trials=3 solver.n_inner_trials=20
>   solver.inner_n_startup_trials=5 n_episodes=1
>   max_steps_per_episode=600` -- 120 trials, ~40-70 min. The equilibrium
>   is closed-form: reducers at (150 RPM, ~3 Hz), increasers at (150 RPM,
>   ~1 Hz), value ±1.53; **reducer score ≈ +1.2 to +1.6 with the
>   increaser the mirror negative**. A clearly nonzero saddle shows the
>   wake shielding working end-to-end through the solver stack (with no
>   shielding the symmetric teams would cancel to ≈0). Optuna at this
>   budget is a rough search: expect within ~0.2-0.3 of closed form.

## Step 11 -- interrupt and crash safety

On hardware this is a safety property, not a nicety. During a sweep from
step 9: Ctrl-C the sweep mid-trial; separately, `kill -TERM` a single
trial subprocess and let the solver continue; separately, `kill -9` one.
After each, judge that every motor is stopped (not coasting at its last
command), the serial and CAN ports are released, no orphan processes
remain, the laser is off, and `trials.jsonl` plus the W&B runs reflect
exactly the trials that completed. A trial that dies leaving motors
spinning is a stop-everything finding. In sim the same teardown checks
apply with nothing at stake -- run them there first.

## Step 12 -- cross-check the two passes

With both passes on the same checkout, compare the *shape*: same per-trial
bookkeeping, same ordering across frequencies where the presets match,
same solver behavior. The sim pass validates the plumbing and the solver
stack against designed optima; the hardware pass decides what the tabletop
water channel actually does, and the two only have to agree on the parts
that are software.

## Coverage

| Axis | Covered | Still uncovered |
|---|---|---|
| Entry points | `viewer_demo` v0/v1, `flowgames.dashboard.app`, `open_loop_optimization` v0/v1 | `replay` (§3.1 of the manual), `drag_control` (its own protocol) |
| Hardware reset path | 60 s settle, `collect_torque_reference`, both stability bands, reference stability across a sweep (steps 7, 8) | the bands as config keys -- they are constants today (see Known limits) |
| Devices | GSV3 torque, Maxon, Apisqueen, MyActuator CAN (N + 2 motors), camera + laser | multi-torque-sensor layouts (§1.1's two-sensor case) |
| Rates | 100 Hz software stress in sim (steps 2-4, 9); checked-in rates verified per node; hardware ladder to 100 Hz recorded per node (step 5) | a documented per-machine ceiling -- this protocol produces the first one |
| Solvers | `grid_debug`, `grid`, explicit `solver.params` overrides, `objective_team`, `nested_optuna` (sim) | `optuna`, `grid_x_optuna`; `nested_optuna` on hardware (cost-prohibitive) |
| Team presets | v0 `motor_only`, `motor_and_prop`; v1 `cyl1_solo`, `cyl3_vs_prop3`, `cyl3_vs_cyl3` | v0 `prop_only`, v1 `cyl6_vs_prop3` |
| Motor layouts | the checked-in id tables, and `--cylinder-ids`/`--propeller-ids` for a bus that differs (step 4) | id overrides for the open-loop team presets |
| Logging | goggles → W&B per node, `trials.jsonl`, run-directory artifacts, dashboard session capture A/B | -- |
| Safety | Ctrl-C, SIGTERM and SIGKILL of a trial, port and laser release (step 11) | power-loss and E-stop paths (§1.4's CAN emergency stop is not exercised inside an experiment) |

## Known limits

- **The reset constants are hard-coded.** `RESET_ENV_SLEEP_S = 60.0`,
  `window_size=30`, `stable_after=3.0`, and the stability ranges live in
  the setups' config builders with no Hydra key. A sensor whose resting
  reading sits outside its setup's band hangs the reset, and the only way
  out is a source edit. Promote them to config keys the moment the
  pre-flight finds this.
- **The two setups gate on different bands** for the same physical
  sensor: v0's hardware range is positive-only `(0.0, 0.095)` while v1's
  is symmetric `(-0.15, 0.15)`. The same resting state can pass one and
  hang the other; decide whether the asymmetry is intentional before this
  protocol becomes routine.
- **Hardware wall cost is dominated by the settle** -- the short shape is
  the protocol, the shipped shape is the production sweep, and
  `nested_optuna` stays sim-only.
- **No absolute pass bar on any hardware score.** Repeatability,
  separation against the recorded noise band, and ordering are the only
  score-shaped judgments; every number in the sim callouts is a sim
  number.
- **v0's agents default to a 30 Hz command cap** (`_AGENT_COMMAND_HZ`);
  `topic_hz` changes component and clock rates on both setups, while
  leaving explicit agent command caps unchanged.

## Status and what to record

The sim pass is established practice; the hardware pass is newly drafted
(issue #216) and its expectations derive from the hardware branches in the
config builders rather than from a completed run. Record in the issue as
the first hardware pass progresses: the per-node rate ceilings from
step 5, the resting torque band and typical `torque_reference` values, and
any reset-band hang (the trigger to promote the reset constants to config
keys). Two questions stay open: whether the rate ladder is routine or a
per-machine one-time characterization, and whether the short episode shape
should become a checked-in preset.
