# Experiment: open loop optimization (setup v1)

Open-loop optimization searches the parameters of prescribed controls.
Each trial runs those controls and measures its outcome; the solver uses
completed trials to choose the next parameters. The hardware determines
the controls and measurements, while the task determines the reward or
objective.

This guide covers cylinder and morphing-foil experiments on the CAN setup.
For the single-cylinder Maxon/Apisqueen serial setup, see
[setup v0](../setup_v0/open_loop_optimization.md).

## Choose the hardware and task

| Hardware | Prescribed controls | Tasks and scores | Configuration |
|---|---|---|---|
| One MyActuator cylinder with fixed propellers | Cylinder sinusoid | Minimize or maximize drag measured through the torque sensor | `teams=cyl1_solo`, `teams.cyl.reward=drag_reduction` or `drag_increase`, and `solver=...` |
| Multiple MyActuator cylinders and propellers | Per-motor sinusoids, grouped into teams | Drag minimization, drag maximization, or opposing teams | A multi-team `teams` preset, each team's `reward`, and `solver=...` |
| KSTX06plus morphing foil with a load cell | Hold a foil shape during each episode | Explore lift and drag, maximize L/D, or maximize L/D fluctuations | `agent=beacon`, `agent.objective`, and the foil reward `mode` |

The cylinder launcher is `experiments.open_loop_optimization.setup_v1.run`.
It selects the search through `solver` and each team's reward through
`teams.<name>.reward`. The [cylinder examples](#cylinder-runs) cover a single
cylinder and several adversarial layouts.

The foil launcher is `experiments.foil_control.setup_v1.run`. Its BEACON
agent selects the next shape between episodes; `mode` selects the foil's
reward, and `agent.objective` selects how completed episodes are scored for
the search. See [the foil examples](#beacon-on-the-morphing-foil).
The foil's `lift_to_drag` and `lift_to_drag_std` modes apply to its load-cell
measurements. Cylinder drag tasks use their own torque-based rewards.

## Cylinder hardware

| Component        | Model / Type                     | Qty |
| ---------------- | -------------------------------- | --- |
| Cylinders        | MyActuator CAN motors            | 1-6 |
| Propellers       | MyActuator CAN motors            | 2   |
| Torque sensor    | Transmetra TD50 + GSV3 amplifier | 1   |

The selected team preset supplies the motor IDs and geometry. All motors
share a single CAN node (channel 0, 1 Mbit/s).

## Cylinder controls and solvers

### Teams

A **team** is a group of motors that share a reward function. Every
motor in the team runs its own sinusoid--the per-motor `amp`,
`bias`, `freq_hz`, and `max_rpm` are independent, so a team can have
one motor at 1 Hz and another at 3 Hz, or all motors synced, or any
mix. The team-level `sine:` block is a broadcast default that each
motor entry may override.

Each team becomes one FlowGames agent publishing a CAN-ID-keyed
subset command to the shared motors action topic; the MyActuator
driver applies subset updates natively so no muxer is needed.
Per-team rewards come for free because the env computes each agent's
reward function on every observation.

Fixed motors--propellers held at a constant speed, for example --
are just a team whose motors all have `amp=0`, `freq_hz=0` and whose
reward is `zero_reward`.

Each motor's realized speed is

```
speed(t) = (bias + amp * sin(2 * pi * freq_hz * t)) * max_rpm
```

Team presets use this schema:

```yaml
teams:
  <team_name>:
    reward: drag_reduction | drag_increase | zero_reward
    sine: {amp, bias, freq_hz, max_rpm}   # broadcast defaults
    motors:
      - {id: <can_id>, amp?, bias?, freq_hz?, max_rpm?}
```

Use the team-level `sine:` block when every motor in the team should
run the same policy. Use per-motor overrides when motors need distinct
parameters; for cylinder teams, it is common to keep shared values
such as `amp` and `bias` in `sine:` while overriding `freq_hz` and
`max_rpm` per motor.

Solvers address either level via dotted paths.
`teams.cyl.sine.freq_hz` broadcasts one sweep value to every motor in
`cyl`, while `teams.cyl.motors.0.freq_hz` addresses one motor.

`teams_from_config` fails fast on empty `teams`, empty `motors` lists,
duplicate motor IDs across teams, missing sine parameters after
broadcast / override resolution, and `abs(bias) + abs(amp) > 1.0` on
any resolved motor.

Available team presets:

- `cyl1_solo.yaml`: one cylinder (id 2) against two fixed propellers.
  Baseline single-agent OLO.
- `cyl3_vs_cyl3.yaml`: cylinders 1-3 (`drag_reduction`) vs cylinders
  4-6 (`drag_increase`), propellers fixed. Intra-cylinder adversarial.
- `cyl3_vs_prop3.yaml`: cylinders 1-3 vs propellers 19-20 as the
  adversary.
- `cyl6_vs_prop3.yaml`: cylinders 1-6 vs propellers 19-20.

Each preset also declares its `geometry`: the cylinder ids in flow
order (upstream first) and the propeller ids. The block is common to
hardware and simulation; in sim the water-channel law reads it to
attribute the commanded trajectories.

### Episode pacing (environment clock)

Every team agent is paced by the environment clock topic
(`environment.clock`): a team steps once per tick and samples its
sinusoid at the published simulated time. With the default
`clock: {tick_hz: 30.0}` and
`max_steps_per_episode: 1800`, an episode is 1800 ticks at 30 Hz = 60 s,
and the environment ends it when the tick budget is spent.

This applies to optimized and fixed teams alike. A fixed team (constant
props, `zero_reward`) publishes its constant command at the tick rate
like any other team; it cannot end the episode early because episode
length is defined by the clock, not by how fast an agent polls
(issue #146). Fixed teams keep their reward stream, so an unswept
adversary with a real reward still reports a meaningful score.

Ticks are real time: simulated and wall seconds are the same clock, so a
sim episode costs the wall time it simulates and is comparable to a
hardware run sample for sample. `clock.tick_hz` is overridable per run
from the CLI; the topic name is wired by the setup and cannot be
overridden.

### Rates

`topic_hz` runs everything at one rate for a session -- every component's
`sampling_hz`, the clock tick (so every team steps at it), and the
viewer's pull rate with the observer headroom. It leaves the checked-in
configs alone; `null` (the default) keeps each configured rate.

```bash
FLOWGAMES_SIM=true uv run python -m \
    experiments.open_loop_optimization.setup_v1.run \
    teams=cyl1_solo solver=grid_debug \
    n_episodes=2 max_steps_per_episode=2000 topic_hz=100
```

Raising it shortens the episode, which is
`max_steps_per_episode / clock.tick_hz` seconds -- raise the step budget
with it to hold a duration.

Two rates it does not touch. A device's own rate is not a publish rate:
the torque amplifier's `measure_hz` stays whatever its config declares.
And an agent's `command_hz` is a control-rate choice -- with none set an
agent acts on every tick, which is already `topic_hz`.

### Solvers

A **solver** orchestrates the search over the sweep space and
delegates each point's evaluation to an `Evaluator`, which shells out
to `run_one` in an isolated subprocess for CAN / W&B / FlowGames
lifecycle hygiene. Every trial logs per-team scores to W&B. Solvers
address team parameters via OmegaConf dotted paths
(`teams.cyl.sine.freq_hz`) so per-team broadcasts and per-motor
overrides are both sweepable.

Registered solvers:

| Solver          | Purpose |
| --------------- | ------- |
| `grid`          | Dense Cartesian product over all params. Writes `artifacts/trial_<step>.json`. Good for NE analysis (builds the full payoff matrix). |
| `optuna`        | Single-level Optuna optimisation of the objective team. |
| `nested_optuna` | Bilevel / Stackelberg: outer Optuna over the adversary, inner Optuna over the defender. |
| `grid_x_optuna` | Coarse outer grid x inner Optuna per cell. NE-friendly alternative to nested Optuna. |
| `beacon` | Novelty search over bounded grid parameters and one or more named evaluator outputs. |

BEACON uses the same `run(evaluator)` interface and solver registry.
The `beacon` preset requires parameter bounds (`solver.params`) and the
score names to explore (`solver.outputs`). Output names must be nonempty
and distinct. The evaluator controls whether each measurement uses a
new experiment process or another episode in the running experiment.
The foil agent keeps the devices running between evaluations, so the load
cell tares once before the flow starts. See
[BEACON on the morphing foil](#beacon-on-the-morphing-foil).

For a drag-only search, set `solver.outputs=[drag_mn]` and provide an
evaluator returning `{"drag_mn": measured_drag}`. Add other measurement
names to explore their joint outcomes. The model dimension follows this
list; parameter and output dimensions are independent. Every configured
output must be finite for a trial to enter the model. An incomplete trial
is still recorded and counts toward the budget.

The foil's boundary report is specific to two-dimensional outcomes. It is
separate from the solver; searches in other dimensions still produce trial
records, predictions and metrics. Joint posterior sampling builds
a covariance matrix over candidates and outputs, so larger output spaces
may require a smaller `candidate_pool_size` to fit available memory.

All solvers share the same `Evaluator` interface
(`dict[team, score]`), so swapping solvers never touches `run_one` or
the base configs. See [`solvers/base.py`](https://github.com/antonioterpin/flowgames/blob/main/src/experiments/open_loop_optimization/shared/solvers/base.py).

For `nested_optuna`, `n_outer_trials` is the total number of outer trials and
`n_inner_trials` is the total number of trials in each inner study. Startup
trials are included in those totals: model-based TPE begins only after
`outer_n_startup_trials` or `inner_n_startup_trials` completed or pruned trials
have accumulated. Failed trials do not count toward Optuna's startup threshold.
If an outer startup threshold is at least the outer total, the outer search is
startup/random-only. Likewise, if an inner threshold is at least the inner
total, every inner search is startup/random-only. Both cases are valid and
produce an explicit runtime warning.

## Cylinder configuration

Hydra composes the trial config from three groups:

```yaml
# configs/config.yaml
defaults:
  - teams: cyl1_solo     # which team preset
  - solver: grid         # which solver to dispatch to
  - _self_
```

Override either group at the CLI to change the matchup or the search
strategy:

```bash
# Intra-cylinder adversarial, grid sweep
... solver=grid teams=cyl3_vs_cyl3

# Propellers as adversary, all six cylinders defending
... solver=grid teams=cyl6_vs_prop3
```

## Cylinder simulation

With `FLOWGAMES_SIM=true`, every trial hosts a simulated water channel
whose torque responds to the commanded cylinder and propeller
trajectories, so any sweep or game runs end to end without touching the
tabletop water channel:

```bash
FLOWGAMES_SIM=true GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.open_loop_optimization.setup_v1.run \
    teams=cyl3_vs_cyl3 solver=grid_debug
```

`run_one` starts a per-trial channel RPC server (shared with setup_v0,
see
[`shared/sim_channel.py`](https://github.com/antonioterpin/flowgames/blob/main/src/experiments/shared/sim_channel.py));
the sim actuator pushes its physical output (RPM per CAN id) in and the
sim torque sensor pulls the computed torque out, so the component network
is identical to the hardware run. The physics is the `wake_coupled_drag`
law
([`flowgames/sim_water_channel/wake_coupled.py`](https://github.com/antonioterpin/flowgames/blob/main/src/flowgames/sim_water_channel/wake_coupled.py)),
configured by the `simulation` block in
[`configs/config.yaml`](https://github.com/antonioterpin/flowgames/blob/main/src/experiments/open_loop_optimization/setup_v1/configs/config.yaml).
The motors come from each preset's common `geometry` block; the preset's
own `simulation.sim_params` adds `freq_shift_neutral`, the propeller
level at which the resonance band is unshifted.

The law is designed for debugging the solvers, including the adversarial
ones: it is non-trivial (cylinders couple through the flow) but its
equilibria are closed-form, so a solver's output can be checked against a
hand-computed value. With shielding `sigma` (default 0.5), band edges
`f_low = 1 Hz` / `f_high = 3 Hz`, and speed reference `rpm_ref = 150`:

- Every cylinder has a **dominant strategy**: full speed at its team's
  band edge (`f_low` to maximize torque, `f_high` to minimize). Nash and
  Stackelberg solutions therefore coincide.
- At the equilibrium the published torque is
  `gain * sum_i s_i * (1 - sigma)^(r_i)`, with `s_i` the cylinder's
  objective sign and `r_i` its rank in the flow order.
- `teams=cyl1_solo`: the sweep peaks at `(150 RPM, 1 Hz)` with torque
  `+1` and bottoms at `(150 RPM, 3 Hz)` with `-1`.
- 1 vs 1 (one cylinder after the other): the upstream cylinder wins by
  exactly `sigma` -- position in the flow matters, and swapping the two
  flips the sign.
- `teams=cyl3_vs_cyl3` (reducers 1-3 upstream of increasers 4-6): the
  equilibrium torque is `-S3 + (1 - sigma)^3 * S3` with
  `S3 = 1 + (1-sigma) + (1-sigma)^2`, i.e. `-1.53125` at the defaults.
  A solo team of `n` cylinders reaches `(1 - (1-sigma)^n) / sigma`, so
  numbers show diminishing returns while `sigma` tunes how much position
  beats them.
- `teams=cyl*_vs_prop3`: the propeller level slides the whole resonance
  band by `freq_shift_gain` Hz per unit of normalized inflow above the
  preset's neutral (the cylinders must re-tune to the shifted edge) and
  adds `prop_drag_gain * level^2` of inflow drag, so adversarial
  propellers have a real, known-optimal lever. Fixed propellers at the
  neutral level leave the band at `(f_low, f_high)`.

The torque baseline in sim is exactly 0, so the per-trial baseline
calibration (and its reset stability wait) is skipped and the reward uses
a 0 reference directly, mirroring setup_v0. The law timestamps its
samples on the same wall clock the environment ticks on, so recovered
frequencies are the commanded ones with no conversion.

## Cylinder runs

All commands assume `GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock` and run via `uv run`.

### Single-cylinder drag minimization or maximization

Use the same hardware, sinusoidal controls, and solver for either task.
Select `drag_reduction` to minimize drag magnitude or `drag_increase` to
maximize it:

```bash
# Minimize drag
FLOWGAMES_SIM=true uv run python -m \
    experiments.open_loop_optimization.setup_v1.run \
    teams=cyl1_solo solver=optuna teams.cyl.reward=drag_reduction

# Maximize drag
FLOWGAMES_SIM=true uv run python -m \
    experiments.open_loop_optimization.setup_v1.run \
    teams=cyl1_solo solver=optuna teams.cyl.reward=drag_increase
```

Both runs maximize the selected reward (`solver.direction=maximize` in
the Optuna preset). `solver.objective_team=team_cyl` selects the cylinder
team's mean reward for each trial; the fixed propellers use `zero_reward`.
Set `FLOWGAMES_SIM=false` to run the same configuration on hardware.

### Single-team baseline (dense grid)

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.open_loop_optimization.setup_v1.run \
    teams=cyl1_solo solver=grid
```

The default [`configs/solver/grid.yaml`](../../../src/experiments/open_loop_optimization/setup_v1/configs/solver/grid.yaml) sweeps
`teams.cyl.sine.freq_hz` and `teams.cyl.sine.max_rpm`. Override the
grid with a CLI dict literal:

```bash
... solver.params='{teams.cyl.sine.freq_hz:[0,1,3,5],teams.cyl.sine.max_rpm:[50,100,150]}'
```

For a short validation run, [`configs/solver/grid_debug.yaml`](../../../src/experiments/open_loop_optimization/setup_v1/configs/solver/grid_debug.yaml)
sweeps the same team with 2 trials at full speed, 1 Hz vs 3 Hz. Both are
points of the dense grid, so a debug run is comparable with the full
sweep:

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.open_loop_optimization.setup_v1.run \
    teams=cyl1_solo solver=grid_debug
```

### Cylinders vs cylinders (intra-cylinder adversarial)

Cylinders 1-3 optimise `drag_reduction`, cylinders 4-6 optimise
`drag_increase`, propellers fixed. Both teams log per-step rewards to
W&B; run a grid over both teams' params for offline NE analysis:

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.open_loop_optimization.setup_v1.run \
    teams=cyl3_vs_cyl3 solver=grid \
    solver.params='{teams.reducer.sine.freq_hz:[0,1,3,5],teams.increaser.sine.freq_hz:[0,1,3,5]}'
```

### Cylinders vs propellers (external adversary)

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.open_loop_optimization.setup_v1.run \
    teams=cyl3_vs_prop3 solver=grid
```

### Live viewer

`viewer=true` serves the running trial in the browser at
<http://localhost:9925/>: filtered torque, plus one panel per motor with its
measured speed (RPM). The port, the rates, and the torque panel live in
[`configs/viewer.yaml`](https://github.com/antonioterpin/flowgames/blob/main/src/experiments/open_loop_optimization/setup_v1/configs/viewer.yaml);
the motor panels are generated from the resolved teams, so they follow the
`teams=` preset--each reads its motor's index in the actuator's feedback
array and is labeled with the team name and CAN id.

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.open_loop_optimization.setup_v1.run \
    teams=cyl3_vs_prop3 solver=grid viewer=true
```

The server binds `0.0.0.0`, so from another machine--e.g. over
**Tailscale**--use the host's IP: `http://<host-ip>:9925`.

A one-team trial also overlays each motor's commanded speed on its
measured one: the normalized command is scaled up by that motor's
`max_rpm` and the measured speed arrives in RPM on both backends, so the
lines coincide (an ideal tracker in simulation). The scales come from
the shared unit convention in `flowgames/actuation/units.py`, the same
one the hardware [dashboard](../../hw_diagnostics/dashboard.md) draws
with. With two or more
teams the command is not plotted: they all publish to the shared motors
action topic, so the value the environment caches belongs to whichever
team wrote last, in that team's own motor order, and cannot be attributed
to a motor. Every preset under `configs/teams/` pairs a cylinder
team with a propeller team, so the overlay appears only for a single-team
preset of your own.

The viewer joins the trial as one more agent--async on observations and
actions, and never acting--so it neither blocks a team nor advances an
episode, and the trial's network gains no node. It reads what the
environment already holds: the measurements it subscribes to, and the agent
actions it caches as it dispatches them. See
[viewer demo](../setup_v0/viewer_demo.md#the-viewer-is-an-agent) for the
full wiring.

Each trial is its own subprocess, so each serves its own viewer on the same
port: the page empties at every trial boundary and refills when the next
trial starts.

### Optuna / bilevel modes

All four solvers -- `grid`, `optuna`, `nested_optuna`, and
`grid_x_optuna` -- are fully implemented and dispatchable: each has a
real `run()` and is listed in `IMPLEMENTED_SOLVERS`
(`src/experiments/open_loop_optimization/shared/solvers/__init__.py`).
`IMPLEMENTED_SOLVERS` is an explicit gate so a *future* scaffold can be
registered for Hydra config-group composition without becoming
dispatchable until its `run()` is done.

## Cylinder trial lifecycle

1. `run.py` composes the Hydra config (`teams` x `solver`), picks a
   solver from `SOLVERS`, builds an `Evaluator` closure.
2. The solver enumerates its search space and calls the evaluator on
   each point. Each call:
   - Deep-copies the base config.
   - Applies the point's dotted-path overrides via
     `OmegaConf.update`.
   - Dumps the resolved config to a scratch YAML.
   - Runs `run_one <cfg.yaml>` as a subprocess with captured
     stdout/stderr, fresh ports, and its own logging socket path
     derived from `GOGGLES_SOCKET`.
3. `run_one` loads the YAML, resolves the team definitions
   (`teams_from_config`), builds the base configs, installs per-team
   wrapped reward functions that accumulate every step's reward into
   a local bucket, assembles `AgentsConfig` with one agent per team,
   and runs the env to completion.
4. After shutdown, `run_one` averages each team's bucket and prints
   one marker line:
   `__FLOWGAMES_TEAM_SCORES__ {"team_cyl": 0.42, ...}`.
5. The evaluator parses the marker from captured stdout and returns
   `dict[team_agent_id, score]` to the solver as soon as the trial
   process exits. Pending uploads continue in the background while
   the solver evaluates the next point.

## Cylinder recordings

- Console: one `[evaluator] Trial N done: <params> -> <scores>` line
  per finished trial, and an end-of-run summary with the winner, a
  ranked table over the swept parameters, the bilevel outer-point
  structure, and the failure count (see `shared/report.py`).
- Per-motor commanded and measured speed (RPM).
- Filtered torque.
- Per-team reward (per step, per episode, cumulative).
- Per-trial W&B run, tagged with `solver`, `trial_id`, and the
  team preset name.
- Grid solver also writes `artifacts/trial_<step>.json` under the Hydra run dir
  with `{trial_id, params, scores}` per line for offline NE /
  bimatrix analysis.

## BEACON on the morphing foil

BEACON (Tang, Chakrabarty & Paulson, *Digital Discovery*, 2026) varies the
seven joint angles of the KSTX06plus foil to explore achievable lift and
drag. It selects poses by predicted novelty and estimates the boundary
of the sampled force values.

The search starts with `init_size` Latin-hypercube poses and evaluates up
to `budget` poses in total. Each subsequent iteration:

1. Fits a two-output Gaussian process to lift and drag using JAX.
2. Samples the joint posterior over admissible, unmeasured candidates
   from a pool of `candidate_pool_size` random grid poses.
3. Evaluates the pose with the largest average distance to its `novelty_k`
   nearest denoised outcomes, scaled by each output's standard deviation.

Joint angles follow the actuator's `max_angle_deg` configuration, with
grid spacing set by `grid_step` in degrees. The shared
[`kstx06plus` configuration](../../../src/experiments/shared/configs/kstx06plus.yaml)
sets `wall_limit_mm`, the maximum lateral distance from the final link tip
to the channel centerline. Both actuator backends scale targets that exceed
this limit uniformly toward neutral. BEACON filters candidates using the
same limit to select feasible poses. The static agent
rejects a pose that would need scaling. During an episode, the actuator logs
the applied factor as `<name>/wall_scale`. Clearance is checked at each target pose.

Simulation and hardware use the same entry point:

```bash
# Simulation
FLOWGAMES_SIM=true uv run --extra sim-foil python -m \
  experiments.foil_control.setup_v1.run agent=beacon

# Hardware
FLOWGAMES_SIM=false uv run python -m \
  experiments.foil_control.setup_v1.run agent=beacon
```

Each proposed pose runs for one episode. The reset returns the joints to
neutral and sets the propeller speeds, waits `reset_settle_s`, and collects
the configured reference. It then moves to the candidate and waits
`reset_settle_s` again. Episode timing and recording start after this sequence.
`max_steps_per_episode` sets the measurement length. Scores use every episode
observation, including the initial observation returned by reset.

`BeaconSolver.suggest(trials, pending)` selects the next candidate.
`observe(proposal, scores)` returns a
completed trial. Pending proposals are excluded from later suggestions and
count toward the budget; model-based selection waits for the initial sample.
This allows callers to schedule evaluations independently. The standard
`run(evaluator)` method uses these functions sequentially and logs each result.
The evaluator holds each proposed pose and summarizes every episode
observation. Other experiments supply their own actions and score reduction.

Search and numerical defaults are defined in the shared
[`BEACON configuration`](../../../src/experiments/shared/configs/beacon.yaml),
which both the solver and agent presets compose.
Override settings with `agent.<name>=<value>`, including
`agent.candidate_pool_size=<count>` and `agent.numerics.pool_bucket=<count>`.
Device overrides such as `+foil.wall_limit_mm=<distance>` and
`+load_cell.sampling_hz=<rate>` are shared by the node and the agent.
The run's `obs_polling_freq` sets the observation polling rate.

With `storage.enabled=true`, `log.jsonl` records forces, observations and
rewards. Boundary trials are under `artifacts/`; `boundary/*` scalar metrics in
`log.jsonl` track area and point counts through the search. `artifacts/trial_<step>.json`
contains one record per evaluated pose, its force statistics and acquisition
metadata.

### Foil rewards and search objectives

In `experiments.foil_control.setup_v1.run`, `mode` selects the reward returned
to BEACON, learning agents and static agents. Both foil modes compute
lift-to-drag (L/D) from the filtered load-cell forces and use the same drag floor:

| Mode | Reward at each observation |
|---|---|
| `lift_to_drag` | The measured L/D ratio. |
| `lift_to_drag_std` | The rolling population standard deviation of a moving average of L/D. |

For `lift_to_drag_std`, `reward.average_readings` sets the moving-average
window and `reward.window_readings` sets the standard-deviation window.
Both are positive sample counts; their defaults are in the
[foil configuration](../../../src/experiments/foil_control/setup_v1/configs/config.yaml).
For example, set `reward.average_readings=3 reward.window_readings=50`.
Both filters use available samples until full and restart each episode,
so the first reward is zero. The windows count reward deliveries, and
their duration depends on the observation rate. Force filtering applies
before either reward is computed.

For BEACON, `agent.objective` selects what the search optimizes:

| Objective | Search behavior |
|---|---|
| `null` (default) | Explore the range of episode-mean lift and drag. |
| `lift_to_drag` | Model episode-mean lift and drag and maximize their ratio, using the drag floor. The `agent=beacon_ldmax` preset selects this objective. |
| `mean_reward` | Model and maximize the episode mean of the reward selected by `mode`. Force statistics remain available as trial diagnostics. |

To maximize mean per-observation L/D:

```bash
uv run python -m experiments.foil_control.setup_v1.run \
    agent=beacon agent.objective=mean_reward mode=lift_to_drag
```

To maximize rolling L/D fluctuations:

```bash
uv run python -m experiments.foil_control.setup_v1.run \
    agent=beacon agent.objective=mean_reward mode=lift_to_drag_std
```

To maximize the ratio of episode-mean forces:

```bash
uv run python -m experiments.foil_control.setup_v1.run \
    agent=beacon agent.objective=lift_to_drag
```

The solver proposes a pose, the actuator holds it, and the agent scores the
observations after settling. `FLOWGAMES_SIM=true` selects simulation and
`FLOWGAMES_SIM=false` selects hardware. The simulation law is selected in
`simulation.law`, with parameters under `simulation.sim_params`. NeuralFoil
requires the `sim-foil` extra and logs its confidence as a diagnostic.

Search settings are under `agent`, including `agent.budget`, `agent.seed`,
and `agent.local_centres`. Joint bounds and tip clearance come from the
actuator's `foil` configuration. Append `--cfg job --resolve` to a command
to inspect its configuration before running.

Both reward modes support `storage.enabled=false`. With storage enabled,
`log.jsonl` records forces, observations and rewards, and
`artifacts/trial_<step>.json` retains each completed evaluation. Reward
searches record `scores/mean_reward` progress metrics. Searches with the
`lift_to_drag` objective record measured forces, L/D, the best measured ratio
and the best posterior-mean estimate under `objective/*`, with the trial
number as their step.

Use `agent=static` with `agent.pose_deg=[...]` to hold a selected pose, or the
repeatability preset below to measure the best recorded L/D pose again.

### Repeating the best pose

The repeatability preset selects the measured BEACON trial with the highest
lift-to-drag ratio and supplies its pose to the replay agent:

```bash
uv run python -m experiments.foil_control.setup_v1.run agent=repeatability \
    agent.beacon_run=results/experiments/foil_control/<source-run>
```

Each reset returns the joints to neutral, waits `reset_settle_s`, collects
the configured reference, moves to the selected pose and waits
`reset_settle_s` again. The replay agent then holds
that pose for the whole episode. Set the number and length of episodes with
`agent.max_episodes` and `max_steps_per_episode`. The resolved actuator
configuration supplies joint limits and tip clearance. Propeller speeds
come from `propellers.prop_speeds_rpm`, as for every other agent.

Use `storage.enabled=true` to record the run locally. The run's `log.jsonl`
contains raw and filtered forces, actions, observations and rewards with
episode timestamps. The selected trial is included in the run metadata.
The same records can be sent to the configured remote storage handler and
downloaded for analysis or replay.

### Episode-based L/D search

Use `agent=ldmax_analysis` to initialize BEACON from earlier trials and
measure new poses through the same observations and rewards as a learning
agent:

```bash
uv run python -m experiments.foil_control.setup_v1.run agent=ldmax_analysis \
    agent.warm_start=results/experiments/foil_control/<earlier-search>
```

The source folder must contain recorded trials with enough complete force
measurements to fit the model. Source poses must satisfy the resolved
`foil.max_angle_deg` and `foil.wall_limit_mm` constraints. BEACON excludes
those poses from new proposals; `agent.budget` counts only new episodes.

Reset moves directly from the previous pose to the next candidate, keeps the
propellers running and waits `reset_settle_s`. The whole settled episode is
scored, including its initial observation and excluding the repeated terminal
observation. `max_steps_per_episode` controls its length. The agent ends the
run when its search finishes.

Scores include mean lift and drag, their population standard deviations,
per-step L/D statistics and `mean_reward`. They use the filtered forces
observed by the environment. Use compatible measurement settings and flow
conditions for the source trials so their scores remain comparable.

The [analysis preset](../../../src/experiments/foil_control/setup_v1/configs/agent/ldmax_analysis.yaml)
sets the default budget and inherits the shared
BEACON settings. Override solver settings with `agent.<setting>=<value>`.

The run retains `artifacts/trial_<step>.json` for replay and warm starts.
Raw forces, observations and rewards are recorded in `log.jsonl`. Use `agent=repeatability` to
measure a selected pose again.

### Reference collection

Reset-time baselines use the environment's `data_collection` command and the
shared mean aggregation used by drag min/max. A reference can come from any
numeric topic delivered to the environment, including a dimensionless ratio
or a vector of measurements. Collection stores the mean of complete finite
samples; an interval without a finite sample fails.

For foil runs, select the source with `reference.topic` and the collection
interval with `reference.duration`. The defaults are in the
[foil configuration](../../../src/experiments/foil_control/setup_v1/configs/config.yaml).
For example, `reference.topic=foil.joint_angles reference.duration=2.0`
measures a baseline for the joint-angle topic. Set `reference=null` to
disable collection.

Every reset pose uses the same `reset_settle_s` wait, including neutral.
Reference collection follows the first pose's settling wait and finishes
before movement to a fixed or agent-supplied pose. That pose then settles
for `reset_settle_s` before the episode starts. Searches that move directly
between candidate poses skip the neutral reference and settle once at the
new pose.

The result is retained in reset state as `<topic>_reference` and logged under
`data_collection/<topic>_reference`; vector components have indexed metric
names. Drag min/max uses the same mean aggregation over a rolling window,
waiting for the configured stability range and duration before saving its
`torque_reference`. The foil's timed reference is available for comparison;
its reward uses the measured values directly.

### Hold a static foil pose

Use `agent=static` to hold the seven angles in `agent.pose_deg` for each
episode:

```bash
FLOWGAMES_SIM=true uv run --extra sim-foil python -m \
  experiments.foil_control.setup_v1.run agent=static
```

The static preset runs the shared sinusoidal controller with zero amplitude
and a separate constant bias for each joint. Reset settles at neutral,
collects the configured reference, then moves to the static pose and settles
again. Both waits use `reset_settle_s`. The episode summary
includes the initial reward and every subsequent measurement, excluding the
repeated terminal reward. Override `agent.pose_deg` to select another pose
and `agent.max_episodes` to set the number of episodes.
