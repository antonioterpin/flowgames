# Experiment: open loop optimization (setup v1)

Open-loop optimization searches the parameters of prescribed controls.
Each trial runs those controls and measures its outcome; the solver uses
completed trials to choose the next parameters. The hardware determines
the controls and measurements, while the task determines the reward or
objective.

This guide introduces cylinder and morphing-foil searches on the CAN setup.
Foil operating instructions are in the [foil-control guide](foil_control.md).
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
the search. See [foil rewards and search objectives](foil_control.md#foil-rewards-and-search-objectives).
The foil's `lift_to_drag` and `lift_to_drag_std_min` modes apply to its load-cell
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

See the [team resolver](../../../src/experiments/open_loop_optimization/setup_v1/base_configs.py)
for the supported schema and the selected team file for its settings.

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

Team recipes cover a solo cylinder, opposing cylinder teams, and cylinders
against propeller teams. Their motor IDs, grouping, sine parameters and
geometry live in the [team configuration files](../../../src/experiments/open_loop_optimization/setup_v1/configs/teams/cyl1_solo.yaml).
Inspect the selected `teams` group with Hydra before running it.

Each preset also declares its `geometry`: the cylinder ids in flow
order (upstream first) and the propeller ids. The block is common to
hardware and simulation; in sim the water-channel law reads it to
attribute the commanded trajectories.

### Episode pacing (environment clock)

Every team agent is paced by the environment clock topic
(`environment.clock`): a team steps once per tick and samples its
sinusoid at the published simulated time. The nominal episode duration is
`max_steps_per_episode / clock.tick_hz`. The environment ends it when the
tick budget is spent.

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

Device acquisition rates, such as the torque amplifier's `measure_hz`,
come from device configuration. An agent's `command_hz` sets its control
rate; by default the agent acts on every `topic_hz` tick.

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

For a drag-only search, set `solver.outputs=[drag_mn]` and provide an
evaluator returning `{"drag_mn": measured_drag}`. Add other measurement
names to explore their joint outcomes. The model dimension follows this
list; parameter and output dimensions are independent. Every configured
output must be finite for a trial to enter the model. An incomplete trial
is still recorded and counts toward the budget.

The search starts with `init_size` points and evaluates up to `budget`
points in total. `init_sampler` draws the start: `lhs`, a Latin hypercube
snapped to the grid (the default), or `grid_uniform`, every grid value of
every parameter equally likely. With `init_size` equal to `budget`,
`grid_uniform` is a random search: no model is fitted. Each subsequent
iteration:

1. Fits a Gaussian process to the configured outputs.
2. Samples the joint posterior over admissible, unmeasured candidates
   from a pool of `candidate_pool_size` random grid points.
3. Evaluates the point with the largest average distance to its `novelty_k`
   nearest denoised outcomes, scaled by each output's standard deviation.

`BeaconSolver.suggest(trials, pending)` selects the next candidate.
`observe(proposal, scores)` returns a
completed trial. Pending proposals are excluded from later suggestions and
count toward the budget; model-based selection waits for the initial sample.
This allows callers to schedule evaluations independently. The standard
`run(evaluator)` method uses these functions sequentially and logs each result.
Each evaluator maps proposed parameters to experiment actions and returns
the configured measurements.

Joint posterior sampling builds a covariance matrix over candidates and
outputs, so larger output spaces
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

See the [configuration source](../../../src/experiments/open_loop_optimization/setup_v1/configs/config.yaml) for the current fields and settings.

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
hand-computed value from the configured shielding `sigma`, band edges
`f_low` / `f_high`, speed reference `rpm_ref` and `gain`:

- Every cylinder has a **dominant strategy**: full speed at its team's
  band edge (`f_low` to maximize torque, `f_high` to minimize). Nash and
  Stackelberg solutions therefore coincide.
- At the equilibrium the published torque is
  `gain * sum_i s_i * (1 - sigma)^(r_i)`, with `s_i` the cylinder's
  objective sign and `r_i` its rank in the flow order.
- 1 vs 1 (one cylinder after the other): the upstream cylinder wins by
  exactly `sigma` -- position in the flow matters, and swapping the two
  flips the sign.
- `teams=cyl3_vs_cyl3` (reducers 1-3 upstream of increasers 4-6): the
  equilibrium torque is `-S3 + (1 - sigma)^3 * S3` with
  `S3 = 1 + (1-sigma) + (1-sigma)^2`, before applying `gain`.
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

For a short validation run, select the
[`grid_debug` configuration](../../../src/experiments/open_loop_optimization/setup_v1/configs/solver/grid_debug.yaml).
Inspect its composed parameter grid to see which points will be measured:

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

See [foil control](foil_control.md) for pose-search commands, device settings,
reset and reference collection, repeatability runs, and static-pose measurements.

## Inspect the effective configuration

Read the selected presets and resolve command-line overrides before launching:

```bash
uv run python -m experiments.open_loop_optimization.setup_v1.run --cfg job --resolve
```

Append the same overrides you intend to use for the run. Device settings may
also come from [local hardware configuration](../../hw_diagnostics/local-config.md).
The config files and resolved run settings are authoritative for rates,
budgets, device IDs, model sizes and reward tuning.
