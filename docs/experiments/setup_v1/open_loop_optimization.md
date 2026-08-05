# Experiment: open loop optimization (setup v1)

Open-loop sinusoidal control for 1-6 cylinders and 1-3 propellers on a
shared MyActuator CAN bus, with a pluggable solver layer for sweeping
or optimising the sinusoid parameters. Supports single-team baselines,
adversarial inflow perturbation, and team-vs-team games--all from one
entry point.

## Hardware setup

| Component        | Model / Type                     | Qty |
| ---------------- | -------------------------------- | --- |
| Cylinders        | MyActuator CAN motors (IDs 1-6)  | 1-6 |
| Propellers       | MyActuator CAN motors (IDs 19-24)| 1-2 |
| Torque sensor    | Transmetra TD50 + GSV3 amplifier | 1   |

All motors share a single CAN node (channel 0, 1 Mbit/s).

## Core concepts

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

Ready-made presets live in [`configs/teams/`](https://github.com/antonioterpin/flowgames/tree/main/src/experiments/open_loop_optimization/setup_v1/configs/teams/):

- `cyl1_solo.yaml`: one cylinder (id 1) against three fixed propellers.
  Baseline single-agent OLO.
- `cyl3_vs_cyl3.yaml`: cylinders 1-3 (`drag_reduction`) vs cylinders
  4-6 (`drag_increase`), propellers fixed. Intra-cylinder adversarial.
- `cyl3_vs_prop3.yaml`: cylinders 1-3 vs propellers 19-21 as the
  adversary.
- `cyl6_vs_prop3.yaml`: cylinders 1-6 vs propellers 19-21.

### Episode pacing (environment clock)

Every team agent is paced by the environment clock topic
(`environment.clock`): a team steps once per tick and samples its
sinusoid at the published simulated time. With the default
`clock: {rate_hz: 30.0, time_scale: 1.0}` and
`max_steps_per_episode: 1800`, an episode is 1800 ticks at 30 Hz = 60 s,
and the environment ends it when the tick budget is spent.

This applies to optimized and fixed teams alike. A fixed team (constant
props, `zero_reward`) publishes its constant command at the tick rate
like any other team; it cannot end the episode early because episode
length is defined by the clock, not by how fast an agent polls
(issue #146). Fixed teams keep their reward stream, so an unswept
adversary with a real reward still reports a meaningful score.

`time_scale` compresses wall time for validation runs without hardware:
`clock.time_scale=30` plays the same 1800-tick episode in 2 s of wall
time while the sampled waveforms stay identical in simulated time. Runs
on hardware must keep `time_scale: 1.0`. Both `clock.rate_hz` and
`clock.time_scale` are overridable per run from the CLI; the topic name
is wired by the setup and cannot be overridden.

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
| `grid`          | Dense Cartesian product over all params. Writes `trials.jsonl`. Good for NE analysis (builds the full payoff matrix). |
| `optuna`        | Single-level Optuna optimisation of the objective team. |
| `nested_optuna` | Bilevel / Stackelberg: outer Optuna over the adversary, inner Optuna over the defender. |
| `grid_x_optuna` | Coarse outer grid x inner Optuna per cell. NE-friendly alternative to nested Optuna. |

All solvers share the same `Evaluator` interface
(`dict[team, score]`), so swapping solvers never touches `run_one` or
the base configs. See [`solvers/base.py`](https://github.com/antonioterpin/flowgames/blob/main/src/experiments/open_loop_optimization/common/solvers/base.py).

## Configuration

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

## Modes of operation

All commands assume `GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock` and run via `uv run`.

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
measured one, the normalized command scaled up by that motor's `max_rpm`
(in simulation the feedback echoes the normalized command, so it takes the
same scale and the lines coincide)--the same overlay the hardware
[dashboard](../../hw_diagnostics/dashboard.md) draws. With two or more
teams the command is not plotted: they all publish to the shared motors
action topic, so the value the environment caches belongs to whichever
team wrote last, in that team's own motor order, and cannot be attributed
to a motor. Every preset shipped under `configs/teams/` pairs a cylinder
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
(`src/experiments/open_loop_optimization/common/solvers/__init__.py`).
`IMPLEMENTED_SOLVERS` is an explicit gate so a *future* scaffold can be
registered for Hydra config-group composition without becoming
dispatchable until its `run()` is done.

## How a trial flows

1. `run.py` composes the Hydra config (`teams` x `solver`), picks a
   solver from `SOLVERS`, builds an `Evaluator` closure.
2. The solver enumerates its search space and calls the evaluator on
   each point. Each call:
   - Deep-copies the base config.
   - Applies the point's dotted-path overrides via
     `OmegaConf.update`.
   - Dumps the resolved config to a scratch YAML.
   - Runs `run_one <cfg.yaml>` as a subprocess with captured
     stdout/stderr, fresh ports, and its own goggles socket path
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
   process exits. Everything else -- per-step rewards, per-episode
   scores, timing--streams to W&B as normal: the trial's goggles host
   keeps syncing those runs in the background while the solver moves
   on to the next point. No result JSON is written to disk.

## Logged signals

- Per-motor commanded and measured speed (RPM).
- Filtered torque.
- Per-team reward (per step, per episode, cumulative).
- Per-trial W&B run, tagged with `solver`, `trial_id`, and the
  team preset name.
- Grid solver also writes `trials.jsonl` under the Hydra run dir
  with `{trial_id, params, scores}` per line for offline NE /
  bimatrix analysis.

## Relevant files

- [`run.py`](https://github.com/antonioterpin/flowgames/blob/main/src/experiments/open_loop_optimization/setup_v1/run.py)--Hydra entry point + solver dispatcher.
- [`run_one.py`](https://github.com/antonioterpin/flowgames/blob/main/src/experiments/open_loop_optimization/setup_v1/run_one.py)--atomic trial: env lifecycle,
  per-team reward accumulation, stdout marker.
- [`base_configs.py`](https://github.com/antonioterpin/flowgames/blob/main/src/experiments/open_loop_optimization/setup_v1/base_configs.py)--`TeamSpec` /
  `MotorSpec` + `build_base_configs(teams)`.
- [`evaluator.py`](https://github.com/antonioterpin/flowgames/blob/main/src/experiments/open_loop_optimization/setup_v1/evaluator.py)--thin wrapper that re-exports `make_evaluator` from `src/experiments/open_loop_optimization/common/evaluator.py`; handles subprocess shell-out, dotted-path overrides, and stdout parsing.
- [`solvers/`](https://github.com/antonioterpin/flowgames/tree/main/src/experiments/open_loop_optimization/common/solvers/)--`Solver` protocol and implementations.
- [`configs/teams/`](https://github.com/antonioterpin/flowgames/tree/main/src/experiments/open_loop_optimization/setup_v1/configs/teams/)--team presets.
- [`configs/solver/`](https://github.com/antonioterpin/flowgames/tree/main/src/experiments/open_loop_optimization/setup_v1/configs/solver/)--solver presets.
