# Experiment: open loop optimization (setup v0)

## Goal

Sweep sinusoidal actuation parameters on the v0 setup (Maxon cylinder
motor + Apisqueen propellers, both on serial buses) and evaluate the
resulting drag response. Merges the legacy ``open_loop_grid`` and
``open_loop_grid_two_agents`` experiments into one Hydra-driven entry
point with grid and Optuna solvers and a ``teams=`` group for selecting which
actuator(s) run a sine agent.

## Hardware setup

| Component         | Model / Type                          | Qty |
| ----------------- | ------------------------------------- | --- |
| Cylinder actuator | Maxon EPOS2 (serial, single motor)    | 1   |
| Propellers        | Apisqueen ESC (serial, 3 propellers)  | 3   |
| Torque sensor     | Transmetra TD50 + GSV3 amplifier      | 1   |

The cylinder is a single serial motor (no per-ID addressing) and the
propellers are on a separate serial ESC. Grid sweeps and Optuna optimization (`solver=optuna`) are supported.

## Teams

A team is one sine agent bound to a fixed hardware node. Two team
names are available:

- ``motor``--sine on the Maxon cylinder. Supports
  ``max_actuation_speed`` (RPM) to override ``shared/configs/maxon.yaml``
  on a per-trial basis.
- ``prop``--sine on the 3 Apisqueen propellers. Commands are normalised
  in ``[-1, 1]``.

Team presets live under ``configs/teams/``:

- ``motor_only.yaml``--single sine on the cylinder (legacy
  ``open_loop_grid``).
- ``prop_only.yaml``--single sine on the propellers.
- ``motor_and_prop.yaml``--both, matching legacy
  ``open_loop_grid_two_agents``.

## Control

Each sine agent outputs

$u(t) = \text{bias} + \text{amp} \cdot \sin(2\pi \cdot \text{freq\_hz} \cdot t)$

with the constraint $|\text{bias}| + |\text{amp}| \le 1$ (the actuator
clips to its normalised range). The motor team additionally scales the
normalised output by ``max_actuation_speed`` (RPM).

## Grid solver

``configs/solver/grid.yaml`` declares a Cartesian product over dotted-
path parameters--for example

See the [configuration source](../../../src/experiments/open_loop_optimization/setup_v0/configs/config.yaml) for the current fields and settings.

The solver runs every point, records each trial under `artifacts/` in the Hydra
output directory, and returns the best scalar objective from the team
named in ``objective_team``.

Each trial runs in an isolated subprocess with separate ports and logs.
The next trial starts when that process exits; pending uploads continue
in the background.

## Usage

```bash
# Motor-only sweep (replaces legacy open_loop_grid)
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.open_loop_optimization.setup_v0.run teams=motor_only

# Two-agent sweep (replaces legacy open_loop_grid_two_agents). The
# override replaces the whole params dict: its keys are dotted literals,
# so a single-key dotted-path override does not parse.
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.open_loop_optimization.setup_v0.run teams=motor_and_prop \
    'solver.params={teams.motor.sine.amp:[1.0],teams.motor.sine.freq_hz:[0.0,1.0,3.0]}'
```

## Live viewer

``viewer=true`` serves the running trial in the browser at
<http://localhost:9925/>: filtered torque, then one panel per team the
trial runs. The cylinder panel overlays its commanded speed on its
measured one, both on an RPM axis--the normalized command is scaled up by
the motor's ``max_actuation_speed`` and the feedback arrives in RPM on
both backends, so the two lines coincide (an ideal tracker in
simulation). The scales come from the shared unit convention in
`flowgames/actuation/units.py`, the same one the hardware
[dashboard](../../hw_diagnostics/dashboard.md) uses. The propellers
plot their command alone: their ESC reports RPM for a throttle command, so
an overlay would put two quantities on one axis.

The port, the rates, and the torque panel live in
[`configs/viewer.yaml`](https://github.com/antonioterpin/flowgames/blob/main/src/experiments/open_loop_optimization/setup_v0/configs/viewer.yaml);
the team panels are generated from the resolved teams, so `teams=` decides
which ones appear.

```bash
# In simulation, so a sweep can be eyeballed without touching the setup
FLOWGAMES_SIM=true GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.open_loop_optimization.setup_v0.run teams=motor_and_prop \
    solver=grid_debug viewer=true
```

The server binds `0.0.0.0`, so from another machine--e.g. over
**Tailscale**--use the host's IP: `http://<host-ip>:9925`.

The viewer joins the trial as one more agent--async on observations and
actions, and never acting--so it neither blocks a team nor advances an
episode, and the trial's network gains no node. It reads what the
environment already holds: the measurements it subscribes to, and the agent
actions it caches as it dispatches them. See
[viewer demo](viewer_demo.md#the-viewer-is-an-agent) for the full wiring.

Each trial is its own subprocess, so each serves its own viewer on the same
port: the page empties at every trial boundary and refills when the next
trial starts.

## Outputs

- Console: one `[evaluator] Trial N done: <params> -> <scores>` line per
  finished trial, and an end-of-run summary with the winner, a ranked
  table over the swept parameters, and the failure count (see
  `shared/report.py`).
- Per-run Hydra directory: `results/experiments/open_loop_optimization_v0/<timestamp>/`
- Grid log: `artifacts/trial_<step>.json` (one JSON artifact per trial with parameters and team scores)
- W&B runs: one per subprocess trial, tagged with ``experiment`` and
  ``trial_id``.

## Inspect the effective configuration

Read the selected presets and resolve command-line overrides before launching:

```bash
uv run python -m experiments.open_loop_optimization.setup_v0.run --cfg job --resolve
```

Append the same overrides you intend to use for the run. Device settings may
also come from [local hardware configuration](../../hw_diagnostics/local-config.md).
The config files and resolved run settings are authoritative for rates,
budgets, device IDs, model sizes and reward tuning.
