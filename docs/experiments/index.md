# 🧪 Experiments

This document describes the experiment structure, how to run experiments, and common change patterns.


```{toctree}
:maxdepth: 2
:hidden:

configs/agents
configs/network
configs/environment
flow_tracking
channel_tracking
setup_v0/viewer_demo
setup_v0/drag_control
setup_v0/open_loop_optimization
setup_v0/replay
setup_v1/drag_control
setup_v1/rl_quieting
setup_v1/multielementwing_control
setup_v1/open_loop_optimization
setup_v1/foil_control
setup_v1/replay
```

---

## 1. Experiment structure

> [!NOTE]
> **Experiments not part of library**: Experiments are not part of the `flowgames` library. They import and configure it for a specific physical setup.

### Directory layout

`src/experiments/` is organized **experiment-first**: each experiment owns the
code for all of its setups, so editing one experiment across `setup_v0` and
`setup_v1` stays under a single parent directory.

```
src/experiments/
├── shared/                       # imported by MORE THAN ONE experiment
│   ├── configs/                  # base hardware YAMLs + Hydra groups (see
                                  # below)
│   ├── agents/sine.py            # open-loop sinusoidal reference agent
│   ├── data_collection.py        # offline dataset collection
│   ├── rewards.py                # reusable reward implementations
│   └── experiment_lifecycle.py   # env setup + shutdown coordination
└── <experiment>/                 # open_loop_optimization · drag_control ·
                                  # multielementwing_control · replay ·
                                  # viewer_demo
    ├── shared/                   # shared across this experiment's setups
    ├── setup_v0/                 # serial-setup wiring
    └── setup_v1/                 # CAN-setup wiring
```

A module belongs in `shared/` only when more than one experiment imports it;
code used by a single experiment lives under that experiment's `shared/`, and
an experiment never imports another one. For example, the cylinder setup's motor
layout, node-config composition, single-agent builders, filter factories,
scripted-sine oracle and launcher registry live in `shared/` (drag_control,
rl_quieting and foil_control use them), while the solver layer stays under
`open_loop_optimization/shared/` and the replay agent under `replay/shared/`.

### Which setup?

| Setup | Hardware | Pick when |
|---|---|---|
| `setup_v0` | Serial: Maxon EPOS2 cylinder motor + Apisqueen ESC (3 propellers) | Running on the serial setup. Fixed hardware layout, no per-motor CAN addressing. |
| `setup_v1` | CAN: MyActuator cylinder/propeller motors or the KSTX06plus morphing foil | Running on the CAN setup. Each experiment selects its actuators and sensors; cylinder layouts support adversarial / multi-team sweeps. |

Both setups share the Hydra-driven compact layout described below.

### Per-experiment layout

Agent-driven (closed-loop) experiments follow the same file structure
(see the note below for the open-loop optimization layout):

| File | Purpose |
|---|---|
| `run.py` | Hydra entry point; composes config and drives the env/solver |
| `build_config.py` | Assembles `env_config` (reset spec, metadata) |
| `process_configs.py` | Builds per-process configs (actuators, vision, agents) |
| `launcher_fns.py` | Maps launcher function names to callables |
| `reward_fns.py` | `functools.partial` bindings of `shared/rewards.py` onto topics |
| `configs/config.yaml` | Hydra root; declares default config groups |
| `configs/<group>/*.yaml` | Selectable options (e.g. `agent/ppo.yaml`, `teams/motor_only.yaml`) |
| `configs/network.py` | Network topology (nodes, topics, connections) -- Python module |
| `configs/agents.py` | Agent configurations -- Python module |

> [!NOTE]
> **Grid-based experiments**: Open-loop optimization experiments use a different layout with `base_configs.py`, `evaluator.py`, and solver-specific runners instead of the agent-driven layout.

### Hardware configs (`shared/configs/`)

The base YAML for every hardware device lives in `src/experiments/shared/configs/`,
regardless of which setup currently drives it: `maxon.yaml` and `apisqueen.yaml`
(serial, used by `setup_v0` today), `myactuator.yaml` (CAN, `setup_v1`),
`kstx06plus.yaml` and `load_cell.yaml` (CAN, the morphing foil),
`torque_sensor.yaml`, and the `cylinders/` and `propellers/` Hydra groups.
Agent-driven experiments pick them up through the `pkg://experiments.shared.configs`
Hydra searchpath; grid experiments load them by path.

A hardware config describes a **device**, not a setup. A *setup* is just the
collection of experiments wired for one setup, and an experiment is free to
compose whatever devices it needs -- a future experiment could drive the Maxon motor
and the MyActuators together. Keeping every base device config in one folder lets
experiments mix and match them freely; splitting them into per-setup or
per-experiment config folders would scatter a single device's config across the
tree and only grows more confusing as devices and setups multiply. Each experiment
still keeps its *own* configs -- network, agents, config groups, per-trial
overrides -- under its `configs/` directory.

### Simulated channel-flow tracking

[Channel-flow tracking](channel_tracking.md) compares iterative fixed-DIS tuning
with ART of PIV feedback using a common PI controller. It includes image-pair
collection, selection-agent training, validation-based updates, and evaluation.

### Available experiments (setup v0)

Setup v0 runs on the serial setup: a single Maxon EPOS2 cylinder motor and an Apisqueen ESC driving 3 propellers.

| Experiment | Description |
|---|---|
| [Viewer demo](setup_v0/viewer_demo.md) | Runs the setup-v0 component nodes and sine agents, with optional browser visualization and Hydra vision-pipeline scaling sweeps. Supports simulation and hardware. |
| [Drag control](setup_v0/drag_control.md) | Closed-loop drag control (PPO, SAC, or Dreamer via `agent=`). Fixed 1 cylinder + 3 propellers. |
| [Open-loop optimization](setup_v0/open_loop_optimization.md) | Sine sweeps over the motor, the propellers, or both (`teams=motor_only \| prop_only \| motor_and_prop`). Grid solver only. |
| [Replay](setup_v0/replay.md) | Open-loop trajectory replay on any subset of {propellers, cylinder}. |

### Available experiments (setup v1)

Setup v1 experiments use CAN-connected cylinder or foil hardware, or the
USB multielementwing. Cylinder experiments use MyActuator motors and torque
measurements; foil experiments use KSTX06plus servos and a load cell.

| Experiment | Description |
|---|---|
| [Drag control](setup_v1/drag_control.md) | Drag control (PPO, SAC, Dreamer, or Pontryagin), 1-6 cylinders, 1-3 propellers |
| [Flow tracking](flow_tracking.md) | Run and review pinball flow tracking, or reproduce the ART of PIV flow estimator |
| [RL quieting](setup_v1/rl_quieting.md) | Dreamer controls 1-6 cylinders, rewarded by a configurable function of the camera's flow field (quantity, region, estimator) |
| [Open-loop optimization](setup_v1/open_loop_optimization.md) | Single- or multi-cylinder drag minimization/maximization with prescribed sinusoids; shared grid, Optuna, bilevel and BEACON solvers. |
| [Foil control](setup_v1/foil_control.md) | Foil pose searches for lift, drag or L/D fluctuations; reference measurements, repeatability runs and static holds. |
| [Multielementwing control](setup_v1/multielementwing_control.md) | Dreamer controls the pose of 2 to 4 active elements in steady flow to maximize lift-to-drag ratio. |
| [Replay](setup_v1/replay.md) | Open-loop trajectory replay on any subset of the CAN-bus motors. |

Each experiment has dedicated documentation with the setup-specific hardware table, Hydra config schema, and example commands.

To run any experiment in simulation:
```bash
FLOWGAMES_SIM=true uv run python -m experiments.<name>.setup_<version>.run
```

---

## 2. Config building tutorials

Build experiment configurations using these tutorials:

| Tutorial | Content |
|---|---|
| [Agent configuration](configs/agents.md) | Agent types, network architecture, dynamic configuration |
| [Network configuration](configs/network.md) | Inter-process communication setup |
| [Environment configuration](configs/environment.md) | Environment setup and topology |

---

## 3. Common change patterns

### Adding a new experiment

1. Create `src/experiments/<experiment_name>/setup_<version>/`.
2. Add `run.py`, `build_config.py`, `launcher_fns.py`, `reward_fns.py`.
3. Add `configs/` (network, agents, config groups); reuse hardware base YAMLs from `shared/configs/`.
4. Validate end-to-end in simulation: `FLOWGAMES_SIM=true uv run python -m experiments.<experiment_name>.setup_<version>.run`.

### Building reusable utilities

When adding new reward functions, agents, or other utilities:

- **Don't bury them in a single setup** -- if more than one experiment will use a utility, put it in `src/experiments/shared/`; if it is shared only across one experiment's setups, put it in that experiment's `shared/`.
- Use `functools.partial` to bind experiment-specific parameters (e.g., topic names, thresholds) at runtime.
- Place implementations in the appropriate module:
  - Rewards → `shared/rewards.py`
  - Data collection → `shared/data_collection.py`
  - Cross-experiment agents → `shared/agents/` (e.g. the sine agent)
  - Experiment-specific code → that experiment's `shared/` (e.g. `open_loop_optimization/shared/`'s solvers)
- Document parameterization so other experiments can reuse it.

### Adding a new observation or action filter

Filters live in goggles. Add the filter there, then reference it by name in the
`filters_config` YAML for any agent that should use it.
