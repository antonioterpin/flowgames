# 🧪 Experiments

This document describes the experiment structure, how to run experiments, and common change patterns.


```{toctree}
:maxdepth: 2
:hidden:

configs/agents
configs/network
configs/environment
setup_v0/viewer_demo
setup_v0/drag_control
setup_v0/open_loop_optimization
setup_v0/replay
setup_v1/drag_control
setup_v1/open_loop_optimization
setup_v1/replay
```

---

## 1. Experiment structure

> [!NOTE]
> **Experiments not part of library**: Experiments are not part of the `flowgames` library. They import and configure it for a specific physical setup.

### Shared utilities (`experiments/common/`)

| Module | Content |
|---|---|
| `agents/dreamer/` | DreamerV3 agent: embodied framework integration, ninjax/JAX |
| `agents/ppo/` | PPO agent via Stable Baselines 3 |
| `agents/sine.py` | Open-loop sinusoidal reference agent (for system identification) |
| `agents/replay/` | Replay agent for open-loop trajectory execution |
| `viewer_demo/` | Setup-agnostic assembler for the [viewer demo](setup_v0/viewer_demo.md) (network, env, agents) |
| `experiment_lifecycle` | Shared experiment runner: environment setup, shutdown coordination |
| `data_collection.py` | Utilities for collecting offline datasets |
| `filters.py` | Shared filter-bank configurations |
| `rewards.py` | Shared reward function implementations |

### Which setup?

| Setup | Hardware | Pick when |
|---|---|---|
| `setup_v0` | Serial: Maxon EPOS2 cylinder motor + Apisqueen ESC (3 propellers) | Running on the legacy rig. Fixed hardware layout, no per-motor CAN addressing. |
| `setup_v1` | CAN: MyActuator motors (1–6 cylinders, 1–3 propellers) | Running on the CAN rig. Supports dynamic motor layouts and adversarial / multi-team sweeps. |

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
| `reward_fns.py` | `functools.partial` bindings of `common/rewards.py` onto topics |
| `configs/config.yaml` | Hydra root; declares default config groups |
| `configs/<group>/*.yaml` | Selectable options (e.g. `agent/ppo.yaml`, `teams/motor_only.yaml`) |
| `configs/network.py` | Network topology (nodes, topics, connections) — Python module |
| `configs/agents.py` | Agent configurations — Python module |

Shared hardware YAMLs (`apisqueen.yaml`, `maxon.yaml`, `myactuator.yaml`, `torque_sensor.yaml`, `cylinders/`, `propellers/`) live in `experiments/common/configs/` and are resolved through Hydra's `pkg://experiments.common.configs` searchpath.

> [!NOTE]
> **Grid-based experiments**: Open-loop optimization experiments use a different layout with `base_configs.py`, `evaluator.py`, and solver-specific runners instead of the agent-driven layout.

### Available experiments (setup v0)

v0's cylinder motor is a single Maxon EPOS2 on serial (no per-ID addressing), so v0 cannot do the richer adversarial / multi-team sweeps v1 supports.

| Experiment | Description |
|---|---|
| [Viewer demo](setup_v0/viewer_demo.md) | Minimal end-to-end demo: all nodes on the bus + a sine agent, streamed to the browser viewer. Runs in sim or on hardware. |
| [Drag control](setup_v0/drag_control.md) | Closed-loop drag control (PPO or Dreamer via `agent=`). Fixed 1 cylinder + 3 propellers. |
| [Open-loop optimization](setup_v0/open_loop_optimization.md) | Sine sweeps over the motor, the propellers, or both (`teams=motor_only \| prop_only \| motor_and_prop`). Grid solver only. |
| [Replay](setup_v0/replay.md) | Open-loop trajectory replay on any subset of {propellers, cylinder}. |

### Available experiments (setup v1)

Setup v1 uses MyActuator CAN-bus motors (1–6 cylinders, 1–3 propellers).

| Experiment | Description |
|---|---|
| [Drag control](setup_v1/drag_control.md) | Closed-loop drag control (PPO or Dreamer), 1–6 cylinders, 1–3 propellers |
| [Open-loop optimization](setup_v1/open_loop_optimization.md) | Open-loop team optimization with grid / optuna / nested-optuna / grid×optuna solvers |
| [Replay](setup_v1/replay.md) | Open-loop trajectory replay on any subset of the CAN-bus motors. |

Each experiment has dedicated documentation with the setup-specific hardware table, Hydra config schema, and example commands.

To run any experiment in simulation:
```bash
FLOWGAMES_SIM=true uv run python -m experiments.setup_<version>.<name>.run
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

1. Create `src/experiments/setup_<version>/<experiment_name>/`.
2. Add `run.py`, `build_config.py`, `launcher_fns.py`, `reward_fns.py`.
3. Add `configs/` with YAML files for each hardware component.
4. Validate end-to-end in simulation: `FLOWGAMES_SIM=true uv run python -m experiments.setup_<version>.<experiment_name>.run`.

### Building reusable utilities

When adding new reward functions, agents, or other utilities:

- **Don't add them to a single experiment** — build them in `src/experiments/common/` so they can be reused across multiple setups and experiments.
- Use `functools.partial` to bind experiment-specific parameters (e.g., topic names, thresholds) at runtime.
- Place implementations in the appropriate module:
  - Rewards → `common/rewards.py`
  - Filters → `common/filters.py`
  - Agents → `common/agents/<agent_name>/`
  - Data collection → `common/data_collection.py`
- Document parameterization so other experiments can reuse it.

### Adding a new observation or action filter

Filters live in goggles. Add the filter there, then reference it by name in the
`filters_config` YAML for any agent that should use it.
