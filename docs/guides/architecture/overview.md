# 🗺️ Architecture overview

Welcome to FlowGames! This is a high-level map of the codebase to help you get oriented on your first pass through the code.

**Goal**: Here you can find where all the key components live and understand the main tools/concepts used throughout the repo.

---

## 🏗️ Core architecture

FlowGames is built around a **central Environment node** that orchestrates all experiments.

**How it works**: The Environment node coordinates all agents, routes observations to the right agent, and sends actions to the right actuators. It's based on three configuration files:

- **Network config**: Tells TinyROS how components should talk to each other
- **Agent config**: Explains how to route observations and actions to each agent, and how to compute rewards
- **Environment config**: Lists which processes to start and how to reset the water channel between episodes

**Important keywords/tools**:

- **Environment**: The orchestrator--central node that manages everything
- **Settings**: Two env vars (`FLOWGAMES_SIM`, `FLOWGAMES_DEBUG`) control sim/hardware mode and verbosity
- **Components**: Base classes for all hardware and simulation nodes; handle lifecycle and communication
- **TinyROS**: RPC messaging library for inter-process communication ([GitHub](https://github.com/antonioterpin/tinyros))
- **Goggles**: Observability tool--handles experiment logging (console, files) and stores metrics on WandB ([GitHub](https://github.com/antonioterpin/goggles))

---

## 📁 Repository layout

```text
src/
  flowgames/                      # Core library package
    agents/                       # Agent configuration
    environment/                  # Main node, FSM, and lifecycle management
    actuation/                    # Motor and propeller control
    vision/                       # Camera capture and flow estimation
    torque/                       # Torque/drag sensing
    loadcell/                     # Lift/drag load cell (CAN, simulated)
    aux_nodes/                    # Auxiliary processing nodes
    viewer/                       # Live streaming
    run_viewer/                   # Charts of saved runs (log.jsonl, media)
    dashboard/                    # Hardware dashboard web app
    sim_water_channel/            # Physics simulation node

  experiments/                    # Concrete experimental setups (not part of
                                  # the library)
    drag_control/                 # Closed-loop drag control (PPO / Dreamer)
      shared/                     #   shared agents, rewards, filters
      setup_v0/                   #   version-0 physical setup
      setup_v1/                   #   version-1 physical setup
    open_loop_optimization/       # Open-loop sine-sweep optimisation (same
                                  # shared/setup_v0/setup_v1 layout)
    rl_quieting/                  # Image-reward cylinder control (Dreamer;
                                  # shared/ rewards + setup_v1)
    replay/                       # Trajectory replay (same layout)
    viewer_demo/                  # Live-viewer demo (same layout)
    shared/                       # Configs and helpers shared across all
      agents/                     # Reusable FlowGames-side agent integrations
                                  # built on generic FlowGames contracts
                                  # (PPO, SAC, SB3, Dreamer, sine)

third_party/
  dreamerv3/                      # DreamerV3 fork, a git submodule; the
                                  # FlowGames glue lives in
                                  # experiments/shared/agents/dreamer

tests/
  units/                          # Fast, isolated unit tests (environment, FSM,
                                  # sim, hw, vision, ...)
  node_validation/                # Node-level validation tests
  sim_diagnostics/                # Simulation diagnostics
  hw_diagnostics/                 # Manual hardware bring-up scripts
  soak/                           # Long-running soak tests
  support/                        # Shared test helpers and fixtures

docs/
  agents/                         # Agent design and configuration
  experiments/                    # Experiment documentation by setup
  guides/
    architecture/                 # Description of code structure, design
                                  # patterns
    launchers/                    # Launcher scripts and operational entry
                                  # points
  hw_diagnostics/                 # User guides for hardware diagnostic scripts
  standards/                      # Coding standards (one file per topic)
  tests/                          # Test suite documentation
  workflows/                      # Step-by-step task workflows
```

See [subsystems.md](subsystems.md) for the full layout of `actuation/`, `vision/`, `torque/`, and other subsystems. See [experiments](../../experiments/index.md) for the experiments structure.

---

## 🔗 Next steps

| Topic | Document |
|---|---|
| 🎯 Environment lifecycle (init, FSM, reset, shutdown) | [environment.md](environment.md) |
| 💬 Agent-environment communication and sync modes | [communication.md](communication.md) |
| 🎮 Gym / Gymnasium wrapper API | [wrappers.md](wrappers.md) |
| ⚙️ Subsystems and nodes | [subsystems.md](subsystems.md) |
| 🧪 Running and creating experiments | [experiments](../../experiments/index.md) |
| 🛠️ Development setup and PR workflow | [development.md](../development.md) |
