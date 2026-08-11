# 🌊 FlowGames: multi-agent flow control software stack

```{toctree}
:maxdepth: 2
:hidden:

guides/architecture/overview
guides/architecture/environment
guides/architecture/communication
guides/architecture/wrappers
guides/architecture/subsystems
experiments/index
guides/observability
guides/manual-testing
guides/testing-protocol
guides/realtime
guides/development
```

**FlowGames** is the software stack that powers multi-agent flow control experiments on the water channel.

FlowGames decouples control agents, actuators, sensors, and flow-field estimation into separate processes, so a new control strategy or hardware component plugs into the existing stack.

---

## 🚀 Start here

| I want to... | Go to |
|---|---|
| 🗺️ navigate the codebase | [Overview](guides/architecture/overview.md) |
| 🔄 understand the environment lifecycle | [Environment](guides/architecture/environment.md) |
| 💬 understand agent-environment communication | [Communication](guides/architecture/communication.md) |
| 🎮 use FlowGames with Gym or Gymnasium | [Wrappers](guides/architecture/wrappers.md) |
| ⚙️ understand subsystems and nodes | [Subsystems](guides/architecture/subsystems.md) |
| 🌊 set up and run simulations | [Simulation guide](guides/simulation.md) |
| 🧪 run or create an experiment | [Experiments](experiments/index.md) |
| 📊 understand logging, metrics & W&B grouping | [Observability](guides/observability.md) |
| 🔧 install the machine / check each component | [Manual testing and installation](guides/manual-testing.md) |
| 🔬 run the end-to-end regression protocol (sim + hw) | [Testing protocol](guides/testing-protocol.md) |
| ⏱️ diagnose loop stalls / tune the machine | [Real-time tuning](guides/realtime.md) |
| 👨‍💻 contribute to the repository | [Development Guide](guides/development.md) |

---

## 🔗 Resources

**Website:** [activefluidcontrol.com](https://activefluidcontrol.com/)
**GitHub:** [antonioterpin/flowgames](https://github.com/antonioterpin/flowgames)

---

## 🙏 Citation

If you use FlowGames in your research, please cite our work. See the [citation page on activefluidcontrol.com](https://activefluidcontrol.com/cite) for the full BibTeX list and canonical wording.

The anchor citation is:

```bibtex
@article{terpin2025sparks,
  title   = {Sparks of human-like skills acquisition in modern artificial intelligence},
  author  = {Terpin, Antonio and D'Andrea, Raffaello},
  journal = {arXiv preprint arXiv:2512.08463},
  year    = {2025}
}
```

When citing specific software components (Flow Gym, SynthPix, etc.), include those citations as well--see the [citation page](https://activefluidcontrol.com/cite) for the complete list.

---

## 💬 Contact & contributing

Questions, bug reports, or want to contribute? Reach out to **Antonio Terpin**:

📧 [aterpin@ethz.ch](mailto:aterpin@ethz.ch)
🐙 [Open an issue or PR on GitHub](https://github.com/antonioterpin/flowgames)

---

## ⚡ Quick reference

Get from a fresh checkout to a running experiment:

```bash
# 1. Provision from a fresh checkout (add --extra cuda13, or --extra cuda12,
#    for GPU; --extra dev for the test/lint tooling)
uv sync

# 2. Run an experiment in simulation (no hardware required)
FLOWGAMES_SIM=true uv run python -m experiments.<name>.setup_<version>.run
```

Browse the available experiments and their `<version>`/`<name>` in the
[Experiments guide](experiments/index.md), and see the
[Simulation guide](guides/simulation.md) for how the simulation backend works.

Setting up a development environment instead? The test, lint, and type-check
commands live in the [Development Guide](guides/development.md).
