# 🌊 FlowBench: multi-agent flow control software stack

```{toctree}
:maxdepth: 2
:hidden:

guides/architecture/overview
guides/architecture/environment
guides/architecture/communication
guides/architecture/wrappers
guides/architecture/subsystems
experiments/index
guides/manual-testing
guides/development
```

**FlowBench** is the software stack that powers multi-agent flow control experiments on the water channel.

Built with modularity at its core, FlowBench decouples control agents, actuators, sensors, and flow-field estimation—making it easy to develop new control strategies, integrate hardware components, and iterate on designs. Everything is designed to be reproducible and extensible.

---

## 🚀 Start here

| I want to... | Go to |
|---|---|
| 🗺️ navigate the codebase | [Overview](guides/architecture/overview.md) |
| 🔄 understand the environment lifecycle | [Environment](guides/architecture/environment.md) |
| 💬 understand agent-environment communication | [Communication](guides/architecture/communication.md) |
| 🎮 use FlowBench with Gym or Gymnasium | [Wrappers](guides/architecture/wrappers.md) |
| ⚙️ understand subsystems and nodes | [Subsystems](guides/architecture/subsystems.md) |
| 🌊 set up and run simulations | [Simulation guide](guides/simulation.md) |
| 🧪 run or create an experiment | [Experiments](experiments/index.md) |
| 🔧 manually check the hardware setup | [Manual testing](guides/manual-testing.md) |
| 👨‍💻 contribute to the repository | [Development Guide](guides/development.md) |

---

## 🔗 Resources

**Website:** [activefluidcontrol.com](https://activefluidcontrol.com/)
**GitHub:** [antonioterpin/flowbench-sw](https://github.com/antonioterpin/flowbench-sw)

---

## 🙏 Citation

If you use FlowBench in your research, please cite our work. See the [citation page on activefluidcontrol.com](https://activefluidcontrol.com/cite) for the full BibTeX list and canonical wording.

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
🐙 [Open an issue or PR on GitHub](https://github.com/antonioterpin/flowbench-sw)

---

## ⚡ Quick reference

Get from a fresh checkout to a running experiment:

```bash
# 1. Install FlowBench
uv add flowbench            # or: uv add "flowbench[cuda]" for CUDA 12

# 2. Run an experiment in simulation (no hardware required)
FLOWBENCH_SIM=true uv run python -m src.experiments.setup_<version>.<name>.run
```

Browse the available experiments and their `<version>`/`<name>` in the
[Experiments guide](experiments/index.md), and see the
[Simulation guide](guides/simulation.md) for how the simulation backend works.

Setting up a development environment instead? The test, lint, and type-check
commands live in the [Development Guide](guides/development.md).
