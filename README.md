<p align="center">
  <a href="https://activefluidcontrol.com">
    <img src="https://activefluidcontrol.com/images/hero/home-hero.svg" alt="Active Fluid Control water channel — cylinder wake" width="100%">
  </a>
</p>

<h1 align="center">FlowBench</h1>

<p align="center">
  <em>The software stack that runs the Active Fluid Control tabletop water channel.</em><br>
  Real data, not CFD — one real-time loop over sensors, actuators, flow-field estimators, and control agents.
</p>

<p align="center">
  <a href="https://www.arxiv.org/abs/2512.08463"><img src="https://img.shields.io/badge/arXiv-2512.08463-b31b1b?style=flat&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://github.com/antonioterpin/flowgames/actions/workflows/test.yaml"><img src="https://github.com/antonioterpin/flowgames/actions/workflows/test.yaml/badge.svg" alt="Tests"></a>
  <a href="https://codecov.io/gh/antonioterpin/flowgames"><img src="https://codecov.io/gh/antonioterpin/flowgames/graph/badge.svg?token=J49B8TFDSM" alt="codecov"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+"></a>
  <a href="https://github.com/astral-sh/uv"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json" alt="uv"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

<p align="center">
  <a href="https://activefluidcontrol.com/software"><b>Documentation</b></a> ·
  <a href="https://activefluidcontrol.com"><b>Website</b></a> ·
  <a href="https://github.com/antonioterpin/flowbench-hw"><b>Hardware</b></a> ·
  <a href="https://activefluidcontrol.com/cite"><b>Cite</b></a>
</p>

---

FlowBench is an abstract interface to the **tabletop water channel** from
[Terpin & D'Andrea, 2025](https://arxiv.org/abs/2512.08463) for fluids control
research, built for single- and multi-agent experiments. It orchestrates
sensors, actuators, flow-field estimators, and bluff-body control agents behind
one real-time loop, so you can focus on the **design, training, and deployment
of control algorithms**.

## Install

```bash
uv add flowgames            # or: uv add "flowgames[cuda12]" for CUDA 12 (cuda13 also available)
```

Developing FlowBench itself? See the
[Contributing Guide](./CONTRIBUTING.md) for the full setup.

## Same interface for hardware and simulation

FlowBench ships two interchangeable backends — `hardware` for deployment and
`simulation` for testing control algorithms. Select the backend with an
environment variable (e.g. via a `.env` file):

```bash
FLOWBENCH_SIM=true          # swap every hardware module for its sim counterpart on import
```

## Documentation

Full guides — architecture, simulation, experiments, and hardware diagnostics —
live at **[activefluidcontrol.com](https://activefluidcontrol.com/software)**.
The hardware itself (CAD, schematics, BOM, assembly) lives in the separate
[flowbench-hw](https://github.com/antonioterpin/flowbench-hw) repository.

## Citation

If you use FlowBench in your research, please cite our work. See the
[citation page](https://activefluidcontrol.com/cite) for the full list and
canonical wording. The anchor citation is:

```bibtex
@article{terpin2025sparks,
  title   = {Sparks of human-like skills acquisition in modern artificial intelligence},
  author  = {Terpin, Antonio and D'Andrea, Raffaello},
  journal = {arXiv preprint arXiv:2512.08463},
  year    = {2025}
}
```

## Contributing

Contributions are welcome — see the [Contributing Guide](./CONTRIBUTING.md) for
workflow, code style, testing, and commit conventions.

## License

MIT — see [LICENSE](./LICENSE).
