<p align="center">
  <a href="https://activefluidcontrol.com">
    <img src="https://activefluidcontrol.com/images/og/default.jpg" alt="Active Fluid Control water channel — dye flow around a bluff body" width="100%">
  </a>
</p>

<h1 align="center">
  FlowGames&nbsp;&nbsp;<picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-white.svg">
    <img src="https://activefluidcontrol.com/images/logo.svg" alt="FlowGames logo" height="34" align="center">
  </picture>
</h1>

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
  <a href="https://activefluidcontrol.com/hardware"><b>Hardware</b></a> ·
  <a href="https://activefluidcontrol.com/cite"><b>Cite</b></a>
</p>

---

FlowGames is an abstract interface to the **tabletop water channel** from
[Terpin & D'Andrea, 2025](https://arxiv.org/abs/2512.08463) for fluids control
research, built for single- and multi-agent experiments. It orchestrates
sensors, actuators, flow-field estimators, and bluff-body control agents behind
one real-time loop, so you can focus on the **design, training, and deployment
of control algorithms**.

## Install

```bash
git clone --recurse-submodules https://github.com/antonioterpin/flowgames.git
cd flowgames
uv sync                      # add --extra cuda13 (or --extra cuda12) for GPU
                             # support
```

This is everything simulation needs. **Installing the physical machine?**
Follow [manual testing and installation](docs/guides/manual-testing.md):
its §0 adds the vendor drivers (Kvaser CAN, Maxon EPOS -- one checked-in
script each) and `local.yaml`, the git-ignored overlay identifying *your*
water channel (walkthrough in
[local configuration](docs/hw_diagnostics/local-config.md)).

Developing FlowGames itself? See the
[Contributing Guide](docs/guides/contributing.md) for the full setup.

Hardware tools have [documented command shorthands](docs/hw_diagnostics/index.md#command-shorthands),
for example `uv run --no-sync flowgames-gsv-amplifiers` and
`uv run --no-sync flowgames-torque --help`.

### USB permissions for manual testing (Linux)

If a non-root user encounters permission errors accessing USB devices during
manual testing, run the following commands to install and reload udev rules.
These rules grant all local users read and write access to USB devices and
`ttyUSB*` / `ttyACM*` serial devices:

```bash
sudo tee /etc/udev/rules.d/99-usb-all-users.rules >/dev/null <<'EOF'
SUBSYSTEM=="tty", KERNEL=="ttyUSB[0-9]*", MODE="0666"
SUBSYSTEM=="tty", KERNEL=="ttyACM[0-9]*", MODE="0666"
SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", MODE="0666"
EOF

sudo udevadm control --reload-rules
sudo udevadm trigger
```

## Same interface for hardware and simulation

FlowGames ships two interchangeable backends — `hardware` for deployment and
`simulation` for testing control algorithms. Select the backend with an
environment variable (e.g. via a `.env` file):

```bash
FLOWGAMES_SIM=true          # swap every hardware module for its sim counterpart
                            # on import
```

## Documentation

Full guides — architecture, simulation, experiments, and hardware diagnostics —
live at **[activefluidcontrol.com](https://activefluidcontrol.com/software)**.
The water channel hardware (CAD, schematics, BOM, assembly) is documented at
**[activefluidcontrol.com/hardware](https://activefluidcontrol.com/hardware)** —
builds [v0](https://activefluidcontrol.com/hardware/v0) and
[v1](https://activefluidcontrol.com/hardware/v1).

## Citation

If you use FlowGames in your research, please cite our work. See the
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

Contributions are welcome — see the [Contributing Guide](docs/guides/contributing.md) for
workflow, code style, testing, and commit conventions.

## License

MIT — see [LICENSE](./LICENSE).
