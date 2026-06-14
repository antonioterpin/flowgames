# Viewer demo (setup v0)

A minimal end-to-end demo: every component node (vision, the Maxon-driven
cylinder, the torque sensor) runs on the bus under a `FlowGamesEnvironment`
while a sinusoidal agent commands the cylinder, and the browser
[viewer](../../guides/architecture/subsystems.md) taps the bus to show what is
flowing through it. The same command runs against simulation or hardware —
`FLOWGAMES_SIM` selects each node's backend — so you can confirm the wiring
(bus, agent loop, viewer) in sim before touching the real setup.

It is intentionally not a full experiment (no reward, no reset sequence, no
Hydra): it streams, it does not optimize.

## What the viewer shows

| Panel | Source topic | Content |
|---|---|---|
| `Images` | `/vision/images` | PIV image pair (MJPEG) |
| `Flow` | `/vision/flow` | Estimated flow, vorticity + quiver (MJPEG) |
| `Torque` | `/torque/value` | Torque reading (sliding-window plot) |
| `Maxon cylinder` | `/maxon/action`, `/maxon/feedback` | Agent's commanded speed vs. the actuator's feedback |

In sim the torque sensor emits a sine, the simulated camera turns a static
vortex flow into images + an estimated field, and the actuator tracks the
agent's command (so commanded and feedback overlap). On hardware the same
panels show the real signals.

## Running

From the repository root.

**Simulation** (no hardware is touched):

```bash
FLOWGAMES_SIM=true uv run python -m experiments.setup_v0.viewer_demo.run --viewer
```

**Hardware** (drives the real Maxon cylinder, torque sensor, and camera):

```bash
uv run python -m experiments.setup_v0.viewer_demo.run --viewer
```

Then open <http://localhost:9925/>. The server binds `0.0.0.0`, so from another
machine — e.g. over **Tailscale** — use the host's IP: `http://<host-ip>:9925`.

Drop `--viewer` to run the nodes + agent without the browser viewer.

```{note}
Stop with `Ctrl-C` (or `kill`, i.e. `SIGTERM`); either triggers a graceful
shutdown that stops every component and viewer process. Avoid `kill -9`
(`SIGKILL`): it orphans the child processes, which then hold their ports.
```

## How it is wired

`run.py` is a thin entry point: it passes the v0 component list and the sine
agent (from `components.py`) to the shared assembler in
`experiments.common.viewer_demo`, which builds the network, the env config
(zero reward, no reset), and the launcher registry. `--viewer` adds the viewer
node via `enable_viewer`, which subscribes it to each panel's topic. `setup_v1`
specializes the same assembler with a different component list.
