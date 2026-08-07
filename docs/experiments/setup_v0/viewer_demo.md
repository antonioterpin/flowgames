# Viewer demo (setup v0)

A minimal end-to-end demo: every component node (vision, the Maxon-driven
cylinder, the torque sensor) runs on the bus under a `FlowGamesEnvironment`
while a sinusoidal agent commands the cylinder, and the browser
[viewer](../../guides/architecture/subsystems.md) -- registered as one more,
non-acting agent -- pulls those signals back out of the environment and
displays them. The same command runs against simulation or hardware --
`FLOWGAMES_SIM` selects each node's backend -- so you can confirm the wiring
(bus, agent loop, viewer) in sim before touching the real setup.

It is intentionally not a full experiment (no reward, no reset sequence, no
Hydra): it streams, it does not optimize.

## What the viewer shows

The `Source topic` column names the bus topic each value originates from, not a
subscription the viewer holds: the environment subscribes and caches, and the
viewer reads through the agent interface (see
[How it is wired](#how-it-is-wired)).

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
FLOWGAMES_SIM=true uv run python -m experiments.viewer_demo.setup_v0.run --viewer
```

**Hardware** (drives the real Maxon cylinder, torque sensor, and camera):

```bash
uv run python -m experiments.viewer_demo.setup_v0.run --viewer
```

Then open <http://localhost:9925/>. The server binds `0.0.0.0`, so from another
machine — e.g. over **Tailscale** — use the host's IP: `http://<host-ip>:9925`.

Drop `--viewer` to run the nodes + agent without the browser viewer.

### Rate stress (`--topic-hz`)

```bash
FLOWGAMES_SIM=true uv run python -m experiments.viewer_demo.setup_v0.run \
    --viewer --topic-hz 100 --ground-truth-flow
```

Every component rate (torque sensor, Maxon feedback, published
image/flow rates) is an explicit value in that component's own config
under `src/experiments/shared/configs/`, so the same file paces a
hardware run. `--topic-hz` overrides **every** one of them with the given
value and raises the viewer's pull rate to match
(the env delivers at most one fresh sample per poll, so the pull loop must
out-pace the fastest topic). The flow badge then shows what the configured estimator
sustains at that demand — use this to verify whether the estimator can run
at a given frequency.

`--ground-truth-flow` (sim only) publishes the sim camera's known flow
directly — a zero-latency estimator — so the run measures the pipeline
rather than estimation compute.

The viewer's rate badges stay truthful at any rate: they measure the env's
per-topic arrival counts, not rendered frames — the MJPEG streams
deliberately render at a smooth ~30 fps while a 100 Hz badge reads 100 Hz.

### Verifying W&B logging

The viewer only reads its own in-process buffer; goggles logging happens at
the source nodes and the env. To prove nothing is missing after a change,
run the demo with `FLOWGAMES_USE_WANDB=true` and audit that every metric in
the run's local JSONL reached the matching W&B run:

```bash
uv run python scripts/audit_wandb_parity.py
```

It exits non-zero (listing the gaps) if any scope's keys are absent.

```{note}
Stop with `Ctrl-C` (or `kill`, i.e. `SIGTERM`); either triggers a graceful
shutdown that stops every component and viewer process. Avoid `kill -9`
(`SIGKILL`): it orphans the child processes, which then hold their ports.
```

## Setup v1: motor layouts

The v1 demo (`experiments.viewer_demo.setup_v1.run`) drives MyActuator CAN
motors instead of the Maxon/torque pair. Its motor layout — the installed
cylinder table (CAN ids and per-cylinder sinusoid frequencies), the
propellers, and the RPM values — lives in `setup_v1/configs/motors.yaml`;
the node config, the sine agent's per-motor parameters, and the viewer's
per-motor panels are all generated from it. `--cylinders N` runs the first
N cylinders of the table (1–6) alongside the configured propellers. Rates come from
each component's own config under `src/experiments/shared/configs/`; like
v0, `--topic-hz N` overrides them everywhere — both vision streams, motor
feedback, and the agent's command loop — and raises the viewer pull rate
to match:

```bash
FLOWGAMES_SIM=true uv run python -m experiments.viewer_demo.setup_v1.run \
    --viewer --cylinders 6 --topic-hz 100
```

## How it is wired

`run.py` is a thin entry point: it passes the v0 component list and the sine
agents (from `components.py`) to the shared assembler in
`experiments.viewer_demo.common`, which builds the network, the env config
(zero reward, no reset), and the launcher registry. `setup_v1` specializes the
same assembler with a different component list.

`--viewer` does not add a bus node: it appends one more entry to the agents
config and registers `launch_viewer_agent` as that agent's launcher.

### The viewer is an agent

The viewer is registered as a regular agent, with the agent id `viewer` and its
own demo-level `AgentSpec`. Its `obs_spec` is the sorted union of every topic
named in the viewer YAML (image streams and panel series alike), and it is
declared `is_async=True`, which the assembler expands into `async_obs` and
`async_actions` on the environment's agent config. Three properties follow, and
together they are why the viewer never blocks or perturbs the agents it
displays.

**It does not subscribe to the component bus.** `launch_viewer_agent` receives
the network config and discards it -- the viewer process is not a TinyROS node
at all. Instead, the assembler appends each viewer topic to the publishing
component's `observe_topics`, which subscribes the *environment* to it; the
environment caches the latest value per topic and serves it through `get_obs`.
Topics the environment publishes itself (the action topics) need no
subscription -- it caches them as it dispatches them, so an agent's command is
observable the same way a measurement is. Holding no subscription is what keeps
the viewer from ever back-pressuring a publisher: a slow viewer just pulls less
often and skips frames.

**It pulls its observations over the environment RPC.** Its loop calls
`get_obs(agent_id)` on a steady tick at `pull_hz` (30 Hz by default) and feeds
each delivery into the stream buffer, ingesting only the topics the environment
marked `fresh` so that re-polled values do not inflate the displayed per-stream
rates. The Flask layer re-serves that buffer to the browser, which refreshes on
its own schedule at `ui_hz`.

**It never acts.** The launcher never calls `perform_action` -- not even with
an empty `actions={}` dictionary. Async actions are not what make it
non-acting: that flag only keeps it out of the sync-action barrier. The viewer
is non-acting because its loop has no action step at all, and so it never
advances a step counter. Async observations keep it out of the observation
phase cycle as well, so it may request consecutive observations without
submitting anything in between -- which is exactly what a display loop does.

Those two flags exclude the viewer from the per-step barriers. No agent has a
command topic, so the viewer also never receives `reset`, `start_episode` /
`stop_episode`, or `stop`. It still takes part in the episode-transition and
shutdown acknowledgment barriers exactly like any other agent: a
`run_done=True` reply to one of its own `get_obs` calls is what ends the viewer
process. For the general semantics, see
[communication](../../guides/architecture/communication.md) and
[environment lifecycle](../../guides/architecture/environment.md).
