# Viewer demo (setup v0)

The viewer demo runs the vision, Maxon cylinder, and torque-sensor nodes in a
`FlowGamesEnvironment`. A sinusoidal agent commands the cylinder, and the
browser [viewer](../../guides/architecture/subsystems.md) displays the resulting
signals.

Set `FLOWGAMES_SIM=true` to use simulated component backends; otherwise, the
demo uses the hardware backends.

Hydra parameters control vision-pipeline scaling sweeps. During these sweeps,
the motor and propeller sine agents continue to observe only torque.

## What the viewer shows

The `Source topic` column lists the bus topic cached by the environment for
each displayed value. The viewer reads these values through the agent interface
(see
[How it is wired](#how-it-is-wired)).

| Panel | Source topic | Content |
|---|---|---|
| `Images` | `/vision/images` | PIV image pair (MJPEG) |
| `Flow` | `/vision/flow` | Estimated flow, vorticity + quiver (MJPEG) |
| `Torque` | `/torque/value` | Torque reading (sliding-window plot) |
| `Maxon cylinder` | `/maxon/action`, `/maxon/feedback` | Agent's commanded speed vs. the actuator's feedback |

In simulation, the torque sensor publishes a sinusoidal signal, the camera
generates image pairs and an estimated field from a static vortex flow, and the
actuator feedback tracks the commanded speed. On hardware, the panels display
measurements from the configured devices.

## Running

Run the following commands from the repository root.

**Simulation** (no hardware is touched):

```bash
FLOWGAMES_SIM=true uv run python -m experiments.viewer_demo.setup_v0.run \
    viewer=true
```

**Hardware** (drives the real Maxon cylinder, torque sensor, and camera):

```bash
uv run python -m experiments.viewer_demo.setup_v0.run viewer=true
```

Then open <http://localhost:9925/>. The server binds `0.0.0.0`, so from another
machine — e.g. over **Tailscale** — use the host's IP: `http://<host-ip>:9925`.

Leave `viewer=false` (the default) to run the nodes and agents without the
browser viewer.

### Vision-pipeline scaling

```bash
FLOWGAMES_SIM=true uv run python -m experiments.viewer_demo.setup_v0.run \
    viewer=true image_shape=512 topic_hz=100 vision_mode=images_flow
```

The scaling axes are:

- `image_shape`: square resolution of the vision pipeline;
- `topic_hz`: camera, publication, torque, feedback, and sine-command rate;
  the viewer pull rate is derived from this value;
- `vision_mode`: `images`, `flow`, or `images_flow`;
- `vision_gpu`: GPU device used by the vision component;
- `log_full_s`: full-payload image/flow capture interval, or `null` to disable.

`image_shape` sets one resolution for every stage: the simulated camera
acquires at it, the flow estimator preprocesses to it, and the node publishes
image pairs and flow fields at it. In simulation no stage then rescales
another's output, so a run measures the pipeline at that resolution rather
than the cost of resizing between two. The value must be a multiple of 4,
which is the simulated camera's ROI step, and, when flow is estimated, at
least 152: the estimator's coarsest pyramid level is 1/8 of the input and must
still hold one 19-pixel matching patch.

Leaving `image_shape` unset runs the pipeline at `FLOWGAMES_VISION_RESOLUTION`
(256 unless it is exported) and keeps the shipped 64x64 published flow grid,
which the estimator's postprocessing resizes down to.

On hardware the camera acquires on its calibrated crop (1156x904 at the
calibrated offsets), which is a calibration result rather than a benchmark
knob; `image_shape` there sizes the estimator input and the published
payloads, and every stage rescales from the crop. The published image pair is
now bounded by that resolution on both backends: an unset `image_shape` on
hardware publishes 256x256 rather than the full 1156x904 crop.

Component rates are defined in the corresponding files under
`src/experiments/shared/configs/`. The `topic_hz` override sets the camera,
publication, torque, feedback, and command rates. The viewer pull rate is
derived from `topic_hz` with additional freshness headroom because each poll
can return at most one fresh sample per topic. The flow badge reports the
estimator's sustained publication rate.

In simulation, `ground_truth_flow=true` bypasses flow estimation and publishes
the camera's known flow field.

Hydra's multirun runs one job per combination of the listed values. The
following sweep therefore runs 3 resolutions x 3 rates x 3 modes = 27 jobs:

```bash
FLOWGAMES_SIM=true uv run python -m experiments.viewer_demo.setup_v0.run -m \
    image_shape=256,512,1024 \
    topic_hz=10,30,100 \
    vision_mode=images,flow,images_flow \
    n_episodes=1 max_steps_per_episode=300
```

Each Hydra job runs in a separate subprocess with isolated runtime ports and a
derived Goggles socket. If `GOGGLES_SOCKET` is set, its value is used as the
base socket path, unless it sits too deep for the kernel's Unix-socket path
limit, in which case the job takes a socket in the runtime directory instead.

Rate badges report per-topic arrivals at the environment. MJPEG rendering
remains approximately 30 fps, so its frame rate may differ from the displayed
topic rate.

### Verifying W&B logging

The viewer reads from its in-process buffer, while Goggles records metrics at
the source nodes and environment. To compare the local JSONL metrics with the
corresponding W&B run, enable W&B and run:

```bash
uv run python scripts/audit_wandb_parity.py
```

The script lists missing metric keys and exits with a nonzero status if
expected keys are absent.

```{note}
Use `Ctrl-C` or send `SIGTERM` to stop all component and viewer processes
cleanly. Do not send `SIGKILL`; child processes may remain running and retain
their ports.
```

## Setup v1: motor layouts

The setup-v1 demo drives MyActuator CAN motors.
`setup_v1/configs/motors.yaml` defines the installed cylinders, CAN IDs,
sinusoidal frequencies, propellers, and RPM values. The node configuration,
sine-agent parameters, and viewer panels are generated from this file.
`--cylinders N` runs the first N cylinders in the table (1–6) alongside the
configured propellers. The `--topic-hz N` option sets the vision, motor
feedback, and agent command rates and derives a viewer pull rate with additional
freshness headroom:

```bash
FLOWGAMES_SIM=true uv run python -m experiments.viewer_demo.setup_v1.run \
    --viewer --cylinders 6 --topic-hz 100
```

## How it is wired

`run.py` dispatches each Hydra job to `run_one.py`. The job passes the setup-v0
components and sine-agent configurations to `experiments.viewer_demo.common`,
which builds the network, environment configuration, and launcher registry.
`setup_v1` uses the same assembler with a different component list.

`viewer=true` adds a viewer entry to the agent configuration and registers
`launch_viewer_agent` as its launcher.

### The viewer is an agent

The viewer is registered as a regular agent, with the agent id `viewer` and its
own demo-level `AgentSpec`. Its `obs_spec` is the sorted union of every topic
named in the viewer YAML (image streams and panel series alike), and it is
declared `is_async=True`, which the assembler expands into `async_obs` and
`async_actions` on the environment's agent config.

### Environment-managed subscriptions

The assembler adds each viewer topic to the publishing component's
`observe_topics`. The environment subscribes to these topics, caches their
latest values, and returns them through `get_obs`. Action topics are cached when
the environment dispatches them. Because the viewer reads from the environment
cache, its polling rate cannot back-pressure publishers.

### Observation polling

The viewer calls `get_obs(agent_id)` at `pull_hz` and adds topics marked `fresh`
to its stream buffer. This prevents repeated cached values from affecting the
displayed rates. Flask serves the buffer to the browser, which refreshes at
`ui_hz`.

### Asynchronous agent behavior

The viewer does not call `perform_action` or advance an agent step counter.
`async_actions` excludes it from the synchronized action barrier, and
`async_obs` allows consecutive observation requests. It participates in
episode-transition and shutdown acknowledgment barriers. A `run_done=True`
response to `get_obs` terminates the viewer process.
[communication](../../guides/architecture/communication.md) and
[environment lifecycle](../../guides/architecture/environment.md).
