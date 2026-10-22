# Viewer demo (setup v0)

The viewer demo runs the vision, Maxon cylinder, and torque-sensor nodes in a
`FlowGamesEnvironment`. A sinusoidal agent commands the cylinder, and the
browser [viewer](../../guides/architecture/subsystems.md) displays the resulting
signals.

Set `FLOWGAMES_SIM=true` to use simulated component backends; otherwise, the
demo uses the hardware backends.

The motor and propeller agents are open loop, so the
[environment clock](../../guides/architecture/environment.md#environment-clock)
paces them exactly as it does in
[open-loop optimization](open_loop_optimization.md): each agent steps on a
fresh tick and samples its sine at the published simulated time. Hydra
parameters control vision-pipeline scaling sweeps.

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
machine -- e.g. over **Tailscale** -- use the host's IP: `http://<host-ip>:9925`.

Leave `viewer=false` (the default) to run the nodes and agents without the
browser viewer.

### Vision-pipeline scaling

Every shape the vision node runs at is one of its own config keys, so a
resolution is set by overriding those keys -- no dedicated knob. The keys
are declared in the demo's `vision` section (null keeps the shared config's
value):

- `vision.camera_config.sim_config.image_shape`: `[height, width]` the
  simulated camera acquires; the published image pair follows it;
- `vision.flow_input_height` / `vision.flow_input_width`: the frame the flow
  estimator runs on;
- `vision.flow_height` / `vision.flow_width`: the published flow grid;
- `vision.publish.image` / `vision.publish.flow`: which products the run
  publishes (the viewer shows the streams that are published);
- `vision.gpu`: GPU device used by the vision component.

A single run at 512x512 through the whole pipeline -- acquisition,
estimation, and both published payloads:

```bash
FLOWGAMES_SIM=true uv run python -m experiments.viewer_demo.setup_v0.run \
    viewer=true topic_hz=100 \
    'vision.camera_config.sim_config.image_shape=[512,512]' \
    vision.flow_input_height=512 vision.flow_input_width=512 \
    vision.flow_height=512 vision.flow_width=512
```

Leaving a key at null keeps the shared value, so overriding only the
acquisition shape measures a larger camera against the estimator's
configured input. Hydra's multirun runs one job per combination of the
listed values; three acquisition shapes against three rates is nine jobs:

```bash
FLOWGAMES_SIM=true uv run python -m experiments.viewer_demo.setup_v0.run -m \
    'vision.camera_config.sim_config.image_shape=[256,256],[512,512],[1024,1024]' \
    topic_hz=10,30,100 \
    n_episodes=1 max_steps_per_episode=300
```

The remaining run-level knobs each mean one thing:

- `topic_hz`: the rate every publisher, command loop, and the environment
  clock run at;
- `ground_truth_flow`: serve the simulated camera's known flow instead of
  estimating (simulation only; the vision node rejects it on hardware);
- `log_full_s`: full-payload capture interval for the published streams, or
  `null` to disable.

On hardware the camera acquires on the crop its calibration produced, which
is a calibration result rather than a benchmark knob; the shape keys after
the camera apply unchanged.

The `topic_hz` override sets the camera, publication, torque, feedback, and
command rates, and the environment clock ticks with them. The viewer pull
rate is derived from `topic_hz` with additional freshness headroom because
each poll can return at most one fresh sample per topic. The flow badge
reports the estimator's sustained publication rate.

Rate badges report per-topic arrivals at the environment, while the MJPEG
streams render at their own rate, so the two differ.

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
`--cylinders N` runs the first N cylinders in the table (1-6) alongside the
configured propellers. When the ids on the bus differ from the checked-in
table, `--cylinder-ids` and `--propeller-ids` (comma-separated CAN ids)
replace the id tables themselves; the sinusoid frequencies are assigned to
the given cylinders by position from the configured table. The `--topic-hz N`
option sets the vision, motor feedback, and agent command rates and derives a
viewer pull rate with additional freshness headroom:

```bash
FLOWGAMES_SIM=true uv run python -m experiments.viewer_demo.setup_v1.run \
    --viewer --cylinders 6 --topic-hz 100 \
    'motors.cylinder_ids=[1,2,3,4,5,6]' \
    'motors.cylinder_freqs_hz=[0.5,0.6,0.7,0.8,0.9,1.0]' \
    'motors.cylinder_sine_rpm=[150,150,150,150,150,150]'

# A bus whose motors are not flashed as the table expects (two cylinders
# on ids 4 and 6, propellers on 21 and 22):
FLOWGAMES_SIM=true uv run python -m experiments.viewer_demo.setup_v1.run \
    --viewer --cylinders 2 --cylinder-ids 4,6 --propeller-ids 21,22 \
    'motors.cylinder_freqs_hz=[0.5,1.0]' \
    'motors.cylinder_sine_rpm=[150,150]'
```

## How it is wired

`run.py` dispatches each Hydra job to `run_one.py`. The job passes the setup-v0
components and sine-agent configurations to `experiments.viewer_demo.shared`,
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
