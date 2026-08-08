# Vision pipeline scaling (setup v0)

This experiment stresses the complete setup-v0 vision and control pipeline
while varying vision payload size, topic rate, and agent observation mode. It
runs the normal `FlowGamesEnvironment`, simulated water channel and torque
path, Maxon cylinder and propeller actuation, camera and optional optical-flow
estimator, sine agents, logging, episode resets, and shutdown lifecycle. It is
not an isolated camera benchmark and has no solver or optimization objective.
The entry point is
`experiments.vision_pipeline_scaling.setup_v0.run`.

## Scaling axes

The root Hydra config exposes four main axes:

| Option | Default | Meaning |
|---|---:|---|
| `image_shape` | `256` | Height and width of each published square image and flow payload |
| `topic_hz` | `30.0` | Common experiment publication and control rate |
| `vision_mode` | `images_flow` | Vision payloads delivered to both agents |
| `vision_gpu` | `0` | GPU device used by the vision component and flow estimator |

`vision_mode` accepts:

- `images`--publish images and deliver `vision.images` to both agents; do not
  compute or publish flow.
- `flow`--acquire images internally to compute flow, but publish and deliver
  only `vision.flow` to both agents.
- `images_flow`--publish and deliver both `vision.images` and `vision.flow` to
  both agents.

## Resolution pipeline

`image_shape` controls the payload transported out of the vision component;
it does not change every internal resolution:

| Stage | Resolution |
|---|---|
| SynthPix / raw simulated acquisition | `1024 x 1024` |
| Flow-estimator preprocessing | `256 x 256` |
| Published image payload | `image_shape x image_shape` |
| Published flow payload | `image_shape x image_shape` |

## Rates

`topic_hz` is the single experiment rate. It is applied to image and flow
publication, the simulated camera frame rate, torque publication, actuator
feedback, and both sine agents' command cadence.

The viewer pull rate is derived from `topic_hz` using `pull_hz_for(...)`.
Browser rendering remains independently paced by `ui_hz`; it does not limit
topic ingestion.

## Agents and control

The experiment runs two shared sine agents: one commands the Maxon cylinder
and one commands the three propellers. Both agents receive exactly the vision
topics selected by `vision_mode` through the normal
vision process -> environment -> agent observation path.

The shared sine policy intentionally ignores the observation values when it
calculates an action. Control behavior
therefore stays simple while vision load can affect and be measured against
the rest of the pipeline.

## Running

From the repository root, this runs the default `256 x 256`, `30 Hz`,
`images_flow` configuration in simulation with the browser viewer:

```bash
FLOWGAMES_SIM=true \
    GOGGLES_SOCKET=/run/user/$UID/gg-vision-scaling-v0.sock \
    uv run python -m experiments.vision_pipeline_scaling.setup_v0.run \
    image_shape=256 topic_hz=30 vision_mode=images_flow viewer=true
```

Then open <http://localhost:9925/>. The viewer shows the selected image and/or
flow streams together with filtered torque, cylinder command and feedback,
and propeller commands. Set `viewer=false` (the default) to run the same
pipeline without the browser process. Stop the experiment with `Ctrl-C` for
the normal coordinated shutdown.

The server binds `0.0.0.0`, so from another machine--for example over
**Tailscale**--open `http://<host-ip>:9925`. Over SSH, forward the port and
open <http://localhost:9925/> locally:

```bash
ssh -L 9925:localhost:9925 <user>@<experiment-host>
```

### GPU override

Select another vision GPU with a normal Hydra override:

```bash
FLOWGAMES_SIM=true uv run python -m \
    experiments.vision_pipeline_scaling.setup_v0.run \
    vision_gpu=1 image_shape=256 topic_hz=30 \
    vision_mode=images_flow viewer=true
```

No availability or fallback check is performed; `vision_gpu` is passed to the
vision component as configured.

### W&B logging

Like open-loop optimization, this experiment leaves W&B enabled through the
normal environment default. `WANDB_MODE` selects online, offline, or disabled client behavior,
and `FLOWGAMES_WANDB_PROJECT` selects the project. The vision component uses
its existing full-payload logging configuration:

```bash
FLOWGAMES_SIM=true WANDB_MODE=online \
    FLOWGAMES_WANDB_PROJECT=flowgames \
    GOGGLES_SOCKET=/run/user/$UID/gg-vision-scaling-v0.sock \
    uv run python -m experiments.vision_pipeline_scaling.setup_v0.run \
    image_shape=256 topic_hz=30 vision_mode=images_flow viewer=true
```

`log_full_s` controls the period for full selected image/flow payload logs;
the default is `1.0` second. Set it to `null` to disable full-payload logging.
The selected mode decides which media are published, displayed, and eligible
for full-payload logging.

Training run names include every scaling axis needed to identify a run. For
the example above, the name has the form
`vision_scaling_v0_shape256_hz30_images_flow_<timestamp>`.

Hydra writes single-run output under
`results/experiments/vision_pipeline_scaling_v0/<timestamp>/` and multirun
output under a timestamped `multirun_*` directory beside it.

## Full scaling multirun

The intended matrix contains 27 configurations: three payload sizes, three
rates, and three observation modes.

```bash
FLOWGAMES_SIM=true uv run python -m \
    experiments.vision_pipeline_scaling.setup_v0.run -m \
    image_shape=16,256,1024 \
    topic_hz=10,30,100 \
    vision_mode=images,flow,images_flow
```

Add `vision_gpu=<device>` to select a GPU for every job. Add `viewer=true`
only when interactively inspecting a single job: concurrent multirun jobs
would otherwise compete for the same viewer port.
