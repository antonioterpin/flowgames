# Image collection (setup v1)

Collect camera image pairs while the existing replay agent drives motors 8, 20,
2 and 6. Optical-flow and seeding-density estimation are always disabled.
The shared experiment lifecycle handles reset, finite episodes and safe shutdown.

## Configuration and launch

Run from the checkout root with the project environment installed:

```bash
FLOWGAMES_SIM=true uv run python \
  -m experiments.image_collection.setup_v1.run
```

`FLOWGAMES_SIM=true` selects simulation. For hardware, review motor limits,
directions and camera/laser settings, then run:

```bash
FLOWGAMES_SIM=false uv run python \
  -m experiments.image_collection.setup_v1.run
```

Configuration lives in `src/experiments/image_collection/setup_v1/configs/config.yaml`.
Use Hydra overrides for configuration:

- `trajectory.parameters.block_seconds=150`: four alternating A/B blocks,
  giving a derived episode duration of 600 seconds by default.
- `trajectory.parameters.rate_hz=30`: motor trajectory sampling and replay rate.
  Half-blocks must contain an integer number of samples.
- `execution.command_hz=30`: actual command pacing; defaults to the trajectory
  rate through interpolation but can be overridden independently.
- `recording.image_hz=3`: image-pair selection/logging frequency, independent of
  motor sampling and command pacing. This does not change camera trigger rate.
- `execution.n_episodes=1`: episode count.
- `viewer.enabled=true`: enable the optional viewer at <http://localhost:9925>.
- `logging.wandb=false`: disable W&B, which is enabled by default.
- `vision.image_height=256`, `vision.image_width=256`: shared output resolution
  for published and recorded images; camera acquisition is unchanged.
- `actuator.inter_frame_delay_s=0.0`: default delay between CAN frames.

W&B inherits the existing environment and FlowGames defaults;
`logging.wandb_mode` can explicitly select online, offline or disabled mode.
`FLOWGAMES_USE_WANDB=false` also disables its handler.

Propellers follow opposing triangular ramps, reversing direction each block.
The default sequence is A/B/A/B, with 150-second blocks and 75-second ramps
up and down. Motor 8 is negative in A and positive in B; motor 20 opposes it.
Cylinder 2 is effective in A and cylinder 6 in B. Their frequencies are 1.1 Hz
and 0.9 Hz respectively, each at 300 RPM amplitude. Propellers peak at 300 RPM,
with suppression spanning 50–210 RPM.

Cylinder sine phases advance continuously; the ineffective cylinder fades out
between `low_fraction` and `high_fraction` of peak propeller speed.
`trajectory.parameters` controls amplitudes, sine frequencies, effective cylinder
IDs and `prop_sign_a` (the first propeller’s sign in A blocks). Each entry in
`motors` supplies its ID, replay key (`name`), `max_rpm` normalization limit and
`role` (`cylinder` or `propeller`). Configure two motors of each role; amplitudes
and frequencies follow cylinder order, and the second propeller opposes the first.
The default effective-cylinder IDs interpolate from the motor configuration.
Default limits are configuration values, not hardware ratings. `vision` and
`actuator` accept shared component overrides; camera-only operation is enforced.

Episode duration derives from the four blocks. Before each episode, motors
are commanded to zero with a five-second settling interval. Interruption enters
the existing ordered shutdown; software cannot guarantee a motor stop after communication or process failure.

## Trajectory generation and reuse

Trajectories are generated automatically under
`results/image_collection/trajectories/<trajectory.name>.npz` by default.
Compatible files are reused; missing metadata, changed parameters or motor
mappings, or modified NPZ contents cause an error before components start.
Choose a new `trajectory.name`, or remove the existing NPZ and its
`.metadata.json` sidecar to regenerate it. Names contain letters, digits,
underscores or hyphens. Concurrent generation or regeneration during playback
is unsupported.

Use `logging.results_root=/tmp/image-collection` for separate output. Relative
result paths resolve from the original launch directory. Run configuration
snapshots and local Goggles logs live under `runs/<unique-run>/` within that
root; Hydra creates no separate output directory.

## Recording and dataset

Images default to 256 × 256. Resizing happens after acquisition and applies
to both publication and recording. Goggles stores the images as
`vision/image1` and `vision/image2`, alongside existing command/feedback logs.
The camera retains only its latest pair: acquisition, scheduling, logging
latency and shutdown can cause gaps or incomplete records. There is no durable
pair queue, drop accounting or lossless consecutive-pair guarantee.

Logs provide logging-time metadata, not camera-exposure/motor-application
synchronization. Replay uses monotonic elapsed time, so delayed commands can skip
trajectory samples. After the run finishes and logging is finalized,
`dataset.zip` is written inside the local
`runs/<run_id>/` directory (by default,
`results/image_collection/runs/<run_id>/dataset.zip`). The archive contains all
complete, unambiguous image pairs, `controls.csv`, `manifest.json`, and the exact
replay NPZ. Images are grouped by run ID, rather than fixed motor speeds.

Each CSV row associates a pair with the latest preceding logged command in its
episode and includes RPM commands for motors 2, 6, 8 and 20 using the executed
normalization limits. Missing or ambiguous annotations remain blank and carry
a status; absent application evidence is marked `application_unverified`.
Image and command logging timestamps are retained, without exposure-level
synchronization claims. Source images are read directly from local Goggles
storage, independently of W&B and `WANDB_DIR`.

Export errors propagate to the launcher. Export never removes source
recordings or overwrites an existing dataset. Interrupted runs retain their
recordings; if the lifecycle returns after graceful interruption, complete
available pairs can still be exported.

About 1,800 pairs are expected over 600 seconds at 3 Hz; scheduling and teardown
determine the actual count.
