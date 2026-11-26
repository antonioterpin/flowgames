# Pressure-channel regulation

Suppress horizontal flow between stationary no-slip walls with one broad
force and a bounded array of local forces. Pressure pulses disturb the flow.
A fixed PI controller receives only the estimated velocity profile. The
simulator integrates particle displacements and renders consecutive images.

The water configuration uses a 0.5 m square image area, 20 local actuators,
50 Hz control, and 12 s episodes. Physics advances in 2 ms substeps. The
simulation is action-paced: estimator compilation or recording delays do not
advance physical time or skip measurements. The first image pair is unforced.
Each later pair measures the response to the preceding command.

## Run

```bash
FLOWGAMES_SIM=true CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 \
  uv run python -m experiments.pressure_channel.run \
  output=results/pressure_channel/water seeds='[0,10,20]'
```

Choose an unused output directory. Physical parameters, seeding, control gains,
and the estimator can be overridden in the configuration. For example,
`camera.density=0.2` changes the particle density to 0.2 particles per pixel.

The dependency lock pins public FlowGym PR #105, including antialiased DIS
pyramids. Use this revision for both timing and inference.

`estimator` is a FlowGym estimator configuration. It can describe a fixed DIS
configuration or a trained ART of PIV estimator, including its `load_from`
checkpoint and matching configuration. Both use the same image-pair API and
controller. No estimation algorithm is implemented in this experiment.

```bash
FLOWGAMES_SIM=true CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 \
  uv run python -m experiments.pressure_channel.run estimator=art \
  estimator.load_from=/path/to/checkpoints/2250 \
  estimator.config.estimators_list_path=/path/to/estimators.yaml \
  output=results/pressure_channel/art
```

The ART configuration specifies the study's two-layer encoder and classifier
head. Change `estimator.config.router_config` when using another architecture.

## Recordings

Each seed has its own directory. `recording_stride=50` saves image pairs
and flow fields every 50 control steps while retaining all numerical metrics.
The default, 1, records every pair. `images/frame_0.png` is the first exposure;
`frame_k.png` completes pair `k`. `vector_fields/truth_k.npy` contains exact
material displacement, and `estimate_k.npy` contains its reconstruction, both
in source-image pixels in x/y order. Divide by `camera.size / task.length *
task.cadence` to obtain velocity in m/s.

The metric stream records the command, measured feedback, AEPE, and subsequent
true RMS response. The episode artifact records the configuration and sampled
pressure schedule. The summary records time within tolerance, normalized
control effort, control cost, and final settling. Exact flow is used for
scoring only, not by the feedback controller.
