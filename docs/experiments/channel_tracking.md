# Simulated channel-flow tracking

A PI controller regulates streamwise flow in a conducting liquid through an
array of independently commanded actuators. Feedback comes from image-pair
estimates. The study compares retuning a fixed DIS configuration with selecting
an estimator library and training ART of PIV as new recordings accumulate.

## Physical model and observations

The velocity is `v(y, z, t) e_x`, independent of the streamwise coordinate `x`.
It satisfies

```text
dv/dt = nu (d2v/dy2 + d2v/dz2) + P/rho + sum_j a_j(t) g_j(y).
```

The walls at `y = 0, H` and `z = 0, d` impose no slip. Gaussian actuator profiles
`g_j` are normalized to sum to one at every `y`; their commands are independent
and their forcing is uniform in `x` and `z`. A sine-series discretization uses
512 transverse modes and 8 odd depth modes. Modal decay and displacement are
integrated analytically under the mean forcing of each 2.5 ms step. Actuator
commands have a 50 ms first-order response.

| Quantity | Value |
|---|---:|
| Observation width and height | 0.2 m |
| Fluid depth | 0.002 m |
| Density | 1045 kg/m^3 |
| Kinematic viscosity | 1.1e-6 m^2/s |
| Pressure gradient | 45.99 Pa/m |
| Array | 20 actuators, 10 mm pitch, 4 mm profile width |
| Acceleration limit per actuator | 50/1045 m/s^2 |
| PI proportional/integral gains | 5/s and 10/s^2 |
| Control period | 0.05 s |
| Episode duration | 60 s |

The initial velocity is the steady pressure-driven flow, with a center speed of
20 mm/s. Pressure continues throughout the episode. The reference has the same
no-slip profile, scaled to 15 mm/s and then 1 mm/s. Its transition is sampled
uniformly among control instants from 25 to 35 s. Each actuator receives the
velocity error averaged under its own profile. Conditional integration prevents
windup at the acceleration bound.

Particles move in the plane `z = d/2`, retaining their transverse coordinates and
wrapping periodically in `x`. The camera renders 2048 x 2048 grayscale images at
0.04 particles per pixel, with 2.5-pixel Gaussian particle diameter. Integrated
motion gives the exact displacement reference. Flow estimation uses independent
image pairs through the FlowGym API, including checkpoint restoration for ART
of PIV. At a control update the preceding image pair determines the command;
tracking error is evaluated on the ensuing fluid response.

## Run one episode

Run from a FlowGames checkout with its pinned dependencies installed:

```bash
FLOWGAMES_SIM=true uv run python -m experiments.channel_tracking.run \
  output=results/channel_tracking/episode seeds='[0]'
```

Hydra overrides control the camera, physical parameters, PI gains, and estimator
configuration. `feedback_source=ideal` uses exact displacement feedback;
`feedback_source=none` holds all actuator commands at zero. These runs use only
simulation components.

## Reproduce the iterative study

```bash
uv run python -m experiments.channel_tracking.prepare \
  --root results/channel_tracking/study --gpus 0
FLOWGAMES_SIM=true uv run python -m experiments.channel_tracking.repeated_tracking \
  --root results/channel_tracking/study
```

`--gpus` assigns worker devices; several indices distribute independent workers.
The prepared directory freezes the candidate pool, physical configuration, and
training protocol. The shipped pool contains 50 configurations measured against
a 2 ms budget. To check timing on another device, run

```bash
CUDA_VISIBLE_DEVICES=0 uv run python -m experiments.channel_tracking.benchmark \
  --root results/channel_tracking/study --images PATH_TO_RECORDED_IMAGES
```

This measures three blocks of 100 synchronized calls after 20 warmup calls.
Every block's 95th percentile must meet the budget. Each newly measured
candidate has a result in `timing/<candidate-id>.json` and a structured artifact
indexed by `timing/log.jsonl`. The benchmark reuses existing candidate JSON files
when resumed and updates `eligible.json` from those results. If a shipped
candidate fails on the selected device, the coordinator rejects the changed
eligible pool rather than silently changing the comparison.

Each of five repetitions starts each procedure with one uncontrolled recording.
A fixed DIS is selected using relative AEPE. Each of five updates then collects
one episode with the preceding deployed estimator, appends its data, and tunes
on all accumulated training pairs. Fixed retuning minimizes mean relative AEPE
across the pool. ART of PIV greedily reselects up to 10 estimators and trains a
selection agent on the per-pair preferred estimator. The encoder and retained
estimator heads are warm-started when available. Checkpoint selection and update
acceptance use validation relative AEPE: a proposal replaces the incumbent only
if it strictly improves on the same validation pairs. A final independent episode
evaluates each procedure. Every new recording receives a unique consecutive seed,
persisted in a shared ledger so resuming preserves episode identities.

Collection episodes retain every fourth image pair. Each 10 s block reserves
its last 2 s for validation. Training uses the first 8 s with a 0.2 s margin at
each end, yielding 228 training and 60 validation pairs per recording. No exposure
is shared between splits. Relative AEPE normalizes each pair's full-field AEPE
by its requested center displacement. Classification uses 1,500 optimizer steps,
learning rate 1e-4, batch size 4, and validation every 100 steps.

The same command resumes completed stages. A partial recording is reported as
incomplete instead of being silently recollected under an already used seed.

## Fixed DIS tuned on ART of PIV trajectories

```bash
uv run python -m experiments.channel_tracking.prepare \
  --root results/channel_tracking/fixed_on_art --gpus 0 \
  --fixed-on-art results/channel_tracking/study
FLOWGAMES_SIM=true uv run python -m experiments.channel_tracking.fixed_on_art \
  --root results/channel_tracking/fixed_on_art
```

This collects one additional episode from each final ART of PIV agent, tunes a
single fixed configuration on those five recordings using the same objective
and pool, and evaluates it on five further episodes. It shares the study's seed
ledger to keep these recordings independent.

## Inspect and reuse outputs

Each recording contains PNG pairs, a `trajectory.npz` with commands, selections,
true and estimated profiles, and tracking errors, plus `result.json`. Errors and
velocity profiles use m/s; displacement profiles and per-pair AEPE use pixels.
Multiply displacement by `0.2/(2048*0.05)` to obtain pair-average velocity.
The episode score averages `rms[:, 1:]`, excluding repeated interval starts.
Relative tracking error divides each interval by its requested center speed.

```bash
uv run python -m experiments.channel_tracking.repeated_report \
  --root results/channel_tracking/study
uv run python -m experiments.channel_tracking.repeated_evaluation \
  --root results/channel_tracking/study --repetition 0
```

The report exports per-episode errors and estimator-use fractions to CSV. Common
validation evaluation scores each update on the same recorded batches. Repeat
it for each repetition; add `--snapshots` to export representative image pairs,
reference displacements, and reconstructed flow fields.

The public [data](https://huggingface.co/datasets/activefluidcontrol/art-of-piv-pde-data)
contain 80 recordings, Parquet evaluation tables, physical and training settings,
and checksums. The [models](https://huggingface.co/activefluidcontrol/art-of-piv-pde-models)
include candidate configurations, checkpoint weights, and a deployment index.
Use `experiments.channel_tracking.released_model.configuration` to resolve that
index and relative checkpoint paths before calling `make_pair_estimator`.
