# Quieting with ART of PIV

Simulate a periodic incompressible fluid, collect image pairs, train an ART
of PIV router, evaluate each policy in its own closed loop, and run
sensitivity and rescoring studies.

The experiment combines persistent SynthPix particles, a fixed DIS library,
paired seeds and PID feedback. Goggles handles images and logging; FlowGym
provides training and checkpointing.

## Environment and components

Collection, evaluation and sensitivity episodes run inside
`FlowGamesEnvironment`. The experiment uses the core `ComponentSpec` and
`AgentSpec` builders to configure three processes:

| Process | Responsibility |
| --- | --- |
| `quieting_channel` | A `ChannelPublisher` backed by `SimWaterChannel` and the quieting physics law. It integrates the fluid and material tracers under bounded broad/fine force commands. |
| `quieting_camera` | A `ComponentNode` using the core `CameraSim` simulation backend. It exposes the channel's tracer positions and publishes image pairs with aligned flow labels and physical diagnostics. |
| `quieting_actor` | Reads observations through the environment RPC, selects feedback, applies PID, and submits `FlowGamesAction` commands to the environment. It records completed pairs with Goggles. |

```{mermaid}
flowchart LR
    Actor[Quieting actor] -->|FlowGamesAction| Env[FlowGamesEnvironment]
    Env -->|Force command| Channel[Simulated water channel]
    Channel -->|Material scene| Camera[Simulated camera]
    Camera -->|Images and measurements| Env
    Env -->|Observation RPC| Actor
    Actor -->|Pairs and metrics| Goggles[Goggles storage]
```

The channel advances one fixed simulation interval per accepted action.
Rendering and inference time do not change the physical duration of a
command. The environment manages process startup, observation freshness,
episode resets and shutdown. Each episode begins with an unforced exposure
pair; the actor consumes the final command's response before acknowledging
the end of the episode.

The reusable backends are in
[`flowgames/sim_water_channel/quieting.py`](../../src/flowgames/sim_water_channel/quieting.py)
and
[`flowgames/vision/sim/synthpix.py`](../../src/flowgames/vision/sim/synthpix.py).
Flow estimators share the core vision setup in
[`flowgames/vision/estimators.py`](../../src/flowgames/vision/estimators.py).
Experiment wiring, policies and recording live in `experiments/quieting`.

## Run the campaign

Install the project dependencies and run all stages:

```bash
uv sync --extra dev
PYTHONPATH=src uv run python -m experiments.quieting.pipeline --stage all
```

For GPU execution, install the CUDA extra and set the device and deterministic
operations before launching the campaign:

```bash
uv sync --extra dev --extra cuda13
export CUDA_VISIBLE_DEVICES=0
export XLA_FLAGS='--xla_gpu_deterministic_ops=true --xla_gpu_exclude_nondeterministic_ops=true --xla_gpu_enable_scatter_determinism_expander=true'
```

The channel, camera and actor share the selected GPU. The experiment defaults
`XLA_PYTHON_CLIENT_PREALLOCATE` to `false` so they allocate memory on demand.

Use `cuda12` instead if that is the supported toolkit. CPU runs need no
XLA flags. The full nominal campaign is a substantial simulation/training
workload; validate with the small tests below before launching it.

## Stages and resuming

[`configs/nominal.yaml`](../../src/experiments/quieting/configs/nominal.yaml)
contains the task, DIS library, disjoint splits, five teachers, objective,
and three router initialization seeds. The default output directory is
`results/quieting/nominal`; override it with `--output`.

Replace `all` with `collect`, `train`, `evaluate` or `report` to run stages
separately using the same command above:

1. **Collect:** 12 training and six validation seeds under five teachers
   (90 episodes, 380 pairs each). Test seeds remain held out.
2. **Train:** classification from the two specialists' cached whole-frame
   EPE; select checkpoints on validation EPE. The reference is not selectable.
3. **Evaluate:** all five baselines and each trained router run independent
   closed-loop trajectories from the same 30 test realizations.
4. **Report:** paired cost and usable-time differences from the fixed
   reference, and min–max ranges across router seeds (not confidence intervals).

Completed episodes are reused only after identity, event-stream and media-hash validation.
Training-data loading, reporting and rescoring also check the expected campaign,
episode seed, feedback policy and selected ART checkpoint.
Training resumes from the latest Orbax checkpoint, including optimizer state
and the same seeded batch sequence. Configuration, source, dependency or
device changes require a new output root. Partial episode attempts are
recomputed; their deterministic media filenames replace the partial frames.
A Goggles `summary` artifact marks completion after the episode logger has drained.

`collect`, `train`, and `evaluate` accept `--shard i --shards n`. Complete all
workers of a stage before proceeding. Use distinct GPUs and short, unique
`GOGGLES_SOCKET` paths for simultaneous workers, and never run two workers on
the same shard. `all` and `report` require one worker.

## Sensitivity and rescoring

The `original` cohort evaluates all baseline controllers, including the
window oracle and uncontrolled baseline. The `screen` cohort uses separate
seeds to compare the fixed reference and whole-frame oracle across parameter
changes. These studies do not retrain ART.

```bash
PYTHONPATH=src uv run python -m experiments.quieting.sensitivity original
PYTHONPATH=src uv run python -m experiments.quieting.sensitivity screen
PYTHONPATH=src uv run python -m experiments.quieting.sensitivity rescore --original
```

The suite is in
[`configs/sensitivity.yaml`](../../src/experiments/quieting/configs/sensitivity.yaml).
`--config`, `--suite`, `--output`, `--shard`, and `--shards` customize runs.
Rescoring uses stored trajectories; `--source` selects the source run, and
omitting `--original` rescores every nominal baseline and trained ART initialization.
`--original` rescores the reference and whole-frame oracle on their separate cohort.
Rescoring varies tolerance,
effort weight, hold time and whole-interval horizon without changing feedback.
The resolved suite is stored and checked on later invocations. Nonfinite or
numerically unresolved cases retain explicit status in the results.

## Campaign outputs

| Path | Contents |
| --- | --- |
| Root `log.jsonl` and its `run` artifact | Resolved study, source hashes, dependency versions, device and numerical settings |
| `data/{train,validation}/<seed>-<teacher>/images/frame_*.png` | Lossless grayscale frames saved by Goggles |
| Each episode's `log.jsonl` | Per-pair commands, errors, feedback, specialist choices and the full RMS trace |
| Each episode's `episode`, `complete` and `summary` artifacts | Physical realization, numerical diagnostics, scores and verified completion metadata |
| `evaluation/<seed>-<method>/images/snapshot/` and `vector_fields/snapshot/` | Diagnostic image pairs and flow fields for the selected router's first test episode |
| `training/seed*/log.jsonl` | Training metrics, resume events and the selected-checkpoint artifact |
| `training/seed*/checkpoints/` | FlowGym/Orbax model and optimizer checkpoints |
| Root `results` artifact | Paired episode differences and aggregate comparisons |

Goggles owns event serialization, images, vector fields and JSON artifacts.
The `payload` of each media or artifact event gives its path relative to the
log directory. Per-pair metric events retain arrays directly; readers rebuild
trajectories from events ordered by `step`. Training resume events discard
metrics beyond the restored checkpoint before appending new measurements.

The trainer reads Goggles PNGs lazily and takes cached specialist errors from
the same metric events used for evaluation and rescoring. Campaign collection
records frames and errors; standalone collection also records dense labels.
The paper repository's parser converts the Goggles logs into figure and table
inputs. FlowGym/Orbax owns checkpoint storage.

Campaign drivers configure local handlers at recording boundaries and drain
Goggles before reading a completed stage. Run metadata, reports, training and
episode recording receive caller-configured loggers. These producers only
emit events; callers choose the handlers and own their lifetime.
`storage.py` provides readers for the local Goggles event stream and artifacts.

## Pair timing and units

Pair `j` (one-based) uses frames `j-1` and `j`. Pair 1 spans `[-cadence, 0]`
under zero actuation. The metric event at step `j` has command time
`(j-1) * cadence`; its command acts on the **following** interval. The last
command's response is retained in RMS samples; its subsequent image pair is
outside the training dataset.

Per-pair metric events contain `commands`, `choice` (`-1` for ideal or uncontrolled
feedback), `epe`, `window_epe`, `observed`, `ideal_observed`, `modal_estimates`
and `rms`. Library order is specialist0, specialist1, reference. Modal
estimates are logged as six values per pair, in library order with two
feedback coefficients per estimator. RMS includes both endpoints and every
PDE substep of each held-command interval; neighboring rows share an endpoint.

The state begins with broad and fine parallel-shear modes. The solver
uses dealiased Fourier derivatives/RK4 and midpoint tracer integration.
Feedback uses integrated material displacement divided by pair duration,
not instantaneous endpoint velocity. The local PID has filtered derivative
feedback, bounds and anti-windup. Cost combines unavailable-time fraction and
normalized squared actuator effort; negative cost differences mean improvement.

## Standalone labeled collection

Use the Hydra runner to collect dense supervised image/flow pairs:

```bash
PYTHONPATH=src JAX_PLATFORMS=cpu uv run python -m experiments.quieting.run \
  task.grid=32 task.fine_mode=4 task.dt=0.01 task.cadence=0.02 \
  task.horizon=0.04 task.initial_broad=0.1 camera.size=32 \
  'splits.train=[41000]' 'collect_splits=[train]' 'teachers=[ideal_pair]' \
  output=/tmp/quieting-smoke
```

This runner requires a fresh output path and uses a single Goggles manifest.
Prefix `<split>/<seed>-<teacher>` is used under `images/` and `vector_fields/`.
For pair `j`, `images/<prefix>/frame_{j-1}.png` and `frame_j.png` are labeled
by `vector_fields/<prefix>/truth_j.npy`, an `(H, W, 2)` float32 array of pixel
`(x, y)` displacement. Configuration, episode and completion artifacts are
in `artifacts/`; `log.jsonl` records their relative paths and pair diagnostics.

The default collects train/validation; `collect_splits=[test]` opts into the
held-out cohort. Never train on those seeds. Unlike campaign collection,
standalone collection stores every dense label: the nominal 90 × 380 pairs
need about **67 GiB for labels alone**, plus PNGs and logs. This standalone
layout is for general downstream consumers; use `pipeline --stage collect`
for resumable ART campaign inputs.

Both collection paths use the same environment, actor and Goggles pair writer. Goggles owns
image/vector-field encoding, metric serialization and shutdown draining.
The same event stream and completion artifacts support campaign resuming and
rescoring.

## Validation

```bash
PYTHONPATH=src JAX_PLATFORMS=cpu uv run pytest \
  tests/units/sim_water_channel/test_quieting.py \
  tests/units/vision/test_camera_sim_particles.py \
  tests/units/experiments/test_quieting_physics.py \
  tests/units/experiments/test_quieting_collection.py \
  tests/units/experiments/test_quieting_logging.py \
  tests/units/experiments/test_quieting_pipeline.py
```

Campaign tests use small grids and short horizons to validate collection,
training, resuming and reporting. Collection tests exercise real component
processes, environment resets, deterministic data, process teardown and
nonfinite physics failures.

## Simulation object lifetime

The solver and particle camera own their compiled functions. Reusing one
instance across steps or exposures reuses compilation for the same input
signature. Discarding a completed solver or closed camera allows ordinary
garbage collection to release the object and its owned arrays; no global
`jax.clear_caches()` is required. This matters when resets or campaign runs
construct successive simulations in one process.
