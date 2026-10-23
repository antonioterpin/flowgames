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
| `quieting_camera` | A `ComponentNode` using the core `ParticleCamera` simulation backend. It exposes the channel's tracer positions and publishes image pairs with aligned flow labels and physical diagnostics. |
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
[`flowgames/vision/sim/particles.py`](../../src/flowgames/vision/sim/particles.py).
Experiment wiring, policies and recording live in `experiments/quieting`.

## Full campaign runtime

The full campaign requires FlowGym with ART of PIV and
`encoder.first_conv_stride`. Use the pinned runtime below for campaign
commands:

```bash
uv sync --extra dev
export QUIETING_FLOWGYM='flow-gym-suite @ git+ssh://git@github.com/fbanelli/flowgym.git@fea74270969056867f1f8119bca5941dae811650'
PYTHONPATH=src uv run --with "$QUIETING_FLOWGYM" \
  python -m experiments.quieting.pipeline --stage all
```

The prerequisite repository is private: this command requires GitHub SSH
access to `fbanelli/flowgym`. `uv --with` installs the campaign runtime in an
overlay environment.
Use the **same runtime for all stages**, including campaign collection;
recorded library/source/device identities reject mixed environments.
Missing ART of PIV is reported before a campaign creates its output.

For GPU execution, first provision the matching CUDA extra, select a free
GPU and enable deterministic scatter operations before JAX starts:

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

Completed episodes are reused only after identity and file-hash validation.
Training resumes from the latest Orbax checkpoint, including optimizer state
and the same seeded batch sequence. Configuration, source, dependency or
device changes require a new output root. Partial episode attempts are
recomputed; their deterministic media filenames replace the partial frames.
Atomic `summary.json` is published only after storage is finalized.

`collect`, `train`, and `evaluate` accept `--shard i --shards n`. Complete all
workers of a stage before proceeding. Use distinct GPUs and short, unique
`GOGGLES_SOCKET` paths for simultaneous workers, and never run two workers on
the same shard. `all` and `report` require one worker.

## Sensitivity and rescoring

The `original`, `screen` and `confirmation` cohorts use separate seeds.
Screening compares the fixed reference and whole-frame oracle; confirmation
adds the specialists and ideal feedback. The `original` cohort also includes
the window oracle and uncontrolled baseline. These studies do not retrain ART.

```bash
PYTHONPATH=src uv run --with "$QUIETING_FLOWGYM" python -m experiments.quieting.sensitivity original
PYTHONPATH=src uv run --with "$QUIETING_FLOWGYM" python -m experiments.quieting.sensitivity screen
PYTHONPATH=src uv run --with "$QUIETING_FLOWGYM" python -m experiments.quieting.sensitivity confirmation
PYTHONPATH=src uv run --with "$QUIETING_FLOWGYM" python -m experiments.quieting.sensitivity rescore --original
```

The suite is in
[`configs/sensitivity.yaml`](../../src/experiments/quieting/configs/sensitivity.yaml).
`--config`, `--suite`, `--output`, `--shard`, and `--shards` customize runs.
Rescoring uses stored trajectories; `--source` selects the source run, and
omitting `--original` selects nominal ART evaluation. It varies tolerance,
effort weight, hold time and whole-interval horizon without changing feedback.
The resolved suite is stored and checked on later invocations. Nonfinite or
numerically unresolved cases retain explicit status in the results.

## Campaign outputs

| Path | Contents |
| --- | --- |
| `run.json` | Resolved study, source hashes (including installed FlowGym), dependency versions, device and numerical settings |
| `data/{train,validation}/<seed>-<teacher>/images/frame_*.png` | Lossless grayscale frames saved by Goggles |
| Each episode's `log.jsonl`, `artifacts/episode_0.json` | Goggles metric stream and sampled physical realization |
| Each episode's `trajectory.npz`, `summary.json` | Compact trajectory arrays, numerical diagnostics, scores, verified file hashes and completion marker |
| `training/seed*/` | Orbax checkpoints, selected result, resumable training history and Goggles learning logs |
| `evaluation/` | Paired own-loop test episodes; spatial snapshots only for the selected router's first test episode |
| `results.json` | Paired episode differences and aggregate comparisons |

The trainer reads Goggles PNGs lazily and reuses cached EPE from the compact
trajectory arrays. Campaign collection does not save every dense truth field;
training needs frames and cached errors. Evaluation snapshots, trajectory
arrays and JSON reports are available for downstream analysis.

## Pair timing and units

Pair `j` (one-based) uses frames `j-1` and `j`. Pair 1 spans `[-cadence, 0]`
under zero actuation. The metric event at step `j` has command time
`(j-1) * cadence`; its command acts on the **following** interval. The last
command's response is retained in RMS samples; its subsequent image pair is
outside the training dataset.

Trajectory arrays contain `commands`, `choice` (`-1` for ideal or uncontrolled
feedback), `epe`, `window_epe`, `observed`, `ideal_observed`, `modal_estimates`
and `rms`. Library order is specialist0, specialist1, reference. Modal
estimates have shape `(intervals, 3, 2)` in the trajectory and are flattened
to six values per Goggles metric event. RMS includes both endpoints and every
PDE substep of each held-command interval; neighboring rows share an endpoint.

The state begins with broad and fine parallel-shear modes. The solver
uses dealiased Fourier derivatives/RK4 and midpoint tracer integration.
Feedback uses integrated material displacement divided by pair duration,
not instantaneous endpoint velocity. The local PID has filtered derivative
feedback, bounds and anti-windup. Cost combines unavailable-time fraction and
normalized squared actuator effort; negative cost differences mean improvement.

## Standalone labeled collection

For collecting dense supervised image/flow pairs without training, the
Hydra runner works with the existing public dependencies:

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
Compact trajectory arrays and atomic completion metadata support campaign
resuming and rescoring.

## Validation

```bash
# Public runtime: physics, scoring and standalone Goggles collection.
PYTHONPATH=src JAX_PLATFORMS=cpu uv run pytest \
  tests/units/sim_water_channel/test_quieting.py \
  tests/units/vision/test_particle_camera.py \
  tests/units/experiments/test_quieting_physics.py \
  tests/units/experiments/test_quieting_collection.py

# Opt-in runtime: real collection, training, checkpoint resume, evaluation,
# original/screen/confirmation cohorts, rescoring and corrupted artifacts.
PYTHONPATH=src JAX_PLATFORMS=cpu uv run --with "$QUIETING_FLOWGYM" pytest \
  tests/units/experiments/test_quieting_pipeline.py
```

Campaign tests skip explicitly when ART of PIV is absent. They use small
grids and short horizons to validate collection, training, resuming and
reporting. Collection tests exercise real component processes, environment
resets, deterministic data, process teardown and nonfinite physics failures.
