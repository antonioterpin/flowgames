# Experiment: drag control (setup v1)

## Goal

Train a closed-loop RL policy that actuates the cylinders to either
**reduce** or **increase** the measured drag, while the propellers hold
the inflow. The agent (PPO, SAC, or Dreamer) and the cylinder / propeller
layout are both selected from the command line.

## Hardware setup

| Component         | Model / Type                      | Qty |
| ----------------- | --------------------------------- | --- |
| Cylinder actuator | MyActuator CAN motors (IDs 1..N)  | 1-6 |
| Propellers        | MyActuator CAN motors (IDs 19..24)| 1-2 |
| Torque sensor     | Transmetra TD50 + GSV3 amplifier  | 1   |
| Camera            | Used when `agent.flow=true`       | 1   |

All motors communicate over CAN (channel 0, 1 Mbit/s).

## Control

- **Agent**: one of `ppo`, `sac`, or `dreamer`, selected via `agent=<name>`.
- **Observation**: torque (always) plus optional flow field from the
  camera / flow estimator when `agent.flow=true`.
- **Action**: per-cylinder normalized command in `[-1, 1]`, scaled by
  `max_actuation_speed` on the actuator.
- **Reward**: drag-based, sign flipped by `mode`:
  - `drag_reduction`--reward increases as |drag| decreases.
  - `drag_increase`--reward increases as |drag| increases.

## Configuration (Hydra)

```yaml
# configs/config.yaml
defaults:
  - agent: ppo
  - cylinders: one
  - propellers: two
  - _self_

mode: drag_reduction  # drag_reduction | drag_increase
viewer: false         # serve the browser viewer (configs/viewer.yaml)
```

`viewer=true` serves the browser viewer at <http://localhost:9925>
(static parts in `configs/viewer.yaml`): the torque panel plus one panel
per motor of the resolved layout -- cylinders overlay the commanded
speed on the measured one, propellers plot the measured speed alone, so
a propeller drifting off its reset baseline is directly visible. The
viewer registers as one more async, non-acting agent on the
environment, so it adds no node and no network connection.

## Simulation

With `FLOWGAMES_SIM=true` the run hosts a simulated water channel (the
config's `simulation` section, default law `wake_coupled_drag`): the
sim actuators push their per-motor commands to it and the sim torque
sensor pulls the resulting torque, so the reward responds to the agent.
The `geometry` ids follow the selected cylinders/propellers presets,
the torque node gets the short-lag sim filter chain, each reset first
clears the channel state, and the torque reference is still collected
-- the reward is reference-relative on both backends. A null
`freq_shift_neutral` derives the neutral from the propeller preset's
reset level at run time, so the resonance band sits unshifted at
baseline and `drag_reduction`'s designed optimum is a full-amplitude
cylinder oscillation at the 3 Hz band edge. Ignored on hardware.

Per-agent overrides live under `configs/agent/`:

```yaml
# configs/agent/ppo.yaml
type: ppo
max_episodes: 60
flow: true
estimator: dis_jax
```

```yaml
# configs/agent/sac.yaml
type: sac
max_episodes: 60
learning_starts: 100
train_batch_size: 256
gradient_steps: -1
buffer_size: 1000000
flow: true
estimator: dis_jax
```

SAC runs on the same episode-aligned SB3 lifecycle as PPO; `train_freq`
and the replay buffer follow SB3 semantics, with the updates SB3 would
interleave with collection run in the reset window instead (see the
[SAC launcher guide](../../guides/launchers/sac-agent.md)).

```yaml
# configs/agent/dreamer.yaml
type: dreamer
max_episodes: 10
flow: false
estimator: dis_jax
# Dreamer config blocks merged in order: the fork's model sizes / debug
# and the FlowGames blocks (flowgames, policy_sync_episode).
dreamer_configs: [flowgames, size25m]
# Dotted Dreamer config keys applied last.
dreamer_overrides: {}
```

Dreamer itself is the `third_party/dreamerv3` submodule (a fork with
generic real-time adaptations, see its `FORK.md`); the FlowGames-side
glue and the `flowgames` config block live in
`shared/agents/dreamer/`. By default the learner's latest parameters
reach the acting policy after every step. To hold the policy fixed
for a whole physical episode, or to refresh it every N steps:

```bash
# one policy per episode
... agent=dreamer agent.dreamer_configs=[flowgames,size25m,policy_sync_episode]
# every 50 steps
... agent=dreamer +agent.dreamer_overrides.jax.policy_sync_mode=steps \
    +agent.dreamer_overrides.jax.policy_sync_steps=50
```

Flow estimator variants live in `shared/configs/flow_estimators/`
(e.g. `dis_jax_star.yaml`, `admm_huber_dis.yaml`); the default
`dis_jax` is the shared component file
`shared/configs/flow_estimator.yaml`. Estimator files carry only the
algorithm -- every shape the vision node runs at is a key of the
config's `vision` section (e.g. `vision.flow_input_height=256`). The
camera comes from `shared/configs/camera_optolution.yaml` (machine
values from `local.yaml`), the MyActuator and torque configs resolve
through the shared loader, and the filter bank is
`shared/configs/filter_bank.yaml`.

Outputs:
- Single runs -> `results/experiments/drag_control/<timestamp>`
- Multirun  -> `results/experiments/drag_control/multirun_<timestamp>/<job>`

## Modes of operation

### PPO, default 1 cylinder + 2 propellers

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock CUDA_VISIBLE_DEVICES=0 uv run python -m \
    experiments.drag_control.setup_v1.run agent=ppo
```

### Dreamer with flow field, 3 cylinders

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9473.sock uv run python -m \
    experiments.drag_control.setup_v1.run \
    agent=dreamer cylinders=three agent.flow=true
```

### Scripted-sine oracle (calibration, no learning)

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.drag_control.setup_v1.run agent=oracle \
    mode=drag_reduction agent.sine.freq_hz=3.0 agent.sine.amp=1.0
```

`agent=oracle` drives every commanded cylinder with one fixed sine
through the unchanged env, reset, and reward plumbing, and logs each
episode's mean per-step reward at episode end -- the instrument for
calibrating signs and reward values before any RL run.

### Evaluate or resume a saved model

```bash
# Deterministic evaluation of a saved model (per-episode means logged
# in the oracle's format):
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.drag_control.setup_v1.run agent=ppo \
    agent.load_model=/abs/path/to/model.zip agent.eval=true \
    agent.max_episodes=5

# Resume training from a saved model (trains this run's own episode
# budget on top of the loaded weights):
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.drag_control.setup_v1.run agent=ppo \
    agent.load_model=/abs/path/to/model.zip
```

Saving is an on-reset activity for every agent. Every PPO or SAC run keeps
two artifacts in its output directory, refreshed at each episode
boundary: `model_latest.zip` (also written on exit, including Ctrl-C)
and `model_best.zip` (the episode with the highest mean per-step
reward); a SAC run also writes `model_replay_buffer.pkl` at its end, and
resuming from either snapshot restores that replay history and continues
SB3's counters (`agent.eval=true` evaluates SAC like PPO). Dreamer mirrors the scheme under the run's `logs/ckpt/`
directory: `agent` (latest, saved when the actor sees an episode end)
and `agent_best` (best episode mean); resume via
`agent.load_model=/abs/path/to/logs/ckpt/agent`. Evaluation is not
implemented for Dreamer yet. On Ctrl-C the agent keeps running until
the environment delivers the run-over signal, so the latest model is
saved before exit.

### Multirun over reward modes

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.drag_control.setup_v1.run --multirun \
    agent=ppo mode=drag_reduction,drag_increase
```

## Logged signals

- Per-cylinder command & measured speed (RPM)
- Torque (filtered)
- Flow-field estimates when `agent.flow=true`
- Per-episode reward and score via Goggles / W&B

## Prepared fluidic-pinball feedback cases

The `pinball_drag_max` Hydra preset runs the same experiment with
`art_case=tunings` (two DIS tunings), `art_case=regions` (one DIS tuning
in three 256×256 regions), or `art_case=no_flow` (no flow feedback).
The two ART choices change only `agent.estimator` and supply 16×16×2
flow observations. All three use fresh Dreamer training, 15 episodes of
1,800 control steps, cylinders `[3,4,5]` bounded by ±150 RPM, and
propellers `8=-200`, `20=200` RPM. Override the seed or episode count with
`agent.dreamer_overrides.seed=1` or `agent.max_episodes=15`.

The existing lifecycle stops all motors, waits 60 seconds at still water,
and zeros the torque sensor once per run. Before each control episode it
restores the propellers, leaves the cylinders at zero, settles for 60 seconds,
and collects 300 baseline samples (10 seconds at 30 Hz). The reward is
filtered torque minus that baseline. The 15-minute interaction budget excludes
preparation; stopping is by episode/step count rather than wall-clock time.

The frozen local artifacts and machine calibration are under `results/`;
they are not downloaded or retrained by the preset. On the experiment host:

```bash
FLOWGAMES_SIM=false \
FLOWGAMES_USE_WANDB=false WANDB_MODE=disabled \
FLOWGAMES_LOCAL_CONFIG="$PWD/results/pinball_specialization/drag/local.yaml" \
GOGGLES_SOCKET=/tmp/pinball_regions.sock \
CUDA_VISIBLE_DEVICES=0,2 XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONPATH="$PWD/results/pinball_specialization/art_training/flowgym-pr70/src" \
.venv/bin/python -m experiments.drag_control.setup_v1.run \
  +experiment=pinball_drag_max art_case=regions \
  agent.dreamer_overrides.seed=0 \
  hydra.run.dir=results/experiments/drag_control/pinball_regions_seed0
```

This command operates hardware; run it after the current experiment finishes.
Use a new output directory for each fresh run. Replace `art_case=regions` with
`art_case=tunings` to select the existing DIS-tuning case. Append `--cfg job`
to inspect the resolved configuration without starting hardware. GPU 1 hosts
the vision process; the policy and learner use GPUs 0 and 2. Local Goggles
storage and Dreamer JSONL/checkpoints remain the same for both cases.

For the baseline without flow feedback, use the same entrypoint and preset:

```bash
... +experiment=pinball_drag_max art_case=no_flow \
  agent.dreamer_overrides.seed=0 \
  hydra.run.dir=results/experiments/drag_control/pinball_no_flow_seed0
```

The controller still observes filtered torque, measured RPMs of all five
motors, the previous three cylinder actions, and the existing episode-relative
phase clock. The flow observation is absent, rather than replaced by zeros.
The camera, laser and estimator process are not started by this case, so no
ART checkpoint or vision GPU is needed. The actuator limits, torque zeroing,
baseline, reward, episode budget and local scalar logging are shared.
The no-flow preset disables both stream logging and full-payload recording.
Explicitly enabling a diagnostic stream, such as `vision.log_full_s.image=1`,
starts the camera for recording while keeping images and flow out of the
controller's observations. The direct override `agent.flow=false` on an ART
case removes the controller's flow input but retains its explicit full-payload
recording; use `art_case=no_flow` for the baseline without vision computation.
Start a fresh policy for this changed observation space.

The ROI case loads the selected low-learning-rate ART checkpoint at step 3000.
It applies the frozen common crop and intensity capping without blur, selects
one region, and computes DIS only in that region. The native 256×256 field is
resampled to the common 16×16 controller grid; vector values retain their
pixel-displacement units. The selected index is logged as
`vision/estimator_choice`. Member indices and coordinates within the common
720×768 image are:

| Index | Left | Top | Width | Height |
|---|---:|---:|---:|---:|
| 0 | 256 | 64 | 256 | 256 |
| 1 | 0 | 256 | 256 | 256 |
| 2 | 512 | 384 | 256 | 256 |

This deployment requires the local FlowGym patch enabling
`independent_member_pairs`: each selected member initializes its own cropped
previous frame. The router retains the full common crop, and flow from a
previously selected region is not propagated into another. The tunings case
keeps its original dispatch mode. The identity 256×256 output resize in the
ROI estimator config also declares its native history geometry to FlowGames.

Offline replay evidence is saved in
`results/pinball_specialization/drag/roi_readiness/verification.json`.
`scripts/pinball_specialization/verify_roi_drag.py` replays recorded validation
pairs through the actual publisher computation, compares with independent
member inference, checks all three selections and region switching, and
measures synchronized latency. It does not acquire images or command motors.
The existing immutable media archiver, dashboard watcher, and CPU image
preview can be reused for a subsequent ROI run; their `selector.yaml`
provenance must be copied from `pinball_roi_art.yaml` instead of the tunings
config. The common input preview is the router input; selected-region fields
are interpreted using the logged member index and table above.

### Pinball flow-target tracking

`+experiment=pinball_flow_tracking art_case=tunings` reuses the physical
entrypoint and frozen ART selector for DIS A/B. A fresh Dreamer model trains
for up to 200 episodes of 300 control steps (about 30 seconds at 10 Hz). Propellers remain 8=−200 and
20=+200 RPM; cylinders 3, 4, 5 are limited to ±150 RPM. The flow task starts no torque process and performs no torque zeroing or
baseline collection. Before each episode, cylinders are set to zero, the
prescribed propeller speeds are restored, and the environment waits 10 seconds.

The explicit `phase_durations_seconds: [5, 20, 5]` schedule uses actual episode time:

1. 0–5 s: uniform leftward flow `(u,v)=(-2,0)` throughout the 16×16 grid.
2. 5–25 s: display top half stationary `(0,0)`, display bottom half still `(-2,0)`.
3. 25–30 s: uniform leftward flow again. If control is delayed beyond 30 s, hold this final target until the episode ends.

The physical camera is displayed with a vertical flip. Thus display top is
native rows 8:16; display bottom is native rows 0:8. Vector units are
source-image pixels per image pair, after the deployed antialiased reduction.

```python
top_u = 0.0 if 5 <= elapsed_seconds < 25 else -2.0
target = np.zeros((16, 16, 2))
target[:8, :, 0] = -2.0  # Display bottom, fixed in both phases.
target[8:, :, 0] = top_u  # Display top, alternating.
error = np.linalg.norm(art_flow - target, axis=-1).mean()
reward = -error / 2.0
```

Every grid vector contributes its Euclidean (L2) error. Vertical motion and
local errors cannot cancel through spatial averaging. Zero reward means a
perfect match; negative values are tracking penalties. No clipping is used.

The ART-selected flow is computed at 30 Hz and passed through the existing
Goggles `AverageFilter` with `window_size: 3`, configured under
`vision.flow_filter_configs`. This causal average uses the three latest fields
(roughly 33 ms mean lag) and resets its history at each episode.
The same smoothed flow supplies policy feedback, reward, saved fields and the dashboard.
`control_hz: 10` sets the existing previous-action filter-bank publisher rate;
its freshness paces complete observations while camera and motor feedback remain at 30 Hz. The preset
sets `reuse_primary: true`; no independent fixed DIS is computed. Dreamer
observes the smoothed `(16,16,2)` ART field, a separate two-value target description
`[display_top_u, display_bottom_u]`, five motor RPMs, three previous
actions and a 30-second sine/cosine clock. Torque is excluded from policy
observations and reward. No torque sensor is required by this task.
The error field is a dashboard
visualization, not a replacement for the flow observation.

The timestamped reward packet is 257×2: `[episode_seconds, pair_sequence]`,
then 256 vectors. Its observation filter exposes only the two target values;
the reward reads the unfiltered field. The existing asynchronous observation
path retains sensor arrivals during policy inference.

`agent.flow_encoder=mlp` presents the flow to Dreamer as a
512-element vector. The default `agent.flow_encoder=cnn` retains the 16×16×2
representation. This changes both the encoder and reconstruction decoder:
the pinned Dreamer fork selects its vector MLP and signed symlog-MSE head
for one-dimensional observations. Flattening uses native row-major order
with interleaved u/v components; it does not scale, clip, flip or subtract
the target. The target description, phase clock and other observations
are unchanged.

The reshape happens inside the Dreamer Gym adapter. FlowGames still
publishes, scores and logs the native grid, so the dashboard and reward
calculation keep their original inputs and no 512-component scalar logging
is introduced. With `art_case=no_flow`, no flow is added. The option requires
Dreamer. Changing the representation requires a fresh model; a CNN checkpoint
has a different architecture. Existing running processes are not modified.

Preview the MLP variant without starting hardware:

```bash
.venv/bin/python -m experiments.drag_control.setup_v1.run \
  +experiment=pinball_flow_tracking art_case=tunings \
  agent.flow_encoder=mlp --cfg job --resolve
```

Inspect the configuration without starting hardware:

```bash
.venv/bin/python -m experiments.drag_control.setup_v1.run \
  +experiment=pinball_flow_tracking art_case=tunings --cfg job --resolve
```

The fresh spatial-target run is
`results/experiments/drag_control/pinball_dis_art_spatial_mlp_no_torque_20s_20261026_seed0_200episodes`.
Earlier uniform-left/all-still and drag runs are separate and are not resumed.

Local logs retain every ART reward field under the episode-qualified
`vision/reference_flow/episodeN` key. Diagnostics include target phase,
half-field target/mean velocities, half-field errors, full-field mean error,
and normalized reward. Timing metrics distinguish computation, transfer,
publication, and controller intervals.

`watch_flow_tracking.py` validates saved fields against the logged reward and
exports fields/scalars to `tracking_parquet/`. `watch_tracking_training.py`
matches rewards and target values at exact agent observation timestamps,
exports episode results to `dashboard_training/episodes.parquet`, and reads
native Dreamer returns and losses. Partial episodes are labeled separately.

`publish_spatial_tracking.py` publishes the live page at
`http://100.93.224.45:8766/flow-targets.html`. It shows both target fields, the
latest target/estimate/error, per-half tracking traces, episode returns and
errors, learner losses, timings, and acquired/processed camera previews. The
monitor uses CPU-only saved logs; the browser draws the flow fields. No extra
camera acquisition or GPU computation is required by the dashboard.

### Error-only tracking with discrete cylinder commands

The current Dreamer variant is `+experiment=pinball_flow_error_dreamer`.
It uses `[flowgames,size1m]`, an MLP input of 514 error values and a categorical
27-choice policy. The next larger built-in model preset is `size12m`:
`agent.dreamer_configs=[flowgames,size12m]`. Both use exactly the observations,
actions, reward and hardware settings described below. Only the learner differs.

`+experiment=pinball_flow_error_discrete` selects a lightweight QR-DQN learner
from SB3 Contrib, using the same physical entrypoint, ART estimator, reward,
three-field average, 10 Hz control, 5/20/5-second target schedule and 10-second
reset wait. Install the `qrdqn` extra. The preset keeps propeller 8 at −200 RPM
and propeller 20 at +200 RPM, and uses no torque sensor or baseline collection.

The policy receives **only 514 values**. Let `N(F)` scale the whole field,
including both vector components, to `[-1,1]` using its own minimum and maximum.
Its input is `[min(T)-min(F), max(T)-max(F), flatten(N(T)-N(F))]`. Extrema
differences retain pixels per pair; normalized-field differences lie in `[-2,2]`.
A constant field maps to zero while its extrema retain the constant value.
The error filter uses one timestamped physical flow packet for the target and
estimate. Reward still uses the physical three-field average, before normalization.
Motor feedback, previous commands, time and regime indicators are excluded from
the learner and replay. The previous-action topic remains an internal freshness
gate at 10 Hz; the wrapper removes its values at the policy boundary.

`action_space=ternary` exposes a joint `Discrete(27)` action: the Cartesian
product of `[-1,0,1]` for cylinders `[3,4,5]`, with the last cylinder varying
fastest. Index 13 stops all three cylinders. These normalized commands map to
`[-150,0,150]` RPM through the existing motor node. Continuous actions remain
available through `action_space=continuous`; standard SAC requires that mode.
Dreamer and PPO can also use the joint discrete option.

The QR-DQN preset uses two 128-unit hidden layers, 32 return quantiles,
three-step replay returns, a 60,000-transition buffer and 600 gradient updates
after each episode (batch size 64). Optimization happens through the existing
SB3 reset-window runner, before the physical settling wait. Local logs record
its actual training duration, exploration probability, losses and updates;
the replay buffer and model persist on shutdown. These choices are a test of
sample efficiency on this task, not a measured improvement over Dreamer.

The vision node also independently supports `vision.normalize_flow=true`
and `vision.flow_range_topic=vision.flow_range`: only the published flow is
scaled, and the second topic contains its original `[min,max]`. Reference
packets and physical flow logs retain their units. The error-only preset does
not give this extra range topic or the normalized field directly to the policy.

Preview without touching hardware:

```bash
.venv/bin/python -m experiments.drag_control.setup_v1.run \
  +experiment=pinball_flow_error_discrete --cfg job --resolve
```
