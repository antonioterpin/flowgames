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
| Camera            | Used when `agent.observations` lists `flow` | 1   |

All motors communicate over CAN (channel 0, 1 Mbit/s).

## Control

- **Agent**: one of `ppo`, `sac`, or `dreamer`, selected via `agent=<name>`.
- **Observation**: the motor speeds and previous action, plus the
  optional ones `agent.observations` lists: `torque` (the filtered
  torque, also the reward signal) and `flow` (the flow grid from the
  camera / flow estimator, which launches the vision node). PPO and SAC
  default to `[torque, flow]`, Dreamer and the oracle to `[torque]`.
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
(static parts in `configs/viewer.yaml`): the torque panel when the
torque node runs, the live flow image when the agent observes the flow,
and one panel per motor of the resolved layout -- cylinders overlay the commanded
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
observations: [torque, flow]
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
observations: [torque, flow]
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
observations: [torque]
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
values from `local.yaml`); `camera=cylinder_collection`
(`shared/configs/camera/`) swaps in the cylinder collection's
976x808 crop and homography, fed to the estimator without a resize, for
estimators trained on that collection. The MyActuator and torque configs resolve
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
    agent=dreamer cylinders=three 'agent.observations=[torque,flow]'
```

### Dreamer observing the ART of PIV router's flow

The router trained on the cylinder collection
(`art_of_piv_cylinder_rpm_photo`) picks one of two DIS configs per image
pair; the agent observes the chosen flow on the 16x16 grid. It expects the
collection's camera crop, so select `camera=cylinder_collection`. The
vision node logs the router's choice and logits per flow
(`vision/flow/choice`, `vision/flow/logit_<member>`); `+vision.gpu` puts
it on a GPU apart from Dreamer's.

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9473.sock CUDA_VISIBLE_DEVICES=0,1 uv run python -m \
    experiments.drag_control.setup_v1.run \
    agent=dreamer 'agent.observations=[torque,flow]' \
    agent.estimator=art_of_piv_cylinder_rpm_photo \
    camera=cylinder_collection +vision.gpu=3 \
    'cylinders.cylinder_ids=[3,4,5]' 'propellers.prop_ids=[8,20]' \
    'propellers.prop_speeds_rpm=[-200,200]'
```

### Scripted-sine oracle (calibration, no learning)

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9472.sock uv run python -m \
    experiments.drag_control.setup_v1.run agent=oracle \
    mode=drag_reduction agent.sine.freq_hz=3.0 agent.sine.amp=1.0
```

`agent=oracle` drives every commanded cylinder with one fixed command,
`agent.sine.bias + agent.sine.amp * sin(2 pi agent.sine.freq_hz t)`
(`|amp| + |bias| <= 1`, `bias` defaults to 0), through the unchanged
env, reset, and reward plumbing, and logs each episode's mean per-step
reward at episode end -- the instrument for calibrating signs and reward
values before any RL run. `agent.sine.amp=0` holds a constant offset
(`bias`), or no motion at all.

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
- Flow-field estimates when `agent.observations` lists `flow`, with an
  ART of PIV router's choice and logits (`vision/flow/choice`,
  `vision/flow/logit_<member>`)
- Per-episode reward and score via Goggles / W&B

With `storage.enabled` (the default) the run folder also keeps
everything locally (`experiments/shared/run_storage.py`):

- `log.jsonl`: every metric above, with its episode, step and time.
- `vector_fields/vision/image_pair_<step>.npy`: the full camera pair as
  one uint8 `(H, W, 2)` array every `storage.image_period_s` (0.1 s, about
  every third pair at the ~30 Hz camera rate; ~1.8 MB a pair). Raw arrays
  keep up with the camera; PNG encoding in the storage handler does not
  (at most ~28 pairs/s). With `storage.wandb_payloads=true` the pair is
  logged as two images instead, so W&B can render them.
- `vector_fields/vision/flow_<step>.npy`: the published flow grid every
  `storage.flow_period_s` (0.1 s).

Images and flow fields are stored only during episodes, not during resets
or shutdown.

Pairs and flow fields are captured only when `agent.observations` lists
`flow`, so a torque-only run does not launch the camera for them. They
stay out of W&B (`storage.wandb_payloads: false`): the vision node emits
them on the `flowgames_payloads` scope, which only the run folder's
storage records, while every metric still streams to W&B. Set
`storage.wandb_payloads=true` to upload them too, or
`FLOWGAMES_USE_WANDB=false` to keep everything local.

## Pinball spatial flow tracking

`+experiment=pinball_flow_tracking_dreamer` runs a flow-tracking task on the
drag_control defaults: 30 Hz steps, 60-second episodes (1800 steps), Dreamer
`size25m` and continuous cylinder actions. The two 16×16 targets are uniform
leftward flow `(-2,0)` and a stationary top half with the bottom still moving
`(-2,0)`. Each episode is 30 seconds uniform, then 30 seconds split
(`flow_tracking.switch_period_s`). Top means native
camera rows 8–15 after the vertical display flip.

ART selects between the two DIS tunings in `pinball_dis_library.yaml`.
After reduction to 16×16, each 30 Hz field is averaged with the two before it.
Averaging resets each episode and uses only available fields while its window
fills. Reward is `-mean(||F - target||₂)/2`, using this averaged field in
source-image pixels per image pair.

The vision node publishes the averaged field on `vision.flow_reference` with
its episode time, in place of the `vision.flow` observation. Dreamer observes:

- `target_flow` and `flow`: 16×16×2 images. Both map
  `[-flow_scale, flow_scale]` (4 by default) to Dreamer's `[0, 1]` image
  range, so the convolutional encoder sees them as one 4-channel image.
- `time`: episode time divided by `episode_seconds`, in `[0, 1]`.
- `tracking_reward`: the reward of the same field.
- `motors.speed` of cylinders 3, 4 and 5 only, and the previous action.

Actions are the standard continuous `[-1, 1]` per cylinder, scaled to
±150 RPM. Propellers 8 and 20 stay at −200 and +200 RPM. The torque node is not
launched: resets use the drag_control sequence (motors to zero, baseline,
60-second settle) without the torque-reference collection. The preset trains
for 20 episodes.

Supply the matching ART checkpoint at launch. The preset includes the router
architecture and DIS library; model weights are supplied separately. Use the
camera calibration in your machine's `FLOWGAMES_LOCAL_CONFIG` overlay. For a
configuration-only check, append `--cfg job --resolve`:

```bash
FLOWGAMES_SIM=false CUDA_VISIBLE_DEVICES=0,2 \
  uv run python -m experiments.drag_control.setup_v1.run \
  +experiment=pinball_flow_tracking_dreamer art_checkpoint="$ART_CHECKPOINT"
```

The preset reserves GPU 1 for ART; Dreamer sees GPUs 0 and 2. Native local
storage keeps every camera image pair and every raw and averaged flow field
(capture periods shorter than one frame), plus per-step ART choices and logits,
cylinder commands and motor feedback, the per-half targets, measured flows,
errors and reward (`vision/reference/*`), and timing metrics. The packed
observation is 2-D, so the environment logs its statistics, not every value. Checkpoints and learning curves use Dreamer's existing local
logger. Add `viewer=true` to watch the flow and the motors live; the viewer
has no torque panel here.
