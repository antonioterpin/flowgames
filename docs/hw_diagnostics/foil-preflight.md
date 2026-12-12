# Foil checks before a run

Use this procedure before running `experiments.foil_control.setup_v1.run`
on hardware. Device and search defaults are defined in
`src/experiments/shared/configs/kstx06plus.yaml`,
`src/flowgames/actuation/kstx06plus/config.py`, and the foil experiment's
`configs/agent/beacon.yaml` preset.
Use the intended run's joint limits, flow settings and measurement durations
throughout these checks.

## Prepare the setup

Check power, wiring and mechanical clearance. Fill the water channel and
keep hands and tools clear of the foil and propellers. Check for processes
left by an earlier run:

```bash
uv run --no-sync flowgames-pids list
```

Stop any earlier run before using an operator tool. If it left joints active,
use [`release`](kstx06plus-operator.md#release-brake-every-joint).

Identify the CAN channels using [CAN channels](can-channels.md). In the
commands below, set `FOIL_CHANNEL` to the verified channel index. If the load
cell or propellers use a different bus, use that bus's channel for their tools.
Runs combine shared and local defaults with each component's experiment
settings. Foil-control exposes these as `foil`, `load_cell` and
`propellers.actuator`, so the components can use different channels.
Operator tools take `--channel` explicitly. Run one tool at a time on each bus.

## Check the joints

Listen for the configured joints, then inspect their firmware settings:

```bash
uv run --no-sync python -m flowgames.actuation.kstx06plus.hw.cli --channel "$FOIL_CHANNEL" scan
uv run --no-sync python -m flowgames.actuation.kstx06plus.hw.cli --channel "$FOIL_CHANNEL" params
uv run --no-sync python -m flowgames.actuation.kstx06plus.hw.cli --channel "$FOIL_CHANNEL" watch
```

`scan` and `watch` only listen. **`params` brakes each joint before reading it.**
Check that every configured joint responds with angle telemetry and that its
firmware travel limit covers the intended run's range. `_TP_` or `_ADC_`
telemetry indicates an uncalibrated joint or assembly mode; see the
[operator guide](kstx06plus-operator.md#scan-what-is-on-the-bus).

Run the self-test at a small angle, then at the intended operating range in
both directions. Set `TEST_ANGLE_DEG` for each check:

```bash
uv run --no-sync python -m flowgames.actuation.kstx06plus.hw.cli --channel "$FOIL_CHANNEL" test --angle "$TEST_ANGLE_DEG" --both-directions
```

The test activates the joints. Check its settling results and confirm that
all joints return to neutral and brake. Investigate a failed check or an
over-current trip before increasing the range. The tool's `--help` lists
its angle limit and settling defaults.

## Check the load cell

With the propellers stopped, wait for the water to settle. Read the load
cell's settings and watch its readings:

```bash
uv run --no-sync python -m flowgames.loadcell.can.hw.cli --channel "$FOIL_CHANNEL" params
uv run --no-sync python -m flowgames.loadcell.can.hw.cli --channel "$FOIL_CHANNEL" watch
```

Check the parameter dump, signs, calibration mass, sampling rate and noise
against the setup's calibration record. Tare and verify the zero:

```bash
uv run --no-sync python -m flowgames.loadcell.can.hw.cli --channel "$FOIL_CHANNEL" tare
uv run --no-sync python -m flowgames.loadcell.can.hw.cli --channel "$FOIL_CHANNEL" watch
```

Apply a known mass to each measurement axis in turn. Check the sign, force
magnitude and response on the unloaded axis using the
[load-cell calibration procedure](load-cell.md#calibrate). Remove the mass
when finished. The experiment tares again during startup, before starting
the flow.

## Check the propellers

Use the motor IDs and signed speeds from the selected propeller config.
With the motors idle, run `flowgames-myactuator --channel "$FOIL_CHANNEL"
scan`, supplying each ID with `--motor-id`. The scan sends zero-speed commands.

Use `flowgames-myactuator-test` to check motion at the intended speeds; its
`--motor ID=RPM` option accepts each motor's ID and signed speed. This diagnostic
reads the `myactuator` section of `local.yaml`. Confirm that feedback follows
the commands and that all propellers stop when the diagnostic finishes.
See the [MyActuator guide](myactuator.md#first-checks-and-expected-results)
for the command options.

While the diagnostic holds the bus, a joints tool on the same channel must
be refused by the bus lock. When the diagnostic ends, wait for the water to
settle before another tare. Investigate repeated feedback timeouts rather
than treating them as confirmation that a motor is running correctly.

## Run a short BEACON search

Choose a small trial budget and an initial sample smaller than that budget
so the check exercises both initialization and model-based proposals. Set
`TRIAL_BUDGET` and `INITIAL_POSES` accordingly:

```bash
FLOWGAMES_USE_WANDB=false uv run --no-sync python -m \
    experiments.foil_control.setup_v1.run agent=beacon \
    agent.budget="$TRIAL_BUDGET" agent.init_size="$INITIAL_POSES"
```

Apply the same device overrides planned for the full run. For example,
`+foil.max_angle_deg` changes the actuator limits used by BEACON, and
`+foil.wall_limit_mm` changes the target-pose clearance. These are actuator
settings; see the [foil-control guide](../experiments/setup_v1/foil_control.md).

With a tip limit configured, the actuator scales targets that exceed it
uniformly toward neutral. This applies to every joint range and to partial
commands, which can also change the other joints' targets. The limit checks
the target pose. Check motion-path clearance separately.
BEACON filters proposals using the same limit, and the pose oracle rejects
poses that would need scaling. During an episode, `<name>/wall_scale` records
the factor applied by the actuator; a value below one means it changed the
requested pose.

Check the following sequence:

1. Each device logs the expected CAN channel. Stop before the propellers
   start if a channel is wrong.
2. The load cell tares with the flow off, then the devices report ready.
3. Each candidate runs in its own episode. Reset brings the joints to
   neutral, sets the propeller speeds, waits for `reset_settle_s` and
   collects the configured reference. It then moves to the candidate and
   waits for the same `reset_settle_s`. If `home_settle_s` is set, the
   wait at neutral uses it instead.
4. The candidate is measured for `max_steps_per_episode` environment steps.
5. After the last evaluation, shutdown stops the propellers, returns the
   joints to neutral and brakes them.

In the run's output folder, check `artifacts/trial_<step>.json` for completed evaluations
and finite force measurements. The boundary report requires enough
nondegenerate outcomes; a small or interrupted run may not provide them.
With `storage.enabled`, `log.jsonl` records warnings and measurements.

Confirm shutdown with `flowgames-pids list` and the joints' `release` tool.
The latter should report that the joints were already braked.

## Start the full run

Use the same verified configuration with the intended search budget:

```bash
uv run --no-sync python -m experiments.foil_control.setup_v1.run agent=beacon
```

For remote sessions, use a terminal multiplexer to keep the run active
across SSH disconnections. Set `FLOWGAMES_USE_WANDB=false` if W&B logging is
unwanted; local storage is controlled separately by `storage.enabled`.

`on_overcurrent` belongs to the actuator configuration. Its default, `stop`,
latches a fault on a trip and starts shutdown. If the experiment calls for
continued operation, `+foil.on_overcurrent=continue` logs and counts trips
while the firmware handles the affected joint. A joint exceeding
`max_overcurrent_trips` still causes a fault. These settings can also be
supplied through the shared `kstx06plus` configuration or its local overlay.

The solver includes measurements recorded during trips. Check the joint
feedback against the requested angles when reviewing those measurements.

Estimate duration from the configured budget, reset, reference collection and
episode lengths, allowing for proposal computation and startup. Follow
completed trials in `artifacts/trial_<step>.json` and inspect trip warnings
in the run log.

## Troubleshooting

| Symptom | Action |
|---|---|
| The run needs to stop | Press Ctrl+C and wait for shutdown. Completed evaluations remain in `artifacts/trial_<step>.json`. |
| A trip or another fault stops the run | The driver starts a bounded return to neutral, then brakes the joints. Inspect shutdown warnings and the affected hardware before restarting. |
| A joint remains active | Use the joints' `release` command on its verified channel. |
| A propeller remains active | Use `flowgames-myactuator stop` with its channel and motor ID. |
| The bus lock refuses a tool | Check for a live run or another tool on that channel. |
| A device uses the wrong channel | Recheck adapter identities and `local.yaml`; see [CAN channels](can-channels.md). |

A new BEACON run starts a new search; resuming a previous run is not supported.

## Record the checks

Keep these measurements with the setup's calibration record and run config:

- adapter identities, channels and responding nodes;
- joint travel limits, trip settings, settling results and noise;
- load-cell calibration, zero, sampling rate and noise;
- propeller commands, measured speeds and shutdown results;
- short-run measurements, warnings and output directory.
