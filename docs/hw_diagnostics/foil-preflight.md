# Foil preflight checks

The checks to run on the setup before a foil run, and before a BEACON campaign above all: a campaign takes about 2½ to 3 hours, tares the load cell once, and cannot be resumed. They take about 30 minutes. Each check reuses an operator tool, so the details are on its own page: the [joints](kstx06plus-operator.md), the [load cell](load-cell-operator.md) and [MyActuator](myactuator.md).

The order matters: listening first, then the joints, then the load cell with the water still, then the propellers, and last a short BEACON run that goes through every step of the real one.

| # | Check | Moves something? | Pass when |
|---|---|---|---|
| 1 | The adapter and the bus | No | Every joint and the load cell are heard |
| 2 | The joints | **The foil** | 7 of 7 joints pass the self-test both ways, out to the run's range |
| 3 | The load cell | No | Quiet at rest, near 0 after a tare, the right sign and size under a known mass |
| 4 | The propellers | **The flow** | Both motors answer and hold their speeds; the bus guard refuses a tool |
| 5 | A 6-pose BEACON run | **Both** | The run goes start to finish on the right channel and writes its files; everything ends stopped |
| 6 | The campaign | **Both** | 500 lines in `trials.jsonl`, and the boundary files |

Fill in the [record sheet](#record-sheet) as you go.

## Before you start

- **Powered:** the seven joints, the load cell and the two propellers; the Kvaser adapter plugged in.
- **Clear:** the foil free to move, the propellers free to turn, hands and tools away from both, the water channel filled.
- **Nothing else on the bus:** no run and no other CAN tool. Check that no FlowGames process is left from an earlier session:

  ```bash
  uv run --no-sync flowgames-pids list
  ```

  If a live process is listed, stop it with `uv run --no-sync flowgames-pids kill`, then run [`release`](kstx06plus-operator.md#release-brake-every-joint) on the joints.
- **The PC:** BEACON needs about 3 GB of free memory (`free -h`). For the campaign, W&B logged in, or `FLOWGAMES_USE_WANDB=false`.
- **Several Kvaser adapters:** the commands below use channel 0. On a machine with more than one adapter, first find the foil's channel and write it in `local.yaml`, as [CAN channels](can-channels.md) shows, then put `--channel N` in front of every tool command below (after `cli` or `flowgames-myactuator`). Runs take the channel from `local.yaml`.

Each tool takes the bus for itself and gives it back when it ends, so run them one at a time, unless a step says otherwise.

## 1. The adapter and the bus

Nothing here sends a command.

```bash
uv run --no-sync flowgames-myactuator channels
uv run --no-sync python -m flowgames.actuation.hw.kstx06plus.cli scan --seconds 5
```

**Expect:** the foil's adapter among the physical Kvaser channels; then all seven joints sending `_AA_ angle` at about 100 Hz, and node 108 sending `untagged` at about 100 Hz: *"All 7 joints heard."* The propellers send nothing until they are asked, so they are not listed here.

A joint sending `_TP_` or `_ADC_` instead of `_AA_` is uncalibrated or in assembly mode: see [scan](kstx06plus-operator.md#scan-what-is-on-the-bus).

## 2. The joints

The first two commands only listen (`params` brakes each joint first, which is harmless).

```bash
uv run --no-sync python -m flowgames.actuation.hw.kstx06plus.cli params
uv run --no-sync python -m flowgames.actuation.hw.kstx06plus.cli watch --seconds 10
```

**Expect:** every joint answers `params`; note its current trip, dead band and travel limit. The travel limit must be at least the run's range. `watch` shows each joint still, with a standard deviation of a few thousandths of a degree.

Then the self-test, gentle first, then out to the range the run will use: ±5° by default. **The foil moves.**

```bash
uv run --no-sync python -m flowgames.actuation.hw.kstx06plus.cli test --angle 1
uv run --no-sync python -m flowgames.actuation.hw.kstx06plus.cli test --both-directions
```

For a run with `joint_range_deg` above 5, test out to that angle too, for example 10°:

```bash
uv run --no-sync python -m flowgames.actuation.hw.kstx06plus.cli test --angle 10 --both-directions
```

**Expect:** *"7 of 7 joints passed."* each time, and every joint back at 0° and braked at the end. The middle joints (103 to 106) overshoot by up to about 1° and take up to about 2.5 s to settle at 5°; that passes.

A joint that stops just outside the 0.2° tolerance can fail when its dead band (in `params`) is as wide as the tolerance: run the test again on that joint alone (`test --both-directions --node N`). A joint that fails again, or an over-current trip (`_OC_`), means the joint is not moving freely: look at it before going on.

## 3. The load cell

**The water still:** if the propellers have run, wait 60 s after they stop.

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9682.sock uv run --no-sync python -m \
    flowgames.loadcell.hw.cli params
GOGGLES_SOCKET=/run/user/$UID/gg-9682.sock uv run --no-sync python -m \
    flowgames.loadcell.hw.cli watch --seconds 60
```

**Expect:** the whole parameter dump, signs and last proof mass included. Then about 100 readings a second, with lift's std near 0.3 mN and drag's near 0.7 mN at rest. If `params` reports an incomplete dump, the node's firmware is not resending frames lost on the bus: see the [load cell's troubleshooting](load-cell.md#troubleshooting).

Tare, and check the new zero:

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9682.sock uv run --no-sync python -m \
    flowgames.loadcell.hw.cli tare
GOGGLES_SOCKET=/run/user/$UID/gg-9682.sock uv run --no-sync python -m \
    flowgames.loadcell.hw.cli watch
```

**Expect:** both means within about 1 mN of 0.

The signs and the size, with a known mass (say 100 g): hang it on the **lift** pulley and `watch`, then take it off, hang it on the **drag** pulley and `watch` again.

**Expect:** the channel loaded reads **positive**, about the mass in grams × 9.81 mN (100 g: about 981 mN), and the other stays small, about 1% of it. A channel reading negative has the wrong sign: fix it once on the node with [`signs`](load-cell-operator.md), never anywhere else. A size off by more than a few percent calls for a [calibration](load-cell.md#calibrate). Take the mass off at the end.

This tare is only a check: the run tares again by itself when it starts, with the flow off.

## 4. The propellers and the flow

The propellers' IDs and speeds are the run's own: 19 at −300 RPM and 22 at +300 RPM by default. Test them at the speeds the campaign will use. First, check both answer. `scan` sends them zero-speed commands:

```bash
uv run --no-sync flowgames-myactuator --channel 0 scan --motor-id 19 --motor-id 22
```

**Expect:** *"Responding motor IDs: 19, 22"*.

Then the flow for 30 s, through the run's own driver. **The propellers turn.**

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-myactuator.sock uv run --no-sync flowgames-myactuator-test \
    --motor 19=-300 --motor 22=300 --seconds 30 --no-wandb
```

For a campaign at 100 RPM, use `--motor 19=-100 --motor 22=100`.

**Expect:** both motors' feedback follows their speeds, the flow runs as in a run, and both stop after 30 s.

**The bus guard**, while the propellers turn: in a second terminal, try a joints tool.

```bash
uv run --no-sync python -m flowgames.actuation.hw.kstx06plus.cli scan
```

**Expect:** refused with *"A FlowGames run is using CAN channel 0"*, exit code 1, and the propellers carry on.

Once they stop, **wait 60 s** for the water to settle before step 5: the run tares the load cell as it starts.

## 5. A 6-pose BEACON run

A run with everything the campaign has, made short: 4 starting poses and 2 BEACON picks. W&B is left out. Give it the same settings as the campaign, for example its `joint_range_deg` and propeller speeds.

```bash
FLOWGAMES_USE_WANDB=false uv run --no-sync python -m \
    experiments.foil_control.setup_v1.run agent=beacon agent.budget=6 agent.init_size=4
```

**Expect,** in about 5 minutes:

1. The first lines name the foil's channel for all three devices: *Connecting to KSTX06plus on CAN channel N*, *Connecting to the load cell, node 108, on CAN channel N* and *Connecting to MyActuator on CAN channel N*. If one names another channel, stop with Ctrl+C before the propellers start.
2. The load cell tares with the flow off, and every device reports ready.
3. The first reset sends the joints to 0° and starts the propellers, then waits 60 s.
4. Six poses, each held 5 s then averaged over 10 s. Before each of the last two, BEACON takes a few seconds to pick; the foil holds still meanwhile.
5. The run resets once more and ends by itself: the joints at 0° and braked, the propellers stopped.

Warnings that *MyActuator feedback timed out* for motor 22, or 19, are harmless: the run does not use the propellers' feedback. A larger `read_timeout_ms` in the `myactuator` section of `local.yaml` (say 30) quiets them.

The files are in the run's folder, `results/experiments/foil_control/<date>_<time>/`:

- `trials.jsonl`: 6 lines, each with 7 angles within the run's range, and finite `lift_mn`, `drag_mn`, `lift_std_mn` and `drag_std_mn`. The spreads are the noise with the flow on: larger than step 3's at rest, not hundreds of mN.
- `boundary.csv`, `boundary_growth.csv`, `boundary.png` and `boundary_growth.png`.

Then check that everything stopped:

```bash
uv run --no-sync python -m flowgames.actuation.hw.kstx06plus.cli release
uv run --no-sync flowgames-pids list
```

**Expect:** every joint *"already braked."*, and no live process.

## 6. The campaign

Wait 60 s after the rehearsal's propellers stop. Over SSH, start a `tmux` session first (`tmux new -s beacon`), so the run survives a dropped connection; Ctrl+B then D leaves it running, and `tmux attach -t beacon` returns to it. Then:

```bash
PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu uv run --no-sync python -m \
    experiments.foil_control.setup_v1.run agent=beacon on_overcurrent=continue \
    2>&1 | tee -i results/beacon-campaign-$(date +%Y-%m-%d_%H-%M).log
```

Add the campaign's own settings, for example `joint_range_deg=10` or `'propellers.prop_speeds_rpm=[-100.0,100.0]'`.

- `JAX_PLATFORMS=cpu` keeps BEACON off the GPUs, which matters on a shared machine.
- `tee -i` keeps the console, and with it every over-current warning, in `results/`.
- **`on_overcurrent=continue`:** with the default `stop`, a single trip ends a campaign that cannot be resumed. With `continue`, a trip is logged (*Over-current trip on joint node N (n of 3 allowed)*) and the run carries on, but the tripped joint is braked by its firmware until it cools while BEACON records that pose as if the joint held its angle: treat a pose with a trip during it as suspect. A joint's fourth trip still ends the run (`max_overcurrent_trips`, 3 by default), to spare its winding.

500 poses: about 15 s each plus BEACON's pick of a few seconds, so 2½ to 3 hours. `trials.jsonl` grows by one line a pose, so `wc -l` on it shows the progress, and `grep "Over-current trip"` on the log shows the trips. Every operator tool is refused while the run goes, the load cell's `watch` included.

A joint that keeps tripping holds a pose that needs more current than its trip allows: on 2026-10-27, at a 10° range and 100 RPM, joint 103 tripped four times in 51 poses, each time while holding a pose. Try a new range or flow speed with the 6-pose run before a campaign.

## If something goes wrong

| What happens | What to do |
|---|---|
| You need to stop | Ctrl+C once in the run's terminal, and wait: it sends the joints to 0°, brakes them and stops the propellers. The poses done so far stay in `trials.jsonl` |
| A joint trips (`_OC_`) under `stop`, a joint's trips pass the cap under `continue`, or another fault | The run sends every joint to 0° and brakes it at once, then ends; it can take about two minutes to exit. BEACON keeps the poses done and draws their boundary. Check the joint moves freely before another run |
| A joint stays active after a run | `uv run --no-sync python -m flowgames.actuation.hw.kstx06plus.cli release` |
| A propeller keeps turning | `uv run --no-sync flowgames-myactuator --channel 0 stop --motor-id 19 --motor-id 22` |
| A tool is refused although no run is going | A FlowGames process is still alive: `uv run --no-sync flowgames-pids list`, then `kill` |
| The run refuses to start: *"An operator tool is using CAN channel 0"* | Close the tool |
| A run's first lines name an unexpected channel | See [CAN channels](can-channels.md): the adapters' numbers may have swapped |

A campaign stopped early cannot be resumed: a new run starts again from its first pose.

## Record sheet

| Check | Value | Last measured |
|---|---|---|
| Joints heard, rate | | 7, about 100 Hz |
| Joints' current trip, dead band, travel limit | | 0.200 A, ±0.2°, ±10° on every joint (2026-10-27) |
| Joints' noise (std) | | 0.003 to 0.006° (2026-10-18) |
| Self-test, ±1° | / 7 | |
| Self-test, ±5° both ways | / 7 | 7 / 7 (2026-10-27) |
| Self-test at the run's range, if above 5° | / 7 | |
| Load cell readings per second | | about 100 (2026-10-27) |
| Load cell noise at rest, lift / drag (std) | | 0.32 / 0.73 mN (2026-10-27) |
| Load cell signs and last proof mass (`params`) | | both negated, 43.2 g (2026-10-27) |
| Known mass: lift / drag reading | | |
| Propellers answering | | |
| Bus guard refused the tool | | |
| Rehearsal: lift / drag spread with the flow on | | 3 to 6 / 3 to 6 mN at 300 RPM (2026-10-27) |
| Rehearsal: everything stopped afterwards | | |
