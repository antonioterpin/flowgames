# KSTX06plus joints operator tool

The operator tool for the seven KSTX06plus joints of the hydrofoil (CAN nodes 101 to 107, on the bus with the load cell, node 108). Use it at the setup to see what is on the bus, read each joint's settings, watch the joints' angles, move a joint, run the joints' self-test, brake every joint after a crash, and commission a new joint. It lives in `src/flowgames/actuation/hw/kstx06plus/cli/` and runs as `python -m flowgames.actuation.hw.kstx06plus.cli`.

Most commands never activate a joint. Only `move`, `neutral` and `test` do: they drive the joints through the run's own driver, so every move keeps within the joints' velocity and acceleration limits and within ±10°, the joints' travel ceiling in FlowGames. A run keeps to ±5° unless it asks for more (`joint_range_deg`), up to the same ceiling; the tool reaches the ceiling so you can check the joints out before a run goes there.

## Before you start

- **Kvaser drivers.** The tool uses the same Kvaser adapter and `canlib` setup as the MyActuator motors: follow [MyActuator's driver setup](myactuator.md#driver-setup), and its [troubleshooting](myactuator.md#troubleshooting-linux) if `canlib` sees no channel.
- **No run on the bus.** The tool takes the bus for itself: while a FlowGames run uses the channel it is refused (*"A FlowGames run is using CAN channel 0"*), and a run refuses to start while the tool is open.
- **No other tool on the joints.** Close any other CAN tool on the bus. If another program commands a joint while the tool talks to it, the tool stops with *"Another sender sent ... to joint node N"*.
- **Before `move`, `neutral` or `test`:** the foil must be free to move, with hands and tools clear of it. Every joint is activated, and keep the joints' power within reach.

## The command line

```bash
uv run python -m flowgames.actuation.hw.kstx06plus.cli [--channel N] [--bitrate RATE] COMMAND [COMMAND OPTIONS]
```

Run it from the repository's root. The bus options come **before** the command; the command's own options come after it.

| Bus option | Default | Meaning |
|---|---|---|
| `--channel N` | `0` | Kvaser channel index |
| `--bitrate RATE` | `1M` | Bitrate to open the bus at: `125K`, `250K`, `500K` or `1M` |

| Command | What it does | Moves a joint? |
|---|---|---|
| `scan [--seconds S]` | Lists every node heard and what it sends | No: only listens |
| `watch [--seconds S] [--node N ...]` | Shows the joints' live angles, then each one's mean, std and range | No: only listens |
| `params [--node N ...]` | Prints each joint's saved settings, decoded | No: brakes it first |
| `release [--node N ...]` | Brakes each joint (`_DIAG_`), saying which were active | No: brakes it |
| `move --node N --angle DEG` | Moves one joint, holds it until Enter, then returns every joint to 0° | **Yes** |
| `neutral` | Returns every joint to 0°, then brakes them | **Yes** |
| `test` | The self-test: each joint to +5° (up to +10°) and back, checking it settles | **Yes** |
| `set-node --node N ADDRESS` | Saves a new node address on one joint | No: brakes it first |
| `set-bitrate --node N RATE` | Saves a new bitrate on one joint | No: brakes it first |

`--node` may be repeated to pick several joints; without it, a command acts on all seven, 101 to 107. Help for the tool, and for each command:

```bash
uv run python -m flowgames.actuation.hw.kstx06plus.cli --help
uv run python -m flowgames.actuation.hw.kstx06plus.cli test --help
```

**Exit codes:** `0` done; `1` not done, with one line saying why (a busy bus, a joint missing, silent or refusing, a joint that did not settle, a cancelled command); `2` a mistake on the command line, found before the bus is opened. Ctrl+C ends any command with one line and releases the bus; a command that moves joints first returns every joint to 0° and brakes it (a second Ctrl+C brakes them at once), and `watch` gives the numbers so far.

**Degrees:** every angle the tool takes or shows is in the foil's frame, as a run's: a positive angle turns each joint the way the foil counts positive. The joints are mounted alternately, so the tool sends the odd joints (101, 103, 105, 107) the angle asked for and the even joints (102, 104, 106) its negative: `move --node 102 --angle 2` sends −2° to joint 102's own sensor. `params` shows the firmware's settings as the joint sends them.

**Several tools at once:** if another FlowGames tool that logs through goggles runs at the same time, put `GOGGLES_SOCKET=/run/user/$UID/gg-9683.sock` in front of the command, to keep their logs apart.

The outputs below show the layout; their numbers are examples, not the setup's. Most were made against the test suite's fake joints, which follow every setpoint at once: real joints take longer to settle and overshoot a little.

## scan: what is on the bus

Listens for a second and lists every node heard: what it sends, how often, and its latest value. It sends nothing, so it is the safe first command. It exits 1 when a joint is not heard.

```bash
# One second (the default)
uv run python -m flowgames.actuation.hw.kstx06plus.cli scan

# Five seconds, for steadier rates
uv run python -m flowgames.actuation.hw.kstx06plus.cli scan --seconds 5
```

```text
Listening on CAN channel 0 at 1M for 1 s...
Node  Sends                             Rate  Latest
101   _AA_ angle                      100 Hz  +0.120 deg
102   _AA_ angle                      100 Hz  -0.050 deg
...
107   _AA_ angle                      100 Hz  -0.110 deg
108   untagged                         98 Hz
All 7 joints heard.
```

What a node sends tells its state: `_AA_ angle` is a calibrated joint; `_TP_ raw ADC (uncalibrated)` a joint without a calibration, which sends raw counts instead of angles; `_ADC_ raw ADC (assembly mode)` a joint left in assembly mode (`release` takes it out); `untagged` the load cell's lift and drag. A joint missing is named (*"Joints not heard: 105."*), and another program commanding a joint is warned of.

## watch: live angles and their statistics

Shows each joint's latest angle every second, then each one's angle count, mean, sample standard deviation, minimum and maximum: where each joint sits, and its sensor's noise. It sends nothing. Ctrl+C stops it early, with the numbers so far.

```bash
# Every joint for 10 seconds (the default)
uv run python -m flowgames.actuation.hw.kstx06plus.cli watch

# Joints 101 and 103 for 60 seconds, to measure their noise
uv run python -m flowgames.actuation.hw.kstx06plus.cli watch --seconds 60 --node 101 --node 103
```

```text
Watching joints 101, 103 for 60 s...
  101 +0.120  103 +0.310  (deg)
  ...
101: 6000 angles, mean +0.118 deg, std 0.004 deg, min +0.110 deg, max +0.127 deg
103: 6000 angles, mean +0.309 deg, std 0.005 deg, min +0.297 deg, max +0.322 deg
```

A joint that sends no angle, such as an uncalibrated one, is named (*"105: no angle heard."*), and `watch` exits 1.

## params: each joint's settings

Reads each joint's settings and prints them decoded, with their units. The joint is braked first (`_DIAG_`), since it sends its settings in no other mode: harmless while no run is going. Without `--node`, it reads all seven in turn, and carries on past a joint that does not answer.

```bash
# Every joint
uv run python -m flowgames.actuation.hw.kstx06plus.cli params

# Joint 103 only
uv run python -m flowgames.actuation.hw.kstx06plus.cli params --node 103

# A new joint, still at the factory address
uv run python -m flowgames.actuation.hw.kstx06plus.cli params --node 1
```

```text
Joint 103:
  CAN address:      0x67 (103)
  CAN bitrate:      1M
  Travel limit:     ±12.000 deg
  ADC counts/deg:   91.022
  PID gains:        P 0.001000, I 0.000000, D 0.000000
  Dead band:        off
  Current:          trip at 0.900 A, jiggle test up to 0.150 A
  Telemetry period: 10 ms
  Input filter:     IIR off (cut-off 20.000 Hz)
  Front end:        gain 4.700 (Rf/Rin), DAC pivot 2048, INA219 at 0x40
```

(The values are an example.) The travel limit is the firmware's own clamp on every setpoint; FlowGames keeps within ±10° whatever it is, and a run within its own range, ±5° by default; keep the firmware's limit at least that wide. `ADC counts/deg: 0 (uncalibrated)` means the joint has no calibration and sends no angles. The current trip is where the joint stops with `_OC_`. A setting the tool does not know, from a newer firmware, is shown as the joint sends it.

## release: brake every joint

Sends `_DIAG_` to each joint: its motor braked, its setpoints ignored. **This is the way out after a crash:** the joints' firmware has no timeout of its own, so a joint left active by a program that crashed, or was killed, keeps holding its last setpoint for as long as it is powered.

```bash
# Every joint
uv run python -m flowgames.actuation.hw.kstx06plus.cli release

# Joint 104 only
uv run python -m flowgames.actuation.hw.kstx06plus.cli release --node 104
```

```text
Joint 101: already braked.
...
Joint 104: was active (or in assembly mode), now braked.
...
```

A joint that does not answer is named, and the others are still braked.

## move: move one joint

Activates every joint, each held where it stands, then moves one joint to an angle within ±10° while the others hold. It says how the joint settled: when it came within the tolerance (0.2° by default) and stayed there for 0.5 s, its error and its overshoot. Then it holds the angle until you press Enter, and returns every joint to 0° and brakes them.

```bash
# Joint 103 to +2.5 deg
uv run python -m flowgames.actuation.hw.kstx06plus.cli move --node 103 --angle 2.5

# A small first move
uv run python -m flowgames.actuation.hw.kstx06plus.cli move --node 103 --angle 1

# Leave it braked at -2.5 deg instead of returning it
uv run python -m flowgames.actuation.hw.kstx06plus.cli move --node 103 --angle -2.5 --stay

# A looser check: within 0.5 deg, 10 s to get there
uv run python -m flowgames.actuation.hw.kstx06plus.cli move --node 103 --angle 2.5 --tolerance 0.5 --timeout 10
```

```text
Moving joint 103 to +2.500 deg; the others hold where they stand.
Joint 103 settled at +2.500 deg (error +0.000 deg) after 0.34 s; overshoot 0.000 deg.
Holding. Enter to return every joint to 0 deg and release them:
Joint 101: +0.000 deg
...
Joint 107: +0.000 deg
Every joint at 0 deg and braked.
```

The settle time is when the joint first came within the tolerance for good. A joint that does not settle is said, with where it stayed (*"Joint 103 did not settle within 0.2 deg of +2.500 deg in 5 s: it stayed at +1.870 deg"*), every joint is still returned and braked, and `move` exits 1. With `--stay`, every joint is braked where it is: the joint moved stays there, braked, until something drives it again.

Activating a joint can make it twitch for up to 10 ms toward its previous setpoint: the firmware restarts its setpoint ramp there before the tool's hold takes over. Joints usually rest near 0°, where every session leaves them, so the twitch is usually too small to see.

## neutral: every joint to 0°

Activates every joint, returns each to 0°, says where each ended up, then brakes them all: what a run does when it stops. A joint that did not get within 0.2° of 0° is named, and `neutral` exits 1.

```bash
uv run python -m flowgames.actuation.hw.kstx06plus.cli neutral
```

```text
Returning every joint to 0 deg...
Joint 101: +0.000 deg
...
Joint 104: +3.000 deg, not at 0 deg
...
1 joint did not reach 0 deg; every joint is braked.
```

## test: the self-test

Tests each joint in turn while the others hold where they stand: to +5° and back to 0°, each time checking it settles within 0.2° for 0.5 s straight, within 5 s. A joint passes when it settled there and back. A joint that fails is noted and the test carries on to the next one. At the end every joint is returned to 0° and braked, then a table and the number of joints that passed are said; `test` exits 0 only when every joint passed.

```bash
# The full test: every joint to +5 deg and back
uv run python -m flowgames.actuation.hw.kstx06plus.cli test

# A gentle first run, +1 deg
uv run python -m flowgames.actuation.hw.kstx06plus.cli test --angle 1

# Both ways: +5 deg and back, then -5 deg and back
uv run python -m flowgames.actuation.hw.kstx06plus.cli test --both-directions

# Joints 103 and 105 only
uv run python -m flowgames.actuation.hw.kstx06plus.cli test --node 103 --node 105
```

```text
Self-test of joints 101, 102, 103, 104, 105, 106, 107: each to +1.000 deg and back to 0 deg, settled within 0.2 deg for 0.5 s, 5 s each.
Joint 101 to +1.000 deg: settled in 0.18 s; back at 0 deg.
...
Every joint at 0 deg and braked.
Joint  Target  Settled  Settle time  Final error  Overshoot  Back at 0
101    +1.000  yes      0.18 s       +0.000       0.000      yes
102    +1.000  yes      0.20 s       +0.000       0.000      yes
...
7 of 7 joints passed.
```

`--angle` is how far each way, above 0° and at most 10° (5° by default); `--tolerance` and `--timeout` loosen or tighten the check. Ctrl+C returns and brakes every joint, and gives the rows so far.

## set-node: give a joint an address

Saves a new node address on one joint, which then reboots at it. A new joint answers at the factory address, 1, and so does every joint after a firmware update that changes the settings' format: **commission one new joint at a time, with only that new joint on the bus besides commissioned ones.** The tool first listens: it refuses a joint it does not hear, and an address already on the bus, since two nodes at one address would both answer. You type the new address again to confirm; anything else, or Ctrl+C, sends nothing. After the save, the tool listens for the joint at its new address.

```bash
# Commission a new joint as joint 4
uv run python -m flowgames.actuation.hw.kstx06plus.cli set-node --node 1 104

# Then talk to it at its new address
uv run python -m flowgames.actuation.hw.kstx06plus.cli params --node 104
```

```text
Type 104 again to save it as joint 1's new address: 104
Saved. Joint 1 reboots at 104; listening for it...
Joint 1 now answers at 104.
```

Addresses run from 0 to 254 (255 is the broadcast address, which every joint obeys; the tool never sends to it). The joints use 101 to 107 and the load cell 108.

## set-bitrate: change a joint's bitrate

**Every node on a CAN bus must use the same bitrate, and the joints run at 1M**: change it only with the whole bus. Saves a new bitrate on one joint after you type it again; the joint reboots onto it at once, and the tool checks it has gone quiet at the old bitrate. From then on it is heard only with `--bitrate` set to the new one.

```bash
# Joint 103 to 500 kbit/s
uv run python -m flowgames.actuation.hw.kstx06plus.cli set-bitrate --node 103 500K

# Talk to it at its new bitrate
uv run python -m flowgames.actuation.hw.kstx06plus.cli --bitrate 500K params --node 103

# Bring it back to 1 Mbit/s
uv run python -m flowgames.actuation.hw.kstx06plus.cli --bitrate 500K set-bitrate --node 103 1M
```

```text
Every node on a CAN bus must share one bitrate, and the joints run at 1M. After this, joint 103 is heard only with --bitrate 500K.
Type 500K again to save it as joint 103's new bitrate: 500K
Saved. Joint 103 reboots onto 500K; checking it has gone quiet at 1M...
Joint 103 is no longer heard at 1M. Reach it with --bitrate 500K.
```

## Recipes

### A first session on the setup

With the joints and the load cell powered, no run, and no other CAN tool on the bus:

```bash
uv run python -m flowgames.actuation.hw.kstx06plus.cli scan
uv run python -m flowgames.actuation.hw.kstx06plus.cli params
uv run python -m flowgames.actuation.hw.kstx06plus.cli watch --seconds 10
```

Every joint should be heard sending `_AA_` angles at about 100 Hz, and sit still within a few hundredths of a degree. Then, with the foil free to move and hands clear, a small move, a return, and the self-test, gentle first:

```bash
uv run python -m flowgames.actuation.hw.kstx06plus.cli move --node 103 --angle 1
uv run python -m flowgames.actuation.hw.kstx06plus.cli neutral
uv run python -m flowgames.actuation.hw.kstx06plus.cli test --angle 1
uv run python -m flowgames.actuation.hw.kstx06plus.cli test
```

### Before a run past ±5°

A run with `joint_range_deg` above 5 takes the joints further than the self-test's default. Check them out that far first, gently, then both ways:

```bash
uv run python -m flowgames.actuation.hw.kstx06plus.cli test --angle 7
uv run python -m flowgames.actuation.hw.kstx06plus.cli test --angle 10 --both-directions
```

Each joint's firmware travel limit (`params`) must be at least as wide as the run's range, or the firmware clamps its setpoints there.

### After a crash

A program that crashed may have left joints active, holding their last setpoint:

```bash
uv run python -m flowgames.actuation.hw.kstx06plus.cli release
```

If the tool is refused because *"A FlowGames run is using CAN channel 0"* although no run is going, another FlowGames process still has the channel open: a crashed process frees it, so look for one that is still alive.

### Commission a new joint

With only the new joint on the bus besides the commissioned ones:

```bash
uv run python -m flowgames.actuation.hw.kstx06plus.cli scan
uv run python -m flowgames.actuation.hw.kstx06plus.cli params --node 1
uv run python -m flowgames.actuation.hw.kstx06plus.cli set-node --node 1 104
uv run python -m flowgames.actuation.hw.kstx06plus.cli test --node 104 --angle 1
```

`scan` shows the new joint at 1; if it sends `_TP_` rather than `_AA_`, it has no calibration yet.

## When it says no

| The tool says | Do this |
|---|---|
| *A FlowGames run is using CAN channel 0* | Stop the run first |
| *Another operator tool is using CAN channel 0* | Close the other tool (this one, the load cell's or MyActuator's) |
| *Joint node N did not answer _DIAG_ within 1.0 s* | Check the joint's power, its address (`--node 1` for a new joint) and `--bitrate` |
| *No _AA_ telemetry from joint node(s) [N]* | The same: `move`, `neutral` and `test` need an angle from every joint before they activate any. A joint `scan` shows sending `_TP_` is there but uncalibrated, so it sends no angle |
| *Joints not heard: N.* | Check the joint's power, its address and `--bitrate` |
| *Another sender sent ... to joint node N* | Close any other program on the bus |
| *Joint node N reported an over-current trip (_OC_)* | The joint stalled or is blocked: check it moves freely, then `release` |
| *Joint N did not settle within ...* | Check the joint moves freely, and its settings with `params` |
| *Node N is already on the bus* | Pick another address, or take the other node off the bus |
| *Joint N is not heard at ADDRESS within 5 s* | Power-cycle the joint, then `scan` |
| *could not save ... (_E1_)* | The joint's memory refused the save; it keeps its old setting. Try again |

The tool never runs the joints' motor test (`_MT_`): it is too aggressive for the foil.

## Source

[`src/flowgames/actuation/hw/kstx06plus/cli/`](https://github.com/antonioterpin/flowgames/blob/main/src/flowgames/actuation/hw/kstx06plus/cli/)
