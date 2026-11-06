# Load cell operator tool

The command reference for the operator at the setup: every command of the load cell's operator tool, with complete commands to copy. For what to check before starting, a first test session and troubleshooting, see [the load cell diagnostics](load-cell.md).

Use the tool only when no FlowGames run is going: it takes the bus for itself, so it is refused during a run, and a run refuses to start while it is open. Close any other CAN tool on the bus too.

## The command line

```bash
uv run python -m flowgames.loadcell.can.hw.cli [--channel N] [--bitrate RATE] [--node N] COMMAND [COMMAND OPTIONS]
```

Run it from the repository's root. The bus options come **before** the command; the command's own options come after it.

| Bus option | Default | Meaning |
|---|---|---|
| `--channel N` | `0` | Kvaser channel index |
| `--bitrate RATE` | `1M` | Bitrate to open the bus at: `125K`, `250K`, `500K` or `1M` |
| `--node N` | `108` | The load cell's node address; a new, never commissioned node answers at `1` |

| Command | What it does |
|---|---|
| `params` | Prints every saved setting, decoded |
| `watch [--seconds S]` | Shows live lift and drag, then each channel's mean, std and range |
| `tare` | Zeroes both channels on their present load |
| `signs [--lift SIGN] [--drag SIGN]` | Shows the channels' signs, or sets them |
| `calibrate --proof-mass GRAMS` | The guided calibration with your proof mass |
| `set-node ADDRESS` | Saves a new node address |
| `set-bitrate RATE` | Saves a new bitrate |

Help for the tool, and for each command:

```bash
uv run python -m flowgames.loadcell.can.hw.cli --help
uv run python -m flowgames.loadcell.can.hw.cli calibrate --help
```

**Exit codes:** `0` done; `1` not done, with one line saying why (a busy bus, a silent node, a refusal, a cancelled or aborted command); `2` a mistake on the command line, found before anything is sent. Ctrl+C ends any command with one line, `Interrupted.`, and releases the bus; during a calibration it abandons the sequence, and during `watch` it gives the numbers so far.

**Several tools at once:** if another FlowGames tool that logs runs at the same time, put `GOGGLES_SOCKET=/run/user/$UID/gg-9682.sock` in front of the command, to keep their logs apart:

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9682.sock uv run python -m flowgames.loadcell.can.hw.cli params
```

## params: read the settings

Prints every setting the node has saved. It changes nothing, so it is the safe first command, and it shows the node is there.

```bash
# The setup's load cell: node 108 on channel 0 at 1 Mbit/s
uv run python -m flowgames.loadcell.can.hw.cli params

# The same, every bus option written out
uv run python -m flowgames.loadcell.can.hw.cli --channel 0 --bitrate 1M --node 108 params

# A new node, still at the factory address
uv run python -m flowgames.loadcell.can.hw.cli --node 1 params

# A load cell on the second Kvaser channel
uv run python -m flowgames.loadcell.can.hw.cli --channel 1 params
```

```text
CAN address:    0x6C (108)
CAN bitrate:    1M
Inverse matrix: [[0, 0], [0, 0]] (x1000 g per ADC count, truncated by the node)
Signs:          lift negated, drag negated
Proof mass:     43.2 g, at the last calibration
Amplifier:      gain index 5, rate index 4
Raw mode:       off
```

These are the setup's settings on 2026-10-18. `Proof mass: never calibrated` means no calibration was ever saved. The node sends its inverse matrix in grams per ADC count, multiplied by 1000 and cut to a whole number, so its real entries, about 0.001 g per count, come out as 0: the tool shows the numbers as the node sends them. The node does not resend a frame lost on a busy bus, so when a dump arrives incomplete, the tool asks for it again, up to three times.

## watch: live readings and their statistics

Shows the latest lift and drag every second, then each channel's mean, sample standard deviation, minimum and maximum. Readings the node marks stale (NaN) are counted out and reported. It changes nothing.

```bash
# 10 seconds (the default)
uv run python -m flowgames.loadcell.can.hw.cli watch

# 60 seconds, to measure the noise
uv run python -m flowgames.loadcell.can.hw.cli watch --seconds 60

# 2 seconds, a quick look
uv run python -m flowgames.loadcell.can.hw.cli watch --seconds 2
```

```text
Watching load cell node 108 for 10 s...
  lift -0.1 mN, drag -0.3 mN
  lift 0.5 mN, drag -0.5 mN
  ...
987 readings in 10 s.
lift: mean -0.008 mN, std 0.726 mN, min -7.521 mN, max 5.646 mN
drag: mean -0.092 mN, std 1.271 mN, min -13.706 mN, max 11.216 mN
```

This is the setup at rest, just after a tare. A force reads in mN: a mass of m grams hanging in a channel's direction reads about m × 9.81 mN (100 g: about 981 mN). About 98 readings a second arrive rather than 100: the node does not resend a reading lost on a busy bus. Ctrl+C stops `watch` early, with the numbers of what arrived so far.

## tare: zero both channels

Zeroes both channels on the load they carry now, then waits about 2 s for the new zero to settle. **The flow must be off and settled** (60 s after the thrusters stop), or the zero takes in the flow's own drag. The zero lives in the node's memory only until it reboots, and the node tares itself at every boot.

```bash
uv run python -m flowgames.loadcell.can.hw.cli tare
```

```text
Tared: load cell node 108 answered Ack, and the new zero has settled.
```

To check it, watch for a few seconds: both means should sit near 0 mN.

```bash
uv run python -m flowgames.loadcell.can.hw.cli tare
uv run python -m flowgames.loadcell.can.hw.cli watch --seconds 5
```

## signs: show or set the signs

Each channel is reported as measured (`normal`) or with its sign flipped (`negated`). Signs are saved in the node and survive a reboot. Set them once, when the load cell is mounted: a force in the foil's lift direction must read positive lift, and the same for drag. The node is the only place signs are set: never flip one in a run's filter chain as well.

```bash
# Show the signs; nothing is changed
uv run python -m flowgames.loadcell.can.hw.cli signs

# Negate lift only
uv run python -m flowgames.loadcell.can.hw.cli signs --lift negated

# Negate drag only
uv run python -m flowgames.loadcell.can.hw.cli signs --drag negated

# Set both at once
uv run python -m flowgames.loadcell.can.hw.cli signs --lift negated --drag normal

# Back to the signs as measured
uv run python -m flowgames.loadcell.can.hw.cli signs --lift normal --drag normal
```

```text
Signs: lift normal, drag normal
Signs now: lift negated, drag normal
```

To find the right signs, hang a known mass so that it pulls in the lift direction and watch: lift must read positive. Then the same for drag.

```bash
uv run python -m flowgames.loadcell.can.hw.cli watch --seconds 5
```

## calibrate: the guided calibration

Calibrates both channels, and the cross-talk between them, with a proof mass. `--proof-mass` is required, in grams, at least 0.1 g, and has no default: give the mass you will actually hang. **The flow must be off and settled**, and nothing else may touch the foil.

```bash
uv run python -m flowgames.loadcell.can.hw.cli calibrate --proof-mass 112.34
```

Here 112.34 g stands in for your proof mass. The tool then takes you through ten stages:

1. The node tares both channels.
2. **Hang the proof mass on the LIFT pulley.** The tool shows the live reading; press Enter once the mass hangs still.
3. The node samples the lift axis.
4. **Remove the mass from the LIFT pulley.** Press Enter once it is off.
5. The node re-tares for the drag axis.
6. **Hang the proof mass on the DRAG pulley.** Press Enter once it hangs still.
7. The node samples the drag axis.
8. It inverts the interaction matrix.
9. It saves the result to its memory.
10. Done: the tool reads back and shows the new matrix.

```text
Calibrating load cell node 108 with a 112.34 g proof mass. Type a + Enter at any prompt to abort.
[1/10] Taring both channels for the lift axis...
[2/10] Hang the proof mass on the LIFT pulley, then confirm.
       now: lift 1101.9 mN, drag 12.0 mN
       Enter to confirm, r + Enter to refresh the reading, a + Enter to abort:
[3/10] Sampling the lift axis...
[4/10] Remove the mass from the LIFT pulley, then confirm.
       now: lift 0.3 mN, drag -0.1 mN
       Enter to confirm, r + Enter to refresh the reading, a + Enter to abort:
[5/10] Re-taring both channels for the drag axis...
[6/10] Hang the proof mass on the DRAG pulley, then confirm.
       now: lift 8.7 mN, drag 1098.2 mN
       Enter to confirm, r + Enter to refresh the reading, a + Enter to abort:
[7/10] Sampling the drag axis...
[8/10] Inverting the interaction matrix...
[9/10] Saving to non-volatile memory...
[10/10] Calibration complete -- S^-1 is live.
New inverse matrix: [[0, 0], [0, 0]] (x1000 g per ADC count, truncated by the node), proof mass 112.34 g.
```

At each prompt:

| Type | Then |
|---|---|
| Enter | Confirm: the mass is where the prompt says |
| `r` + Enter | Show the live reading again, without confirming |
| `a` + Enter, or Ctrl+C | Abort: the node abandons the calibration and keeps the saved one ("Aborted. Nothing was written.") |

The node gives up on an unanswered prompt by itself after 300 s. If the calibration fails, the tool prints the node's reason; *"Interaction matrix is singular"* usually means the mass did not actually hang on the pulley, or a cell is not wired. After a calibration, check the signs and the readings with a known mass:

```bash
uv run python -m flowgames.loadcell.can.hw.cli params
uv run python -m flowgames.loadcell.can.hw.cli watch --seconds 10
```

## set-node: give the node an address

Saves a new node address. The node reboots at it at once, and the tool checks it answers there. You must type the new address again to confirm; anything else, or Ctrl+C, cancels and sends nothing. Every FlowGames config that names the load cell must then use the new address (the run's default is 108).

```bash
# Commission a new load cell: from the factory address 1 to the setup's 108
uv run python -m flowgames.loadcell.can.hw.cli --node 1 set-node 108

# Move the setup's load cell from 108 to 109
uv run python -m flowgames.loadcell.can.hw.cli set-node 109

# Then talk to it at its new address
uv run python -m flowgames.loadcell.can.hw.cli --node 109 params
```

```text
Load cell node 1 will save address 108 and reboot at it. Every config that names the load cell must then use node 108.
Type 108 to confirm, anything else to cancel: 108
Load cell node 108 answers at address 108.
```

Addresses run from 0 to 254 (255 is the broadcast address). Only one node may answer at an address, so commission one new node at a time, with only that one new node on the bus. The joints use 101 to 107.

## set-bitrate: change the node's bitrate

**Every node on a CAN bus must use the same bitrate, and the joints run at 1M**: change it only with the whole bus. Saves a new bitrate after you type it again; the node reboots onto it at once and is then heard only with `--bitrate` set to it.

```bash
# Move the load cell to 500 kbit/s
uv run python -m flowgames.loadcell.can.hw.cli set-bitrate 500K

# Talk to it at its new bitrate
uv run python -m flowgames.loadcell.can.hw.cli --bitrate 500K params

# Bring it back to 1 Mbit/s
uv run python -m flowgames.loadcell.can.hw.cli --bitrate 500K set-bitrate 1M
```

```text
Every node on a CAN bus must use the same bitrate, and the joints run at 1M. Load cell node 108 will save 500K and reboot onto it; from then on it is heard only at --bitrate 500K.
Type 500K to confirm, anything else to cancel: 500K
Load cell node 108 saved 500K and is rebooting onto it. To reach it again: python -m flowgames.loadcell.can.hw.cli --bitrate 500K --node 108 params
```

## Recipes

### Commission a new load cell

With only the new load cell and the joints on the bus, and no run:

```bash
uv run python -m flowgames.loadcell.can.hw.cli --node 1 params
uv run python -m flowgames.loadcell.can.hw.cli --node 1 set-node 108
uv run python -m flowgames.loadcell.can.hw.cli params
uv run python -m flowgames.loadcell.can.hw.cli calibrate --proof-mass 112.34
uv run python -m flowgames.loadcell.can.hw.cli signs
uv run python -m flowgames.loadcell.can.hw.cli watch --seconds 10
```

Then fix the signs with `signs --lift ... --drag ...` if a known mass reads negative.

### Check the load cell before a session

With the flow off and settled:

```bash
uv run python -m flowgames.loadcell.can.hw.cli params
uv run python -m flowgames.loadcell.can.hw.cli tare
uv run python -m flowgames.loadcell.can.hw.cli watch --seconds 60
```

Close the tool before starting the run: a run refuses to start while it is open.

### Measure the noise

```bash
# The flow off and settled
uv run python -m flowgames.loadcell.can.hw.cli watch --seconds 60

# The flow on
uv run python -m flowgames.loadcell.can.hw.cli watch --seconds 60
```

Compare each channel's std between the two, to choose a run's averaging window.

### After a mechanical change to the load cell

```bash
uv run python -m flowgames.loadcell.can.hw.cli calibrate --proof-mass 112.34
uv run python -m flowgames.loadcell.can.hw.cli watch --seconds 10
```

Check the signs with a known mass, as in [signs](#signs-show-or-set-the-signs).

## When it says no

| The tool says | Do this |
|---|---|
| *A FlowGames run is using CAN channel 0* | Stop the run first |
| *Another operator tool is using CAN channel 0* | Close the other tool (this one, the joints' or MyActuator's) |
| *No telemetry from load cell node 108* | Check the power, the address (`--node 1` for a new node) and `--bitrate` |
| *Another sender sent ... to load cell node 108* | Close any other program on the bus |
| *refused the tare (Nack)* or *(_E1_)* | A calibration is still running on the node: wait 300 s or power-cycle it |
| *A calibration is already in progress* | The same: wait 300 s or power-cycle the node |
| *did not send a complete parameter dump in 3 tries* | The load cell's replies are being lost on a busy bus (its firmware does not resend them): run the command again, or power the joints down |
| *did not answer the tare in 3 tries* | The same |

More in [the load cell diagnostics' troubleshooting](load-cell.md#troubleshooting).
