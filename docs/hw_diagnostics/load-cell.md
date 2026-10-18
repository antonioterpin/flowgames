# Load cell (lift and drag, CAN node 108)

Operator tool for the lift/drag load cell under the KSTX06plus foil, a node on the joints' CAN bus (1 Mbit/s). Use it to check the node, read its settings, tare it, watch its readings, run the guided calibration, set the channels' signs, and commission a new node. It is the FlowGames counterpart of the hydrofoil `can_ui`'s load cell page, with the same calibration prompts word for word.

It lives in `src/flowgames/loadcell/hw/cli/` and runs as `python -m flowgames.loadcell.hw.cli`.

Every command, with complete commands to copy, is in the [load cell operator tool](load-cell-operator.md) reference.

## What this tests

- That the node is on the bus and streaming: lift and drag in mN at 100 Hz.
- Its saved settings: address, bitrate, calibration matrix, signs, last proof mass.
- The tare, the signs, and the guided calibration with a proof mass.
- The noise on each channel, at rest and with the flow on.

## Before you start

- **Kvaser drivers.** The tool uses the same Kvaser adapter and `canlib` setup as the MyActuator motors: follow [MyActuator's driver setup](myactuator.md#driver-setup), and its [troubleshooting](myactuator.md#troubleshooting-linux) if `canlib` sees no channel.
- **No run on the bus.** The tool takes the bus lock for itself. While a FlowGames run uses the channel, the tool is refused (*"A FlowGames run is using CAN channel 0"*), and a run refuses to start while the tool is open.
- **No other tool on the node.** Close the hydrofoil `can_ui`. If another sender commands node 108 while the tool runs, the tool stops with *"Another sender sent ... to load cell node 108"*.
- **The flow off and settled** (wait 60 s after the thrusters stop) before a tare or a calibration: a tare under flow zeroes the flow's own drag.

## Basic usage

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9682.sock uv run python -m \
    flowgames.loadcell.hw.cli <command> [options]
```

> [!NOTE]
> goggles routes a user's logs through a single shared per-user socket.
> When running more than one tool at once, give each its own
> `GOGGLES_SOCKET=/run/user/$UID/gg-<unique>.sock` to avoid log cross-talk.

Common options, before the command:

- `--channel N`: Kvaser channel index (default: 0).
- `--bitrate RATE`: the bitrate to open the bus at: 125K, 250K, 500K or 1M (default: 1M).
- `--node N`: the load cell's node address (default: 108; a new node answers at 1).

Every command ends with exit code 0 on success. A busy bus, a silent node, a refusal or an aborted calibration ends it with one line saying why and exit code 1; a usage mistake exits with 2 before anything is sent.

## Commands

### Read the settings

Prints every saved setting, decoded. A good first command: it shows the node is there.

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9682.sock uv run python -m \
    flowgames.loadcell.hw.cli params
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

(These are the setup's settings on 2026-10-18.) `Proof mass: never calibrated` means no calibration was ever saved. The node sends its inverse matrix in grams per ADC count, multiplied by 1000 and cut to a whole number, so its real entries, about 0.001 g per count, come out as 0: the tool shows the numbers as the node sends them. The node does not resend a frame lost on a busy bus, so when a dump arrives incomplete, the tool asks for it again, up to three times.

### Watch the readings

Shows the latest lift and drag every second, then each channel's mean, sample standard deviation and range. Readings the node marks stale (NaN) are counted out. Ctrl+C stops it early, with the numbers of what arrived so far. About 98 readings a second arrive rather than 100: the node does not resend a reading lost on a busy bus.

```bash
# 10 seconds (the default)
GOGGLES_SOCKET=/run/user/$UID/gg-9682.sock uv run python -m \
    flowgames.loadcell.hw.cli watch

# 60 seconds, for a noise measurement
GOGGLES_SOCKET=/run/user/$UID/gg-9682.sock uv run python -m \
    flowgames.loadcell.hw.cli watch --seconds 60
```

```text
Watching load cell node 108 for 10 s...
  lift -0.1 mN, drag -0.3 mN
  ...
987 readings in 10 s.
lift: mean -0.008 mN, std 0.726 mN, min -7.521 mN, max 5.646 mN
drag: mean -0.092 mN, std 1.271 mN, min -13.706 mN, max 11.216 mN
```

### Tare

Zeroes both channels on their present load and waits for the new zero to settle (about 2 s). The flow must be off and settled.

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9682.sock uv run python -m \
    flowgames.loadcell.hw.cli tare
```

A `Nack` means a calibration is running on the node, or a cell timed out; the old zero is kept.

### Show or set the signs

On its own, `signs` shows each channel's sign. With `--lift` and/or `--drag` (`normal` or `negated`), it saves the new sign on the node and reads it back. The node's signs are the only place signs are set: never flip a sign in a run's filter chain as well.

```bash
# Show them
GOGGLES_SOCKET=/run/user/$UID/gg-9682.sock uv run python -m \
    flowgames.loadcell.hw.cli signs

# Negate lift, leave drag as it is
GOGGLES_SOCKET=/run/user/$UID/gg-9682.sock uv run python -m \
    flowgames.loadcell.hw.cli signs --lift negated
```

### Calibrate

The guided calibration: with your proof mass in grams (required; there is no default), the node tares, then asks you to hang the mass on the lift pulley, remove it, and hang it on the drag pulley, sampling each, then solves and saves the matrix that removes the cross-talk between the two cells. The tool shows each stage, and at each prompt the live reading: press Enter once the mass hangs still. `r` + Enter shows the reading again, and `a` + Enter or Ctrl+C abandons the calibration, leaving the saved one as it was.

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9682.sock uv run python -m \
    flowgames.loadcell.hw.cli calibrate --proof-mass 112.34
```

Here 112.34 g stands in for your proof mass. A session looks like this:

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

The node gives up on a prompt by itself after 300 s. If it fails, the tool prints the node's reason; *"Interaction matrix is singular"* usually means the mass did not actually hang on the pulley, or a cell is not wired.

### Commission a new node

A new load cell answers at the factory address 1. `set-node` saves a new address, after you type it again to confirm; the node reboots at it, and the tool checks that it answers there.

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9682.sock uv run python -m \
    flowgames.loadcell.hw.cli --node 1 set-node 108
```

Only one node may answer at an address: commission one new node at a time.

### Set the bitrate

**Every node on a CAN bus must use the same bitrate, and the joints run at 1M**, so this is almost never needed. `set-bitrate` saves a new bitrate after you type it again; the node reboots onto it at once and is then heard only with `--bitrate <rate>`.

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-9682.sock uv run python -m \
    flowgames.loadcell.hw.cli set-bitrate 500K
```

## A first test session on the setup

In this order, with the joints and the load cell powered and no run going:

1. **Is the node there?** `params`. Note the signs and the last proof mass.
2. **Noise at rest:** with the flow off and settled, `watch --seconds 60`. Note each channel's std.
3. **Tare:** `tare`, then `watch` for a few seconds: both means should sit near 0 mN.
4. **The signs:** hang a known mass so that it pulls the foil in the lift direction, then `watch`. Lift should read positive, about the mass in grams × 9.81 mN (100 g reads about 981 mN). Do the same for drag. If a channel reads negative, fix it once with `signs --lift negated` (or `--drag`).
5. **Calibrate** if the readings are off, or after any mechanical change: `calibrate --proof-mass <grams>`, then repeat step 4.
6. **Noise with the flow on:** `watch --seconds 60` again with the thrusters running, to choose the run's averaging window.
7. **The bus guard:** start a run, then run `params`: the tool must be refused with *"A FlowGames run is using CAN channel 0"*. The guard's other setup checks are in the CAN bus guard's design notes.

## Troubleshooting

### "A FlowGames run is using CAN channel 0"

A run's driver holds the bus. Stop the run first. If no run is going, another FlowGames process still has the channel open: a crashed process frees it, so look for one that is still alive.

### "An operator tool is using CAN channel 0"

Another operator tool (this one, or MyActuator's) is open on the channel. Close it.

### "No telemetry from load cell node 108"

The node sent nothing within 2 s. Check that it is powered, that the address is right (a new node answers at `--node 1`), and that its bitrate matches `--bitrate`.

### "Another sender sent ... to load cell node 108"

Another program, such as the hydrofoil `can_ui`, commanded the node while the tool ran. Close it and run the command again.

### "did not send a complete parameter dump in 3 tries" or "did not answer the tare in 3 tries"

The load cell's firmware does not resend a frame that loses arbitration, and the joints' telemetry always wins it, so on a busy bus the load cell's replies can be lost. The tool asks again three times before giving up. Run the command again; if it keeps failing, power the joints down, or ask for the firmware to resend lost frames (its `AutoRetransmission` is disabled).

### "refused the tare (Nack)" or "_E1_"

A calibration is still running on the node (it locks out every other command), or saving to its memory failed. A calibration abandoned at a prompt ends by itself after 300 s; power-cycling the node ends it at once.

## Source

[`src/flowgames/loadcell/hw/cli/`](https://github.com/antonioterpin/flowgames/blob/main/src/flowgames/loadcell/hw/cli/)
