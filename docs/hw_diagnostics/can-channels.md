# CAN channels with several Kvaser adapters

Each Kvaser adapter, such as a Leaf, gives canlib one CAN channel. FlowGames' CAN devices (the KSTX06plus joints, the load cell and the MyActuator motors) each open the channel their config names, channel 0 unless told otherwise. With one adapter that is all there is to it. With several, every device must be told which channel its bus is on, and that is a fact about the machine, so it goes in the machine's [`local.yaml`](local-config.md), never in a committed config.

**Channel numbers follow the order canlib finds the adapters, not the adapters themselves.** After a replug or a reboot, two adapters can swap numbers. Check which adapter has which number at the start of every session, before anything moves.

## 1. See which adapters are online

Kvaser's driver installs a small tool that lists every channel canlib sees, with each adapter's model and serial number:

```bash
/usr/doc/canlib/examples/listChannels
```

```text
CANlib version 5.53
Found 2 channel(s).
ch  0: Kvaser Leaf Light v2               	73-30130-00685-0, s/n 48909, v4.4.391  (leaf v8.53.676)
ch  1: Kvaser Leaf v3                     	73-30130-01424-4, s/n 20518, v3.35.399  (mhydra v8.53.676)
```

(An example from one machine.) Each line is one channel: its number (`ch 0`), the adapter's model, its product number, **its serial number (`s/n`)**, its firmware, and the Kvaser driver that holds it (`leaf` or `mhydra`). The serial number is what tells two adapters of the same model apart. A line named `Kvaser Virtual CAN` is a virtual channel, which reaches no hardware.

FlowGames' own listing gives the physical channel numbers only, without models or serials:

```bash
uv run --no-sync flowgames-myactuator channels
```

**An adapter is missing from the list:**

- `lsusb | grep -i kvaser` lists every Kvaser on USB. If it is not there, the cable, hub or port is the problem, not the software.
- If `lsusb` shows it but `listChannels` does not, the kernel's own CAN driver has probably claimed it instead of Kvaser's. See [MyActuator's troubleshooting](myactuator.md#troubleshooting-linux): `sudo scripts/fix-kvaser-driver.sh` hands the adapter to Kvaser's `mhydra` driver. That is the driver for the Leaf v3; older models such as the Leaf Light v2 use Kvaser's `leaf` driver, which the script leaves alone. With the in-kernel driver blacklisted (`--persist`), replugging such an adapter lets `leaf` claim it.

## 2. Find which channel each bus is on

**Label each adapter** with its serial number and the bus it is wired to, for example *"s/n 20518: foil bus (joints, load cell)"*. Then `listChannels` alone tells you each bus's channel.

To check a channel's bus, listen on it. The joints' tool only listens, and names every node it hears:

```bash
uv run --no-sync python -m flowgames.actuation.hw.kstx06plus.cli --channel 0 scan
uv run --no-sync python -m flowgames.actuation.hw.kstx06plus.cli --channel 1 scan
```

The foil's bus shows joints 101 to 107 and the load cell, node 108 (*"All 7 joints heard."*). A bus of MyActuator motors looks empty here: the motors send nothing until asked. To find them, scan for them by ID. This sends them zero-speed commands, so only do it with the motors idle:

```bash
uv run --no-sync flowgames-myactuator --channel 1 scan --motor-id 19 --motor-id 22
```

## 3. Write the channels in local.yaml

Each CAN device's config is a shared file in `src/experiments/shared/configs/`, and `local.yaml` overrides it with a section of the same name:

| Device | Shared config | `local.yaml` section |
|---|---|---|
| KSTX06plus joints | `kstx06plus.yaml` | `kstx06plus` |
| Load cell | `load_cell.yaml` | `load_cell` |
| MyActuator motors | `myactuator.yaml` | `myactuator` |

For example, with the foil's bus (joints, load cell and propellers) on channel 1:

```yaml
kstx06plus:
  channel: 1
load_cell:
  channel: 1
myactuator:
  channel: 1
```

The rules:

- **Devices wired to one bus share its channel.** The joints and the load cell are always on the same bus, so they always have the same channel.
- **Every node on a bus shares one bitrate,** and FlowGames' buses run at 1 Mbit/s. Each section's `bitrate` is `"1M"` already: change it only with the whole bus.
- **Only the channel belongs here.** Motor IDs and speeds belong to the experiment configs.
- **`local.yaml` belongs to one checkout.** git ignores it, so every checkout, and every machine, has its own. If the machine has none yet, start one with just these sections: the values in `local.yaml.example` are placeholders, which other tools would take as real.
- How sections merge with the shared files is in [local configuration](local-config.md#layering-semantics).

## 4. What reads local.yaml, and what does not

| | Reads `local.yaml`? | How it picks its channel |
|---|---|---|
| A run, through the shared device configs | Yes | The device's section |
| `flowgames-myactuator-test` and `flowgames-myactuator-benchmark` | Yes | The `myactuator` section. Leave out `--detect-channel`: it takes the first adapter canlib finds |
| The dashboard | Yes | The `myactuator` section, once its MyActuator entry has `detect_channel: false`; the default, `true`, takes the first adapter canlib finds (see the [dashboard](dashboard.md)) |
| The joints', load cell's and MyActuator's operator tools | **No** | `--channel N`, before the command |

The operator tools' `--channel` always comes before the command:

```bash
uv run --no-sync python -m flowgames.actuation.hw.kstx06plus.cli --channel 1 watch
GOGGLES_SOCKET=/run/user/$UID/gg-9682.sock uv run --no-sync python -m flowgames.loadcell.hw.cli --channel 1 params
uv run --no-sync flowgames-myactuator --channel 1 stop --motor-id 19 --motor-id 22
```

## 5. Check a run's channels as it starts

Each CAN device names its channel in the run's first lines:

| Device | First line |
|---|---|
| Joints | *Connecting to KSTX06plus on CAN channel 1 (1M), joints: (101, …)* |
| Load cell | *Connecting to the load cell, node 108, on CAN channel 1 (1M).* |
| MyActuator motors | *Connecting to MyActuator on CAN channel 1 (1M), motors: [19, 22]* |

If any names the wrong channel, stop the run with Ctrl+C before the propellers start, and check `listChannels` against `local.yaml`.

## Two setups on one machine

The bus lock is per channel: a run or a tool on channel 0 takes `flowgames-can-0.lock`, and one on channel 1 takes `flowgames-can-1.lock` (in the temp directory, or `FLOWGAMES_CAN_LOCK_DIR`). So two setups on two channels never block each other, while each setup's run still refuses its own operator tools, and the reverse.

`local.yaml` belongs to one checkout, so run each setup from its own checkout, each with its own `local.yaml`.

## When it goes wrong

| What happens | What to do |
|---|---|
| `listChannels` lists fewer adapters than are plugged in | [Step 1](#1-see-which-adapters-are-online): `lsusb`, then the driver |
| *No physical Kvaser CAN channels detected* | The same |
| *Joints not heard*, *No telemetry from load cell node 108*, or a motor scan finds nothing | Probably the other bus: compare `listChannels` with `local.yaml` and the tool's `--channel` |
| A run's first lines name an unexpected channel | `local.yaml` has no section for that device, or the numbers swapped after a replug: [check](#1-see-which-adapters-are-online), then fix `local.yaml` |
| *A FlowGames run is using CAN channel N* | A run holds that channel: check it is the channel you meant, then stop the run or pick the right channel |
