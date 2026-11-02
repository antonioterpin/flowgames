# CAN channels with several Kvaser adapters

Each component opens the channel selected by its configuration. One experiment
can use several CAN channels, including for instances of the same device type.
The machine's git-ignored [`local.yaml`](local-config.md) supplies defaults;
explicit component settings in the experiment take precedence.

Channel indices may change after reconnecting adapters or rebooting. Check
the mapping before starting a run.

## Identify the adapters

Kvaser's Linux driver examples include `listChannels`, which prints channel
indices, adapter models and serial numbers. On installations using the
standard example directory:

```bash
/usr/doc/canlib/examples/listChannels
```

Use the serial number to distinguish adapters of the same model. Label each
adapter with the bus it connects to. Virtual channels do not reach hardware.
FlowGames can also list physical channel indices:

```bash
uv run --no-sync flowgames-myactuator channels
```

If an adapter is missing, compare USB enumeration (`lsusb`) with the driver
listing and follow the [MyActuator driver checks](myactuator.md#troubleshooting-linux).

## Check the bus

Set `CAN_CHANNEL` to the index being checked. The joints' scan only listens:

```bash
uv run --no-sync python -m flowgames.actuation.hw.kstx06plus.cli --channel "$CAN_CHANNEL" scan
```

Compare the reported joint and load-cell addresses with their configuration.
MyActuator motors need a request before they respond. Scan for the configured
motor IDs with `flowgames-myactuator --channel "$CAN_CHANNEL" scan`, adding
`--motor-id` for each ID. **That scan sends zero-speed commands**, so use it
only on an idle bus.

## Configure the channels

The shared device files are in `src/experiments/shared/configs/`. Their names
identify the matching `local.yaml` sections:

| Device | Shared config | Local section |
|---|---|---|
| KSTX06plus joints | `kstx06plus.yaml` | `kstx06plus` |
| Load cell | `load_cell.yaml` | `load_cell` |
| MyActuator motors | `myactuator.yaml` | `myactuator` |

For example, if all three devices share the adapter currently listed as
channel 1, the overlay is:

```yaml
kstx06plus:
  channel: 1
load_cell:
  channel: 1
myactuator:
  channel: 1
```

Replace the example index with the verified channel for each device. Devices
on the same physical bus must use the same channel and bitrate. Device IDs
and operating speeds remain in the appropriate experiment configuration.
See [local configuration](local-config.md#layering-semantics) for how overlays
merge with shared files.

## Runs and operator tools

Experiment component settings are resolved in this order:

1. The shared device configuration.
2. The matching device-type section in `local.yaml`.
3. The experiment's settings for that component instance.

For example, a foil-control run can use one channel for the joints and load
cell and another for the propellers:

```yaml
foil:
  channel: 0
  detect_channel: false
load_cell:
  channel: 0
propellers:
  actuator:
    channel: 1
    detect_channel: false
```

These channel indices are examples; use the verified adapter mapping. The
equivalent command-line overrides are `+foil.channel`, `+load_cell.channel`
and `+propellers.actuator.channel`. Disable `detect_channel` for an explicit
selection if automatic detection was enabled in a lower configuration layer.

Experiment builders can resolve separate instances of any shared device type
with `load_shared_config(name, overrides=component_settings)`. Call it for
each component, then pass the result as that component's launcher config.
Two MyActuator components can therefore use different channels even though
they share the `myactuator` defaults in `local.yaml`.

| Caller | Channel selection |
|---|---|
| Experiments using shared device configs | The corresponding `local.yaml` section, followed by any run override |
| `flowgames-myactuator-test` and `flowgames-myactuator-benchmark` | The `myactuator` section; `--detect-channel` instead selects a detected adapter |
| Dashboard MyActuator entry | The configured channel when `detect_channel: false`; otherwise automatic detection |
| Joint, load-cell and MyActuator operator tools | Explicit `--channel`; these tools do not read `local.yaml` |

For operator tools, put `--channel` before the subcommand:

```bash
uv run --no-sync python -m flowgames.actuation.hw.kstx06plus.cli --channel "$CAN_CHANNEL" watch
uv run --no-sync python -m flowgames.loadcell.hw.cli --channel "$CAN_CHANNEL" params
```

At startup, each device logs its selected channel. Compare those lines with
the verified adapter mapping and stop a misconfigured run before motion.

## Separate setups

Bus locks are per channel. A run excludes operator tools on its channel;
a different channel has a separate lock. A lock does not isolate the rest
of an experiment: network ports, output paths and other devices must also
be configured for separate runs.

Each checkout has its own `local.yaml`. Configure each setup's device sections
in the checkout used to run it.

## Troubleshooting

| Symptom | Check |
|---|---|
| An adapter is missing from the driver listing | USB connection and [driver installation](myactuator.md#troubleshooting-linux) |
| Expected nodes do not respond | Adapter identity, wiring, configured addresses, bitrate and selected channel |
| Startup logs an unexpected channel | The device's local section and any run override; repeat enumeration after reconnecting adapters |
| The bus lock refuses access | A run or tool still holds that channel; confirm the channel before stopping its owner |
