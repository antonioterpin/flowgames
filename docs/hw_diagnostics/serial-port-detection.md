# Serial port detection (FTDI double-booking)

**When to use:** After changing port detection, after replugging or
rewiring the rig, or whenever a node fails to open its serial port.

## Symptom

A node fails at startup with a permission or busy error on
`/dev/ttyUSB0`, or the torque amplifier and the Maxon appear to fight
over the same port. Typically one node starts fine and the other — the
one that opens second — fails.

## Cause

The GSV-3USB torque amplifier and the Maxon EPOS are both FTDI serial
devices, so they share the `/dev/ttyUSB*` namespace. The index a device
receives is assigned in enumeration order, so it **changes across
replugs** and is not stable between the two devices. Any config that
hard-codes `port: /dev/ttyUSB0` for both therefore double-books one port.

A second, subtler cause: devices are told apart by USB serial number, and
some adapters report an empty serial (`""`). Two such adapters collapse
into a single group and one of them becomes invisible to detection. Cheap
CH340/PL2303-class adapters can also ship a *shared* non-empty serial,
which fails the same way and cannot be resolved by serial at all.

## Fix

Set `detect_port: True` on the component config instead of relying on the
index. Each driver then matches its own device by USB identity
(`TorqueSensorGSV.detect_port()`, `ActuatorMaxon.detect_port()`), and the
`port` key remains only as a fallback for a rig where detection is
unavailable. Detection has no side effects — it never opens a port — so
it cannot disturb a device already in use.

## Bench check

Run the checker with both devices plugged in and powered:

```bash
FLOWGAMES_SIM=false uv run scripts/check_serial_port_detection.py
```

It lists every USB serial port with its VID:PID, serial and location,
then verifies that:

- no port reports a blank serial, and no serial is claimed by two
  *physical* devices;
- no device group mixes two physical devices (which would hide one);
- the GSV and the Maxon are each detected;
- the two resolve to **different** ports.

It exits non-zero if any check fails, so it can gate a bench session.

One serial appearing on several ports is normal and not a fault: the
GSV-3USB is a dual-interface FTDI device, so it exposes two ports
(`...:1.0` and `...:1.1`) under one serial at one USB location.
Detection returns interface 0 — the measurement stream — per amplifier.
A serial is only ambiguous when it spans two different USB locations.

### More than one amplifier attached

With two GSV amplifiers plugged in, detection correctly returns both
data ports, but `_resolve_torque_port` binds `detected[0]` — the
lowest-numbered one — with nothing said. The checker reports this as
`WARN`. If the rig has a spare amplifier connected, either unplug it or
set `port` explicitly instead of relying on `detect_port`, so the choice
is recorded rather than incidental.

### Replug-order check

Index assignment depends on enumeration order, so a single passing run
does not prove the fix. Repeat with the plug order reversed:

1. Run the checker; note which port each device resolved to.
2. Unplug both devices.
3. Plug them back in the **opposite order**.
4. Run the checker again.

Each device must resolve to its own port both times. The physical paths
are expected to swap between runs — that is the renumbering the fix
exists to absorb. What must not change is that the two ports stay
distinct and each device is found.

### End-to-end

With the checker passing, confirm the real launch path:

```bash
FLOWGAMES_SIM=false uv run python -m experiments.viewer_demo.setup_v0.run
```

Both the torque and Maxon nodes must reach their ready state. If one
fails to open its port, re-run the checker — a `FAIL` there localizes the
problem to detection rather than to the node.

## If detection finds nothing

`detect_port: True` with no matching device raises
`RuntimeError: detect_port is set but no GSV torque amplifier was
detected.` Check, in order: the device is powered; the cable is a data
cable; it enumerates (`ls /dev/ttyUSB*`); and your user is in the
`dialout` group. The checker's port listing shows what the system
actually sees, which distinguishes "not enumerating" from "enumerating
but not matching the expected USB identity".
