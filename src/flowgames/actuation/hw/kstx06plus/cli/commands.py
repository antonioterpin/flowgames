"""The KSTX06plus operator tool's commands.

Each command takes the parsed arguments and a :class:`Session` (the open
joint bus, the console, and the joints to act on) and returns the tool's
exit code: 0 on success, 1 when a joint is missing, silent or refuses. A
command that acts on several joints carries on past one that fails, so
the operator sees them all. A failure that ends the whole command, such
as a bus error, raises ``RuntimeError``, which the entry point turns into
one line and exit code 1.

Angles are shown in the foil's frame, as a run's: each joint's reported
angle times its mounting sign.

None of these commands activates a joint: ``scan`` and ``watch`` only
listen, and ``params``, ``release``, ``set-node`` and ``set-bitrate``
send ``_DIAG_`` first.
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from flowgames.actuation.hw.kstx06plus.protocol import (
    ANGLE_TAG,
    ASSEMBLY_TAG,
    BROADCAST_ADDRESS,
    UNCALIBRATED_TAG,
    Kstx06PlusAngleTelemetry,
    Kstx06PlusAssemblyTelemetry,
    Kstx06PlusReply,
    Kstx06PlusUncalibratedTelemetry,
    MessageType,
)
from flowgames.can import CanBitrate

from .bus import HeardFrame, JointBus, tag_of

# The joints' bitrate codes (``_CAN_`` and the dump's ``can_bitrate``).
_BITRATE_NAMES = {0: "125K", 1: "250K", 2: "500K", 3: "1M"}

# How often ``watch`` shows the latest angles while it collects.
_WATCH_REPORT_PERIOD_S = 1.0

# The width of a decoded setting's label, so the values line up.
_LABEL_WIDTH = 18

# How long the settings commands listen to see who is on the bus.
_LISTEN_S = 1.0

# How long ``set-node`` waits to hear the joint at its new address: it
# saves the address, then reboots.
_REBOOT_TIMEOUT_S = 5.0


class Console(Protocol):
    """Where the tool talks to the operator and asks them things."""

    def say(self, text: str) -> None:
        """Show one line."""

    def ask(self, prompt: str) -> str:
        """Ask, and return the typed answer."""
        ...


class Terminal:
    """The console of a person at the setup."""

    def say(self, text: str) -> None:
        """Print one line at once."""
        print(text, flush=True)

    def ask(self, prompt: str) -> str:
        """Prompt and read one typed line."""
        return input(prompt)


@dataclass
class Session:
    """What a command works with.

    Attributes:
        bus: The open joint bus, with the operator lock.
        console: Where to talk to the operator.
        joints: The joints to act on: those given with --node, or the
            foil's seven.
        signs: Each joint's mounting sign, by node: the angle it reports
            times its sign is its angle in the foil's frame. A node not
            listed is shown as it reports.
    """

    bus: JointBus
    console: Console
    joints: tuple[int, ...]
    signs: dict[int, int]


# ---------------------------------------------------------------------- #
# scan
# ---------------------------------------------------------------------- #
@dataclass
class _Source:
    """One node's stream of one kind of telemetry, as heard by ``scan``."""

    count: int
    latest: bytes


def _describe_telemetry(data: bytes, sign: int = 1) -> tuple[str, str]:
    """Name a telemetry frame's kind and read its value.

    Args:
        data: The frame's payload.
        sign: The sender's mounting sign, which an angle is multiplied by.

    Returns:
        What the node sends, such as ``"_AA_ angle"``, and the frame's
        value with its unit, or an empty string when it has none the tool
        reads.
    """
    try:
        if data.startswith(ANGLE_TAG):
            angle = Kstx06PlusAngleTelemetry.from_bytes(data).angle_deg
            return "_AA_ angle", f"{angle * sign + 0.0:+.3f} deg"
        if data.startswith(UNCALIBRATED_TAG):
            count = Kstx06PlusUncalibratedTelemetry.from_bytes(data).adc_count
            return "_TP_ raw ADC (uncalibrated)", f"{count} counts"
        if data.startswith(ASSEMBLY_TAG):
            count = Kstx06PlusAssemblyTelemetry.from_bytes(data).adc_count
            return "_ADC_ raw ADC (assembly mode)", f"{count} counts"
    except ValueError:
        return f"{tag_of(data)} (malformed)", data.hex(" ")
    tag = tag_of(data)
    return (tag, "") if tag.startswith("_") else ("untagged", "")


def cmd_scan(args: argparse.Namespace, session: Session) -> int:
    """List every node heard and what it sends; send nothing.

    Returns:
        0 if every joint was heard, 1 if one was not.
    """
    console, bus, seconds = session.console, session.bus, args.seconds
    where = f"CAN channel {bus.channel} at {bus.bitrate.value}"
    console.say(f"Listening on {where} for {seconds:g} s...")
    sources: dict[tuple[int, str], _Source] = {}
    commands: dict[tuple[int, str], None] = {}
    for frame in bus.frames(seconds):
        if frame.message_type == MessageType.TELEMETRY:
            kind, _ = _describe_telemetry(frame.data)
            source = sources.setdefault((frame.node, kind), _Source(0, b""))
            source.count += 1
            source.latest = frame.data
        elif frame.message_type == MessageType.COMMAND:
            commands.setdefault((frame.node, tag_of(frame.data)))
    if not sources and not commands:
        console.say(
            f"Nothing heard on {where}: check the power, the wiring and the "
            "bitrate."
        )
        return 1
    console.say(f"{'Node':<5} {'Sends':<30} {'Rate':>7}  Latest")
    for (node, kind), source in sorted(sources.items()):
        _, latest = _describe_telemetry(
            source.latest, session.signs.get(node, 1)
        )
        rate = source.count / seconds
        console.say(f"{node:<5} {kind:<30} {rate:>4.0f} Hz  {latest}")
    for node, tag in commands:
        recipient = (
            f"the broadcast address {BROADCAST_ADDRESS}"
            if node == BROADCAST_ADDRESS
            else f"node {node}"
        )
        console.say(
            f"Another sender sent {tag} to {recipient}: close any other tool "
            "on the bus."
        )
    heard = {node for node, _ in sources}
    missing = [str(node) for node in session.joints if node not in heard]
    if missing:
        console.say(f"Joints not heard: {', '.join(missing)}.")
        return 1
    console.say(f"All {len(session.joints)} joints heard.")
    return 0


# ---------------------------------------------------------------------- #
# watch
# ---------------------------------------------------------------------- #
def cmd_watch(args: argparse.Namespace, session: Session) -> int:
    """Show the joints' live angles, then each one's mean and spread.

    For the setup checks: where each joint sits, and its sensor's noise.
    Ctrl+C stops it early, with the numbers of what arrived so far.

    Returns:
        0, or 1 if a joint sent no angle while watching.
    """
    console, seconds = session.console, args.seconds
    names = ", ".join(str(node) for node in session.joints)
    console.say(f"Watching joints {names} for {seconds:g} s...")
    angles: dict[int, list[float]] = {node: [] for node in session.joints}
    start = time.monotonic()
    try:
        while (remaining := start + seconds - time.monotonic()) > 0:
            period = min(_WATCH_REPORT_PERIOD_S, remaining)
            for frame in session.bus.frames(period):
                _collect_angle(frame, angles, session.signs)
            console.say(_latest_angles(angles))
    except KeyboardInterrupt:
        console.say(f"Stopped early after {time.monotonic() - start:.1f} s.")
    code = 0
    for node, values in angles.items():
        if not values:
            console.say(f"{node}: no angle heard.")
            code = 1
            continue
        console.say(_summarize(node, values))
    return code


def _collect_angle(
    frame: HeardFrame, angles: dict[int, list[float]], signs: dict[int, int]
) -> None:
    """Keep a watched joint's ``_AA_`` angle, in the foil's frame."""
    if (
        frame.node not in angles
        or frame.message_type != MessageType.TELEMETRY
        or not frame.data.startswith(ANGLE_TAG)
    ):
        return
    try:
        telemetry = Kstx06PlusAngleTelemetry.from_bytes(frame.data)
    except ValueError:
        return
    sign = signs.get(frame.node, 1)
    angles[frame.node].append(telemetry.angle_deg * sign + 0.0)


def _latest_angles(angles: dict[int, list[float]]) -> str:
    """One line of each watched joint's latest angle, ``-`` for none yet."""
    readings = "  ".join(
        f"{node} {values[-1]:+.3f}" if values else f"{node} -"
        for node, values in angles.items()
    )
    return f"  {readings}  (deg)"


def _summarize(node: int, values: list[float]) -> str:
    """One joint's angle count, mean, sample std and range."""
    count = len(values)
    std = statistics.stdev(values) if count > 1 else 0.0
    noun = "angle" if count == 1 else "angles"
    return (
        f"{node}: {count} {noun}, mean {statistics.fmean(values):+.3f} deg, "
        f"std {std:.3f} deg, min {min(values):+.3f} deg, "
        f"max {max(values):+.3f} deg"
    )


# ---------------------------------------------------------------------- #
# params
# ---------------------------------------------------------------------- #
def _label(label: str, text: str) -> str:
    """A setting's line: its label padded so the values line up."""
    return f"{label + ':':<{_LABEL_WIDTH}}{text}"


def _milli(value: str) -> float:
    """A value the firmware sends x1000, as a whole number, in its unit."""
    return int(value) / 1000


def describe_parameters(parameters: dict[str, str]) -> list[str]:
    """Turn a joint's parameter dump into lines a person can read.

    The firmware sends most values x1000 (``_milli``) or, for the PID
    gains, x1e6 (``_micro``), cut to whole numbers. ``addr`` and
    ``can_addr`` are the same setting, so only one is shown.

    Args:
        parameters: The joint's settings, as ``read_parameters`` gives them.

    Returns:
        One line per setting or group of settings; any key the tool does
        not know is shown as the joint sent it.
    """
    known = dict(parameters)
    known.pop("addr", None)

    def take(*keys: str) -> list[str] | None:
        if not all(key in known for key in keys):
            return None
        return [known.pop(key) for key in keys]

    lines: list[str] = []
    if value := take("can_addr"):
        address = int(value[0], 16)
        lines.append(_label("CAN address", f"0x{address:02X} ({address})"))
    if value := take("can_bitrate"):
        code = int(value[0])
        name = _BITRATE_NAMES.get(code, f"code {code}")
        lines.append(_label("CAN bitrate", name))
    if value := take("angle_span_deg_milli"):
        lines.append(_label("Travel limit", f"±{_milli(value[0]):.3f} deg"))
    if value := take("adc_per_angle_milli"):
        per_degree = _milli(value[0])
        text = f"{per_degree:.3f}" if per_degree else "0 (uncalibrated)"
        lines.append(_label("ADC counts/deg", text))
    if value := take("pid_p_micro", "pid_i_micro", "pid_d_micro"):
        p, i, d = (int(gain) / 1e6 for gain in value)
        lines.append(_label("PID gains", f"P {p:.6f}, I {i:.6f}, D {d:.6f}"))
    if value := take("deadband_deg_milli", "deadband_hold_i"):
        lines.append(_label("Dead band", _describe_dead_band(*value)))
    if value := take("stall_milli_a", "jiggle_band_milli_a"):
        trip, jiggle = (_milli(current) for current in value)
        lines.append(
            _label(
                "Current",
                f"trip at {trip:.3f} A, jiggle test up to {jiggle:.3f} A",
            )
        )
    if value := take("feedback_period_ms"):
        lines.append(_label("Telemetry period", f"{int(value[0])} ms"))
    if value := take("iir_enabled", "iir_fc_milli_hz"):
        cut_off = _milli(value[1])
        text = (
            f"IIR on, cut-off {cut_off:.3f} Hz"
            if value[0] != "0"
            else f"IIR off (cut-off {cut_off:.3f} Hz)"
        )
        lines.append(_label("Input filter", text))
    if value := take("rf_over_rin_milli", "dac_pivot", "ina219"):
        gain, pivot, ina219 = value
        lines.append(
            _label(
                "Front end",
                f"gain {_milli(gain):.3f} (Rf/Rin), DAC pivot {pivot}, "
                f"INA219 at {ina219}",
            )
        )
    lines += [f"{key}: {value}" for key, value in known.items()]
    return lines


def _describe_dead_band(band_milli: str, hold_integral: str) -> str:
    """The PID's dead band: off, or its half-width and what it does."""
    band = _milli(band_milli)
    if band == 0:
        return "off"
    inside = (
        "integral held inside it"
        if hold_integral != "0"
        else "output zero inside it"
    )
    return f"±{band:.3f} deg, {inside}"


def cmd_params(args: argparse.Namespace, session: Session) -> int:
    """Print each joint's saved settings, decoded.

    Each joint is put in diagnostic mode first: the firmware sends its
    dump in no other mode.

    Returns:
        0, or 1 if a joint did not answer or refused.
    """
    del args
    code = 0
    for node in session.joints:
        session.console.say(f"Joint {node}:")
        try:
            parameters = session.bus.read_parameters(node)
        except RuntimeError as exc:
            session.console.say(f"  {exc}")
            code = 1
            continue
        for line in describe_parameters(parameters):
            session.console.say(f"  {line}")
    return code


# ---------------------------------------------------------------------- #
# release
# ---------------------------------------------------------------------- #
def cmd_release(args: argparse.Namespace, session: Session) -> int:
    """Send ``_DIAG_`` to each joint: its motor braked, setpoints ignored.

    The way out when a crashed program left joints active: the firmware
    has no setpoint watchdog of its own.

    Returns:
        0, or 1 if a joint did not answer or refused.
    """
    del args
    code = 0
    for node in session.joints:
        try:
            reply = session.bus.diag(node)
        except RuntimeError as exc:
            session.console.say(str(exc))
            code = 1
            continue
        state = (
            "was active (or in assembly mode), now braked"
            if reply is Kstx06PlusReply.OK
            else "already braked"
        )
        session.console.say(f"Joint {node}: {state}.")
    return code


# ---------------------------------------------------------------------- #
# set-node and set-bitrate
# ---------------------------------------------------------------------- #
def _heard(bus: JointBus, seconds: float, until: int | None = None) -> set[int]:
    """The nodes heard sending telemetry while listening.

    Args:
        bus: The open joint bus.
        seconds: How long to listen.
        until: Stop as soon as this node is heard.

    Returns:
        Every node heard.
    """
    nodes: set[int] = set()
    for frame in bus.frames(seconds):
        if frame.message_type == MessageType.TELEMETRY:
            nodes.add(frame.node)
            if frame.node == until:
                break
    return nodes


def _not_heard(session: Session, node: int) -> int:
    """Say a joint is not heard, so nothing is sent to it.

    Returns:
        1, the exit code.
    """
    bus = session.bus
    session.console.say(
        f"Joint {node} is not heard on CAN channel {bus.channel} at "
        f"{bus.bitrate.value}: check its address (a new joint answers at 1), "
        "its power and the bitrate. Nothing was sent."
    )
    return 1


def _confirmed(console: Console, expected: str, what: str) -> bool:
    """Ask for a value typed again before it is saved.

    Returns:
        Whether the answer matched, ignoring case and spaces; when it did
        not, that is said.
    """
    answer = console.ask(f"Type {expected} again to save it as {what}: ")
    if answer.strip().upper() == expected.upper():
        return True
    console.say("Not confirmed; nothing was sent.")
    return False


def cmd_set_node(args: argparse.Namespace, session: Session) -> int:
    """Save a new node address on one joint, then find it there.

    Only one node may answer at an address, so an address already heard
    on the bus is refused, and so is a joint not heard at all.

    Returns:
        0 once the joint answers at its new address, or when it already
        had it; 1 otherwise.
    """
    console, bus = session.console, session.bus
    node, address = args.node, args.address
    heard = _heard(bus, _LISTEN_S)
    if node not in heard:
        return _not_heard(session, node)
    if address == node:
        console.say(
            f"Joint {node} already has the address {address}; nothing to "
            "change."
        )
        return 0
    if address in heard:
        console.say(
            f"Node {address} is already on the bus: only one node may answer "
            "at an address. Nothing was sent."
        )
        return 1
    if not _confirmed(console, str(address), f"joint {node}'s new address"):
        return 1
    bus.set_node_address(node, address)
    console.say(
        f"Saved. Joint {node} reboots at {address}; listening for it..."
    )
    if address in _heard(bus, _REBOOT_TIMEOUT_S, until=address):
        console.say(f"Joint {node} now answers at {address}.")
        return 0
    console.say(
        f"Joint {node} is not heard at {address} within "
        f"{_REBOOT_TIMEOUT_S:g} s: power-cycle it, then run scan."
    )
    return 1


def cmd_set_bitrate(args: argparse.Namespace, session: Session) -> int:
    """Save a new bitrate on one joint, then check it went quiet here.

    Every node on a bus must share one bitrate, so this is rarely
    wanted: the joint is heard afterwards only at its new bitrate.

    Returns:
        0 once the joint is no longer heard at the bus's bitrate, or when
        it already runs at the rate asked for; 1 otherwise.
    """
    console, bus = session.console, session.bus
    node, rate = args.node, CanBitrate(args.rate)
    bus_rate = bus.bitrate.value
    if node not in _heard(bus, _LISTEN_S):
        return _not_heard(session, node)
    if rate == bus.bitrate:
        console.say(
            f"Joint {node} already runs at {rate.value}, the bus's bitrate; "
            "nothing to change."
        )
        return 0
    console.say(
        "Every node on a CAN bus must share one bitrate, and the joints run "
        f"at 1M. After this, joint {node} is heard only with --bitrate "
        f"{rate.value}."
    )
    if not _confirmed(console, rate.value, f"joint {node}'s new bitrate"):
        return 1
    bus.set_bitrate(node, rate)
    console.say(
        f"Saved. Joint {node} reboots onto {rate.value}; checking it has gone "
        f"quiet at {bus_rate}..."
    )
    if node in _heard(bus, _LISTEN_S, until=node):
        console.say(
            f"Joint {node} is still heard at {bus_rate}: the change did not "
            "take."
        )
        return 1
    console.say(
        f"Joint {node} is no longer heard at {bus_rate}. Reach it with "
        f"--bitrate {rate.value}."
    )
    return 0


COMMANDS: dict[str, Callable[[argparse.Namespace, Session], int]] = {
    "scan": cmd_scan,
    "watch": cmd_watch,
    "params": cmd_params,
    "release": cmd_release,
    "set-node": cmd_set_node,
    "set-bitrate": cmd_set_bitrate,
}
