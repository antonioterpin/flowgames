"""The KSTX06plus operator tool's passive bus.

``JointBus`` never activates a joint. It listens, and it sends one joint
``_DIAG_`` and then, for a settings command, that command: the parameter
dump (``_PARAM_``), a new node address (``_CANID_``) or a new bitrate
(``_CAN_``), which the firmware takes in diagnostic mode only. ``_DIAG_``
also brakes a joint that a crashed program left active. Moving joints is
the run's driver's job (:class:`ActuatorKstx06Plus`, with the operator
lock).

The bus holds the operator lock on its channel while open
(:class:`flowgames.can.CanBusLock`), so it is refused during a run, and a
run refuses to start meanwhile. It reads in the caller's thread: a request
reads frames until its joint answers, skipping every other frame, and
stops if another sender commands that joint, or every joint through the
broadcast address, since that command's answer could be taken for the
answer to its own. It never sends to the broadcast address.
"""

from __future__ import annotations

import contextlib
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Self

from flowgames.actuation.hw.kstx06plus.protocol import (
    BROADCAST_ADDRESS,
    PARAMETER_KEYS,
    Kstx06PlusBitrateCommand,
    Kstx06PlusDiagnosticCommand,
    Kstx06PlusNodeAddressCommand,
    Kstx06PlusParametersCommand,
    Kstx06PlusReply,
    MessageType,
    arbitration_id,
    decode_reply,
    parse_arbitration_id,
)
from flowgames.can import (
    ERROR_FRAME_FLAG,
    EXTENDED_ID_FLAG,
    CanBitrate,
    CanBusLock,
    ParameterDumpAssembler,
    to_canlib_bitrate,
)

# canlib loads the Kvaser driver (libcanlib) at import time, and its loader
# calls ``exit(1)`` when the driver is absent, so the guard catches
# BaseException. Without the driver this module still imports; JointBus
# raises a clear ImportError instead. Tests inject fakes via these names.
_Frame: Any = None
_canlib_module: Any = None
try:
    from canlib import Frame as _Frame
    from canlib import canlib as _canlib_module
except BaseException:  # pragma: no cover - driver-absent path
    pass

# How many times a parameter dump that arrives incomplete is asked for.
_DUMP_ATTEMPTS = 3

# Blocking timeout (ms) of each read, so a wait ends close to its deadline.
_READ_TIMEOUT_MS = 5

_DIAG = Kstx06PlusDiagnosticCommand().to_bytes()
_PARAM = Kstx06PlusParametersCommand().to_bytes()

# The ASCII tag a frame starts with, such as ``_SA_`` or ``_AA_``.
_TAG = re.compile(rb"^_[A-Z0-9]+_")


@dataclass(frozen=True)
class HeardFrame:
    """A frame heard on the bus, as it arrived.

    Attributes:
        node: The node its ID names: the sender of telemetry or a reply,
            the recipient of a command.
        message_type: Its ID's message type; compares equal to the
            matching :class:`MessageType` member.
        data: Its payload.
        time_s: When it was read, on ``time.perf_counter``'s clock.
    """

    node: int
    message_type: int
    data: bytes
    time_s: float


class JointBus:
    """The operator tool's bus to the joints, which never activates one.

    Use it in a ``with`` block: entering takes the operator lock, opens the
    channel and goes bus-on; leaving undoes all three.
    """

    def __init__(
        self,
        *,
        channel: int = 0,
        bitrate: CanBitrate = CanBitrate.RATE_1M,
        reply_timeout_s: float = 1.0,
    ) -> None:
        """Prepares the bus; nothing is opened or sent until it is entered.

        Args:
            channel: Kvaser CAN channel index.
            bitrate: The bus's bitrate; the joints run at 1M.
            reply_timeout_s: How long a joint has to answer a command, or
                to finish its parameter dump.

        Raises:
            ImportError: If the canlib package or Kvaser drivers are absent.
        """
        if _canlib_module is None or _Frame is None:
            raise ImportError(
                "canlib (Kvaser driver) is required for the KSTX06plus "
                "operator tool but is not available on this machine."
            )
        self.channel = channel
        self.bitrate = bitrate
        self._reply_timeout_s = reply_timeout_s
        self._lock = CanBusLock(channel, "operator")
        self._ch: Any = None
        self._can_no_msg: type[BaseException] = _canlib_module.CanNoMsg

    def __enter__(self) -> Self:
        """Takes the operator lock, then opens the channel and goes bus-on.

        Returns:
            This bus.

        Raises:
            CanBusBusyError: If a run or another operator tool is using the
                channel; nothing is opened or sent.
        """
        self._lock.acquire()
        try:
            self._ch = _canlib_module.openChannel(self.channel)
            self._ch.setBusParams(to_canlib_bitrate(self.bitrate))
            self._ch.busOn()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Closes the bus at the end of the ``with`` block."""
        self.close()

    def close(self) -> None:
        """Goes bus-off, closes the channel and releases the lock.

        Idempotent.
        """
        ch, self._ch = self._ch, None
        if ch is not None:
            with contextlib.suppress(Exception):
                ch.busOff()
            with contextlib.suppress(Exception):
                ch.close()
        self._lock.release()

    # ------------------------------------------------------------------ #
    # Listening
    # ------------------------------------------------------------------ #
    def frames(self, seconds: float) -> Iterator[HeardFrame]:
        """Yields every frame heard for ``seconds``; sends nothing.

        Only 29-bit data frames are yielded, which every node on the
        joints' bus sends; error frames and 11-bit frames are skipped.
        Another sender's commands are yielded like any other frame.

        Args:
            seconds: How long to listen.

        Yields:
            Each frame, in the order heard.
        """
        deadline = time.perf_counter() + seconds
        while (frame := self._read_until(deadline)) is not None:
            yield frame

    # ------------------------------------------------------------------ #
    # Requests
    # ------------------------------------------------------------------ #
    def diag(self, node: int) -> Kstx06PlusReply:
        """Sends ``_DIAG_`` to one joint: its H-bridge off, its motor braked.

        Args:
            node: The joint's node address.

        Returns:
            ``OK`` if the joint was active or in assembly mode, ``ACK`` if
            it was already in diagnostic mode.

        Raises:
            ValueError: If ``node`` is the broadcast address; nothing is
                sent.
            RuntimeError: If the joint does not answer, refuses, or another
                sender commands it meanwhile.
        """
        self._check_node(node)
        reply = self._request(node, _DIAG)
        if reply not in (Kstx06PlusReply.OK, Kstx06PlusReply.ACK):
            raise RuntimeError(
                f"Joint node {node} refused _DIAG_ with "
                f"{reply.value.decode()}."
            )
        return reply

    def read_parameters(self, node: int) -> dict[str, str]:
        """Reads one joint's settings: ``_DIAG_``, then ``_PARAM_``.

        A dump missing any of :data:`PARAMETER_KEYS`, or that never ends,
        is asked for again.

        Args:
            node: The joint's node address.

        Returns:
            Every setting the joint prints, keys to their text values.

        Raises:
            ValueError: If ``node`` is the broadcast address; nothing is
                sent.
            RuntimeError: If the joint does not answer or refuses, sends no
                complete dump in three tries, or another sender commands it
                meanwhile.
        """
        self._check_node(node)
        self.diag(node)
        for _ in range(_DUMP_ATTEMPTS):
            parameters = self._read_dump_once(node)
            if parameters is not None and PARAMETER_KEYS <= parameters.keys():
                return parameters
        raise RuntimeError(
            f"Joint node {node} did not send a complete parameter dump in "
            f"{_DUMP_ATTEMPTS} tries."
        )

    def set_node_address(self, node: int, address: int) -> None:
        """Saves a new node address on one joint: ``_DIAG_``, then ``_CANID_``.

        The joint answers from its old address, then reboots; if the save
        worked, it comes back at the new address, in diagnostic mode.

        Args:
            node: The joint's present node address.
            address: Its new node address (0..254).

        Raises:
            ValueError: If either address is the broadcast address, or the
                new one is not one byte; nothing is sent.
            RuntimeError: If the joint does not answer, refuses, cannot
                save, or another sender commands it meanwhile.
        """
        self._check_node(node)
        command = Kstx06PlusNodeAddressCommand(address=address)
        self.diag(node)
        self._save(node, command.to_bytes(), f"the address {address}")

    def set_bitrate(self, node: int, bitrate: CanBitrate) -> None:
        """Saves a new bitrate on one joint: ``_DIAG_``, then ``_CAN_``.

        The joint answers, then reboots onto the new bitrate; at any other
        bitrate than this bus's, it is no longer heard here.

        Args:
            node: The joint's node address.
            bitrate: Its new bitrate: 125K, 250K, 500K or 1M.

        Raises:
            ValueError: If ``node`` is the broadcast address, or the joints
                lack the bitrate; nothing is sent.
            RuntimeError: If the joint does not answer, refuses, cannot
                save, or another sender commands it meanwhile.
        """
        self._check_node(node)
        command = Kstx06PlusBitrateCommand(bitrate=bitrate)
        self.diag(node)
        self._save(node, command.to_bytes(), f"the bitrate {bitrate.value}")

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    @staticmethod
    def _check_node(node: int) -> None:
        """Refuses the broadcast address, which every joint obeys.

        Raises:
            ValueError: If ``node`` is the broadcast address.
        """
        if node == BROADCAST_ADDRESS:
            raise ValueError(
                f"Node {BROADCAST_ADDRESS} is the broadcast address, which "
                "every joint obeys: the tool only ever addresses one joint."
            )

    def _ensure_open(self) -> Any:
        """Returns the open channel.

        Raises:
            RuntimeError: If the bus is not open.
        """
        if self._ch is None:
            raise RuntimeError("The joint bus is not open: use it in a with.")
        return self._ch

    def _save(self, node: int, payload: bytes, what: str) -> None:
        """Sends a settings command and checks the joint saved it.

        Raises:
            RuntimeError: If the joint does not answer, or answers anything
                but ``_OK_``.
        """
        reply = self._request(node, payload)
        if reply is Kstx06PlusReply.OK:
            return
        if reply is Kstx06PlusReply.E1:
            raise RuntimeError(
                f"Joint node {node} could not save {what} (_E1_): it reboots "
                "with its old setting."
            )
        raise RuntimeError(
            f"Joint node {node} refused {what} ({reply.value.decode()})."
        )

    def _request(self, node: int, payload: bytes) -> Kstx06PlusReply:
        """Sends a command to one joint and waits for its reply code.

        Raises:
            RuntimeError: If the joint does not answer in time, or another
                sender commands it meanwhile.
        """
        self._write(node, payload)
        deadline = time.perf_counter() + self._reply_timeout_s
        while (frame := self._read_until(deadline)) is not None:
            self._raise_if_another_sender(node, frame)
            if frame.message_type == MessageType.REPLY and frame.node == node:
                reply = _as_reply(frame.data)
                if reply is not None:
                    return reply
        name = tag_of(payload)
        raise RuntimeError(
            f"Joint node {node} did not answer {name} within "
            f"{self._reply_timeout_s} s. Check the address (a new joint "
            "answers at 1), the joint's power and the bitrate."
        )

    def _read_dump_once(self, node: int) -> dict[str, str] | None:
        """Asks for one parameter dump and reassembles it.

        Returns:
            The settings, once the dump ends; None if it does not end in
            time.

        Raises:
            RuntimeError: If the joint refuses ``_PARAM_``, or another
                sender commands it meanwhile.
        """
        self._write(node, _PARAM)
        assembler = ParameterDumpAssembler()
        deadline = time.perf_counter() + self._reply_timeout_s
        while (frame := self._read_until(deadline)) is not None:
            self._raise_if_another_sender(node, frame)
            if frame.message_type != MessageType.REPLY or frame.node != node:
                continue
            reply = _as_reply(frame.data)
            if reply is not None:
                raise RuntimeError(
                    f"Joint node {node} refused _PARAM_ with "
                    f"{reply.value.decode()}."
                )
            parameters = assembler.add(frame.data)
            if parameters is not None:
                return parameters
        return None

    def _raise_if_another_sender(self, node: int, frame: HeardFrame) -> None:
        """Stops a request when another sender commands its joint.

        A command to ``node``, or to the broadcast address, which every
        joint obeys, was not sent by this bus: the adapter never hands a
        handle its own frames.

        Raises:
            RuntimeError: If ``frame`` is such a command.
        """
        if frame.message_type != MessageType.COMMAND:
            return
        if frame.node == node:
            recipient = f"joint node {node}"
        elif frame.node == BROADCAST_ADDRESS:
            recipient = f"the broadcast address {BROADCAST_ADDRESS}"
        else:
            return
        raise RuntimeError(
            f"Another sender sent {tag_of(frame.data)} to {recipient}. "
            "Close any other tool on the bus, such as the hydrofoil's "
            "can_ui, and try again."
        )

    def _write(self, node: int, payload: bytes) -> None:
        """Writes one unpadded command frame to ``node``."""
        frame = _Frame(
            id_=arbitration_id(MessageType.COMMAND, node),
            data=payload,
            dlc=len(payload),
            flags=EXTENDED_ID_FLAG,
        )
        self._ensure_open().write(frame)

    def _read_until(self, deadline: float) -> HeardFrame | None:
        """Reads the next 29-bit data frame, or None once ``deadline`` passes.

        Args:
            deadline: A ``time.perf_counter`` time.
        """
        ch = self._ensure_open()
        while time.perf_counter() < deadline:
            try:
                frame = ch.read(timeout=_READ_TIMEOUT_MS)
            except self._can_no_msg:
                continue
            if not frame.flags & EXTENDED_ID_FLAG:
                continue
            if frame.flags & ERROR_FRAME_FLAG:
                continue
            message_type, node = parse_arbitration_id(frame.id)
            return HeardFrame(
                node=node,
                message_type=message_type,
                data=bytes(frame.data),
                time_s=time.perf_counter(),
            )
        return None


def _as_reply(data: bytes) -> Kstx06PlusReply | None:
    """The reply code ``data`` is exactly, or None (a dump frame, say)."""
    try:
        return decode_reply(data)
    except ValueError:
        return None


def tag_of(data: bytes) -> str:
    """A frame's ASCII tag, such as ``_DIAG_``, or its bytes if untagged.

    Args:
        data: A command or telemetry payload.

    Returns:
        The tag, or the payload's ``repr`` when it starts with none.
    """
    match = _TAG.match(data)
    return match.group().decode() if match else repr(data)
