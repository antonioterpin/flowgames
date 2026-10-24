"""The KSTX06plus operator tool's commands that move joints.

``move``, ``neutral`` and the self-test, ``test``, drive the joints
through the run's own driver,
:class:`ActuatorKstx06Plus`, opened with the operator lock. It activates
all seven joints, holding each where it stands, and streams every
joint's setpoint through its trajectory generator, within the joint's
velocity and acceleration limits. Angles are in the foil's frame, as a
run's: the tool opens the driver with the foil's mounting table, so an
even joint is sent the negative of the angle asked for.

Whatever happens, Ctrl+C included, every joint ends braked: returned to
0 deg first, unless ``--stay`` asks to leave them where they are, or a
second Ctrl+C cuts the return short, when closing the driver sends
``_DIAG_`` at once.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

from flowgames.actuation.hw.kstx06plus.actuator import ActuatorKstx06Plus

from .commands import Console
from .settle import SettleResult, wait_to_settle

# How long a joint must stay within tolerance to count as settled.
_SETTLE_HOLD_S = 0.5

# How close to 0 deg ``neutral`` counts as there.
_NEUTRAL_TOLERANCE_DEG = 0.2


@dataclass
class MotionSession:
    """What a command that moves joints works with.

    Attributes:
        console: Where to talk to the operator.
        open_joints: Opens the run's driver with the operator lock, which
            activates every joint, holding each where it stands. The caller
            closes it.
        joints: The joints the self-test tests: those given with --node,
            or the foil's seven.
    """

    console: Console
    open_joints: Callable[[], ActuatorKstx06Plus]
    joints: tuple[int, ...]


def _deg(angle: float) -> str:
    """An angle with its sign, as ``+2.500 deg``; never ``-0.000``."""
    if math.isnan(angle):
        return "no angle heard"
    return f"{angle + 0.0:+.3f} deg"


def _signed(value: float) -> str:
    """A number of degrees with its sign, as ``+0.030``; ``-`` for NaN."""
    return "-" if math.isnan(value) else f"{value + 0.0:+.3f}"


def _angle_of(driver: ActuatorKstx06Plus, index: int) -> float:
    """One joint's latest measured angle, NaN when stale."""
    return float(driver.get_feedback()[index])


def _send_and_settle(
    driver: ActuatorKstx06Plus,
    node: int,
    target_deg: float,
    tolerance_deg: float,
    timeout_s: float,
) -> SettleResult:
    """Send one joint to an angle, the others holding, and check it settles.

    Args:
        driver: The open driver.
        node: The joint to move.
        target_deg: Its angle, in the foil's frame.
        tolerance_deg: How close counts as there.
        timeout_s: How long it has to settle.

    Returns:
        How it settled, or how far off it stayed.
    """
    index = driver.joint_nodes.index(node)
    limits = cast("tuple[float, ...]", driver.config.max_angle_deg)
    start = _angle_of(driver, index)
    driver.apply({node: target_deg / limits[index]})
    return wait_to_settle(
        lambda: _angle_of(driver, index),
        start_deg=start,
        target_deg=target_deg,
        tolerance_deg=tolerance_deg,
        hold_s=_SETTLE_HOLD_S,
        timeout_s=timeout_s,
    )


def cmd_move(args: argparse.Namespace, session: MotionSession) -> int:
    """Take one joint to an angle, the others holding, and say how it went.

    It holds the angle until Enter, then returns every joint to 0 deg and
    brakes them; with ``--stay`` it brakes them where they are instead. A
    joint that does not settle is said, and every joint returned.

    Returns:
        0 if the joint settled, and every joint reached 0 deg when
        returned; 1 otherwise, or on Ctrl+C.
    """
    driver = session.open_joints()
    try:
        return _move(args, driver, session.console)
    except KeyboardInterrupt:
        session.console.say("Interrupted: returning every joint to 0 deg...")
        _return_to_neutral(driver, session.console, args.tolerance)
        return 1
    finally:
        driver.close()


def _move(
    args: argparse.Namespace, driver: ActuatorKstx06Plus, console: Console
) -> int:
    """Move, check the settling, then hold, return or stay."""
    node, target = args.node, args.angle
    console.say(
        f"Moving joint {node} to {_deg(target)}; the others hold where they "
        "stand."
    )
    result = _send_and_settle(
        driver, node, target, args.tolerance, args.timeout
    )
    if not result.settled:
        console.say(
            f"Joint {node} did not settle within {args.tolerance:g} deg of "
            f"{_deg(target)} in {args.timeout:g} s: it stayed at "
            f"{_deg(result.final_deg)} (error {_deg(result.error_deg)})."
        )
        _return_to_neutral(driver, console, args.tolerance)
        return 1
    console.say(
        f"Joint {node} settled at {_deg(result.final_deg)} (error "
        f"{_deg(result.error_deg)}) after {result.settle_time_s:.2f} s; "
        f"overshoot {result.overshoot_deg:.3f} deg."
    )
    if args.stay:
        driver.close()
        console.say(
            f"Every joint braked where it is; joint {node} stays at "
            f"{_deg(result.final_deg)}."
        )
        return 0
    console.ask(
        "Holding. Enter to return every joint to 0 deg and release them: "
    )
    return 0 if _return_to_neutral(driver, console, args.tolerance) else 1


def _return_to_neutral(
    driver: ActuatorKstx06Plus, console: Console, tolerance_deg: float
) -> bool:
    """Return every joint to 0 deg, say where each ended, then brake them.

    The return is the driver's: bounded by its wait timeout, a joint that
    never gets there is still braked.

    Returns:
        Whether every joint ended within ``tolerance_deg`` of 0 deg.
    """
    driver.apply({node: 0.0 for node in driver.joint_nodes}, wait=True)
    # The feedback ends with the trip count, after one angle per joint.
    angles = driver.get_feedback()[: len(driver.joint_nodes)]
    off = 0
    for node, angle in zip(driver.joint_nodes, angles, strict=True):
        there = abs(angle) <= tolerance_deg
        off += not there
        console.say(
            f"Joint {node}: {_deg(angle)}" + ("" if there else ", not at 0 deg")
        )
    driver.stop()
    if off:
        noun = "joint" if off == 1 else "joints"
        console.say(f"{off} {noun} did not reach 0 deg; every joint is braked.")
    else:
        console.say("Every joint at 0 deg and braked.")
    return not off


def cmd_neutral(args: argparse.Namespace, session: MotionSession) -> int:
    """Return every joint to 0 deg, say where each ended, brake them.

    Returns:
        0 if every joint reached 0 deg, 1 otherwise.
    """
    del args
    driver = session.open_joints()
    try:
        session.console.say("Returning every joint to 0 deg...")
        reached = _return_to_neutral(
            driver, session.console, _NEUTRAL_TOLERANCE_DEG
        )
    finally:
        driver.close()
    return 0 if reached else 1


# ---------------------------------------------------------------------- #
# test: the self-test
# ---------------------------------------------------------------------- #
@dataclass(frozen=True)
class _TestRow:
    """One joint's trip to one angle and back to 0 deg."""

    node: int
    there: SettleResult
    back: SettleResult

    @property
    def passed(self) -> bool:
        """Whether it settled at the angle and settled back at 0 deg."""
        return self.there.settled and self.back.settled


# The self-test table's columns; each row lines up under its header.
_TABLE_HEADER = (
    "Joint  Target  Settled  Settle time  Final error  Overshoot  Back at 0"
)


def cmd_test(args: argparse.Namespace, session: MotionSession) -> int:
    """Test each joint in turn: to the angle and back to 0 deg, settled.

    The others hold where they stand meanwhile. A joint that fails is
    noted and the test carries on to the next. At the end, every joint is
    returned to 0 deg and braked, then a table and the number of joints
    that passed are said. Ctrl+C returns and brakes them too, and gives
    the rows so far.

    Returns:
        0 if every joint passed, 1 otherwise, or on Ctrl+C.
    """
    console = session.console
    targets = (
        (args.angle, -args.angle) if args.both_directions else (args.angle,)
    )
    rows: list[_TestRow] = []
    interrupted = False
    driver = session.open_joints()
    try:
        try:
            _self_test(args, driver, console, session.joints, targets, rows)
        except KeyboardInterrupt:
            interrupted = True
            console.say("Interrupted: returning every joint to 0 deg...")
        at_zero = _return_to_neutral(driver, console, args.tolerance)
    finally:
        driver.close()
    console.say(_TABLE_HEADER)
    for row in rows:
        console.say(_table_row(row))
    tested = list(dict.fromkeys(row.node for row in rows))
    passed = [n for n in tested if all(r.passed for r in rows if r.node == n)]
    noun = "joint" if len(tested) == 1 else "joints"
    console.say(f"{len(passed)} of {len(tested)} {noun} passed.")
    return 0 if at_zero and not interrupted and passed == tested else 1


def _self_test(
    args: argparse.Namespace,
    driver: ActuatorKstx06Plus,
    console: Console,
    joints: tuple[int, ...],
    targets: tuple[float, ...],
    rows: list[_TestRow],
) -> None:
    """Send each joint to each target and back, noting each trip in rows."""
    console.say(
        f"Self-test of joints {', '.join(str(n) for n in joints)}: each to "
        f"{' and '.join(_deg(t) for t in targets)} and back to 0 deg, settled "
        f"within {args.tolerance:g} deg for {_SETTLE_HOLD_S:g} s, "
        f"{args.timeout:g} s each."
    )
    for node in joints:
        for target in targets:
            there = _send_and_settle(
                driver, node, target, args.tolerance, args.timeout
            )
            back = _send_and_settle(
                driver, node, 0.0, args.tolerance, args.timeout
            )
            rows.append(_TestRow(node=node, there=there, back=back))
            console.say(_progress(node, there, back))


def _progress(node: int, there: SettleResult, back: SettleResult) -> str:
    """One trip, as it is said while the test goes."""
    went = (
        f"settled in {there.settle_time_s:.2f} s"
        if there.settled
        else f"did not settle (stayed at {_deg(there.final_deg)})"
    )
    returned = (
        "back at 0 deg"
        if back.settled
        else f"not back at 0 deg (at {_deg(back.final_deg)})"
    )
    return f"Joint {node} to {_deg(there.target_deg)}: {went}; {returned}."


def _table_row(row: _TestRow) -> str:
    """One trip's row, lined up under ``_TABLE_HEADER``."""
    there = row.there
    settle_time = (
        f"{there.settle_time_s:.2f} s"
        if there.settle_time_s is not None
        else "-"
    )
    return (
        f"{row.node:<7}{_signed(there.target_deg):<8}"
        f"{'yes' if there.settled else 'no':<9}{settle_time:<13}"
        f"{_signed(there.error_deg):<13}{there.overshoot_deg:<11.3f}"
        f"{'yes' if row.back.settled else 'no'}"
    )


COMMANDS: dict[str, Callable[[argparse.Namespace, MotionSession], int]] = {
    "move": cmd_move,
    "neutral": cmd_neutral,
    "test": cmd_test,
}
