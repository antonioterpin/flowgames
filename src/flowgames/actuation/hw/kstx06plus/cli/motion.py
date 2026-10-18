"""The KSTX06plus operator tool's commands that move joints.

``move`` and ``neutral`` drive the joints through the run's own driver,
:class:`ActuatorKstx06Plus`, opened with the operator lock. It activates
all seven joints, holding each where it stands, and streams every
joint's setpoint through its trajectory generator, within the joint's
velocity and acceleration limits. Angles are each joint's own degrees:
the tool opens the driver with every direction sign +1.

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
from .settle import wait_to_settle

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
    """

    console: Console
    open_joints: Callable[[], ActuatorKstx06Plus]


def _deg(angle: float) -> str:
    """An angle with its sign, as ``+2.500 deg``; never ``-0.000``."""
    if math.isnan(angle):
        return "no angle heard"
    return f"{angle + 0.0:+.3f} deg"


def _angle_of(driver: ActuatorKstx06Plus, index: int) -> float:
    """One joint's latest measured angle, NaN when stale."""
    return float(driver.get_feedback()[index])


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
    index = driver.joint_nodes.index(node)
    limits = cast("tuple[float, ...]", driver.config.max_angle_deg)
    start = _angle_of(driver, index)
    console.say(
        f"Moving joint {node} from {_deg(start)} to {_deg(target)}; the "
        "others hold where they stand."
    )
    driver.apply({node: target / limits[index]})
    result = wait_to_settle(
        lambda: _angle_of(driver, index),
        start_deg=start,
        target_deg=target,
        tolerance_deg=args.tolerance,
        hold_s=_SETTLE_HOLD_S,
        timeout_s=args.timeout,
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
    angles = driver.get_feedback()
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


COMMANDS: dict[str, Callable[[argparse.Namespace, MotionSession], int]] = {
    "move": cmd_move,
    "neutral": cmd_neutral,
}
