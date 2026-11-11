"""Log lines of synthetic runs for the run viewer tests.

A run's ``log.jsonl`` is written line by line as goggles writes it: one JSON
object per line, with ``json.dumps``' default separators.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def metric(scope: str, payload: dict[str, Any], **extra: Any) -> str:
    """One metric line of a log."""
    return json.dumps(
        {"kind": "metric", "scope": scope, "payload": payload} | extra
    )


def episode_metric(
    episode: int, node: str, t: float, payload: dict[str, Any]
) -> str:
    """A metric logged in an episode, at time ``t`` of the episode."""
    return metric(
        f"flowgames.episode{episode}.{node}",
        payload,
        **{"extra.custom_step": {"time": t}},
    )


def message(scope: str, level: int, text: str) -> str:
    """One log message line."""
    return json.dumps(
        {"kind": "log", "scope": scope, "payload": text, "level": level}
    )


def run_lines(episodes: int = 2) -> list[str]:
    """A small run: two episodes of foil, propeller and load-cell metrics.

    Each episode logs at 0, 1 and 2 s; the summary logs a score, a reference
    and a duration per episode; a search logs one trial per episode; the
    transport logs two samples.
    """
    lines = []
    for e in range(episodes):
        for t in (0.0, 1.0, 2.0):
            lines += [
                episode_metric(e, "agent0", t, {"agent0/reward": e + t}),
                episode_metric(
                    e,
                    "foil",
                    t,
                    {
                        "foil/measured_position_0": t,
                        "foil/measured_position_1": -t,
                    },
                ),
                episode_metric(
                    e,
                    "propellers",
                    t,
                    {
                        "propellers/measured_speed_0": -300.0,
                        "propellers/measured_speed_1": 0.0 if e == 0 else 300.0,
                    },
                ),
                episode_metric(
                    e, "loadcell", t, {"loadcell/forces_mn_1": 25.0 + e}
                ),
            ]
        lines += [
            metric("flowgames.summary.agent0", {"agent0/score": 1.5 * (e + 1)}),
            metric(
                "flowgames.summary.environment",
                {"data_collection/loadcell.forces_reference_1": 25.0 + e},
            ),
            metric(
                "flowgames.summary.environment", {"timing/env_reset_s": 60.0}
            ),
            metric(
                "flowgames.experiments.open_loop_optimization",
                {"scores/drag_mn": 30.0 - e},
                step=e + 1,
            ),
        ]
    queue = "environment/transport/foil.command->foil.on_cmd/queue_depth"
    lines += [
        metric("flowgames.transport.environment", {queue: float(i)})
        for i in range(2)
    ]
    lines += [
        message(
            "flowgames.episode0.propellers",
            30,
            "Failed to set actuation: MyActuator speed not reached within "
            "2.00s: motor 22 at 0.0 RPM, target 300.0 RPM.",
        ),
        message(
            "flowgames.episode1.propellers",
            30,
            "Failed to set actuation: MyActuator speed not reached within "
            "2.00s: motor 22 at 12.5 RPM, target 300.0 RPM.",
        ),
        message("flowgames.summary.environment", 20, "Environment sleeping."),
        json.dumps({"kind": "image", "scope": "x", "payload": "images/a.jpg"}),
    ]
    return lines


def write_lines(path: Path, lines: list[str]) -> None:
    """Append lines to a log, each ending in a newline."""
    with path.open("a") as f:
        f.writelines(line + "\n" for line in lines)
