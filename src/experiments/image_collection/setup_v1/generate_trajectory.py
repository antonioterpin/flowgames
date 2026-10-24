"""Compute and cache the image-collection waveform for the experiment runner."""

from __future__ import annotations

import hashlib
import json
import string
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

BLOCK_COUNT = 4


def generate(
    parameters: dict[str, Any], motors: list[dict[str, Any]]
) -> dict[str, NDArray[np.float64]]:
    """Return normalized commands, keyed by configured replay motor names.

    Cylinder amplitudes/frequencies and opposing propeller signs follow each
    role's order in the motor configuration. Cylinder phases advance globally.
    Four triangular propeller ramps alternate direction and the effective
    cylinder; the other cylinder is smoothly suppressed as the ramp rises.
    The final sample includes the endpoint for fixed-rate replay.

    Args:
        parameters: Waveform rates, block duration, cylinder amplitudes and
            frequencies, effective cylinder IDs, and propeller ramp settings.
        motors: Two cylinders and two propellers with IDs, names and RPM limits.

    Returns:
        Normalized command arrays in motor order, including the endpoint.

    Raises:
        ValueError: If motor roles or IDs are invalid, waveform settings cannot
            form complete half-blocks, or commands exceed configured limits.
    """
    p = parameters
    cylinders = [m for m in motors if m["role"] == "cylinder"]
    propellers = [m for m in motors if m["role"] == "propeller"]
    if len(motors) != 4 or len(cylinders) != 2 or len(propellers) != 2:
        raise ValueError("Configure two cylinders and two propellers")
    if (
        len({m["id"] for m in motors}) != 4
        or len({m["name"] for m in motors}) != 4
    ):
        raise ValueError("Motor IDs and names must be unique")
    if any(
        p[key] not in [m["id"] for m in cylinders]
        for key in ("effective_a", "effective_b")
    ):
        raise ValueError(
            "Effective cylinder IDs must reference configured cylinders"
        )
    if len(p["amplitudes_rpm"]) != 2 or len(p["frequencies_hz"]) != 2:
        raise ValueError("Configure two cylinder amplitudes and frequencies")
    if (
        not np.isfinite([p["block_seconds"], p["rate_hz"]]).all()
        or min(p["block_seconds"], p["rate_hz"]) <= 0
    ):
        raise ValueError(
            "Block duration and sampling rate must be finite and positive"
        )
    half_ticks = p["block_seconds"] * p["rate_hz"] / 2
    if not np.isclose(half_ticks, round(half_ticks), rtol=0, atol=1e-8):
        raise ValueError("Half a block must contain an integer number of ticks")
    if not 0 <= p["low_fraction"] < p["high_fraction"] <= 1:
        raise ValueError("Require 0 <= low_fraction < high_fraction <= 1")
    if p["prop_sign_a"] not in (-1, 1):
        raise ValueError("Propeller sign must be -1 or 1")

    if not np.isfinite(
        [p["prop_max_rpm"], *p["amplitudes_rpm"], *p["frequencies_hz"]]
    ).all():
        raise ValueError(
            "Trajectory commands must be finite and within "
            "configured RPM limits"
        )

    t = (
        np.arange(round(BLOCK_COUNT * p["block_seconds"] * p["rate_hz"]) + 1)
        / p["rate_hz"]
    )
    block = np.minimum((t / p["block_seconds"]).astype(int), BLOCK_COUNT - 1)
    phase = (t - block * p["block_seconds"]) / p["block_seconds"]
    magnitude = np.maximum(0, 1 - np.abs(2 * phase - 1))
    direction = np.where(block % 2 == 0, 1, -1)
    prop = p["prop_sign_a"] * direction * p["prop_max_rpm"] * magnitude
    x = np.clip(
        (magnitude - p["low_fraction"])
        / (p["high_fraction"] - p["low_fraction"]),
        0,
        1,
    )
    suppression = x * x * (3 - 2 * x)
    effective = np.where(block % 2 == 0, p["effective_a"], p["effective_b"])
    rpm = {
        m["name"]: a
        * np.sin(2 * np.pi * f * t)
        * np.where(effective == m["id"], 1, 1 - suppression)
        for m, a, f in zip(cylinders, p["amplitudes_rpm"], p["frequencies_hz"])
    }
    rpm.update({propellers[0]["name"]: prop, propellers[1]["name"]: -prop})
    for motor in motors:
        values, limit = rpm[motor["name"]], motor["max_rpm"]
        if (
            not np.isfinite(limit)
            or limit <= 0
            or not np.isfinite(values).all()
            or np.any(np.abs(values) > limit)
        ):
            raise ValueError(
                "Trajectory commands must be finite and within "
                "configured RPM limits"
            )
    return {m["name"]: rpm[m["name"]] / m["max_rpm"] for m in motors}


def ensure_trajectory(config: dict[str, Any]) -> Path:
    """Reuse a compatible trajectory or generate its NPZ and metadata files.

    Existing files are reused only when their metadata matches the requested
    waveform parameters and motor layout. A mismatch requires a new name or
    removal of both files before regeneration.

    Args:
        config: Resolved configuration with trajectory, motors and logging.

    Returns:
        Absolute NPZ path under the results root's trajectories directory.

    Raises:
        ValueError: If the trajectory name is invalid, cached metadata differs
            or is unreadable, or waveform generation rejects the settings.
        OSError: If the trajectory or metadata cannot be written.
    """
    trajectory = config["trajectory"]
    name = trajectory["name"]
    if not name or any(
        c not in string.ascii_letters + string.digits + "_-" for c in name
    ):
        raise ValueError(
            "trajectory.name must contain only letters, digits, '_' or '-'"
        )
    path = (
        Path(config["logging"]["results_root"]).expanduser()
        / "trajectories"
        / f"{name}.npz"
    ).resolve()
    sidecar = path.with_suffix(".metadata.json")
    expected = {
        "parameters": trajectory["parameters"],
        "motors": config["motors"],
    }
    if path.exists():
        expected["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        try:
            compatible = json.loads(sidecar.read_text()) == expected
        except (OSError, ValueError):
            compatible = False
        if not compatible:
            raise ValueError(
                f"Incompatible trajectory: {path}. "
                "Choose a new trajectory.name "
                "or remove the existing NPZ and metadata to regenerate."
            )
    else:
        commands = generate(trajectory["parameters"], config["motors"])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, allow_pickle=False, **commands)
        expected["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        sidecar.write_text(json.dumps(expected, indent=2) + "\n")
    return path


def prepare_experiment(config: dict[str, Any]) -> Path:
    """Prepare the cached trajectory and update the runner's replay settings.

    Args:
        config: Resolved configuration, edited in place with the trajectory
            path, replay rate and four-block duration. An explicit command
            rate is preserved; otherwise it follows the trajectory rate.

    Returns:
        Absolute path to the compatible or newly generated trajectory.

    Raises:
        ValueError: If trajectory settings or cached metadata are incompatible.
        OSError: If trajectory files cannot be written.
    """
    path = ensure_trajectory(config)
    p = config["trajectory"]["parameters"]
    config["execution"]["duration_s"] = BLOCK_COUNT * p["block_seconds"]
    config["execution"].setdefault("command_hz", p["rate_hz"])
    config["replay"] = {"trajectory_path": str(path), "rate_hz": p["rate_hz"]}
    return path
