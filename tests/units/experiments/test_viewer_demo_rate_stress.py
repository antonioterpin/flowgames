"""End-to-end guard for the viewer demo's rate-stress acceptance bar.

Issue #107's bar: the measured topic rates stay true up to 100 Hz. This
spawns the real demo (sim backend, zero-latency ground-truth flow so
estimation compute is out of the loop) and asserts every rate badge reaches
the demand -- the guard that caught the publish grid starving vision slots
when the sim camera paced pairs with no headroom over the demand.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import pytest

_TOPIC_HZ = 100.0
_TOLERANCE = 0.95
_VIEWER_URL = "http://127.0.0.1:9925"
_STARTUP_TIMEOUT_S = 120.0
# The rates ramp as nodes come up and get_hz spans a trailing 5 s window;
# the demo must reach the bar within this long after the viewer is up.
_STEADY_TIMEOUT_S = 60.0


def _viewer_port_free() -> bool:
    """Whether the demo's viewer HTTP port can be bound."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("0.0.0.0", 9925))
    except OSError:
        return False
    finally:
        sock.close()
    return True


def _fetch(path: str) -> dict[str, Any]:
    """GET a viewer API endpoint as JSON."""
    with urllib.request.urlopen(_VIEWER_URL + path, timeout=5) as response:
        return json.load(response)


def _measured_rates() -> dict[str, float]:
    """Every rate badge: numeric series and image streams, by key."""
    rates: dict[str, float] = dict(_fetch("/api/state")["hz"])
    for name, stream in _fetch("/api/status")["streams"].items():
        rates[f"stream/{name}"] = float(stream["hz"])
    return rates


@pytest.mark.integration
def test_demo_delivers_the_demanded_rates(tmp_path: Path) -> None:
    """Every rate badge reaches ~100 Hz at --topic-hz 100 (gt flow)."""
    if not _viewer_port_free():
        pytest.skip("port 9925 is in use (a demo is already running)")

    env = dict(os.environ)
    env.update(
        FLOWGAMES_SIM="true",
        GOGGLES_SOCKET=str(tmp_path / "goggles.sock"),
        PYTHONUNBUFFERED="1",
    )
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "experiments.viewer_demo.setup_v0.run",
            "--viewer",
            "--topic-hz",
            str(_TOPIC_HZ),
            "--ground-truth-flow",
        ],
        env=env,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + _STARTUP_TIMEOUT_S
        while True:
            assert process.poll() is None, "the demo died during startup"
            try:
                _fetch("/api/status")
                break
            except OSError:
                assert time.monotonic() < deadline, "the viewer never came up"
                time.sleep(2.0)

        # Poll until every badge reaches the bar; on timeout, report the
        # final snapshot so the shortfall is visible in the failure.
        deadline = time.monotonic() + _STEADY_TIMEOUT_S
        while True:
            rates = _measured_rates()
            slow = {
                key: hz
                for key, hz in rates.items()
                if hz < _TOLERANCE * _TOPIC_HZ
            }
            if not slow:
                break
            assert time.monotonic() < deadline, (
                f"these topics never reached {_TOLERANCE:.0%} of "
                f"{_TOPIC_HZ:.0f} Hz: {slow}"
            )
            time.sleep(2.0)
    finally:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=40)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)
