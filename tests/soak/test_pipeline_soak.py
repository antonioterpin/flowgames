"""Soak tests: the sim pipeline must run reliably in both operating modes.

Episodic (five ~60s episodes with 60s gaps) and continuing (one ~10min
episode). Both run the full setup-v1 demo (vision + actuator + sine agent +
viewer agent) in a subprocess and assert what flowgames controls: clean
completion, no errors, flat memory, and no pipeline death (publish gaps are
reported; only gaps beyond any known machine stall fail the test, since rare
0.1-3.5s sleep-wakeup stalls are machine-level -- see docs/guides/realtime.md).

Select explicitly (skipped otherwise); ~20 minutes total:
    pytest tests/soak -m run_explicitly --no-cov
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "viewer_demo"
ACT_DT_KEY = "timing/myactuator/dt_pub_feedback_s"
VIS_DT_KEY = "timing/dt_on_vision_images_s"
# A pipeline must never gap longer than this; known machine-level wakeup
# stalls reach ~3.5s, anything beyond means death/deadlock.
MAX_GAP_S = 6.0
RSS_GROWTH_LIMIT_MB = 150.0


class _RssSampler(threading.Thread):
    """Sample the subprocess tree's total RSS (MB) every ``period_s``."""

    def __init__(self, pid: int, period_s: float = 10.0) -> None:
        super().__init__(daemon=True)
        self._pid = pid
        self._period = period_s
        self._stop = threading.Event()
        self.samples: list[float] = []

    def run(self) -> None:
        """Sample until stopped or the process exits."""
        while not self._stop.is_set():
            try:
                proc = psutil.Process(self._pid)
                rss = proc.memory_info().rss + sum(
                    c.memory_info().rss for c in proc.children(recursive=True)
                )
                self.samples.append(rss / 1e6)
            except psutil.Error:
                return
            self._stop.wait(self._period)

    def stop(self) -> None:
        """Stop sampling."""
        self._stop.set()


def _run_soak(
    run_name: str,
    extra_args: list[str],
    *,
    timeout_s: float,
    sigint_after_s: float | None = None,
) -> tuple[int, str, list[float]]:
    """Run _soak_demo in a subprocess; (returncode, stdout, rss samples)."""
    env = {
        **os.environ,
        "FLOWGAMES_SIM": "true",
        "FLOWGAMES_USE_WANDB": "false",
        "GOGGLES_SOCKET": f"/tmp/gg-soak-{run_name}.sock",
        "PYTHONPATH": (
            str(ROOT / "src")
            + os.pathsep
            + str(ROOT)
            + os.pathsep
            + os.environ.get("PYTHONPATH", "")
        ),
    }
    cmd = [
        sys.executable,
        "-m",
        "tests.soak._soak_demo",
        "--run-name",
        run_name,
        "--viewer",
        *extra_args,
    ]
    proc = subprocess.Popen(
        cmd,
        env=env,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    sampler = _RssSampler(proc.pid)
    sampler.start()
    try:
        if sigint_after_s is not None:
            time.sleep(sigint_after_s)
            proc.send_signal(signal.SIGINT)
        out, _ = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
        pytest.fail(f"soak run '{run_name}' did not finish in {timeout_s}s")
    finally:
        sampler.stop()
    return proc.returncode, out, sampler.samples


def _dt_series(run_name: str, key: str) -> list[float]:
    """All values of a timing metric from the run's jsonl."""
    vals: list[float] = []
    with (RESULTS / run_name / "log.jsonl").open(errors="ignore") as fh:
        for line in fh:
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if ev.get("kind") != "metric":
                continue
            payload = ev.get("payload")
            if isinstance(payload, dict):
                v = payload.get(key)
                if isinstance(v, (int, float)):
                    vals.append(v)
    return vals


def _report_and_check(run_name: str, out: str, rss: list[float]) -> None:
    """Shared assertions: no errors, flat memory, no pipeline death."""
    assert "Traceback" not in out, f"traceback in soak output:\n{out[-3000:]}"

    act = _dt_series(run_name, ACT_DT_KEY)
    vis = _dt_series(run_name, VIS_DT_KEY)
    assert act, "no actuator dt metrics logged"
    assert vis, "no vision dt metrics logged"
    for label, series in (("actuator", act), ("vision", vis)):
        worst = max(series)
        big = sum(1 for x in series if x > 0.5)
        print(
            f"[soak] {label}: n={len(series)} max_dt={worst * 1000:.0f}ms "
            f">500ms={big}"
        )
        assert worst < MAX_GAP_S, (
            f"{label} publish gap {worst:.1f}s exceeds {MAX_GAP_S}s: "
            "pipeline death, not a machine stall"
        )

    oversleeps = out.count("sleep overshot")
    print(f"[soak] machine-stall warnings (informational): {oversleeps}")

    assert len(rss) >= 6, f"too few RSS samples ({len(rss)})"
    third = len(rss) // 3
    first = sorted(rss[:third])[third // 2]
    last = sorted(rss[-third:])[third // 2]
    print(
        f"[soak] rss first-third median {first:.0f}MB -> "
        f"last-third median {last:.0f}MB"
    )
    assert last - first < RSS_GROWTH_LIMIT_MB, (
        f"memory grew {last - first:.0f}MB over the run (limit "
        f"{RSS_GROWTH_LIMIT_MB:.0f}MB): leak"
    )


@pytest.mark.run_explicitly
def test_episodic_soak() -> None:
    """Five ~60s episodes with 60s gaps; the env ends the run by itself."""
    run_name = f"soak-episodic-{time.strftime('%Y%m%d-%H%M%S')}"
    rc, out, rss = _run_soak(
        run_name,
        ["--episodes", "5", "--steps-per-episode", "1800", "--gap-s", "60"],
        timeout_s=15 * 60,
    )
    assert rc == 0, f"episodic soak exited {rc}:\n{out[-3000:]}"
    episodes = [k for k in range(5) if f"EPISODE {k} START" in out]
    assert episodes == list(
        range(5)
    ), f"expected episodes 0-4, saw banners for {episodes}"
    _report_and_check(run_name, out, rss)


@pytest.mark.run_explicitly
def test_continuing_soak() -> None:
    """One unbounded episode for 10 minutes, stopped externally."""
    run_name = f"soak-continuing-{time.strftime('%Y%m%d-%H%M%S')}"
    rc, out, rss = _run_soak(
        run_name,
        ["--episodes", "0"],
        timeout_s=13 * 60,
        sigint_after_s=600,
    )
    assert rc == 0, f"continuing soak exited {rc}:\n{out[-3000:]}"
    assert "EPISODE 0 START" in out, "episode 0 never started"
    assert (
        "EPISODE 1 START" not in out
    ), "continuing mode must not roll episodes"
    _report_and_check(run_name, out, rss)
