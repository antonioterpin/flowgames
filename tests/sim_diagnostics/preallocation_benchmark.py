"""Find the smallest GPU preallocation that keeps the vision flow loop stable.

Run the viewer demo for one (image resolution, preallocate fraction) cell and
report the vision inter-frame ``dt`` tail (p50/p99/p99.9/max and >100ms / >1s
freeze counts), the peak GPU memory used, and whether JAX hit
RESOURCE_EXHAUSTED. Sweep the grid with Hydra multirun.

With preallocation off, JAX allocates GPU memory on demand and the 30 Hz flow
loop stalls (multi-hundred-ms); that propagates to the motor because the flow
is its feedback. A bounded preallocation removes the stalls; this finds how
small the fraction can be. Each cell passes the resolution to the demo and sets
the GPU-preallocation env vars ``build_vision_config`` reads
(FLOWGAMES_VISION_PREALLOCATE / _PREALLOCATE_FRACTION). The resolution sizes
acquisition, the flow estimator's input, and the published payloads together.

Measured (RTX 5090, setup_v1) with the flow estimator pinned at 256x256 and
the resolution reaching acquisition alone: the GPU footprint is the
preallocated fraction alone, not the resolution -- 0.05 -> ~2.2GB, 0.3 ->
~10.2GB at every resolution, with no OOM. So 0.1 (~3.2GB) is the sensible
default. The residual >1s freezes are JAX recompiles, not allocation, and are
fraction-independent; a short run's p99 is noise. Those cells hold for that
configuration alone: the resolution sizes the estimator's input as well, so
re-measure before reading one as a GPU budget.

Sweep with Hydra multirun (FLOWGAMES_SIM=true); override any field, e.g.
``resolution=256,512,1024 preallocate_fraction=0.05,0.1,0.3``:
    uv run python -m tests.sim_diagnostics.preallocation_benchmark -m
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

import hydra
from omegaconf import DictConfig

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "viewer_demo"
DEMO = "experiments.viewer_demo.setup_v1.run"
VISION_DT_KEY = "timing/dt_on_vision_images_s"


class _GpuSampler(threading.Thread):
    """Poll ``nvidia-smi`` for total GPU memory used; keep the peak (MB)."""

    def __init__(self, period_s: float = 4.0) -> None:
        super().__init__(daemon=True)
        self._stop = threading.Event()
        self._period = period_s
        self.peak_mb = 0

    def run(self) -> None:
        """Sample until stopped."""
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=5,
                )
                self.peak_mb = max(self.peak_mb, int(out.split("\n")[0]))
            except Exception:
                pass
            self._stop.wait(self._period)

    def stop(self) -> None:
        """Stop sampling."""
        self._stop.set()


def _run_demo(
    res: int, frac: float, preallocate: bool, seconds: float, log: Path
) -> bool:
    """Run the headless demo for ``seconds`` at this cell; True on JAX OOM."""
    env = {
        **os.environ,
        "FLOWGAMES_SIM": "true",
        "FLOWGAMES_USE_WANDB": "false",
        "FLOWGAMES_VISION_PREALLOCATE": str(preallocate).lower(),
        "FLOWGAMES_VISION_PREALLOCATE_FRACTION": str(frac),
        "GOGGLES_SOCKET": f"/tmp/gg-prealloc-bench-{res}-{frac}.sock",
        "PYTHONPATH": (
            str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
        ),
    }
    # setup_v1 still takes CLI flags; only setup_v0 reads Hydra overrides.
    cmd = [sys.executable, "-m", DEMO, "--viewer", "--image-shape", str(res)]
    with log.open("w") as fh:
        proc = subprocess.Popen(
            cmd, env=env, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT
        )
        try:
            time.sleep(seconds)
        finally:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=35)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    text = log.read_text(errors="ignore")
    return "RESOURCE_EXHAUSTED" in text or "out of memory" in text.lower()


def _newest_run_log() -> Path | None:
    """Return the most recently written run's ``log.jsonl``, or None."""
    runs = list(RESULTS.glob("*/log.jsonl"))
    return max(runs, key=lambda p: p.stat().st_mtime) if runs else None


def _dt_tail(log: Path, key: str) -> dict[str, float] | None:
    """Parse a timing-metric series from a run's log into millisecond stats."""
    vals: list[float] = []
    with log.open(errors="ignore") as fh:
        for line in fh:
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if ev.get("kind") != "metric":
                continue
            p = ev.get("payload")
            if isinstance(p, dict) and isinstance(p.get(key), (int, float)):
                vals.append(p[key])
    if not vals:
        return None
    s = sorted(vals)
    n = len(s)

    def pq(q: float) -> float:
        return s[min(n - 1, int(q * n))] * 1000

    return {
        "n": n,
        "p50": pq(0.5),
        "p99": pq(0.99),
        "p999": pq(0.999),
        "max": s[-1] * 1000,
        "gt100": sum(1 for x in s if x > 0.1),
        "gt1s": sum(1 for x in s if x > 1.0),
    }


@hydra.main(
    version_base=None,
    config_path="configs",
    config_name="preallocation_benchmark",
)
def main(cfg: DictConfig) -> None:
    """Run one (resolution, fraction) cell and print its result row."""
    res = int(cfg.resolution)
    frac = float(cfg.preallocate_fraction)
    log = Path(f"/tmp/prealloc-bench-{res}-{frac}.log")
    sampler = _GpuSampler()
    sampler.start()
    oom = _run_demo(res, frac, bool(cfg.preallocate), float(cfg.seconds), log)
    sampler.stop()
    time.sleep(4)  # let the env reap + GPU free before the next sweep cell
    run_log = _newest_run_log()
    t = _dt_tail(run_log, VISION_DT_KEY) if run_log else None
    row = (
        f"[bench] res={res} frac={frac} gpu_mb={sampler.peak_mb} "
        f"oom={'Y' if oom else 'n'}"
    )
    if t is not None:
        row += (
            f" n={t['n']} p50={t['p50']:.1f} p99={t['p99']:.1f} "
            f"p99.9={t['p999']:.1f} max={t['max']:.0f} "
            f">100ms={t['gt100']} >1s={t['gt1s']}"
        )
    print(row)


if __name__ == "__main__":
    main()
