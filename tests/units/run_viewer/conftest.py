"""Synthetic run folders for the run viewer tests."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from .support import run_lines, write_lines


@pytest.fixture
def make_run(tmp_path: Path) -> Callable[..., Path]:
    """Factory writing a run folder under ``tmp_path/results``.

    The run gets a log, and optionally camera images, a video and trials.
    """

    def _make(
        name: str = "foil_control/run_a",
        *,
        lines: list[str] | None = None,
        images: int = 0,
        videos: int = 0,
        trials: int = 0,
    ) -> Path:
        folder = tmp_path / "results" / name
        folder.mkdir(parents=True)
        write_lines(
            folder / "log.jsonl", run_lines() if lines is None else lines
        )
        for e in range(images):
            path = folder / "images" / "network_camera" / f"{e:04d}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"jpg" + bytes([e]))
        for e in range(videos):
            path = folder / "videos" / "network_camera" / f"{e:04d}.mp4"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(bytes(range(256)) * 4)
        for i in range(1, trials + 1):
            path = folder / "artifacts" / f"trial_{i}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {
                        "trial_id": f"mean_reward_{i:04d}",
                        "params": {"action_1": 0.1 * i, "action_2": -0.1 * i},
                        "scores": {
                            "drag_mn": 30.0 - i,
                            "mean_reward": i - 30.0,
                        },
                        "extra": {"acquisition_mode": "mean_reward"},
                    }
                )
            )
        return folder

    return _make
