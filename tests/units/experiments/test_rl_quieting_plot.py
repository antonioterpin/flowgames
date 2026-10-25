"""The rl_quieting run plots (``rl_quieting/setup_v1/plot.py``).

A run folder holds goggles' ``log.jsonl`` with the stored payloads beside
it. The tests build one by hand in that format and pin how the script
reads it back -- rewards, flow fields and first frames grouped by episode
from their ``flowgames.episode<N>.<node>`` scope and timed by the
episode-relative ``custom_step``, the reset baselines in order, the region
from the run's Hydra config -- and that it writes one reward plot and one
flow plot per episode.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from experiments.rl_quieting.setup_v1.plot import load_run, main


def _event(
    kind: str, scope: str, payload: Any, *, t: float, **extra: Any
) -> dict[str, Any]:
    """One ``log.jsonl`` record as goggles writes it."""
    record: dict[str, Any] = {
        "kind": kind,
        "scope": scope,
        "payload": payload,
        "extra.custom_step": {"time": t},
    }
    record.update({f"extra.{key}": value for key, value in extra.items()})
    return record


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    """A two-episode run folder with rewards, flows, frames and a region."""
    (tmp_path / ".hydra").mkdir()
    (tmp_path / ".hydra" / "config.yaml").write_text(
        "region:\n  boxes:\n    - [0.5, 0.0, 1.0, 1.0]\n"
    )
    (tmp_path / "vector_fields" / "vision").mkdir(parents=True)
    (tmp_path / "images" / "vision").mkdir(parents=True)
    events = [
        _event(
            "metric",
            "flowgames.summary.environment",
            {"data_collection/flow_reward_reference": 2.0},
            t=0.0,
        ),
        _event(
            "metric",
            "flowgames.summary.environment",
            {"data_collection/flow_reward_reference": 3.0},
            t=0.0,
        ),
    ]
    for episode in (0, 1):
        for step in range(4):
            events.append(
                _event(
                    "metric",
                    f"flowgames.episode{episode}.agent0",
                    {"agent0/reward": 0.1 * step, "agent0/motors.speed": 1.0},
                    t=0.5 * step,
                )
            )
            events.append(
                _event(
                    "metric",
                    f"flowgames.episode{episode}.viewer",
                    {"viewer/reward": 99.0},
                    t=0.5 * step,
                )
            )
        for capture in range(3):
            flow_path = f"vector_fields/vision/flow_{episode}{capture}.npy"
            np.save(tmp_path / flow_path, np.ones((4, 4, 2), np.float32))
            events.append(
                _event(
                    "vector_field",
                    f"flowgames.episode{episode}.vision",
                    flow_path,
                    t=float(capture),
                    name="vision/flow",
                )
            )
            for frame in ("image1", "image2"):
                image_path = f"images/vision/{frame}_{episode}{capture}.png"
                Image.fromarray(np.zeros((8, 10), np.uint8)).save(
                    tmp_path / image_path
                )
                events.append(
                    _event(
                        "image",
                        f"flowgames.episode{episode}.vision",
                        image_path,
                        t=float(capture),
                        name=f"vision/{frame}",
                    )
                )
    with (tmp_path / "log.jsonl").open("w") as log:
        for event in events:
            log.write(json.dumps(event) + "\n")
    return tmp_path


def test_rewards_are_grouped_by_episode(run_dir: Path) -> None:
    """Each episode's agent rewards come back in order, with their times."""
    run = load_run(run_dir)
    assert sorted(run.rewards) == [0, 1], "Both episodes must be read"
    assert [s.value for s in run.rewards[1]] == pytest.approx(
        [0.0, 0.1, 0.2, 0.3]
    ), "Only the agent's reward is read, not the viewer's"
    assert [s.t for s in run.rewards[0]] == pytest.approx(
        [0.0, 0.5, 1.0, 1.5]
    ), "A reward is timed by its episode-relative step"


def test_payloads_and_baselines_are_read(run_dir: Path) -> None:
    """Flow fields, first frames and reset baselines are all collected."""
    run = load_run(run_dir)
    assert len(run.flows[0]) == 3, "Every stored flow field is listed"
    assert len(run.images[0]) == 3, "Only the pair's first frame is listed"
    assert all(
        s.value.startswith("images/vision/image1") for s in run.images[0]
    ), "The listed frames must be the pair's first"
    assert run.references == [2.0, 3.0], "Baselines come in reset order"
    assert run.boxes == [
        (0.5, 0.0, 1.0, 1.0)
    ], "The region comes from the run's Hydra config"


def test_a_run_without_storage_is_reported(tmp_path: Path) -> None:
    """A folder without log.jsonl names the setting that writes it."""
    with pytest.raises(FileNotFoundError, match=r"storage\.enabled"):
        load_run(tmp_path)


def test_main_writes_reward_and_flow_plots(run_dir: Path) -> None:
    """One reward plot and one flow plot per episode land in plots/."""
    written = main([str(run_dir), "--snapshots", "2"])
    assert [p.name for p in written] == [
        "rewards.png",
        "flow_episode0.png",
        "flow_episode1.png",
    ], "The script must write the reward plot and one flow plot per episode"
    for path in written:
        assert (
            path.parent == run_dir / "plots"
        ), f"{path.name} must be written to the run's plots folder"
        assert path.stat().st_size > 0, f"{path.name} must not be empty"
