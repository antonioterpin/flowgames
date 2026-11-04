"""Read complete episode measurements from standard run storage."""

import json
from pathlib import Path

import goggles as gg
import numpy as np
import pytest

from flowgames.recordings import RecordedReadings

_FIELDS = ["loadcell/raw_forces_mn_0", "loadcell/raw_forces_mn_1"]
_END = "loadcell/episode_end_s"


def _event(time_s: float, axis: int, value: float, *, episode: int = 0) -> str:
    """Encode one component using the standard metric format."""
    return (
        json.dumps(
            {
                "kind": "metric",
                "scope": f"flowgames.episode{episode}.loadcell",
                "step": int(time_s),
                "payload": {_FIELDS[axis]: value},
                "extra.custom_step": {"monotonic_s": time_s},
            }
        )
        + "\n"
    )


def _end(time_s: float) -> str:
    """Encode the producer's episode completion marker."""
    return json.dumps({"kind": "metric", "payload": {_END: time_s}}) + "\n"


def test_episodes_include_the_tail_and_preserve_future_samples(
    tmp_path: Path,
) -> None:
    """Whole episodes exclude reset history and keep buffered later readings."""
    path = tmp_path / "log.jsonl"
    path.write_text(
        "".join(
            _event(t, axis, value)
            for t in range(5)
            for axis, value in enumerate((float(t), float(t * 2)))
        )
        + _end(2.5)
        + _end(4.5)
    )
    reader = RecordedReadings(path, _FIELDS, completion_key=_END)
    assert reader.episode(1) == pytest.approx(
        np.array([[0, 1, 2], [1, 2, 4]])
    ), "Include the final raw sample before episode closure"
    assert reader.episode(3) == pytest.approx(
        np.array([[0, 3, 6], [1, 4, 8]])
    ), "Do not carry history from the previous episode"


def test_partial_events_and_other_episodes_cannot_complete_a_pair(
    tmp_path: Path,
) -> None:
    """Only complete lines and matching scopes can form one vector reading."""
    path = tmp_path / "log.jsonl"
    path.write_text(
        _event(1, 0, float("nan"))
        + _event(1, 1, 4.0)
        + _event(2, 0, 6.0)
        + _event(2, 1, 99.0, episode=1)
        + _event(2, 1, 8.0)[:-1]
    )
    reader = RecordedReadings(path, _FIELDS, completion_key=_END, wait_s=0.01)
    with pytest.raises(TimeoutError, match="no completed episode"):
        reader.episode(1)
    with path.open("a") as stream:
        stream.write("\n" + _end(2.5))
    rows = reader.episode(1)
    assert rows.shape == (2, 3), "Keep both complete measured pairs"
    assert np.isnan(rows[0, 1]), "Preserve lost readings"
    assert rows[:, 2] == pytest.approx(
        [4.0, 8.0]
    ), "Never pair components from different scopes"


def test_raw_samples_do_not_replace_the_completion_marker(
    tmp_path: Path,
) -> None:
    """Raw samples alone cannot confirm that an episode has ended."""
    path = tmp_path / "log.jsonl"
    path.write_text(_event(1, 0, 2.0) + _event(1, 1, 4.0))
    reader = RecordedReadings(path, _FIELDS, completion_key=_END, wait_s=0.01)
    with pytest.raises(TimeoutError, match="no completed episode"):
        reader.episode(1)
    with path.open("a") as stream:
        stream.write(_end(1.02))
    assert reader.episode(1) == pytest.approx(
        np.array([[0, 2, 4]])
    ), "Closure covers the gap after the final raw sample"


def test_reads_standard_scalar_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read scalar events written by the standard storage handler."""
    storage = gg.LocalStorageHandler(tmp_path)
    storage.open()
    logger = gg.get_logger(
        "test.recordings",
        scope="flowgames.episode0.recordings",
        with_metrics=True,
    )
    monkeypatch.setattr(
        logger, "_dispatch", lambda event, **kwargs: storage.handle(event)
    )
    try:
        logger.scalar(
            _FIELDS[0], 3.0, step=0, custom_step={"monotonic_s": 10.2}
        )
        logger.scalar(
            _FIELDS[1], 5.0, step=0, custom_step={"monotonic_s": 10.2}
        )
        logger.scalar(_END, 10.5, step=1)
        reader = RecordedReadings(
            tmp_path / "log.jsonl", _FIELDS, completion_key=_END
        )
        assert reader.episode(10.0) == pytest.approx(
            np.array([[0.2, 3.0, 5.0]])
        ), "Use ordinary scalar events without a separate recording schema"
    finally:
        storage.close()
