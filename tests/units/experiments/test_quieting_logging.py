"""Quieting producers leave Goggles handler policy to their callers."""

from pathlib import Path

import goggles as gg
import pytest

from experiments.quieting.artifacts import prepare_run
from experiments.quieting.campaign import local_logging
from experiments.quieting.config import load_study
from experiments.quieting.storage import read_artifact


def test_metadata_uses_caller_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Metadata neither installs storage nor shuts down an attached logger."""
    scope = "flowgames.experiments.quieting.test.metadata"
    destination = tmp_path / "caller-selected"
    root = tmp_path / "run"
    study = load_study(Path("src/experiments/quieting/configs/nominal.yaml"))
    gg.attach(gg.LocalStorageHandler(destination), scopes=[scope])
    logger = gg.get_logger(__name__, scope=scope, with_metrics=True)

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("A metadata producer must not change logging lifecycle")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(gg, "attach", unexpected)
            patch.setattr(gg, "finish", unexpected)
            patch.setattr(gg, "get_logger", unexpected)
            identity = prepare_run(study, root, logger=logger)
            logger.artifact(
                {"alive": True},
                step=1,
                name="after",
                format="json",
                async_mode=False,
            )
    finally:
        gg.finish()
    assert (
        read_artifact(destination, "run")["identity"] == identity
    ), "The caller's handler receives run metadata"
    assert read_artifact(destination, "after")[
        "alive"
    ], "The supplied logger remains usable after metadata emission"
    assert not root.exists(), "The producer does not create local storage"


def test_metadata_without_handler_creates_no_files(tmp_path: Path) -> None:
    """An unattached logger remains a valid metadata destination."""
    study = load_study(Path("src/experiments/quieting/configs/nominal.yaml"))
    root = tmp_path / "unrecorded"
    logger = gg.get_logger(
        __name__,
        scope="flowgames.experiments.quieting.test.unrecorded",
        with_metrics=True,
    )
    try:
        identity = prepare_run(study, root, logger=logger)
    finally:
        gg.finish()
    assert identity, "Run identity is available without a storage handler"
    assert not root.exists(), "Logging does not implicitly enable persistence"


def test_recording_boundaries_release_storage_on_a_shared_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Later recordings cannot overwrite an earlier destination's artifacts."""
    first, second = tmp_path / "first", tmp_path / "second"
    finish = gg.finish
    try:
        with monkeypatch.context() as patch:
            # Another client can keep the host and its handlers alive.
            patch.setattr(gg, "finish", lambda: None)
            for destination in (first, second):
                with local_logging(
                    destination, "quieting.test.boundary"
                ) as logger:
                    logger.artifact(
                        {"run": destination.name},
                        step=0,
                        name="summary",
                        format="json",
                        async_mode=False,
                    )
    finally:
        finish()

    assert read_artifact(first, "summary") == {
        "run": "first"
    }, "Keep the first recording"
    assert read_artifact(second, "summary") == {
        "run": "second"
    }, "Write to the current destination"
