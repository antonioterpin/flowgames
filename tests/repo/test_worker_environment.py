"""Parallel test processes keep logging and process recovery independent."""

import socket
from pathlib import Path

import pytest

from tests.support.worker_env import isolate_worker_environment


def test_serial_environment_is_unchanged(tmp_path: Path) -> None:
    """A serial run retains explicitly configured endpoints and records."""
    environ = {
        "GOGGLES_SOCKET": str(tmp_path / "logging.sock"),
        "FLOWGAMES_PID_DIR": str(tmp_path / "pids"),
        "FLOWGAMES_PORT_OFFSET": "1000",
    }
    original = dict(environ)
    isolate_worker_environment(environ)
    assert environ == original, "Serial test settings must remain intact"


@pytest.mark.parametrize(
    ("second_run", "second_worker"), [("run-a", "gw1"), ("run-b", "gw0")]
)
def test_workers_and_runs_have_separate_resources(
    tmp_path: Path, second_run: str, second_worker: str
) -> None:
    """Workers and concurrent controllers cannot share logs or PID records."""
    base = {
        "GOGGLES_SOCKET": str(tmp_path / "logging.sock"),
        "FLOWGAMES_PID_DIR": str(tmp_path / "pids"),
        "FLOWGAMES_PORT_OFFSET": "1000",
    }
    first = dict(
        base, PYTEST_XDIST_WORKER="gw0", PYTEST_XDIST_TESTRUNUID="run-a"
    )
    second = dict(
        base,
        PYTEST_XDIST_WORKER=second_worker,
        PYTEST_XDIST_TESTRUNUID=second_run,
    )
    for environ in (first, second):
        isolate_worker_environment(environ)
        assert Path(environ["FLOWGAMES_PID_DIR"]).is_relative_to(
            tmp_path / "pids"
        ), "Keep process records under the configured registry"
        assert (
            environ["FLOWGAMES_PORT_OFFSET"] == "1000"
        ), "Worker isolation must preserve device port settings"
    for name in ("GOGGLES_SOCKET", "FLOWGAMES_PID_DIR"):
        assert (
            first[name] != second[name]
        ), "Each worker needs separate resources"


def test_long_socket_override_produces_a_bindable_path(tmp_path: Path) -> None:
    """A long caller-supplied path cannot exceed the Unix socket limit."""
    environ = {
        "PYTEST_XDIST_WORKER": "gw0",
        "PYTEST_XDIST_TESTRUNUID": tmp_path.name,
        "GOGGLES_SOCKET": str(tmp_path / ("logging" * 50)),
    }
    isolate_worker_environment(environ)
    path = Path(environ["GOGGLES_SOCKET"])
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(str(path))
            assert path.exists(), "The worker's logging socket must be usable"
    finally:
        path.unlink(missing_ok=True)
