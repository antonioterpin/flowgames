"""Separate logging and process records for parallel test workers."""

import hashlib
import os
import tempfile
from collections.abc import MutableMapping
from pathlib import Path


def isolate_worker_environment(environ: MutableMapping[str, str]) -> None:
    """Give each xdist worker its own socket and PID registry.

    Serial runs keep their environment. Socket names remain short even when
    the caller's socket path is near the Unix-domain path limit.
    """
    worker = environ.get("PYTEST_XDIST_WORKER")
    if worker is None:
        return
    run = environ.get("PYTEST_XDIST_TESTRUNUID", str(os.getppid()))
    base = environ.get("GOGGLES_SOCKET", "flowgames-pytest")
    identity = hashlib.sha256(f"{base}:{run}:{worker}".encode()).hexdigest()
    temporary = Path(tempfile.gettempdir())
    environ["GOGGLES_SOCKET"] = str(temporary / f"fg-{identity[:16]}.sock")
    registry = Path(
        environ.get("FLOWGAMES_PID_DIR", str(temporary / "flowgames-test-pids"))
    )
    environ["FLOWGAMES_PID_DIR"] = str(registry / run / worker)
