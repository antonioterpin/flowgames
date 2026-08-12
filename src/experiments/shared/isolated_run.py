"""Run one resolved experiment configuration in an isolated subprocess."""

from __future__ import annotations

import contextlib
import os
import random
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import IO

from omegaconf import DictConfig, OmegaConf

from flowgames import pids

_PORT_SCAN_LOW = 20000
_PORT_SCAN_FALLBACK_HIGH = 32768
_PORT_RETRY_WAIT_S = 5.0
_PIPE_QUIESCENT_S = 0.3
_PIPE_DRAIN_MAX_S = 2.0
# A Unix socket path lives in a 108-byte sun_path, terminator included, so a
# per-job suffix on a caller's socket can push it past what bind() accepts.
_SOCKET_PATH_MAX = 107
_JOB_TOKEN_CHARS = 8


class Signaled(BaseException):
    """A termination signal arrived while a dispatched child was running."""

    def __init__(self, signum: int) -> None:
        """Record which signal arrived.

        Args:
            signum: The signal delivered to this process.
        """
        super().__init__(signum)
        self.signum = signum


# Backwards-compatible private alias (the class predates its export).
_Signaled = Signaled


def _raise_signaled(signum: int, _frame: object) -> None:
    """Signal handler: surface a termination signal as :class:`Signaled`.

    Args:
        signum: The signal delivered to this process.
        _frame: The interrupted stack frame.

    Raises:
        Signaled: Always, carrying ``signum``.
    """
    raise Signaled(signum)


@contextlib.contextmanager
def sigterm_raises() -> Iterator[None]:
    """Turn SIGTERM into a :class:`Signaled` exception inside the context.

    A child spawned with ``start_new_session`` never receives the
    signals sent to its dispatcher, so the dispatcher must catch its own
    termination and reap the child's group. Enter this context *before*
    the spawn: the handler then covers the window between ``Popen`` and
    the wait, and it is uninstalled on exit -- before the teardown the
    exception triggers -- so a second signal cannot re-enter it.
    """
    previous = signal.signal(signal.SIGTERM, _raise_signaled)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def kill_process_group(proc: subprocess.Popen[str]) -> None:
    """Best-effort SIGTERM then SIGKILL of an isolated child group."""
    try:
        pgid = os.getpgid(proc.pid)
    except (ProcessLookupError, OSError):
        # A reaped group leader may still have live descendants. Because these
        # children are launched with start_new_session, its PID is the PGID.
        pgid = proc.pid
    with contextlib.suppress(ProcessLookupError, OSError):
        os.killpg(pgid, signal.SIGTERM)
    try:
        proc.wait(timeout=10)
        return
    except subprocess.TimeoutExpired:
        pass
    with contextlib.suppress(ProcessLookupError, OSError):
        os.killpg(pgid, signal.SIGKILL)


def _drain_pipe(stream: IO[str], chunks: list[str], sink: IO[str]) -> None:
    """Relay a subprocess stream to ``sink`` line by line until EOF.

    Every line is also accumulated in ``chunks`` so a failing child's
    output can be attached to its error.
    """
    with contextlib.suppress(OSError, ValueError):
        for line in stream:
            chunks.append(line)
            sink.write(line)
            sink.flush()


def start_pipe_readers(
    proc: subprocess.Popen[str],
    out_chunks: list[str],
    err_chunks: list[str],
) -> list[threading.Thread]:
    """Start daemon threads that relay the child's output pipes live."""
    streams: list[tuple[IO[str] | None, list[str], IO[str]]] = [
        (proc.stdout, out_chunks, sys.stdout),
        (proc.stderr, err_chunks, sys.stderr),
    ]
    readers: list[threading.Thread] = []
    for stream, chunks, sink in streams:
        assert stream is not None, "The child must pipe stdout and stderr."
        reader = threading.Thread(
            target=_drain_pipe, args=(stream, chunks, sink), daemon=True
        )
        reader.start()
        readers.append(reader)
    return readers


def await_pipe_quiescence(
    readers: list[threading.Thread],
    out_chunks: list[str],
    err_chunks: list[str],
) -> None:
    """Wait boundedly for inherited output pipes to stop growing."""
    deadline = time.monotonic() + _PIPE_DRAIN_MAX_S
    sizes = (len(out_chunks), len(err_chunks))
    while time.monotonic() < deadline:
        if not any(reader.is_alive() for reader in readers):
            return
        time.sleep(_PIPE_QUIESCENT_S)
        new_sizes = (len(out_chunks), len(err_chunks))
        if new_sizes == sizes:
            return
        sizes = new_sizes


def ephemeral_floor() -> int:
    """Return the lowest port in the kernel's ephemeral range."""
    try:
        with Path("/proc/sys/net/ipv4/ip_local_port_range").open() as config:
            return int(config.read().split()[0])
    except (OSError, ValueError, IndexError):
        return _PORT_SCAN_FALLBACK_HIGH


def free_ports(
    count: int,
    *,
    scan_low: int = _PORT_SCAN_LOW,
    fallback_high: int = _PORT_SCAN_FALLBACK_HIGH,
    floor_fn: Callable[[], int] = ephemeral_floor,
    retry_wait_s: float = _PORT_RETRY_WAIT_S,
    sleep_fn: Callable[[float], None] = time.sleep,
    message_prefix: str = "isolated run",
) -> list[int]:
    """Return distinct free TCP ports below the ephemeral range."""
    if count == 0:
        return []
    high = floor_fn()
    if high <= scan_low:
        high = fallback_high
    band = high - scan_low
    while True:
        start = random.randrange(band)
        ports: list[int] = []
        sockets: list[socket.socket] = []
        try:
            for offset in range(band):
                candidate = scan_low + (start + offset) % band
                candidate_socket = socket.socket(
                    socket.AF_INET, socket.SOCK_STREAM
                )
                try:
                    candidate_socket.bind(("", candidate))
                except OSError:
                    candidate_socket.close()
                    continue
                sockets.append(candidate_socket)
                ports.append(candidate)
                if len(ports) == count:
                    return ports
        finally:
            for candidate_socket in sockets:
                candidate_socket.close()
        print(
            f"[{message_prefix}] Only {len(ports)} of {count} ports free in "
            f"[{scan_low}, {high}); retrying in {retry_wait_s:.0f}s."
        )
        sleep_fn(retry_wait_s)


def isolated_runtime_env(
    *,
    port_env_vars: Sequence[str],
    base_env: Mapping[str, str] | None = None,
    job_token: str | None = None,
) -> dict[str, str]:
    """Build an environment with fresh ports and a unique Goggles socket."""
    env = dict(os.environ if base_env is None else base_env)
    for name, port in zip(port_env_vars, free_ports(len(port_env_vars))):
        env[name] = str(port)

    token = job_token or uuid.uuid4().hex[:_JOB_TOKEN_CHARS]
    runtime_dir = env.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()
    default_socket = os.path.join(runtime_dir, f"goggles-{os.getuid()}.sock")
    base_socket = env.get("GOGGLES_SOCKET", default_socket)
    socket_path = f"{base_socket}.{token}"
    if len(os.fsencode(socket_path)) > _SOCKET_PATH_MAX:
        # The caller's directory is too deep to carry a per-job socket, so the
        # job takes one in the runtime directory instead of failing to bind.
        socket_path = os.path.join(runtime_dir, f"goggles-{token}.sock")
    env["GOGGLES_SOCKET"] = socket_path
    return env


def run_resolved_config(
    cfg: DictConfig,
    *,
    run_one_module: str,
    port_env_vars: Sequence[str],
    temp_prefix: str,
) -> None:
    """Serialize a Hydra config and execute it in an isolated child."""
    resolved = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    config_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False, prefix=temp_prefix
        ) as config_file:
            OmegaConf.save(resolved, config_file)
            config_path = config_file.name
        cmd = [sys.executable, "-m", run_one_module, config_path]
        proc: subprocess.Popen[str] | None = None
        out_chunks: list[str] = []
        err_chunks: list[str] = []
        readers: list[threading.Thread] = []

        def _on_signal(signum: int, _frame: object) -> None:
            """Break the wait so the child's group is torn down.

            Args:
                signum: The signal delivered to this process.
                _frame: The interrupted stack frame.

            Raises:
                _Signaled: Always, carrying ``signum``.
            """
            raise _Signaled(signum)

        # The child runs in its own session, so a signal sent to this process
        # never reaches it. Ctrl-C already arrives as KeyboardInterrupt;
        # SIGTERM has to be turned into one too, or terminating the dispatcher
        # would leave the whole component tree running. The handler covers the
        # spawn as well, so a signal cannot slip in between it and the wait,
        # and it is taken down before the teardown it triggers: a second
        # signal must not cut short the child's SIGTERM-then-SIGKILL exit.
        previous = signal.signal(signal.SIGTERM, _on_signal)
        try:
            try:
                proc = subprocess.Popen(
                    cmd,
                    env=isolated_runtime_env(port_env_vars=port_env_vars),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
                # start_new_session makes the child its own group leader
                # (pgid == pid); record the group so an abrupt dispatcher
                # death still leaves a reapable trace.
                pids.register(
                    f"isolated:{run_one_module}",
                    pid=proc.pid,
                    pgid=proc.pid,
                    kill_group=True,
                )
                readers = start_pipe_readers(proc, out_chunks, err_chunks)
                returncode = proc.wait()
            finally:
                signal.signal(signal.SIGTERM, previous)
        except BaseException as error:
            if proc is not None:
                kill_process_group(proc)
                proc.wait()
                pids.unregister(proc.pid)
            await_pipe_quiescence(readers, out_chunks, err_chunks)
            if isinstance(error, KeyboardInterrupt):
                # Ctrl-C is the demo's documented stop; the child's group
                # has been shut down, so end without a traceback.
                print("[isolated run] stopped", flush=True)
                raise SystemExit(128 + signal.SIGINT) from None
            if isinstance(error, _Signaled):
                raise SystemExit(128 + error.signum) from None
            raise

        assert proc is not None, "A completed wait implies a launched child."
        await_pipe_quiescence(readers, out_chunks, err_chunks)
        pids.unregister(proc.pid)
        if returncode != 0:
            kill_process_group(proc)
            raise subprocess.CalledProcessError(
                returncode,
                cmd,
                output="".join(out_chunks),
                stderr="".join(err_chunks),
            )
    finally:
        if config_path is not None:
            Path(config_path).unlink(missing_ok=True)
