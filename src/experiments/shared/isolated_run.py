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
from dataclasses import dataclass
from pathlib import Path
from typing import IO, NoReturn

import goggles as gg
from omegaconf import DictConfig, OmegaConf

from flowgames import pids

progress = gg.get_logger(__name__, scope="flowgames.experiments")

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


def kill_process_group(
    proc: subprocess.Popen[str], *, grace_s: float = 10.0
) -> bool:
    """Terminate a group, keeping its record until exit is confirmed.

    Args:
        proc: The child group's leader (spawned with
            ``start_new_session``).
        grace_s: Seconds the group gets to finish its own ordered
            teardown after the SIGTERM before the SIGKILL escalation.
            Size it to the child's legitimate shutdown time: a hardware
            experiment flushes logs and joins processes for minutes, a
            demo for seconds -- a grace shorter than the teardown
            SIGKILLs a healthy exit and recreates the abrupt-exit
            problem this module exists to prevent.

    Returns:
        True only when every non-zombie group member has exited.
    """
    records = [
        record for record in pids.load_records() if record.pid == proc.pid
    ]
    if not records and not (pids.pid_dir() / f"{proc.pid}.json").exists():
        # Standalone callers also leave a recovery trace if termination fails.
        # start_new_session guarantees the child's PID is its group ID.
        pids.register(
            "isolated child", pid=proc.pid, pgid=proc.pid, kill_group=True
        )
        records = [
            record for record in pids.load_records() if record.pid == proc.pid
        ]
    confirmed = bool(records) and pids.reap(
        records[0], term_timeout_s=grace_s
    ) in ("gone", "terminated", "killed")
    # Reap the leader's zombie without an unbounded wait after a failed kill.
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=0)
    if not confirmed:
        progress.warning(
            f"[isolated run] cleanup unconfirmed for group {proc.pid}; "
            "PID record retained for recovery."
        )
    return confirmed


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
        progress.info(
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


def _reap_interrupted_child(
    proc: subprocess.Popen[str] | None,
    readers: list[threading.Thread],
    out_chunks: list[str],
    err_chunks: list[str],
    *,
    label: str,
    grace_s: float,
    error: BaseException,
) -> NoReturn:
    """Kill an in-flight child's group, then exit as the signal asked.

    Args:
        proc: The child subprocess, or ``None`` if the spawn itself was
            interrupted.
        readers: The pipe-relay threads draining the child's output.
        out_chunks: Accumulated stdout lines.
        err_chunks: Accumulated stderr lines.
        label: Console prefix for the stop announcement.
        grace_s: SIGTERM-to-SIGKILL grace for the group kill.
        error: The interruption that unwound the wait.

    Raises:
        SystemExit: For Ctrl-C / SIGTERM, with the conventional
            ``128 + signum`` code.
        BaseException: ``error`` itself, for any other interruption.
    """
    if proc is not None:
        kill_process_group(proc, grace_s=grace_s)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=0)
        pids.unregister(proc.pid)
    await_pipe_quiescence(readers, out_chunks, err_chunks)
    if isinstance(error, KeyboardInterrupt):
        # Ctrl-C is the documented stop. Cleanup failures were reported
        # above; end without an interruption traceback.
        progress.info(f"[{label}] stopped")
        raise SystemExit(128 + signal.SIGINT) from None
    if isinstance(error, Signaled):
        raise SystemExit(128 + error.signum) from None
    raise error


@dataclass(frozen=True)
class IsolatedRunResult:
    """Outcome of one isolated child run.

    Attributes:
        returncode: The child's exit status (negative for a signal
            death, as ``Popen`` reports it), or 1 if group cleanup fails
            after an otherwise successful leader exit.
        stdout: The child's full standard output. It was also relayed
            to this console live, line by line, while the child ran.
        stderr: The child's full standard error (also relayed live).
        timed_out: Whether the child exceeded ``timeout_s``. Failed
            cleanup retains the PID record and reports a nonzero status.
    """

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool


def run_resolved_config(
    cfg: DictConfig,
    *,
    run_one_module: str,
    temp_prefix: str,
    port_env_vars: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
    timeout_s: float | None = None,
    check: bool = True,
    grace_s: float = 10.0,
    label: str = "isolated run",
) -> IsolatedRunResult:
    """Serialize a Hydra config and execute it in an isolated child.

    The child runs ``python -m <run_one_module> <cfg.yaml>`` in its own
    session, so a signal sent to this dispatcher never reaches it:
    Ctrl-C and SIGTERM are caught here and answered by reaping the
    child's whole process group -- SIGTERM first (``grace_s`` seconds
    for the child's own ordered teardown), then SIGKILL. The SIGTERM
    handler goes in *before* the spawn, so a signal cannot slip in
    between the ``Popen`` and the wait, and it is taken down before the
    teardown it triggers, so a second signal cannot re-enter it.

    Args:
        cfg: Hydra config, resolved here and serialized for the child.
        run_one_module: Fully-qualified *installed* module path executed
            via ``python -m`` (works regardless of the launch CWD).
        temp_prefix: Prefix for the per-run scratch YAML file.
        port_env_vars: Env vars to fill with fresh free ports; consumed
            only when ``env`` is None.
        env: Complete child environment, used verbatim. ``None`` builds
            one via :func:`isolated_runtime_env` (fresh ports for
            ``port_env_vars``, a unique goggles socket).
        timeout_s: Wall-clock bound on the child; on expiry the group
            cleanup is attempted and the result reports ``timed_out``.
            ``None`` waits indefinitely.
        check: Raise on a failed or timed-out child (the strict, single
            run behavior). ``False`` returns the result instead, for
            batch dispatchers that must keep going (the open-loop
            sweep).
        grace_s: SIGTERM-to-SIGKILL grace for every group kill; see
            :func:`kill_process_group` for how to size it.
        label: Console prefix for the stop / timeout announcements.

    Returns:
        The child's outcome: exit status, captured output, timeout flag.

    Raises:
        subprocess.CalledProcessError: With ``check``, when the child
            exits non-zero.
        subprocess.TimeoutExpired: With ``check``, when the child hits
            ``timeout_s``.
        SystemExit: On Ctrl-C / SIGTERM, after bounded group cleanup,
            with the conventional ``128 + signum`` code.
    """
    resolved = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    config_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False, prefix=temp_prefix
        ) as config_file:
            OmegaConf.save(resolved, config_file)
            config_path = config_file.name
        cmd = [sys.executable, "-m", run_one_module, config_path]
        child_env = (
            dict(env)
            if env is not None
            else isolated_runtime_env(port_env_vars=port_env_vars)
        )
        proc: subprocess.Popen[str] | None = None
        out_chunks: list[str] = []
        err_chunks: list[str] = []
        readers: list[threading.Thread] = []
        timed_out = False
        cleanup_confirmed = True

        try:
            with sigterm_raises():
                proc = subprocess.Popen(
                    cmd,
                    env=child_env,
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
                try:
                    returncode = proc.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    cleanup_confirmed = kill_process_group(
                        proc, grace_s=grace_s
                    )
                    try:
                        returncode = proc.wait(timeout=0)
                    except subprocess.TimeoutExpired:
                        returncode = 1
                    timed_out = True
        except BaseException as error:
            _reap_interrupted_child(
                proc,
                readers,
                out_chunks,
                err_chunks,
                label=label,
                grace_s=grace_s,
                error=error,
            )

        assert proc is not None, "A completed wait implies a launched child."
        if not timed_out and (returncode != 0 or not pids.unregister(proc.pid)):
            # A successful leader exit can leave descendants alive too.
            cleanup_confirmed = kill_process_group(proc, grace_s=grace_s)
        pids.unregister(proc.pid)
        if not cleanup_confirmed and returncode == 0:
            returncode = 1
        await_pipe_quiescence(readers, out_chunks, err_chunks)
        if timed_out:
            cleanup = (
                "process group exited"
                if cleanup_confirmed
                else "cleanup unconfirmed; PID record retained"
            )
            progress.warning(
                f"[{label}] child timed out after "
                f"{(timeout_s or 0.0):.0f}s; {cleanup}."
            )
        result = IsolatedRunResult(
            returncode=returncode,
            stdout="".join(out_chunks),
            stderr="".join(err_chunks),
            timed_out=timed_out,
        )
        if check and timed_out:
            raise subprocess.TimeoutExpired(
                cmd,
                timeout_s or 0.0,
                output=result.stdout,
                stderr=result.stderr,
            )
        if check and returncode != 0:
            raise subprocess.CalledProcessError(
                returncode,
                cmd,
                output=result.stdout,
                stderr=result.stderr,
            )
        return result
    finally:
        if config_path is not None:
            Path(config_path).unlink(missing_ok=True)
