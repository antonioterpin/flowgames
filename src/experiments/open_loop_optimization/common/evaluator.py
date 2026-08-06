"""Shared subprocess evaluator for open_loop_optimization solvers.

Every solver calls the evaluator to score one parameter point. The
evaluator overlays the trial params onto a deep-copied base config,
dumps it to a scratch YAML, and shells out to the setup-specific
``run_one`` module as a subprocess for hardware / W&B / FlowGames
lifecycle isolation.

Trial params use Hydra / OmegaConf dotted paths (e.g.
``teams.reducer.sine.freq_hz``) so solvers can address team fields
directly. Per-team scores come back via a single marker line on
``run_one``'s stdout; everything else streams to W&B.

A trial is finished when its process exits. The goggles logging host it
spawned deliberately outlives it to finish syncing the trial's W&B runs;
that sync continues in the background while the solver moves on to the
next trial, and console lines the host emits after the trial's exit are
not relayed to the solver's stdout. Every trial hosts goggles on its own
socket path (derived from ``GOGGLES_SOCKET``), so a next trial never
attaches to the prior trial's still-winding-down host.

Setup-specific call sites pass their ``run_one`` module path and any
extra env vars (e.g. ``solver_name`` for v1); the core behavior is
otherwise identical across setups.
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import random
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import IO

from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from experiments.open_loop_optimization.common.solver_types import (
    Evaluator,
    Params,
    TeamScores,
)

TEAM_SCORES_MARKER: str = "__FLOWGAMES_TEAM_SCORES__"

# Port env vars consumed by the per-setup ``configs/network.py``. Each trial
# subprocess gets a fresh free port for each so concurrent / back-to-back
# trials never collide on a shared port. The goggles unix socket
# (``GOGGLES_SOCKET``) is freshened separately with a per-trial path suffix:
# the prior trial's logging host keeps its socket alive for a while after
# that trial exits (it still has W&B syncing and an event backlog to work
# through), and a next trial reusing the path would attach to that dying
# host and leak its console/W&B events into the prior trial's runs.
_PORT_ENV_VARS: tuple[str, ...] = (
    "FLOWGAMES_ENVIRONMENT_PORT",
    "FLOWGAMES_MOTORS_PORT",
    "FLOWGAMES_TORQUE_PORT",
)

# After the trial process exits, processes it left behind (the detached
# goggles host and the wandb service, which finish syncing W&B runs on
# their own schedule) may still write trial console lines through the
# inherited stdout/stderr pipes. The relayed output is snapshotted once
# both streams have been quiet for ``_PIPE_QUIESCENT_S``, waiting at most
# ``_PIPE_DRAIN_MAX_S`` in total.
_PIPE_QUIESCENT_S: float = 0.3
_PIPE_DRAIN_MAX_S: float = 2.0


# Trial ports are drawn from below the kernel's ephemeral range. A port
# from ``bind(("", 0))`` comes from the same pool every outgoing TCP
# connection allocates from, so on a machine with active W&B uploads a
# just-released port number can be taken as a source port before the
# trial subprocess binds it. Nothing allocates below the ephemeral floor
# on its own, so a bind-tested port from this band stays free in the
# handover window unless another process explicitly binds it.
_PORT_SCAN_LOW = 20000
_PORT_SCAN_FALLBACK_HIGH = 32768

# Seconds between scans when the band is (transiently) exhausted. Waiting
# beats failing: a crashed sweep loses every remaining trial, while port
# pressure resolves as other trials and services release theirs.
_PORT_RETRY_WAIT_S = 5.0


def _ephemeral_floor() -> int:
    """Return the lowest port of the kernel's ephemeral range.

    Returns:
        The first ephemeral port, or the Linux default when the sysctl
        is unreadable (non-Linux platforms).
    """
    try:
        with open("/proc/sys/net/ipv4/ip_local_port_range") as f:
            return int(f.read().split()[0])
    except (OSError, ValueError, IndexError):
        return _PORT_SCAN_FALLBACK_HIGH


def _free_ports(n: int) -> list[int]:
    """Return ``n`` distinct free TCP ports from below the ephemeral range.

    Every allocation socket is held open until all ``n`` ports are drawn,
    so the ports are distinct by construction. Candidates that are bound
    (or parked in TIME_WAIT) fail the bind test and are skipped. The scan
    starts at a random offset so concurrent sweeps on one machine spread
    over the band instead of racing for the same first free port. A band
    with fewer than ``n`` free ports is treated as transient pressure:
    the scan warns, waits, and retries until it succeeds, so a sweep
    stalls visibly instead of crashing away its remaining trials.

    A handover window remains between releasing the sockets here and the
    trial subprocess binding the ports, but outside the ephemeral range
    only another explicit binder can take them in that window.

    Args:
        n: Number of ports to allocate.

    Returns:
        ``n`` distinct TCP ports that were free when drawn.
    """
    high = _ephemeral_floor()
    if high <= _PORT_SCAN_LOW:
        high = _PORT_SCAN_FALLBACK_HIGH
    band = high - _PORT_SCAN_LOW
    while True:
        start = random.randrange(band)
        ports: list[int] = []
        socks: list[socket.socket] = []
        try:
            for offset in range(band):
                candidate = _PORT_SCAN_LOW + (start + offset) % band
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                try:
                    s.bind(("", candidate))
                except OSError:
                    s.close()
                    continue
                socks.append(s)
                ports.append(candidate)
                if len(ports) == n:
                    return ports
        finally:
            for s in socks:
                s.close()
        print(
            f"[evaluator] Only {len(ports)} of {n} ports free in "
            f"[{_PORT_SCAN_LOW}, {high}); retrying in "
            f"{_PORT_RETRY_WAIT_S:.0f}s."
        )
        time.sleep(_PORT_RETRY_WAIT_S)


def _default_trial_timeout_s(base_cfg: DictConfig) -> float:
    """Generous per-trial wall-clock bound derived from the run config.

    A trial does a long env reset + torque-stability wait per episode;
    we budget that plus the step budget (the environment clock rate
    times its time scale, 30 Hz real time by default) plus a fixed
    safety margin, with an absolute floor so short configs still
    tolerate hardware hiccups.

    Args:
        base_cfg: Run config the per-episode budget is derived from;
            ``n_episodes`` and ``max_steps_per_episode`` are read from it.

    Returns:
        A per-trial wall-clock timeout in seconds.
    """
    try:
        n_ep = int(base_cfg.get("n_episodes", 1))
        max_steps = int(base_cfg.get("max_steps_per_episode", 1800))
        clock = base_cfg.get("clock") or {}
        steps_hz = float(clock.get("rate_hz", 30.0)) * float(
            clock.get("time_scale", 1.0)
        )
    except Exception:
        n_ep, max_steps, steps_hz = 1, 1800, 30.0
    per_episode = 90.0 + max_steps / steps_hz + 120.0
    return max(900.0, per_episode * max(n_ep, 1) + 180.0)


def _trial_env(
    *,
    run_timestamp: str,
    trial_id: int,
    solver_name: str | None,
    extra_port_env_vars: tuple[str, ...],
) -> dict[str, str]:
    """Build the environment one trial subprocess runs under.

    Args:
        run_timestamp: Shared timestamp grouping this solver invocation.
        trial_id: Index of the trial within the invocation.
        solver_name: Solver to record for W&B, or None to leave it unset.
        extra_port_env_vars: Port vars this setup binds beyond the shared
            set.

    Returns:
        A copy of the current environment carrying the trial's ports,
        socket path and run identifiers.
    """
    env = os.environ.copy()
    # Fresh free port per resource per trial: never collide with a
    # concurrent trial, a stale prior trial, or another operator.
    # dict.fromkeys dedupes while preserving order.
    port_vars = list(dict.fromkeys(_PORT_ENV_VARS + extra_port_env_vars))
    for var, port in zip(port_vars, _free_ports(len(port_vars))):
        env[var] = str(port)
    if "GOGGLES_SOCKET" in env:
        # Suffixed with the run timestamp too so concurrent solver
        # invocations sharing a base path cannot collide on a trial id.
        env["GOGGLES_SOCKET"] = (
            f"{env['GOGGLES_SOCKET']}.{run_timestamp}.t{trial_id}"
        )
    env["FLOWGAMES_EXPERIMENT_TIMESTAMP"] = run_timestamp
    if solver_name is not None:
        env["FLOWGAMES_SOLVER"] = solver_name
    return env


def make_evaluator(
    *,
    base_cfg: DictConfig,
    run_timestamp: str,
    run_one_module: str,
    solver_name: str | None = None,
    tmp_prefix: str = "olo_cfg_",
    trial_timeout_s: float | None = None,
    extra_port_env_vars: tuple[str, ...] = (),
) -> Evaluator:
    """Build an :data:`Evaluator` that shells out to ``run_one``.

    The returned callable exposes ``.last_status`` (a dict) describing
    how the most recent trial ended (``ok`` / ``subprocess_failed`` /
    ``timeout`` / ``no_scores``) so the solver can record it in the
    trial log and operators can tell a *bad point* apart from a *crashed
    / hung subprocess*.

    Args:
        base_cfg: Hydra-composed config for the experiment. Each trial
            is a deep copy with the solver's dotted-path params applied
            via :func:`OmegaConf.update`.
        run_timestamp: Shared timestamp for all trials in this solver
            invocation; ``run_one`` uses it to group W&B runs.
        run_one_module: Fully-qualified *installed* module path used by
            ``python -m`` to spawn the trial subprocess (e.g.
            ``"experiments.open_loop_optimization.setup_v1.run_one"``).
            Using the installed package name (not ``src.experiments``)
            means the subprocess works regardless of the launch CWD.
        solver_name: If set, logged on every trial via the
            ``FLOWGAMES_SOLVER`` env var so W&B dashboards can filter by
            solver. If ``None``, the env var is not set.
        tmp_prefix: Prefix for the per-trial scratch YAML file.
        trial_timeout_s: Hard wall-clock bound per trial subprocess. A
            hung trial is killed (process group) so the sweep keeps
            moving instead of wedging forever. Defaults to a generous
            bound derived from ``n_episodes`` / ``max_steps_per_episode``.
        extra_port_env_vars: Additional port env vars (beyond the shared
            :data:`_PORT_ENV_VARS`) that this setup binds and so needs a
            fresh free port for each trial -- e.g. the agent RPC port and
            the per-setup actuator-node ports. Without these, back-to-back
            trials reuse a fixed port and collide once the prior trial's
            socket lingers in ``TIME_WAIT``.

    Returns:
        An :data:`Evaluator` callable that scores one parameter point and
        exposes a ``.last_status`` dict describing the last trial outcome.
    """
    trial_counter: dict[str, int] = {"i": 0}
    timeout_s = (
        trial_timeout_s
        if trial_timeout_s is not None
        else _default_trial_timeout_s(base_cfg)
    )

    def evaluate(params: Params) -> TeamScores:
        """Score one parameter point by running a trial subprocess.

        Overlays ``params`` onto a deep copy of ``base_cfg``, dumps it to
        a scratch YAML, spawns ``run_one`` as a process group, and parses
        the per-team scores marker from its stdout. Records the outcome on
        ``evaluate.last_status``.

        Args:
            params: Dotted-path overrides to apply to the base config for
                this trial.

        Returns:
            Per-team scores parsed from the subprocess, or an empty dict
            if the trial timed out, the subprocess failed, or no scores
            marker was emitted.
        """
        trial_id: int = trial_counter["i"]
        trial_counter["i"] += 1

        trial_cfg: DictConfig = copy.deepcopy(base_cfg)
        for path, value in params.items():
            OmegaConf.update(trial_cfg, path, value, merge=False)
        # force_add: base_cfg is struct-locked (Hydra), so a plain attribute
        # set of the new _trial_id key raises ConfigAttributeError.
        OmegaConf.update(trial_cfg, "_trial_id", trial_id, force_add=True)

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False, prefix=tmp_prefix
        ) as cfg_f:
            OmegaConf.save(trial_cfg, cfg_f)
            cfg_path = cfg_f.name

        env = _trial_env(
            run_timestamp=run_timestamp,
            trial_id=trial_id,
            solver_name=solver_name,
            extra_port_env_vars=extra_port_env_vars,
        )

        cmd = [sys.executable, "-m", run_one_module, cfg_path]

        try:
            # start_new_session so a hung trial (and any env-node
            # subprocesses it spawned) can be killed as a whole group.
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            # Wait on process exit, not Popen.communicate(): communicate
            # returns only at pipe EOF, and the trial's detached goggles
            # host (plus the wandb service it spawns) inherits the pipes
            # and holds them long after the trial exits while it finishes
            # syncing W&B runs. Waiting for EOF serialized that sync into
            # the sweep as tens of idle seconds between trials.
            out_chunks, err_chunks = [], []
            readers = _start_pipe_readers(proc, out_chunks, err_chunks)
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                _kill_process_group(proc)
                proc.wait()
                _await_pipe_quiescence(readers, out_chunks, err_chunks)
                sys.stdout.write("".join(out_chunks))
                sys.stderr.write("".join(err_chunks))
                print(
                    f"[evaluator] Trial {trial_id} timed out after "
                    f"{timeout_s:.0f}s; killed. Continuing sweep."
                )
                evaluate.last_status = {  # type: ignore[attr-defined]
                    "status": "timeout",
                    "timeout_s": timeout_s,
                }
                return {}

            _await_pipe_quiescence(readers, out_chunks, err_chunks)
            out = "".join(out_chunks)
            sys.stdout.write(out)
            sys.stderr.write("".join(err_chunks))
            if proc.returncode != 0:
                print(
                    f"[evaluator] Trial {trial_id} subprocess failed "
                    f"(returncode={proc.returncode})"
                )
                evaluate.last_status = {  # type: ignore[attr-defined]
                    "status": "subprocess_failed",
                    "returncode": proc.returncode,
                }
                return {}

            scores = _parse_team_scores_marker(out or "", trial_id=trial_id)
            evaluate.last_status = {  # type: ignore[attr-defined]
                "status": "ok" if scores else "no_scores"
            }
            # One line per finished trial, so a sweep is readable from the
            # console without opening W&B or trials.jsonl.
            rendered_params = " ".join(
                f"{k}={v}" for k, v in sorted(params.items())
            )
            rendered_scores = (
                " ".join(
                    f"{team}={score:.4g}"
                    for team, score in sorted(scores.items())
                )
                or "no scores"
            )
            print(
                f"[evaluator] Trial {trial_id} done: {rendered_params}"
                f" -> {rendered_scores}"
            )
            return scores
        finally:
            try:
                os.unlink(cfg_path)
            except OSError:
                pass

    evaluate.last_status = {"status": "pending"}  # type: ignore[attr-defined]
    return evaluate


def _kill_process_group(proc: subprocess.Popen) -> None:
    """Best-effort SIGTERM->SIGKILL of the trial's whole process group.

    Args:
        proc: Trial subprocess whose process group is terminated.
    """
    try:
        pgid = os.getpgid(proc.pid)
    except (ProcessLookupError, OSError):
        return
    with contextlib.suppress(ProcessLookupError, OSError):
        os.killpg(pgid, signal.SIGTERM)
    try:
        proc.wait(timeout=10)
        return
    except subprocess.TimeoutExpired:
        pass
    with contextlib.suppress(ProcessLookupError, OSError):
        os.killpg(pgid, signal.SIGKILL)


def _start_pipe_readers(
    proc: subprocess.Popen,
    out_chunks: list[str],
    err_chunks: list[str],
) -> list[threading.Thread]:
    """Start daemon threads draining the trial's stdout/stderr pipes.

    Continuous draining keeps the trial (and every process sharing its
    pipes) from blocking on a full pipe buffer. Daemon threads: after the
    quiescence snapshot they linger only to consume what stragglers still
    write, and must not block solver exit.

    Args:
        proc: Trial subprocess whose ``stdout`` / ``stderr`` pipes are read.
        out_chunks: Destination list for stdout chunks.
        err_chunks: Destination list for stderr chunks.

    Returns:
        The two started reader threads.
    """
    streams: list[tuple[IO[str] | None, list[str]]] = [
        (proc.stdout, out_chunks),
        (proc.stderr, err_chunks),
    ]
    readers: list[threading.Thread] = []
    for stream, chunks in streams:
        assert (
            stream is not None
        ), "The trial Popen must pipe both stdout and stderr"
        reader = threading.Thread(
            target=_drain_pipe, args=(stream, chunks), daemon=True
        )
        reader.start()
        readers.append(reader)
    return readers


def _drain_pipe(stream: IO[str], chunks: list[str]) -> None:
    """Accumulate a subprocess stream into ``chunks`` until EOF.

    Reads line by line: ``read(n)`` on a blocking pipe returns only once
    ``n`` characters accumulated (or EOF), which would hold the trial's
    final lines hostage inside the read call for as long as some straggler
    process keeps the pipe open.

    Args:
        stream: Text-mode pipe to read.
        chunks: Destination list; each line is appended as it arrives.
    """
    with contextlib.suppress(OSError, ValueError):
        for line in stream:
            chunks.append(line)


def _await_pipe_quiescence(
    readers: list[threading.Thread],
    out_chunks: list[str],
    err_chunks: list[str],
) -> None:
    """Wait (bounded) until the trial's output streams stop growing.

    Called after the trial process has exited: everything the trial itself
    wrote is already in the pipes, so a short quiet period is enough to
    capture it plus any console lines its logging host relays right around
    exit. Output the host produces later (while it finishes syncing W&B in
    the background) is intentionally not waited for.

    Args:
        readers: Pipe reader threads; both finishing (EOF) ends the wait.
        out_chunks: Stdout chunk list observed for growth.
        err_chunks: Stderr chunk list observed for growth.
    """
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


def _parse_team_scores_marker(
    stdout: str, trial_id: object = "?"
) -> TeamScores:
    """Extract per-team scores from ``run_one``'s stdout marker line.

    Args:
        stdout: Captured stdout of the trial subprocess; the last line
            beginning with :data:`TEAM_SCORES_MARKER` is parsed.
        trial_id: Trial identifier used only in diagnostic messages.

    Returns:
        Mapping ``{team: score}`` parsed from the marker, or an empty
        dict if no marker is present or the payload is malformed.
    """
    for line in reversed(stdout.splitlines()):
        if line.startswith(TEAM_SCORES_MARKER):
            payload = line[len(TEAM_SCORES_MARKER) :].strip()
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                print(
                    f"[evaluator] Trial {trial_id}: malformed scores marker: "
                    f"{payload!r}"
                )
                return {}
            if not isinstance(data, dict):
                print(
                    f"[evaluator] Trial {trial_id}: scores marker is not a "
                    f"JSON object: {data!r}"
                )
                return {}
            try:
                return {str(k): float(v) for k, v in data.items()}
            except (TypeError, ValueError) as e:
                print(
                    f"[evaluator] Trial {trial_id}: non-numeric score value "
                    f"in marker {data!r}: {e}"
                )
                return {}
    return {}


def artifacts_dir_for(base_cfg: DictConfig) -> Path:
    """Return the Hydra run directory as a :class:`Path`.

    Args:
        base_cfg: Accepted for call-site symmetry with the other
            evaluator helpers; unused.

    Returns:
        The Hydra runtime output directory as a :class:`Path`.
    """
    del base_cfg
    return Path(HydraConfig.get().runtime.output_dir)
