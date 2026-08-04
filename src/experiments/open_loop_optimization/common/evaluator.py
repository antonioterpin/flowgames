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

Setup-specific call sites pass their ``run_one`` module path and any
extra env vars (e.g. ``solver_name`` for v1); the core behavior is
otherwise identical across setups.
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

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
# trials never collide on a shared port. goggles is not among them: it hosts
# over a unix socket (``GOGGLES_SOCKET``), so it has no port to freshen.
_PORT_ENV_VARS: tuple[str, ...] = (
    "FLOWGAMES_ENVIRONMENT_PORT",
    "FLOWGAMES_MOTORS_PORT",
    "FLOWGAMES_TORQUE_PORT",
)


def _free_port() -> int:
    """Return a currently-free TCP port (bind to 0, read, release).

    There is an unavoidable small TOCTOU window between releasing the
    socket here and the subprocess binding it, but this is dramatically
    safer than a hard-coded shared port and is the standard approach for
    handing a fresh port to a child process.

    Returns:
        A TCP port number that was free at the moment it was read.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return int(s.getsockname()[1])


def _default_trial_timeout_s(base_cfg: DictConfig) -> float:
    """Generous per-trial wall-clock bound derived from the run config.

    A trial does a long env reset + torque-stability wait per episode;
    we budget that plus the step budget (control loop ~30 Hz) plus a
    fixed safety margin, with an absolute floor so short configs still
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
    except Exception:
        n_ep, max_steps = 1, 1800
    per_episode = 90.0 + max_steps / 30.0 + 120.0
    return max(900.0, per_episode * max(n_ep, 1) + 180.0)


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

        env = os.environ.copy()
        # Fresh free port per resource per trial: never collide with a
        # concurrent trial, a stale prior trial, or another operator.
        # dict.fromkeys dedupes while preserving order.
        for var in dict.fromkeys(_PORT_ENV_VARS + extra_port_env_vars):
            env[var] = str(_free_port())
        env["FLOWGAMES_EXPERIMENT_TIMESTAMP"] = run_timestamp
        if solver_name is not None:
            env["FLOWGAMES_SOLVER"] = solver_name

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
            try:
                out, err = proc.communicate(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                _kill_process_group(proc)
                out, err = proc.communicate()
                sys.stdout.write(out or "")
                sys.stderr.write(err or "")
                print(
                    f"[evaluator] Trial {trial_id} timed out after "
                    f"{timeout_s:.0f}s; killed. Continuing sweep."
                )
                evaluate.last_status = {  # type: ignore[attr-defined]
                    "status": "timeout",
                    "timeout_s": timeout_s,
                }
                return {}

            sys.stdout.write(out or "")
            sys.stderr.write(err or "")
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
