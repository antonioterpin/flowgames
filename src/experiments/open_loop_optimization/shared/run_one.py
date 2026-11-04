"""Shared trial-execution core for open_loop_optimization run_one entry points.

Each setup ships a tiny ``run_one.py`` that wires in its own
``build_base_configs``, ``teams_from_config``, ``team_agent_id``,
``NETWORK_CONFIG``, and agent-server constants and then calls
:func:`run_trial`. The trial subprocess is still spawned as
``python -m experiments.setup_vX.open_loop_optimization.run_one``,
so the setup-level entry point stays discoverable.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, TypeAlias, cast

import goggles as gg
from omegaconf import OmegaConf
from tinyros import TinyNetworkConfig

from experiments.open_loop_optimization.shared.evaluator import (
    TEAM_SCORES_MARKER,
)
from experiments.shared.viewer import (
    VIEWER_AGENT_ID,
    add_viewer_agent,
)
from flowgames.agents.types import AgentsConfig, ObservationSpec
from flowgames.environment.env import FlowGamesEnvironment
from flowgames.environment.state import FlowGamesEnvironmentState
from flowgames.logging import attach_console
from flowgames.rates import pull_hz_for

progress = gg.get_logger(__name__, scope="flowgames.experiments")

__all__ = [
    "TEAM_SCORES_MARKER",
    "AgentServerConstants",
    "run_trial",
]

_RewardFn: TypeAlias = Callable[[FlowGamesEnvironmentState], float]
# ``build_base_configs`` hands back one reward factory per mode; calling it with
# a team's agent id yields that team's own reward instance (a fresh matched-
# filter state for the stateful ``resonance`` mode), so no two teams share
# reward state.
_RewardFactory: TypeAlias = Callable[[str], _RewardFn]


def _flatten_config(prefix: str, obj: Any) -> dict[str, Any]:
    """Flatten a nested config into dotted keys for the W&B run config.

    Args:
        prefix: Key prefix for this level (e.g. ``"teams"``).
        obj: Nested dict/list/scalar to flatten.

    Returns:
        Mapping of dotted key -> scalar, e.g.
        ``{"teams.motor.sine.amp": 1.0, "teams.motor.sine.freq_hz": 1.0}``.
    """
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(_flatten_config(f"{prefix}.{k}", v))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(_flatten_config(f"{prefix}.{i}", v))
    else:
        out[prefix] = obj
    return out


@dataclass(frozen=True)
class AgentServerConstants:
    """Agent-server wiring shared by every team in a trial."""

    env_agent_rpc_port: int
    env_agent_server_name: str
    sync_actions: bool
    sync_obs: bool


def _wrap_reward(base_fn: _RewardFn, bucket: list[float]) -> _RewardFn:
    """Wrap a reward fn so every value it returns is also recorded.

    Args:
        base_fn: Base reward function to delegate the scoring to.
        bucket: Mutable list each computed reward is appended to, used
            to accumulate per-team totals across the trial.

    Returns:
        A reward function with the same signature as ``base_fn`` that
        records each reward into ``bucket`` before returning it.
    """

    def wrapped(state: FlowGamesEnvironmentState) -> float:
        """Compute the wrapped reward and record it in ``bucket``.

        Args:
            state: Current environment state to score.

        Returns:
            The reward computed by ``base_fn`` for ``state``.
        """
        r = float(base_fn(state))
        bucket.append(r)
        return r

    return wrapped


def apply_topic_hz(
    process_configs: dict[str, dict[str, Any]],
    env_config: dict[str, Any],
    viewer_config: str | dict[str, Any] | None,
    topic_hz: float | None,
) -> str | dict[str, Any] | None:
    """Run everything at ``topic_hz`` for this session.

    The counterpart of the viewer demos' and the dashboard's
    ``--topic-hz``: one knob that moves every rate in the run and leaves
    the checked-in configs alone. It sets each component's publish rate,
    the environment clock's tick rate (so the agents step at it too), and
    the viewer's pull rate with the observer headroom, since the
    environment delivers at most one fresh sample per poll.

    Two things it deliberately does not touch. A device's own rate is not
    a publish rate -- the torque amplifier's ``measure_hz`` is whatever
    it serves. And an agent's ``command_hz`` is a control-rate choice,
    not a session rate: with none set an agent already acts on every
    tick, which is ``topic_hz``.

    Raising the tick rate shortens the episode, which is
    ``max_steps_per_episode / tick_hz`` seconds; raise the step budget
    with it to hold a duration.

    Args:
        process_configs: Process configs to mutate in place.
        env_config: Env config whose clock block is retimed in place.
        viewer_config: The trial's viewer config, if it serves one.
        topic_hz: The rate to run at, or ``None`` to keep every
            configured rate.

    Returns:
        The viewer config, retimed when it is a dict this run owns.

    Raises:
        ValueError: If ``topic_hz`` is not positive.
    """
    if topic_hz is None:
        return viewer_config
    rate_hz = float(topic_hz)
    if rate_hz <= 0.0:
        raise ValueError(f"topic_hz must be positive, got {topic_hz!r}")

    for process in process_configs.values():
        config = process.get("config")
        if isinstance(config, str):
            # A component may name its config by path rather than inline
            # it (the torque sensor does on hardware). Load it so the
            # override reaches the same components on either backend;
            # the launchers accept both shapes.
            config = dict(gg.load_configuration(config))
            process["config"] = config
        if isinstance(config, dict) and "sampling_hz" in config:
            config["sampling_hz"] = rate_hz

    clock = env_config.get("clock")
    if isinstance(clock, dict):
        clock["tick_hz"] = rate_hz

    if isinstance(viewer_config, str):
        viewer_config = dict(gg.load_configuration(viewer_config))
    if isinstance(viewer_config, dict):
        viewer_config["pull_hz"] = pull_hz_for(rate_hz)
    return viewer_config


def _resolve_clock(
    env_config: dict[str, Any], trial_cfg: dict[str, Any]
) -> str | None:
    """Apply trial clock overrides to ``env_config``; return the topic.

    The trial config may tune the environment clock (e.g. ``tick_hz``).
    The topic itself is wired by the setup's base config into both the
    env and the agents, so a per-trial topic override would desync them
    and is rejected. Setups without a clock (no ``clock`` in their env
    config) are left unchanged.

    Args:
        env_config: Environment config from ``build_base_configs``;
            its ``clock`` block is updated in place.
        trial_cfg: Fully-resolved trial config, whose optional ``clock``
            block overrides rate and time scale.

    Returns:
        The clock topic every team must require as its obs spec, or
        ``None`` when the setup has no clock.

    Raises:
        ValueError: If the trial config tries to override the topic.
    """
    overrides = trial_cfg.get("clock")
    if isinstance(overrides, dict) and "clock" in env_config:
        if "topic" in overrides:
            raise ValueError(
                "clock.topic cannot be overridden per trial; the setup's "
                "base config wires it into the agents"
            )
        env_config["clock"] = {**env_config["clock"], **overrides}
    return (env_config.get("clock") or {}).get("topic")


def _build_agents_config(
    *,
    teams: list[Any],
    reward_fn_keys: dict[str, str],
    agent_server: AgentServerConstants,
    team_agent_id: Callable[[str], str],
    clock_topic: str | None,
    viewer_obs_spec: ObservationSpec | None = None,
    reward_specs: dict[str, list[str]] | None = None,
) -> AgentsConfig:
    """Assemble the :class:`AgentsConfig` shared by a trial's teams.

    Args:
        reward_specs: Optional per-agent reward measurement requirements.
        teams: Parsed team specs for the trial.
        reward_fn_keys: Mapping from agent id to its reward-function key,
            used to register the per-team game and async-agent sets.
        agent_server: Setup-specific agent-server wiring constants.
        team_agent_id: Mapping from a team name to its agent id.
        clock_topic: Environment clock topic every team requires as its
            obs spec, so agents step once per tick instead of at RPC
            speed. ``None`` leaves the team obs specs empty (unpaced).
            The viewer never requires it: a display loop must read the
            bus topics as they arrive, not once per tick.
        viewer_obs_spec: Observation spec of the viewer agent, or ``None``
            when the trial runs without a viewer. The viewer is async on
            obs and actions whatever the setup's sync constants say: it is
            a display loop, so a barrier it joined would stall the teams.

    Returns:
        The assembled :class:`AgentsConfig` for the trial environment.
    """
    team_obs_spec: ObservationSpec = (
        [{"topic": clock_topic, "include_age": False}]
        if clock_topic is not None
        else []
    )
    obs_specs: dict[str, ObservationSpec] = {
        team_agent_id(t.name): list(team_obs_spec) for t in teams
    }
    viewer_ids: set[str] = set()
    if viewer_obs_spec is not None:
        obs_specs[VIEWER_AGENT_ID] = list(viewer_obs_spec)
        viewer_ids = {VIEWER_AGENT_ID}
    return AgentsConfig.make(
        env_agent_rpc_port=agent_server.env_agent_rpc_port,
        env_agent_server_name=agent_server.env_agent_server_name,
        obs_barrier=agent_server.sync_obs,
        async_obs_agents=(
            viewer_ids if agent_server.sync_obs else set(reward_fn_keys)
        ),
        async_action_agents=(
            viewer_ids if agent_server.sync_actions else set(reward_fn_keys)
        ),
        game=reward_fn_keys,
        obs_specs=obs_specs,
        reward_specs=reward_specs,
        video_logs=None,
    )


def _wandb_extras(
    trial_id: Any,
    teams_cfg: dict[str, Any],
    extra_wandb_config: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build the fields that identify a trial's W&B run.

    Args:
        trial_id: Identifier the parent evaluator assigned this trial.
        teams_cfg: The trial's ``teams`` block, flattened into dotted keys so
            a run is identifiable by its grid/optuna point (the swept
            amp/freq, the reward, ...).
        extra_wandb_config: Optional setup-specific fields (e.g. the solver).

    Returns:
        The mapping the environment merges into its W&B run config.
    """
    extras: dict[str, Any] = {"trial_id": trial_id}
    extras.update(_flatten_config("teams", teams_cfg))
    if extra_wandb_config:
        extras.update(extra_wandb_config)
    return extras


def _viewer_config(
    cfg_dict: dict[str, Any],
    build_viewer_config: Callable[[list[Any]], str | dict[str, Any]] | None,
    teams: list[Any],
) -> str | dict[str, Any] | None:
    """Resolve the trial's viewer config, or ``None`` when it runs without.

    Args:
        cfg_dict: The resolved trial config; ``viewer`` turns the viewer on.
        build_viewer_config: The setup's viewer-config factory, if it has one.
        teams: Resolved teams the factory builds the panels from.

    Returns:
        The viewer config to serve, or ``None``.

    Raises:
        ValueError: If the config asks for a viewer the setup cannot build.
    """
    if not bool(cfg_dict.get("viewer", False)):
        return None
    if build_viewer_config is None:
        raise ValueError(
            "cfg sets 'viewer: true' but this setup passed no "
            "build_viewer_config to run_trial."
        )
    return build_viewer_config(teams)


def run_trial(
    *,
    cfg_path: str,
    experiment_name: str,
    run_name_prefix: str,
    network_config: TinyNetworkConfig,
    agent_server: AgentServerConstants,
    build_base_configs: Callable[
        [list[Any]],
        tuple[
            dict[str, dict[str, Any]],
            dict[str, Any],
            dict[str, Callable[..., None]],
            dict[str, _RewardFactory],
        ],
    ],
    teams_from_config: Callable[[dict[str, Any]], list[Any]],
    team_agent_id: Callable[[str], str],
    reward_topics: dict[str, list[str]],
    extra_wandb_config: dict[str, Any] | None = None,
    build_viewer_config: (
        Callable[[list[Any]], str | dict[str, Any]] | None
    ) = None,
) -> dict[str, float]:
    """Run one open_loop_optimization trial and return per-team avg reward.

    Args:
        reward_topics: Reward-mode mapping to required topic lists.
        cfg_path: Path to the trial YAML written by the parent evaluator.
        experiment_name: Logged under ``experiment`` in W&B.
        run_name_prefix: Prefix for the W&B training run name
            (``"{prefix}_trial{trial_id}_{run_timestamp}"``).
        network_config: Setup-specific tiny network config.
        agent_server: Setup-specific agent-server wiring constants.
        build_base_configs: Setup-specific factory returning
            (process_configs, env_config, launcher_fns, base_reward_fns),
            where ``base_reward_fns`` maps each reward mode to a per-team
            factory ``agent_id -> reward`` (see
            :func:`experiments.open_loop_optimization.shared.reward_fns.build_open_loop_reward_fns`),
            so each team is bound to its own reward instance.
        teams_from_config: Setup-specific parser turning the ``teams``
            dict block into a list of team specs.
        team_agent_id: Setup-specific mapping from team name to agent id.
        extra_wandb_config: Optional additional fields to merge into the
            W&B run config (e.g. solver name).
        build_viewer_config: Setup-specific factory turning the resolved
            teams into the viewer config to serve. Called only when the
            trial config sets ``viewer: true``, which every trial of a
            sweep then serves on the port that config names.

    Returns:
        Mapping ``{agent_id: average_reward}`` over the whole trial.

    Raises:
        ValueError: If the trial config has no ``teams`` mapping, or asks
            for a viewer the setup cannot build one for.
    """
    attach_console()
    cfg = OmegaConf.load(cfg_path)
    cfg_dict = cast("dict[str, Any]", OmegaConf.to_container(cfg, resolve=True))

    teams_cfg = cfg_dict.get("teams")
    if not isinstance(teams_cfg, dict):
        raise ValueError("cfg is missing a 'teams' mapping")
    teams = teams_from_config(teams_cfg)

    viewer_config = _viewer_config(cfg_dict, build_viewer_config, teams)

    # Reproducible payoff measurement depends on these limits; a silent
    # default (e.g. an override that strips them) would quietly change
    # what every trial measures. Warn loudly when defaulting, and always
    # echo the resolved values in the run_one header below.
    _missing = [
        k for k in ("n_episodes", "max_steps_per_episode") if k not in cfg_dict
    ]
    n_episodes = int(cfg_dict.get("n_episodes", 1))
    max_steps_per_episode = int(cfg_dict.get("max_steps_per_episode", 1800))
    trial_id = cfg_dict.get("_trial_id", 0)
    if _missing:
        progress.warning(
            f"[olo run_one] missing {_missing} in trial cfg; "
            f"using defaults n_episodes={n_episodes}, "
            f"max_steps_per_episode={max_steps_per_episode}."
        )
    progress.info(
        f"[olo run_one] trial={trial_id} n_episodes={n_episodes} "
        f"max_steps_per_episode={max_steps_per_episode} "
        f"teams={sorted(teams_cfg)}"
    )
    run_timestamp = os.environ.get(
        "FLOWGAMES_EXPERIMENT_TIMESTAMP",
        datetime.now().strftime("%Y%m%d_%H%M%S"),
    )

    process_configs, env_config, launcher_fns, base_reward_fns = (
        build_base_configs(teams)
    )
    viewer_config = apply_topic_hz(
        process_configs, env_config, viewer_config, cfg_dict.get("topic_hz")
    )

    clock_topic = _resolve_clock(env_config, cfg_dict)

    team_totals: dict[str, list[float]] = {
        team_agent_id(t.name): [] for t in teams
    }
    reward_fns: dict[str, _RewardFn] = {}
    reward_fn_keys: dict[str, str] = {}
    for team in teams:
        aid = team_agent_id(team.name)
        key = f"{aid}__{team.reward}"
        # Instantiate a fresh reward per team from its mode factory: two teams
        # sharing the stateful resonance mode must not share matched-filter
        # state (see build_open_loop_reward_fns).
        reward_fns[key] = _wrap_reward(
            base_reward_fns[team.reward](aid), team_totals[aid]
        )
        reward_fn_keys[aid] = key

    viewer_obs_spec = (
        None
        if viewer_config is None
        else add_viewer_agent(
            viewer_config,
            process_configs=process_configs,
            launcher_fns=launcher_fns,
            reward_fns=reward_fns,
            reward_fn_keys=reward_fn_keys,
        )
    )

    agents_config = _build_agents_config(
        teams=teams,
        reward_fn_keys=reward_fn_keys,
        agent_server=agent_server,
        team_agent_id=team_agent_id,
        clock_topic=clock_topic,
        viewer_obs_spec=viewer_obs_spec,
        reward_specs={
            team_agent_id(team.name): list(reward_topics[team.reward])
            for team in teams
        },
    )

    training_run_name = f"{run_name_prefix}_trial{trial_id}_{run_timestamp}"
    env_config["experiment"] = experiment_name
    env_config["training_run_name"] = training_run_name
    env_config["max_episodes"] = n_episodes
    env_config["max_steps_per_episode"] = max_steps_per_episode

    # The environment attaches the trial's single W&B handler; these fields
    # ride along in the run config it builds.
    env_config["wandb_extras"] = _wandb_extras(
        trial_id, teams_cfg, extra_wandb_config
    )

    env = None
    try:
        env = FlowGamesEnvironment(
            config=env_config,
            agents_config=agents_config,
            network_config=network_config,
            process_configs=process_configs,
            launcher_fns=launcher_fns,
            reward_fns=reward_fns,
        )

        env.setup()
        successful = env.wait_for_shutdown()
        if not successful:
            progress.warning(
                "[olo run_one] Environment shutdown timed out or failed."
            )
    finally:
        try:
            if env is not None:
                env.request_shutdown(wait=True, timeout=10)
        except Exception as exc:
            # Surface shutdown failures: a stuck actuator on shutdown
            # must not look identical to a clean exit in the parent's
            # relayed stdout.
            progress.warning(f"[olo run_one] shutdown error: {exc}")
        # Drains this process's queue to the logging host completely (an
        # exact, naturally terminating handoff) without waiting for the
        # host itself: it deliberately outlives the trial to dispatch and
        # sync the W&B runs, and the evaluator only waits on process exit.
        gg.finish(wait_for_host=False)

    return {
        aid: (sum(rs) / len(rs) if rs else 0.0)
        for aid, rs in team_totals.items()
    }
