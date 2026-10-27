"""FlowGames-side DreamerV3 runner.

Assembles the Dreamer config from the fork's ``configs.yaml`` and the
FlowGames overlay (``dreamer.yaml`` next to this module), builds the
FlowGames Gym environment the way Dreamer expects it, and runs the fork's
parallel actor/learner topology with FlowGames' finite-run signal.

The fork is a git submodule (see ``paths.py``); nothing in it knows about
FlowGames, so every FlowGames-specific choice is made here.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from functools import partial as bind
from pathlib import Path
from typing import Any

import elements
import portal
from ruamel import yaml
from tinyros import TinyNetworkConfig

from experiments.shared.agents.dreamer.key_adapter import (
    DreamerKeyAdapter,
)
from experiments.shared.agents.dreamer.paths import (
    DREAMERV3_ROOT,
    ensure_importable,
)
from flowgames.agents.types import AgentsConfig
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError
from flowgames.environment.wrappers.gym_env import (
    make_env as make_flowgames_env,
)

ensure_importable()

# The fork's packages resolve only once ``ensure_importable`` ran above, so
# these imports sit below it (E402 is off for this file in pyproject.toml).
import embodied
from dreamerv3.agent import Agent
from dreamerv3.main import make_logger, make_replay, make_stream, wrap_env
from embodied.envs import from_gym

# The fork's config blocks (``defaults``, model sizes, ``debug``) and the
# FlowGames blocks layered on top of them.
BASE_CONFIG_PATH: Path = DREAMERV3_ROOT / "dreamerv3" / "configs.yaml"
OVERLAY_CONFIG_PATH: Path = Path(__file__).with_name("dreamer.yaml")

# ``run`` keys a launcher config may override directly.
_RUN_OVERRIDE_KEYS: tuple[str, ...] = ("steps", "save_every", "from_checkpoint")


def _load_yaml(path: Path) -> dict[str, Any]:
    """Parse a Dreamer config file into its named blocks.

    Args:
        path: The YAML file to parse.

    Returns:
        The mapping from block name to its (possibly dotted-key) content.
    """
    loaded = yaml.YAML(typ="safe").load(path.read_text())
    return dict(loaded or {})


def build_config(config_dict: Mapping[str, Any]) -> elements.Config:
    """Assemble the Dreamer config for a launcher config.

    Starts from the fork's ``defaults``, merges the named blocks of
    ``dreamer_configs`` in order (an overlay block shadows a fork block of
    the same name), applies ``dreamer_overrides`` last, then the launcher's
    ``logdir`` template and its optional ``run`` overrides.

    Args:
        config_dict: Launcher config with ``dreamer_configs`` (block names)
            and ``logdir`` (a template with ``{timestamp}``); optionally
            ``dreamer_overrides`` (dotted Dreamer keys), ``steps``,
            ``save_every``, and ``from_checkpoint``.

    Returns:
        The resolved Dreamer config.

    Raises:
        ValueError: If a block name is unknown, ``defaults`` is selected, or
            the overlay redefines ``defaults``.
    """
    base = _load_yaml(BASE_CONFIG_PATH)
    overlay = _load_yaml(OVERLAY_CONFIG_PATH)
    if "defaults" in overlay:
        raise ValueError(
            f"{OVERLAY_CONFIG_PATH} must not redefine 'defaults'; the fork's "
            "defaults are the base every block is merged onto."
        )
    config = elements.Config(base["defaults"])
    available = sorted((set(base) | set(overlay)) - {"defaults"})
    for name in config_dict["dreamer_configs"]:
        if name == "defaults":
            raise ValueError(
                "'defaults' is applied automatically; do not list it in "
                "dreamer_configs."
            )
        if name in overlay:
            block = overlay[name]
        elif name in base:
            block = base[name]
        else:
            raise ValueError(
                f"Dreamer config {name!r} is neither in {OVERLAY_CONFIG_PATH} "
                f"nor in {BASE_CONFIG_PATH}. Available: {available}"
            )
        config = config.update(block)
    overrides = dict(config_dict.get("dreamer_overrides") or {})
    if overrides:
        config = config.update(overrides)
    config = config.update(
        logdir=config_dict["logdir"].format(timestamp=elements.timestamp())
    )
    run_overrides = {
        f"run.{key}": config_dict[key]
        for key in _RUN_OVERRIDE_KEYS
        if key in config_dict
    }
    if run_overrides:
        config = config.update(run_overrides)
    return config


def make_env(
    config: elements.Config,
    env_wrapper_config: Mapping[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
    index: int,
) -> Any:
    """Create the FlowGames environment wrapped for Dreamer.

    Args:
        config: The resolved Dreamer config.
        env_wrapper_config: FlowGames environment wrapper configuration.
        agents_config: FlowGames agents configuration.
        network_config: FlowGames network configuration.
        index: Environment index assigned by the runner (FlowGames runs a
            single physical environment, so it is unused).

    Returns:
        The embodied environment with Dreamer's standard wrappers applied.
    """
    del index
    wrapper_config = dict(env_wrapper_config)
    splits = wrapper_config.pop("split_observation_keys", {})
    raw = make_flowgames_env(wrapper_config, agents_config, network_config)
    # Dotted FlowGames topic names are not valid Ninjax module names.
    env = from_gym.FromGym(
        DreamerKeyAdapter(raw, split_observation_keys=splits)
    )
    return wrap_env(env, config)


def make_agent(
    config: elements.Config, env_factory: Callable[[int], Any]
) -> Any:
    """Create the Dreamer agent for the environment's spaces.

    Args:
        config: The resolved Dreamer config.
        env_factory: Environment factory taking the environment index; one
            environment is created and closed to read its spaces.

    Returns:
        The JAX Dreamer agent.
    """
    env = env_factory(0)
    obs_space = {
        k: v for k, v in env.obs_space.items() if not k.startswith("log/")
    }
    act_space = {k: v for k, v in env.act_space.items() if k != "reset"}
    env.close()
    return Agent(
        obs_space,
        act_space,
        elements.Config(
            **config.agent,
            logdir=config.logdir,
            seed=config.seed,
            jax=config.jax,
            batch_size=config.batch_size,
            batch_length=config.batch_length,
            replay_context=config.replay_context,
            report_length=config.report_length,
            replica=config.replica,
            replicas=config.replicas,
        ),
    )


def run(
    config: elements.Config,
    env_wrapper_config: Mapping[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Run Dreamer's parallel actor/learner topology on FlowGames.

    Args:
        config: The resolved Dreamer config (see :func:`build_config`).
        env_wrapper_config: FlowGames environment wrapper configuration.
        agents_config: FlowGames agents configuration.
        network_config: FlowGames network configuration.

    Raises:
        NotImplementedError: If the config selects a script other than
            ``parallel`` or ``eval_only``.
    """
    if "JOB_COMPLETION_INDEX" in os.environ:
        config = config.update(replica=int(os.environ["JOB_COMPLETION_INDEX"]))
    if config.script not in ("parallel", "eval_only"):
        raise NotImplementedError(
            f"FlowGames runs Dreamer's 'parallel' and 'eval_only' scripts "
            f"only, got {config.script!r}."
        )
    logdir = elements.Path(config.logdir)
    logdir.mkdir()
    config.save(logdir / "config.yaml")

    def init() -> None:
        """Apply the config's timer switch in every Portal worker."""
        elements.timer.global_timer.enabled = bool(config.logger.timer)

    portal.setup(
        errfile=config.errfile and logdir / "error",
        clientkw=dict(logging_color="cyan"),
        serverkw=dict(logging_color="cyan"),
        initfns=[init],
        ipv6=config.ipv6,
    )
    args = elements.Config(
        **config.run,
        replica=config.replica,
        replicas=config.replicas,
        logdir=config.logdir,
        batch_size=config.batch_size,
        batch_length=config.batch_length,
        report_length=config.report_length,
        consec_train=config.consec_train,
        consec_report=config.consec_report,
        replay_context=config.replay_context,
    )
    env_factory = bind(
        make_env, config, env_wrapper_config, agents_config, network_config
    )
    if config.script == "eval_only":
        _evaluate(config, args, env_factory)
        return
    embodied.run.parallel.combined(
        bind(make_agent, config, env_factory),
        bind(make_replay, config, "replay"),
        bind(make_replay, config, "replay_eval", "eval"),
        env_factory,
        env_factory,
        bind(make_stream, config),
        bind(make_logger, config),
        args,
        # FlowGames raises this on the reset after its last episode; the
        # fork treats it as normal completion and flushes before exiting.
        run_done_error=FlowGamesRunDoneError,
    )


def resolve_checkpoint(path: str) -> str:
    """Return the save folder Dreamer loads from a checkpoint path.

    Training writes ``<logdir>/ckpt/agent/<timestamp>-<step>/`` and names the
    latest complete save in ``ckpt/agent/latest``. The path may be the
    ``ckpt`` directory, its ``agent`` directory or a save folder itself.

    Args:
        path: A ``ckpt``, ``ckpt/agent`` or save-folder path.

    Returns:
        The save folder containing ``agent.pkl``.

    Raises:
        FileNotFoundError: If no complete save is found.
    """
    folder = Path(path)
    if (folder / "agent").is_dir():
        folder = folder / "agent"
    if (folder / "latest").is_file():
        folder = folder / (folder / "latest").read_text().strip()
    if not all((folder / name).is_file() for name in ("done", "agent.pkl")):
        raise FileNotFoundError(f"No complete Dreamer save in {path}.")
    return str(folder)


def _evaluate(
    config: elements.Config,
    args: elements.Config,
    env_factory: Callable[[int], Any],
) -> None:
    """Run the fork's eval-only loop until FlowGames ends the run.

    FlowGames ends the run by raising on the reset after its last episode;
    the logger is closed afterwards so the episode scores are written.

    Args:
        config: The resolved Dreamer config.
        args: The run arguments built from ``config.run``.
        env_factory: Environment factory taking the environment index.
    """
    loggers: list[Any] = []

    def logger_factory() -> Any:
        """Create the logger and keep it for the final flush."""
        loggers.append(make_logger(config))
        return loggers[-1]

    args = args.update(
        from_checkpoint=resolve_checkpoint(str(args.from_checkpoint))
    )
    try:
        embodied.run.eval_only(
            bind(make_agent, config, env_factory),
            env_factory,
            logger_factory,
            args,
        )
    except FlowGamesRunDoneError:
        pass
    finally:
        for logger in loggers:
            logger.close()
