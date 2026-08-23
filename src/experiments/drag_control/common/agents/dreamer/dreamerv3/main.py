import os
import pathlib
import sys
from functools import partial as bind

folder = pathlib.Path(__file__).parent
sys.path.insert(0, str(folder.parent))
sys.path.insert(1, str(folder.parent.parent))
__package__ = folder.name

import elements
import embodied
import numpy as np
import portal
import ruamel.yaml as yaml
import gym

from experiments.drag_control.common.agents.dreamer.key_adapter import (
    DreamerKeyAdapter,
)
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError


def main(config_dict, env_wrapper_config, agents_config, network_config):
    """Launch Dreamer training with FlowGames environment.

    This launcher loads Dreamer's configuration from configs/dreamer.yaml,
    merges selected config sections, and injects FlowGames environment settings.

    Args:
        config_dict: Configuration dict containing:
            - dreamer_configs: List of config names to merge (e.g., ["flowgames", "size25m"])
            - logdir: Logdir template with {timestamp} placeholder
        env_wrapper_config: FlowGames environment wrapper configuration
        agents_config: FlowGames agents configuration
        network_config: FlowGames network configuration
    """
    from .agent import Agent

    [elements.print(line) for line in Agent.banner]

    # Extract Dreamer-specific configuration
    dreamer_configs_list = config_dict["dreamer_configs"]
    logdir_template = config_dict["logdir"]

    # Load Dreamer config definitions from local config file
    # This allows selecting model sizes (size25m, size50m, etc.) and task configs (flowgames, etc.)
    base_config_path = folder.parent / "dreamer.yaml"

    if not base_config_path.exists():
        raise FileNotFoundError(
            f"Dreamer configs not found at {base_config_path}. "
            f"Expected dreamer.yaml in {folder.parent}"
        )

    configs = elements.Path(base_config_path).read()
    configs = yaml.YAML(typ="safe").load(configs)

    # Start with defaults and merge selected configs
    config = elements.Config(configs["defaults"])
    for name in dreamer_configs_list:
        if name == "defaults":
            raise ValueError(
                "'defaults' should not be in dreamer_configs_list, it's applied automatically"
            )
        if name not in configs:
            raise ValueError(
                f"Dreamer config '{name}' not found in {base_config_path}. Available configs: {list(configs.keys())}"
            )
        config = config.update(configs[name])

    # Update logdir with timestamp
    config = config.update(
        logdir=(logdir_template.format(timestamp=elements.timestamp()))
    )

    # Override steps from config_dict if provided (for limited episode runs on real hardware)
    if "steps" in config_dict:
        config = config.update(run=dict(config.run, steps=config_dict["steps"]))

    # Override save_every from config_dict if provided (to control checkpoint frequency)
    if "save_every" in config_dict:
        config = config.update(
            run=dict(config.run, save_every=config_dict["save_every"])
        )

    # Override from_checkpoint when a resume is requested (same pattern as
    # save_every above).
    if "from_checkpoint" in config_dict:
        config = config.update(
            run=dict(config.run, from_checkpoint=config_dict["from_checkpoint"])
        )

    if "JOB_COMPLETION_INDEX" in os.environ:
        config = config.update(replica=int(os.environ["JOB_COMPLETION_INDEX"]))
    print("Replica:", config.replica, "/", config.replicas)
    print("Training for", config.run.steps, "steps")

    logdir = elements.Path(config.logdir)
    print("Logdir:", logdir)
    print("Run script:", config.script)
    if not config.script.endswith(("_env", "_replay")):
        logdir.mkdir()
        config.save(logdir / "config.yaml")

    def init():
        elements.timer.global_timer.enabled = config.logger.timer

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

    if config.script == "parallel":
        embodied.run.parallel.combined(
            bind(make_agent, config, env_wrapper_config, agents_config, network_config),
            bind(make_replay, config, "replay"),
            bind(make_replay, config, "replay_eval", "eval"),
            bind(make_env, config, env_wrapper_config, agents_config, network_config),
            bind(make_env, config, env_wrapper_config, agents_config, network_config),
            bind(make_stream, config),
            bind(make_logger, config),
            args,
            # FlowGames uses this typed exception as its authoritative finite
            # physical-run signal; generic Dreamer environments remain infinite.
            run_done_error=FlowGamesRunDoneError,
        )

    elif config.script == "parallel_env":
        is_eval = config.replica >= args.envs
        embodied.run.parallel.parallel_env(
            bind(make_env, config, env_wrapper_config, agents_config, network_config),
            config.replica,
            args,
            is_eval,
        )

    elif config.script == "parallel_envs":
        is_eval = config.replica >= args.envs
        embodied.run.parallel.parallel_envs(
            bind(make_env, config, env_wrapper_config, agents_config, network_config),
            bind(make_env, config, env_wrapper_config, agents_config, network_config),
            args,
        )

    elif config.script == "parallel_replay":
        embodied.run.parallel.parallel_replay(
            bind(make_replay, config, "replay"),
            bind(make_replay, config, "replay_eval", "eval"),
            bind(make_stream, config),
            args,
        )

    else:
        raise NotImplementedError(config.script)


def make_agent(config, env_wrapper_config, agents_config, network_config):
    from .agent import Agent

    env = make_env(config, env_wrapper_config, agents_config, network_config, 0)
    notlog = lambda k: not k.startswith("log/")
    obs_space = {k: v for k, v in env.obs_space.items() if notlog(k)}
    act_space = {k: v for k, v in env.act_space.items() if k != "reset"}
    env.close()
    cpdir = elements.Path(config.logdir)
    cpdir = cpdir.parent if config.replicas > 1 else cpdir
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


def make_logger(config):
    step = elements.Counter()
    logdir = config.logdir
    outputs = []
    outputs.append(elements.logger.TerminalOutput(config.logger.filter, "Agent"))
    for output in config.logger.outputs:
        if output == "jsonl":
            outputs.append(elements.logger.JSONLOutput(logdir, "metrics.jsonl"))
            outputs.append(
                elements.logger.JSONLOutput(logdir, "scores.jsonl", "episode/score")
            )
        elif output == "tensorboard":
            outputs.append(elements.logger.TensorBoardOutput(logdir, config.logger.fps))
        elif output == "expa":
            exp = logdir.split("/")[-4]
            run = "/".join(logdir.split("/")[-3:])
            proj = "embodied" if logdir.startswith(("/cns/", "gs://")) else "debug"
            outputs.append(
                elements.logger.ExpaOutput(
                    exp, run, proj, config.logger.user, config.flat
                )
            )
        elif output == "wandb":
            name = "/".join(logdir.split("/")[-4:])
            outputs.append(elements.logger.WandBOutput(name))
        elif output == "scope":
            outputs.append(elements.logger.ScopeOutput(elements.Path(logdir)))
        else:
            raise NotImplementedError(output)
    logger = elements.Logger(step, outputs)
    return logger


def make_replay(config, folder, mode="train"):
    batlen = config.batch_length if mode == "train" else config.report_length
    consec = config.consec_train if mode == "train" else config.consec_report
    capacity = config.replay.size if mode == "train" else config.replay.size / 10
    length = consec * batlen + config.replay_context
    assert config.batch_size * length <= capacity

    directory = elements.Path(config.logdir) / folder
    if config.replicas > 1:
        directory /= f"{config.replica:05}"
    kwargs = dict(
        length=length,
        capacity=int(capacity),
        online=config.replay.online,
        chunksize=config.replay.chunksize,
        directory=directory,
    )

    if config.replay.fracs.uniform < 1 and mode == "train":
        assert config.jax.compute_dtype in ("bfloat16", "float32"), (
            "Gradient scaling for low-precision training can produce invalid loss "
            "outputs that are incompatible with prioritized replay."
        )
        recency = 1.0 / np.arange(1, capacity + 1) ** config.replay.recexp
        selectors = embodied.replay.selectors
        kwargs["selector"] = selectors.Mixture(
            dict(
                uniform=selectors.Uniform(),
                priority=selectors.Prioritized(**config.replay.prio),
                recency=selectors.Recency(recency),
            ),
            config.replay.fracs,
        )

    return embodied.replay.Replay(**kwargs)


class StripResetAction(gym.ActionWrapper):
    """Gym wrapper that removes 'reset' key from action dict before passing to env."""

    def action(self, action):
        """Remove 'reset' key from action dict if present."""
        if isinstance(action, dict):
            action = dict(action)
            action.pop("reset", None)
        return action


def make_env(
    config, env_wrapper_config, agents_config, network_config, index, **overrides
):
    """Create FlowGames Gym environment wrapped for Dreamer.

    Args:
        config: Configuration dict.
        env_wrapper_config: FlowGames environment wrapper configuration.
        agents_config: FlowGames agents configuration.
        network_config: FlowGames network configuration.
        index: Environment index (for parallel envs).
        **overrides: Additional overrides (unused).

    Returns:
        Wrapped environment ready for Dreamer training.
    """
    from embodied.envs import from_gym
    from flowgames.environment.wrappers.gym_env import make_env as make_flowgames_env

    # Create FlowGames Gym environment
    raw = make_flowgames_env(env_wrapper_config, agents_config, network_config)
    raw = StripResetAction(raw)

    # Keep dotted FlowGames topic names below the Dreamer/Ninjax boundary.
    raw = DreamerKeyAdapter(raw)
    # Wrap in FromGym and then policy wrappers.
    env = from_gym.FromGym(raw)

    return wrap_env(env, config)


def wrap_env(env, config):
    for name, space in env.act_space.items():
        if not space.discrete:
            env = embodied.wrappers.NormalizeAction(env, name)
    env = embodied.wrappers.UnifyDtypes(env)
    env = embodied.wrappers.CheckSpaces(env)
    for name, space in env.act_space.items():
        if not space.discrete:
            env = embodied.wrappers.ClipAction(env, name)
    return env


def make_stream(config, replay, mode):
    fn = bind(replay.sample, config.batch_size, mode)
    stream = embodied.streams.Stateless(fn)
    stream = embodied.streams.Consec(
        stream,
        length=config.batch_length if mode == "train" else config.report_length,
        consec=config.consec_train if mode == "train" else config.consec_report,
        prefix=config.replay_context,
        strict=(mode == "train"),
        contiguous=True,
    )

    return stream
