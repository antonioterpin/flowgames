"""FlowGames Environment utility functions."""

import math
from collections.abc import Callable
from typing import Any

import cv2
import goggles as gg
import numpy as np
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.environment.clock import ClockConfig
from flowgames.environment.filters import FLOWGAMES_FILTERS
from flowgames.environment.types import (
    COMPONENT_LIFECYCLE_COMMANDS as LIFECYCLE_COMMANDS,
)
from flowgames.environment.types import (
    FlowGamesCmd,
)
from flowgames.validation import is_number

logger = gg.get_logger(
    "flowgames.environment.env",
    scope="flowgames.environment.env",
    with_metrics=True,
)

REQUIRED_CONFIG_KEYS: dict[str, type | tuple[type, ...]] = {
    "env_node_name": str,
    "command_topics": dict,
    "reset_spec": list,
    "info_topic": str,
    "first_episode_number": int,
    "experiment": str,
    "training_run_name": str,
}

OPTIONAL_CONFIG_KEYS: dict[str, type | tuple[type, ...]] = {
    "use_wandb": bool,
    "wandb_extras": (dict, type(None)),
    "max_steps_per_episode": (int, type(None)),
    "max_episodes": (int, type(None)),
    "filters_config": (dict, str, type(None)),
    "clock": (dict, type(None)),
    "component_startup_timeout_s": (int, float),
    "component_ready_timeout_s": (int, float),
    "data_collection_timeout_s": (int, float),
    "agent_reset_timeout_s": (int, float),
    "reset_command_validators": dict,
    "gc_off_during_episodes": bool,
}

LIFECYCLE_TIMEOUT_KEYS = (
    "component_startup_timeout_s",
    "component_ready_timeout_s",
    "data_collection_timeout_s",
    "agent_reset_timeout_s",
)


def validate_reset_command(
    cmd: FlowGamesCmd,
    *,
    local: bool,
    agent_supplied: bool = False,
) -> None:
    """Check reset command structure and environment-owned operations."""
    if not isinstance(cmd.command, str) or not cmd.command:
        raise ValueError("Reset command must be a nonempty string")
    if not isinstance(cmd.data, dict):
        raise ValueError("Reset command data must be a dict")
    if agent_supplied and cmd.command in LIFECYCLE_COMMANDS:
        raise ValueError(
            f"Agents cannot submit lifecycle command '{cmd.command}'"
        )
    if not local:
        return
    if cmd.command == "sleep":
        duration = cmd.data.get("duration")
        if (
            isinstance(duration, bool)
            or not isinstance(duration, (int, float))
            or not math.isfinite(duration)
            or duration < 0
        ):
            raise ValueError(
                "Sleep duration must be a nonnegative finite number"
            )
    elif cmd.command == "data_collection":
        if "duration" in cmd.data:
            duration = cmd.data["duration"]
            if not is_number(duration) or duration <= 0:
                raise ValueError(
                    "data_collection duration must be positive and finite"
                )
    else:
        raise ValueError(f"Unknown environment command '{cmd.command}'")


def convert_reset_spec_dicts_to_cmd(
    reset_spec: list,
) -> list:
    """Convert dict commands in reset_spec to FlowGamesCmd objects.

    Args:
        reset_spec: Command steps and ``from_agent`` placeholders. Each
            command step contains (node_name, command) pairs, with commands
            represented by FlowGamesCmd objects or dictionaries.

    Returns:
        The same reset_spec but with all dict commands converted to
        FlowGamesCmd objects.
    """
    converted_spec: list = []

    for step in reset_spec:
        if isinstance(step, dict):
            converted_spec.append(step.copy())
            continue
        converted_step: list[tuple[str, FlowGamesCmd]] = []
        for node_name, cmd in step:
            if isinstance(cmd, dict):
                # Convert dict to FlowGamesCmd
                # Expect dict with "command" key, and optionally "data" key
                command: str = cmd["command"]  # type: ignore
                data: dict[str, Any] = cmd.get("data", {})
                # Rebinding the loop variable is the conversion: the
                # spec holds either form and the caller wants the object.
                cmd = FlowGamesCmd(command=command, data=data)  # noqa: PLW2901
            converted_step.append((node_name, cmd))
        converted_spec.append(converted_step)

    return converted_spec


def reset_step_agents(spec: list) -> set[str]:
    """Return the agents supplying steps in this reset sequence."""
    return {step["from_agent"] for step in spec if isinstance(step, dict)}


def resolve_reset_steps(spec: list, agent_steps: dict[str, list]) -> list:
    """Insert each agent's submitted steps at its configured reset position."""
    return [
        step
        for entry in spec
        for step in (
            agent_steps[entry["from_agent"]]
            if isinstance(entry, dict)
            else [entry]
        )
    ]


def validate_reset_spec(  # noqa: PLR0912 - ordered validation, first failure wins
    reset_spec: list,
    *,
    command_nodes: set[str],
    agents: set[str],
    env_node_name: str | None = None,
    agent_supplied: bool = False,
    command_validators: dict[str, Callable[[FlowGamesCmd], None]] | None = None,
) -> None:
    """Validate fixed reset commands and agent-supplied step placeholders."""
    if not isinstance(reset_spec, list):
        raise ValueError("reset_spec must be a list")
    validators = command_validators or {}
    for node, validator in validators.items():
        if (
            node not in command_nodes
            or node == env_node_name
            or not callable(validator)
        ):
            raise ValueError(
                "reset_command_validators must map component nodes to callables"
            )
    for step_idx, step in enumerate(reset_spec):
        if isinstance(step, dict):
            agent = step.get("from_agent")
            if set(step) != {"from_agent"} or not isinstance(agent, str):
                raise ValueError(
                    "Agent reset steps require a from_agent string"
                )
            if agent not in agents:
                raise ValueError(f"Reset steps name unknown agent: {agent}")
            continue
        if not isinstance(step, list):
            raise ValueError(
                f"reset_spec[{step_idx}] must be a list, got {type(step)}."
            )
        for elem_idx, elem in enumerate(step):
            if not isinstance(elem, (list, tuple)) or len(elem) != 2:
                raise ValueError(
                    f"reset_spec[{step_idx}][{elem_idx}] must be a "
                    f"(node_name, FlowGamesCmd) pair."
                )
            node_name, cmd = elem
            if not isinstance(node_name, str):
                raise ValueError(
                    f"reset_spec[{step_idx}][{elem_idx}]: node_name must be a "
                    f"string, "
                    f"got {type(node_name)}."
                )
            if not isinstance(cmd, (FlowGamesCmd, dict)):
                raise ValueError(
                    f"reset_spec[{step_idx}][{elem_idx}]: command must be a "
                    f"FlowGamesCmd or a dict, "
                    f"got {type(cmd)}."
                )
            if isinstance(cmd, dict) and "command" not in cmd:
                raise ValueError(
                    f"reset_spec[{step_idx}][{elem_idx}]: command dict must "
                    f"have a 'command' key."
                )
            if node_name not in command_nodes:
                raise ValueError(
                    f"reset_spec[{step_idx}][{elem_idx}]: node '{node_name}' "
                    f"is not in command_topics and is not the environment node."
                )

            # Additional validation for specific command types
            cmd_obj = (
                cmd
                if isinstance(cmd, FlowGamesCmd)
                else FlowGamesCmd.from_dict(cmd)
            )
            validate_reset_command(
                cmd_obj,
                local=node_name == env_node_name,
                agent_supplied=agent_supplied,
            )
            if cmd_obj.command == "data_collection":
                data = cmd_obj.data
                if "topic" not in data or "fn" not in data:
                    raise ValueError(
                        f"reset_spec[{step_idx}][{elem_idx}]: data_collection "
                        f"command must have "
                        f"'topic' and 'fn' in data. Got: {list(data.keys())}"
                    )
                if not isinstance(data["topic"], str):
                    raise ValueError(
                        f"reset_spec[{step_idx}][{elem_idx}]: data_collection "
                        f"'topic' must be a string, "
                        f"got {type(data['topic'])}."
                    )
                if not callable(data["fn"]):
                    raise ValueError(
                        f"reset_spec[{step_idx}][{elem_idx}]: data_collection "
                        f"'fn' must be callable, "
                        f"got {type(data['fn'])}."
                    )
            if node_name in validators:
                validators[node_name](cmd_obj)


def config_validation(  # noqa: PLR0912, PLR0915 - ordered validation
    config: dict | str,
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
    process_configs: dict[str, dict],
    launcher_fns: dict[str, Callable],
    reward_fns: dict[str, Callable],
) -> None:
    """Validate the inputs for FlowGames environment setup.

    Args:
        config: Configuration dictionary or path to config file for the
        environment node.
        agents_config: Configuration for the agents.
        network_config: TinyROS network configuration.
        process_configs: Dictionary mapping node names to process configuration
        dictionaries.
        launcher_fns: Mapping of node names to their launcher functions.
        reward_fns: Mapping of reward function names to their callables.

    Raises:
        ValueError: If any validation check fails.
    """
    if not isinstance(config, (dict, str)):
        raise ValueError("config must be a dict or a path to a config file.")

    config = (
        gg.load_configuration(config) if isinstance(config, str) else config
    )

    missing = [k for k in REQUIRED_CONFIG_KEYS if k not in config]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

    wrong_type = [
        k
        for k in REQUIRED_CONFIG_KEYS
        if not isinstance(config[k], REQUIRED_CONFIG_KEYS[k])
    ]
    if wrong_type:
        detail = [
            (k, type(config[k]), REQUIRED_CONFIG_KEYS[k]) for k in wrong_type
        ]
        raise TypeError(f"Config keys with wrong types: {detail}")

    # Validate optional config keys
    for k, v in OPTIONAL_CONFIG_KEYS.items():
        if k in config and not isinstance(config[k], v):
            raise TypeError(
                f"Config key '{k}' has wrong type: {type(config[k])}, "
                f"expected {v}."
            )

    for key in LIFECYCLE_TIMEOUT_KEYS:
        if key not in config:
            continue
        value = config[key]
        if (
            isinstance(value, bool)
            or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            raise ValueError(
                f"Config key '{key}' must be a positive finite number of "
                "seconds."
            )

    env_node_name = config["env_node_name"]

    if not isinstance(agents_config, AgentsConfig):
        raise ValueError("agents_config must be an instance of AgentsConfig.")

    if not isinstance(network_config, TinyNetworkConfig):
        raise ValueError(
            "network_config must be an instance of TinyNetworkConfig."
        )

    if not isinstance(process_configs, dict):
        raise ValueError("process_configs must be a dict.")

    if not isinstance(launcher_fns, dict):
        raise ValueError("launcher_fns must be a dict of str to callable.")
    if not all(
        isinstance(k, str) and callable(v) for k, v in launcher_fns.items()
    ):
        raise ValueError("launcher_fns must be a dict of str to callable.")

    if not isinstance(reward_fns, dict) or not reward_fns:
        raise ValueError(
            "reward_fns must be a non-empty dict of str to callable."
        )
    if not all(
        isinstance(k, str) and callable(v) for k, v in reward_fns.items()
    ):
        raise ValueError("reward_fns must be a dict of str to callable.")

    # The clock topic is produced by the environment itself, so it must not
    # collide with a bus topic and is a valid obs-spec entry below.
    env_subscribes = network_config.get_subscribers_for_node(env_node_name)
    env_publishes = network_config.get_publishers_for_node(env_node_name)
    clock_topic: str | None = None
    if config.get("clock") is not None:
        clock_topic = ClockConfig.from_config(config["clock"]).topic
        if clock_topic in env_subscribes or clock_topic in env_publishes:
            raise ValueError(
                f"Clock topic '{clock_topic}' collides with a bus topic of "
                f"the environment node."
            )

    # Checks that env is subscribing to (or itself publishing) all the topics
    # in all observation specs, to avoid deadlocks (i.e. an agent waiting for
    # obs that never arrive)
    for agent_id, agent_cfg in agents_config.agents.items():
        for topic in [*agent_cfg.obs_topics, *agent_cfg.reward_spec]:
            if (
                topic not in env_subscribes
                and topic not in env_publishes
                and topic != clock_topic
            ):
                raise ValueError(
                    f"Environment node neither subscribes to nor publishes "
                    f"topic '{topic}' required by agent '{agent_id}'."
                )

    # Checks that all process configs are real nodes or agents
    valid_node_names = set(network_config.nodes.keys()).union(
        agents_config.agents.keys()
    )
    for proc_name in process_configs.keys():
        if proc_name not in valid_node_names:
            raise ValueError(
                f"Process config for unknown node/agent '{proc_name}'."
            )

    # Checks that all reward functions used by agents are defined
    for agent_id, agent_cfg in agents_config.agents.items():
        reward_fn_name = agent_cfg.reward_fn
        if reward_fn_name not in reward_fns:
            raise ValueError(
                f"Reward function '{reward_fn_name}' used by agent "
                f"'{agent_id}' is not defined in reward_fns."
            )
    # Checks that each process config has the expected schema and references
    # valid launchers
    for process_name, process_cfg in process_configs.items():
        if not isinstance(process_cfg, dict):
            raise ValueError(
                f"Config for process '{process_name}' must be a dict."
            )
        component_type = process_cfg.get("type", None)
        launch_fn_name = process_cfg.get("launch_fn_name", None)
        cfg = process_cfg.get("config", None)

        if component_type is None:
            raise ValueError(
                f"Config for process '{process_name}' missing 'type'."
            )
        if launch_fn_name is None:
            raise ValueError(
                f"Config for process '{process_name}' missing 'launch_fn_name'."
            )
        if cfg is None:
            raise ValueError(
                f"Config for process '{process_name}' missing 'config'."
            )

        if not isinstance(component_type, str):
            raise ValueError(
                f"Config for process '{process_name}': 'type' must be a string."
            )
        if not isinstance(launch_fn_name, str):
            raise ValueError(
                f"Config for process '{process_name}': 'launch_fn_name' must "
                f"be a string."
            )
        if launch_fn_name not in launcher_fns:
            raise ValueError(
                f"Config for process '{process_name}': launch function "
                f"'{launch_fn_name}' not found."
            )
        if not isinstance(cfg, dict | str):
            raise ValueError(
                f"Config for process '{process_name}': 'config' must be a "
                f"dict or a path to a config file."
            )

    # Validate command_topics: must map non-agent process names to non-empty
    # string topics
    command_topics = config["command_topics"]
    for proc_name, topic in command_topics.items():
        if not isinstance(proc_name, str):
            raise ValueError(
                f"command_topics key must be a string, got {type(proc_name)}."
            )
        if proc_name in agents_config.agents:
            raise ValueError(
                f"command_topics cannot reference agent '{proc_name}' since "
                f"agents are not directly commanded by the environment."
            )
        if proc_name not in valid_node_names:
            raise ValueError(
                f"command_topics references unknown process '{proc_name}'."
            )
        if not isinstance(topic, str) or not topic:
            raise ValueError(
                f"command_topics['{proc_name}'] must be a non-empty string."
            )

    # Validate that all command topics are in the published topics of the
    # environment
    published_topics = set(
        network_config.get_publishers_for_node(env_node_name).keys()
    )
    for proc_name, topic in command_topics.items():
        if topic not in published_topics:
            raise ValueError(
                f"Command topic '{topic}' for node '{proc_name}' is not in the "
                f"published topics for environment '{env_node_name}'. "
                f"Published topics: {sorted(published_topics)}"
            )

    validate_reset_spec(
        config["reset_spec"],
        command_nodes=set(command_topics) | {env_node_name},
        agents=set(agents_config.agents),
        env_node_name=env_node_name,
        command_validators=config.get("reset_command_validators"),
    )

    # Validate filters_config if provided
    if "filters_config" in config:
        filters_config = config["filters_config"]
        if filters_config is not None:
            if isinstance(filters_config, str):
                filters_config = gg.load_configuration(filters_config)

            if not isinstance(filters_config, dict):
                raise TypeError(
                    f"filters_config must be a dict or a path to a config "
                    f"file, "
                    f"got {type(filters_config)}."
                )

            # Validate filters structure: maps topic names to lists of filter
            # configurations
            for topic, configs in filters_config.items():
                if not isinstance(topic, str):
                    raise TypeError(
                        f"filters_config keys (topic names) must be strings, "
                        f"got {type(topic)}."
                    )
                if not isinstance(configs, list):
                    raise TypeError(
                        f"filters_config['{topic}'] must be a list of filter "
                        f"configurations, "
                        f"got {type(configs)}."
                    )
                # Each config in the list should be a dict with 'type' and
                # 'parameters'
                for idx, config_item in enumerate(configs):
                    if not isinstance(config_item, dict):
                        raise TypeError(
                            f"filters_config['{topic}'][{idx}] must be a dict, "
                            f"got {type(config_item)}."
                        )

    # Warnings for potentially misconfigured setups

    # Warn if some nodes are missing process configs
    all_nodes = set(getattr(network_config, "nodes", {}).keys()) - {
        env_node_name
    }

    missing_nodes = all_nodes - set(process_configs.keys())
    if missing_nodes:
        logger.warning(
            f"Some nodes ({', '.join(sorted(missing_nodes))}) are referenced "
            f"by TinyROS connections but are not present in "
            "process_configs, so FlowGamesEnvironment.setup() will NOT start "
            "them. "
            "If they are started externally, you can ignore this.\n"
            f"Missing node process configs: {sorted(missing_nodes)}"
        )

    # Warn if some agents are missing process configs
    missing_agent_procs = set(agents_config.agents.keys()) - set(
        process_configs.keys()
    )
    if missing_agent_procs:
        logger.warning(
            f"Some agents ({', '.join(sorted(missing_agent_procs))}) exist in "
            f"agents_config but do not have entries in process_configs, "
            "so FlowGamesEnvironment.setup() will NOT spawn those agent "
            "processes.\n"
            f"Missing agent process configs: {sorted(missing_agent_procs)}"
        )


def prepare_video(  # noqa: PLR0912 - one branch per frame layout
    frame: Any,
    *,
    out_shape: tuple[int, ...],
    topic: str,
) -> np.ndarray:
    """Convert `frame` to match the video buffer's per-frame shape.

    Guarantees:
    - dtype uint8
    - shape exactly == out_shape (H,W) or (H,W,C)
    - channels match expected channels
    - spatial resize (bilinear) if needed

    Args:
        frame: The input video frame to be prepared.
        out_shape: The expected output shape for each video frame (H,W) or
        (H,W,C).
        topic: The topic for which the video frame is being prepared.

    Returns:
        The prepared video frame as a numpy array with dtype uint8 and shape
        exactly == out_shape.
    """
    frame_np = np.asarray(frame)

    # --- sanitize values ---
    if frame_np.dtype != np.uint8:
        if np.issubdtype(frame_np.dtype, np.floating):
            frame_np = np.nan_to_num(
                frame_np, nan=0.0, posinf=255.0, neginf=0.0
            )

            # If the input is float and already in [0,1], scale to [0,255].
            if (
                frame_np.size
                and frame_np.min() >= 0.0
                and frame_np.max() <= 1.0
            ):
                frame_np = frame_np * 255.0

            frame_np = np.clip(frame_np, 0.0, 255.0).astype(np.uint8)
        else:
            frame_np = np.clip(frame_np, 0, 255).astype(np.uint8)

    # --- validate and reshape channels ---
    if frame_np.ndim not in (2, 3):
        raise ValueError(
            f"Video frame for topic '{topic}' must be 2D or 3D after "
            f"transform, got {frame_np.shape}."
        )

    if len(out_shape) not in (2, 3):
        raise ValueError(
            f"Video buffer for topic '{topic}' must have per-frame shape "
            f"(H,W) or (H,W,C), got {out_shape}."
        )

    out_h, out_w = out_shape[:2]
    out_c = out_shape[2] if len(out_shape) == 3 else None

    # Bring input to match expected channel convention. A 2D frame carries
    # one channel implicitly; counting it off shape[2] indexes past the end
    # when the buffer is 2D too, so neither side is unwrapped blindly.
    if frame_np.ndim == 2:
        in_c = 1
        if out_c is not None:
            frame_np = frame_np[..., np.newaxis]  # (H,W) -> (H,W,1)
    else:
        in_c = frame_np.shape[2]
    if out_c is None:
        # buffer expects (H,W); only allow single-channel input
        if in_c != 1:
            raise ValueError(
                f"Video frame for topic '{topic}' has {in_c} channels but "
                f"buffer expects 2D (H,W)."
            )
        if frame_np.ndim == 3:
            frame_np = frame_np[..., 0]  # (H,W,1) -> (H,W)
    # Kept nested: the outer branch decides the buffer's dimensionality
    # and the inner one the channel count, which are separate questions.
    else:  # noqa: PLR5501
        if in_c == out_c:
            pass  # already correct
        elif in_c == 1:
            # expand grayscale to match expected channels
            frame_np = np.repeat(
                frame_np, out_c, axis=2
            )  # (H,W,1) -> (H,W,out_c)
        else:
            raise ValueError(
                f"Video frame for topic '{topic}' has {in_c} channels but "
                f"expected {out_c}."
            )

    # Resize spatial dims if needed
    in_h, in_w = frame_np.shape[:2]
    if (in_h != out_h) or (in_w != out_w):
        frame_np = cv2.resize(
            frame_np, (out_w, out_h), interpolation=cv2.INTER_LINEAR
        )

    # cv2 may drop channel dim for single-channel; restore if buffer expects
    # channels
    if out_c is not None and frame_np.ndim == 2:
        frame_np = frame_np[..., np.newaxis]

    if tuple(frame_np.shape) != tuple(out_shape):
        raise ValueError(
            f"Prepared frame for topic '{topic}' has shape {frame_np.shape}, "
            f"expected {out_shape}."
        )

    return frame_np


def compile_environment_filters(
    filters_config: dict[str, list[dict[str, Any]]] | None,
) -> dict[str, Callable[[Any], Any]]:
    """Compile environment filter configurations into callable filters.

    Args:
        filters_config: Configuration dictionary mapping topic names to lists
        of filter configurations.
                       Each filter configuration is a dict with 'type' and
                       'parameters' keys.
                       If None, returns an empty dictionary.

    Returns:
        A dictionary mapping topic names to compiled filter callables.
    """
    if filters_config is None:
        return {}

    compiled_filters: dict[str, Callable[[Any], Any]] = {}

    for topic, configs in filters_config.items():
        if not configs:
            # Empty list, skip this topic
            continue

        try:
            filter_configs = [
                gg.filters.FilterConfig.from_config(c) for c in configs
            ]
            compiled_filter = gg.filters.create_concat_filter(
                filter_configs, available_filters=FLOWGAMES_FILTERS
            )
            compiled_filters[topic] = compiled_filter.step
        except Exception as e:
            raise ValueError(
                f"Failed to compile filters for topic '{topic}': {e}"
            ) from e

    return compiled_filters
