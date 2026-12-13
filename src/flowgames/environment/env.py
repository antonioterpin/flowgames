"""FlowGames environment entry point.

Handles all the HW/SIM environment interactions, and provides
a unified interface to the FlowGames.
"""

import _thread
import concurrent.futures
import functools
import gc
import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple

import goggles as gg
import numpy as np
import portal
from tinyros import (
    TinyNetworkConfig,
    TinyNodeDescription,
    TinySubscription,
)

from flowgames import pids
from flowgames.agents.types import (
    AgentConfig,
    AgentsConfig,
    observation_age_key,
)
from flowgames.environment.clock import ClockConfig, run_clock
from flowgames.environment.finite_state_machine import (
    FlowGamesFSM,
    FSMOutcomeType,
    ObsFreshness,
)
from flowgames.environment.network import resolve_network_ports
from flowgames.environment.pacing import IntervalGate
from flowgames.environment.phase_clock import (
    phase_clock_observation,
)
from flowgames.environment.state import (
    ComponentStatus,
    FlowGamesEnvironmentState,
)
from flowgames.environment.types import (
    INJECTED_KEYS_KEY,
    FlowGamesAction,
    FlowGamesCmd,
    FlowGamesFeedback,
    FlowGamesInfo,
)
from flowgames.environment.utils import (
    compile_environment_filters,
    config_validation,
    convert_reset_spec_dicts_to_cmd,
    prepare_video,
    reset_step_agents,
    validate_reset_command,
    validate_reset_spec,
)
from flowgames.logging import LoggingState, attach_console
from flowgames.settings import RUN_ON_HARDWARE, WANDB_PROJECT
from flowgames.transport import FlowGamesNode, wait_for_delivery
from flowgames.types import PHASE_CLOCK_OBS_KEY, ObservationValue
from flowgames.utils import (
    POLLING_TIME_S,
    read_process_memory,
)
from flowgames.validation import is_number

_MAX_LOG_VECTOR_SIZE = 64


class Loggers(NamedTuple):
    """Loggers for an environment or agent."""

    summary: gg.GogglesLogger
    episode: gg.GogglesLogger


@dataclass
class _DataCollectionProgress:
    """Mutable callback result shared with the reset wait loop."""

    metrics: dict[str, Any] = field(default_factory=dict)
    error: RuntimeError | None = None
    active: bool = True


class _ResetCancelledError(Exception):
    """Shutdown interrupted reset before teardown can proceed."""


# general dictionary to store loggers for each environment and agent by their
# IDs.
# It's ok to have a general mutable variable here because multiple environments
# are meant to run in separate processes,
# so there is no shared memory concurrency to worry about.
loggers: dict[str, Loggers] = {}


def _collect_garbage(phase: str) -> dict[str, float]:
    """Run a full collection and report what it did.

    Args:
        phase: Boundary name used as the metric key infix.

    Returns:
        Collected count, duration, and post-collection tracked-object count.
        A tracked count that grows across episodes means objects are retained.
    """
    start = time.perf_counter()
    collected = gc.collect()
    return {
        f"gc_{phase}_collect_s": time.perf_counter() - start,
        f"gc_{phase}_collected_objects": collected,
        f"gc_{phase}_tracked_objects": len(gc.get_objects()),
    }


# Time interval (in seconds) between logging messages while waiting for
# components/data in the environment.
# This controls how frequently status updates are printed during long-running
# wait loops.
LOGGING_INTERVAL_WHILE_WAITING_S = 5.0

# Maximum time (in seconds) to wait for configured agents to observe done flags
# (episode_done during transitions, run_done during shutdown).
DONE_FLAG_DELIVERY_TIMEOUT_S = 2.0

# Hardware startup and reset operations can legitimately take several seconds,
# so defaults are deliberately generous. They are still finite so an unplugged
# device or lost acknowledgement cannot wedge automation indefinitely.
DEFAULT_COMPONENT_STARTUP_TIMEOUT_S = 180.0
DEFAULT_COMPONENT_READY_TIMEOUT_S = 120.0
DEFAULT_DATA_COLLECTION_TIMEOUT_S = 120.0


class FlowGamesEnvironment(FlowGamesNode):
    """TinyROS node for the FlowGames environment.

    See ENVIRONMENT.md for a description of the environment's design and
    functionality.
    """

    def __init__(  # noqa: PLR0915 - wires every configured component
        self,
        config: dict | str,
        agents_config: AgentsConfig,
        network_config: TinyNetworkConfig,
        process_configs: dict[str, dict],
        launcher_fns: dict[str, Callable],
        reward_fns: dict[str, Callable],
    ) -> None:
        """Initializes the FlowGamesEnvironment node.

        Args:
            config: Configuration dictionary or path to config file for the
            environment node.
            agents_config: Configuration for the agents.
            network_config: The network configuration.
            process_configs: Dictionary mapping node names to process
            configuration
                dictionaries or paths to configuration files. Each value
                contains:
                - type: The type of the component (e.g., "torque sensor",
                "agent").
                - launch_fn_name: The name of the launch function to use.
                - config: The configuration dictionary or path to config file
                for that process.
            launcher_fns: Dictionary of launcher functions for processes.
            reward_fns: Dictionary with all the possible reward functions.
                It maps reward function names to the callable functions.
        """
        self._init_time = time.perf_counter()
        self._t0_general = self._init_time
        self._t0_episode: float | None = None

        # Convert config paths to dictionaries
        if not isinstance(config, (dict, str)):
            raise ValueError(
                "config must be a dict or a path to a config file."
            )
        if not isinstance(process_configs, dict):
            raise ValueError("process_configs must be a dict.")

        config = (
            gg.load_configuration(config) if isinstance(config, str) else config
        )
        process_configs = process_configs.copy()  # do not mutate input

        for process_name, process_cfg in process_configs.items():
            process_cfg = dict(process_cfg)  # noqa: PLW2901  (shallow copy)

            cfg = process_cfg["config"]
            if isinstance(cfg, str):
                process_cfg["config"] = gg.load_configuration(cfg)

            process_configs[process_name] = process_cfg

        config, process_configs, launcher_fns, network_config = (
            self._configure_simulation_if_needed(
                config=config,
                process_configs=process_configs,
                launcher_fns=launcher_fns,
                network_config=network_config,
            )
        )

        # Validate inputs after automatic simulation wiring is applied. This
        # lets simulation configs omit the sim channel from the base network.
        config_validation(
            config,
            agents_config,
            network_config,
            process_configs,
            launcher_fns,
            reward_fns,
        )

        network_config, agents_config = resolve_network_ports(
            network_config, agents_config, env_name=config["env_node_name"]
        )

        # Initialize instance variables from config
        self.name: str = config["env_node_name"]
        self.agents_config: AgentsConfig = agents_config
        self.network_config: TinyNetworkConfig = network_config
        self.process_configs: dict[str, dict] = process_configs
        self.process_launcher_fns: dict[str, Callable] = launcher_fns
        self.reward_fns: dict[str, Callable] = reward_fns
        self.command_topics: dict[str, str] = config["command_topics"]
        self.reset_spec: list = convert_reset_spec_dicts_to_cmd(
            config["reset_spec"]
        )
        self.agent_reset_timeout_s = float(
            config.get("agent_reset_timeout_s", 120.0)
        )
        self.reset_command_validators = config.get(
            "reset_command_validators", {}
        )
        self.info_topic: str = config["info_topic"]
        self.first_episode_number: int = config["first_episode_number"]
        self.current_episode_number: int = config["first_episode_number"]
        self.experiment: str = config["experiment"]
        self.training_run_name: str = config["training_run_name"]
        self.use_wandb: bool = config.get("use_wandb", True)
        self.wandb_extras: dict[str, Any] = dict(
            config.get("wandb_extras") or {}
        )
        self.max_steps_per_episode: int | None = config.get(
            "max_steps_per_episode", None
        )
        self.max_episodes: int | None = config.get("max_episodes", None)
        # Garbage collection pauses every thread for a full heap scan, which
        # stalls topic callbacks mid-episode; collect during resets instead.
        self.gc_off_during_episodes: bool = config.get(
            "gc_off_during_episodes", True
        )
        # Optional environment-produced clock topic pacing the agents'
        # observation-action loop (see flowgames.environment.clock).
        self.clock_config: ClockConfig | None = (
            ClockConfig.from_config(config["clock"])
            if config.get("clock") is not None
            else None
        )
        self.component_startup_timeout_s = float(
            config.get(
                "component_startup_timeout_s",
                DEFAULT_COMPONENT_STARTUP_TIMEOUT_S,
            )
        )
        self.component_ready_timeout_s = float(
            config.get(
                "component_ready_timeout_s",
                DEFAULT_COMPONENT_READY_TIMEOUT_S,
            )
        )
        self.data_collection_timeout_s = float(
            config.get(
                "data_collection_timeout_s",
                DEFAULT_DATA_COLLECTION_TIMEOUT_S,
            )
        )
        self._lifecycle_error: str | None = None
        self._log_final_score = False

        # Load and compile environment filters
        filters_config = config.get("filters_config", None)
        if filters_config is not None and isinstance(filters_config, str):
            filters_config = gg.load_configuration(filters_config)
        self.topic_filters: dict[str, Callable[[Any], Any]] = (
            compile_environment_filters(filters_config)
        )

        # Initialize loggers
        self._init_loggers()
        logger = loggers[self.name].summary

        # Initialize video logging buffers and counts
        self._init_video_logging()

        # Setup finite state machine
        self.fsm = FlowGamesFSM(agents_config)

        # Create callback functions for subscriptions
        env_subs = self.network_config.get_subscribers_for_node(self.name)
        # Exclude info_topic from subscriptions that need callbacks
        subscribed_topics = {
            t: cb for t, cb in env_subs.items() if t != self.info_topic
        }
        self._last_on_topic_time: dict[str, float | None] = {
            topic: None for topic in subscribed_topics.keys()
        }
        if self.clock_config is not None:
            # The clock topic goes through on_topic like a bus topic, so it
            # needs the same timing bookkeeping.
            self._last_on_topic_time[self.clock_config.topic] = None
        self._last_on_topic_time_locks: dict[str, _thread.LockType] = {
            topic: threading.Lock() for topic in self._last_on_topic_time.keys()
        }
        for topic, cb_name in subscribed_topics.items():
            if hasattr(self, cb_name):
                # Guard against accidental overwrite
                # All callbacks should be unique
                raise RuntimeError(f"Callback {cb_name} already exists")
            cb_fn = functools.partial(self.on_topic, topic)
            setattr(self, cb_name, cb_fn)
            logger.info(f"Created callback '{cb_name}' for topic '{topic}'.")

        # Node initialization
        super().__init__(
            name=self.name,
            network_config=network_config,
            reliable_topics=set(self.command_topics.values()),
        )

        logger.info(
            f"FlowGamesEnvironment node '{self.name}' initialized on port "
            f"{self.port}."
        )

        # Create agent server
        self.agents_port = agents_config.env_agent_rpc_port
        self.agent_server = portal.Server(
            name=agents_config.env_agent_server_name + f"_{self.agents_port}",
            port=self.agents_port,
            logging=False,
        )
        self.agent_server.bind(
            "perform_action",
            self.perform_action,
            workers=max(1, len(agents_config.agents)),
        )
        self.agent_server.bind(
            "get_obs",
            self.get_obs,
            workers=max(1, len(agents_config.agents)),
        )
        self.agent_server.bind("finish_run", self.finish_run)
        self.agent_server.bind("prepare_episode", self.prepare_episode)

        # Initialize environment state
        self.state = FlowGamesEnvironmentState.initialize(agents_config)
        self.state_lock: _thread.LockType = (
            threading.Lock()
        )  # Protects self.state during concurrent access

        # Set allowed action topics
        # For allowed action topics, we consider all topics that this
        # environment node publishes to
        # (e.g. actuators) EXCEPT command topics, which are for communicating
        # with components.
        # Only agent action topics should be included in allowed_action_topics.
        published_topics = self.network_config.get_publishers_for_node(
            self.name
        ).keys()
        self.allowed_action_topics = set(published_topics) - set(
            self.command_topics.values()
        )

        # shutdown coordination (prevents close() deadlocks)
        self._closing = (
            threading.Event()
        )  # do NOT accept new RPC work while shutting down
        self._rpc_calls_active = (
            0  # active RPCs, measurement callbacks, and reset work
        )
        self._rpc_calls_lock: _thread.LockType = (
            threading.Lock()
        )  # protects _rpc_calls_active
        self._rpc_calls_drained = threading.Condition(
            self._rpc_calls_lock
        )  # signaled when _rpc_calls_active reaches 0

        # episode transition coordination (prevents RPC calls during component
        # reset)
        self._episode_transition = (
            threading.Event()
        )  # set during episode transitions

        # Keep a synchronous action batch atomic while paced RPCs wait
        # independently outside this lock.
        self._action_batch_lock = threading.Lock()
        self._obs_gates = {
            agent: IntervalGate(
                cfg.min_obs_interval_s,
                self._rpc_calls_drained,
                self._rpc_pacing_cancelled,
            )
            for agent, cfg in agents_config.agents.items()
        }
        self._action_gates = {
            agent: IntervalGate(
                cfg.min_action_interval_s,
                self._rpc_calls_drained,
                self._rpc_pacing_cancelled,
            )
            for agent, cfg in agents_config.agents.items()
        }

        # Startup has no prior episode whose done flag agents must observe.
        # This only selects get_obs semantics while the transition is active.
        self._startup_transition = False

        # shutdown request / completion signaling
        self._shutdown_requested = threading.Event()
        self._shutdown_completed = threading.Event()
        # Serializes GC suspension with the shutdown restore; once shutdown
        # has restored GC, later episode transitions must not disable it.
        self._gc_lock = threading.Lock()
        self._gc_shutdown = False

        # done-flag delivery tracking (ensures configured agents have observed
        # episode_done/run_done at least once during transitions/shutdown)
        self._episode_done_seen_agents: set[str] = set()
        self._shutdown_done_seen_agents: set[str] = set()
        self._done_flags_condition = threading.Condition()

        # Episode readiness coordination prevents new_episode() from starting
        # until all agents poll after observing the episode_done flag.
        self._reset_steps: dict[str, list] = {}
        self._episode_ready_agents: set[str] = set()
        self._episode_ready_condition = threading.Condition()

        # new episode worker (prevents deadlock when calling new_episode from
        # RPC handler)
        self._new_episode_requested = threading.Event()
        self._new_episode_thread = threading.Thread(
            target=self._new_episode_worker,
            name="flowgames-new-episode-worker",
            daemon=True,
        )
        self._new_episode_thread.start()

        # background shutdown worker
        self._shutdown_thread = threading.Thread(
            target=self._shutdown_worker,
            name="flowgames-shutdown-worker",
            daemon=True,
        )
        self._shutdown_thread.start()

        # environment clock: ticks the configured topic while an episode is
        # running, and ends the episode after max_steps_per_episode ticks.
        self._clock_thread: threading.Thread | None = None
        if self.clock_config is not None:
            self._clock_thread = threading.Thread(
                target=run_clock,
                kwargs={
                    "config": self.clock_config,
                    "publish": functools.partial(
                        self.on_topic, self.clock_config.topic
                    ),
                    "episode_active": self._episode_running,
                    "stop": self._shutdown_requested,
                    "request_new_episode": self._on_clock_budget_exhausted,
                    "max_ticks": self.max_steps_per_episode,
                },
                name="flowgames-clock",
                daemon=True,
            )
            self._clock_thread.start()

        self.agent_server.start(block=False)
        logger.info(f"Agent server started on port {self.agents_port}.")

        log_dict = {"env_init_s": time.perf_counter() - self._init_time}
        self._log(
            logger_id=self.name,
            level="summary",
            prefix="timing",
            values=log_dict,
        )

        logger.info("FlowGames environment initialization complete.")

    @staticmethod
    def _configure_simulation_if_needed(
        *,
        config: dict[str, Any],
        process_configs: dict[str, dict],
        launcher_fns: dict[str, Callable],
        network_config: TinyNetworkConfig,
    ) -> tuple[
        dict[str, Any], dict[str, dict], dict[str, Callable], TinyNetworkConfig
    ]:
        """Inject the simulated water channel before full env validation."""
        simulation_config = config.get("simulation", None)
        if simulation_config is None or RUN_ON_HARDWARE:
            return config, process_configs, launcher_fns, network_config
        if not isinstance(simulation_config, dict):
            raise ValueError("simulation config must be a dict.")

        sim_channel_config = simulation_config.get("sim_channel_config")
        update_state_fn = simulation_config.get("update_state_fn")

        if sim_channel_config is None:
            raise ValueError(
                "simulation config must contain 'sim_channel_config' key"
            )
        if update_state_fn is None:
            raise ValueError(
                "simulation config must contain 'update_state_fn' key"
            )

        if isinstance(sim_channel_config, str):
            sim_channel_config = gg.load_configuration(sim_channel_config)
        if not isinstance(sim_channel_config, dict):
            raise ValueError(
                "simulation sim_channel_config must be a dict or path."
            )

        config = dict(config)
        process_configs = process_configs.copy()

        sim_channel_config = dict(sim_channel_config)
        env_info_topic = config["info_topic"]
        sim_info_topic = sim_channel_config.get("info_topic")
        if sim_info_topic != env_info_topic:
            raise ValueError(
                "simulation sim_channel_config['info_topic'] must match the "
                f"environment info_topic '{env_info_topic}', got "
                f"'{sim_info_topic}'."
            )

        channel_name = sim_channel_config.get("name", "sim_water_channel")
        cmd_topic = sim_channel_config.get("cmd_topic")
        if not isinstance(channel_name, str) or not channel_name:
            raise ValueError(
                "simulation channel name must be a non-empty string."
            )
        if not isinstance(cmd_topic, str) or not cmd_topic:
            raise ValueError(
                "simulation sim_channel_config['cmd_topic'] is required."
            )

        command_topics = dict(config["command_topics"])
        command_topics[channel_name] = cmd_topic
        config["command_topics"] = command_topics

        if channel_name not in process_configs:
            process_configs[channel_name] = {
                "type": "channel",
                "launch_fn_name": "launch_sim_water_channel",
                "config": sim_channel_config,
            }

        if "launch_sim_water_channel" not in launcher_fns:
            # sim-only: keep the sim subsystem an optional import
            from flowgames.sim_water_channel.channel_launcher import (  # noqa: PLC0415
                launch_sim_water_channel,
            )

            launcher_fns = launcher_fns.copy()
            launcher_fns["launch_sim_water_channel"] = functools.partial(
                launch_sim_water_channel,
                update_state_fn=update_state_fn,
            )

        network_config = FlowGamesEnvironment._update_network_for_sim(
            config, process_configs, channel_name, network_config
        )
        return config, process_configs, launcher_fns, network_config

    @staticmethod
    def _update_network_for_sim(
        config: dict[str, Any],
        process_configs: dict[str, dict],
        channel_name: str,
        network_config: TinyNetworkConfig,
    ) -> TinyNetworkConfig:
        """Build water channel network connections from component declarations.

        Handles both component-declared sim_connections and automatic
        cmd_topic/info_topic connections from the water channel config.

        Each process can declare sim_connections in its config:
        - "to_sim": topic flows from component → water channel
        - "from_sim": topic flows from water channel → component

        Each sim_connection requires:
        - "name": Topic name
        - "direction": "to_sim" or "from_sim"
        - "cb_name": Callback method name

        Args:
            config: Environment config dict with env_node_name and
                command_topics.
            process_configs: All process configurations.
            channel_name: Name of the water channel node.
            network_config: TinyNetworkConfig to extend.

        Returns:
            A new TinyNetworkConfig with water channel node and
            connections added.
        """
        # Create a copy of nodes and connections dicts to avoid mutating input
        nodes = dict(network_config.nodes)
        connections = {
            k: dict(v) for k, v in network_config.connections.items()
        }

        # Add water channel node to network if not present
        if channel_name not in nodes:
            port = int(os.getenv(f"FLOWGAMES_{channel_name.upper()}_PORT", "0"))
            nodes[channel_name] = TinyNodeDescription(
                port=port, host="localhost"
            )

        env_name = config["env_node_name"]
        sim_channel_config = process_configs.get(channel_name, {}).get(
            "config", {}
        )
        cmd_topic = sim_channel_config.get("cmd_topic")
        info_topic = sim_channel_config.get("info_topic")

        # Add cmd_topic connection: environment → water channel with on_cmd
        if cmd_topic is not None:
            if env_name not in connections:
                connections[env_name] = {}
            connections[env_name][cmd_topic] = (
                TinySubscription(actor=channel_name, cb_name="on_cmd"),
            )

        # Add info_topic connection: water channel → environment
        # (for status publishing: ready, terminated, fatal)
        if info_topic is not None:
            if channel_name not in connections:
                connections[channel_name] = {}
            connections[channel_name][info_topic] = (
                TinySubscription(actor=env_name, cb_name="on_info"),
            )

        # Traverse all process configs looking for sim_connections
        for proc_name, proc_cfg in process_configs.items():
            if proc_name == channel_name:
                # Skip the water channel itself
                continue

            sim_conns = proc_cfg.get("config", {}).get("sim_connections", [])
            for conn in sim_conns:
                topic_name = conn["name"]
                direction = conn["direction"]
                cb_name = conn["cb_name"]

                if direction == "to_sim":
                    # Component publishes → water channel subscribes
                    # Connection: component → channel
                    if proc_name not in connections:
                        connections[proc_name] = {}
                    connections[proc_name][topic_name] = (
                        TinySubscription(actor=channel_name, cb_name=cb_name),
                    )

                elif direction == "from_sim":
                    # Water channel publishes → component subscribes
                    # Connection: channel → component
                    if channel_name not in connections:
                        connections[channel_name] = {}
                    connections[channel_name][topic_name] = (
                        TinySubscription(actor=proc_name, cb_name=cb_name),
                    )

        # Return a new TinyNetworkConfig with updated nodes and connections
        return TinyNetworkConfig(nodes=nodes, connections=connections)

    def setup(self) -> None:  # noqa: PLR0915 - ordered startup
        """Sets up the environment with the given state."""
        logger = loggers[self.name].summary

        self._log_lifecycle_banner(
            f"EPISODE {self.current_episode_number} PREP",
            border_char="-",
        )
        logger.info("Setting up the FlowGames environment.")
        start_time_setup = time.perf_counter()

        # Prevent RPC calls during setup and wait for active RPC calls to
        # drain.
        # During setup, agents may not be started yet, so skip done-flag
        # delivery
        # verification here to avoid first-episode timeout.
        self._prepare_episode_transition(
            wait_for_done_delivery=False, startup_transition=True
        )

        # Start component processes
        logger.info("Starting component processes.")
        start_time_components = time.perf_counter()
        for process_name, process_cfg in self.process_configs.items():
            if process_cfg["type"] == "agent":
                # Agent processes are started after receiving the "ready" info
                # from all components.
                continue
            process = self._create_process(process_name)
            with self.state_lock:
                # Only track status for processes with command topics
                # (orchestrated components)
                track_status = process_name in self.command_topics
                self.state = self.state.add_process(
                    process_name,
                    process,
                    process_type=process_cfg["type"],
                    track_status=track_status,
                )
                # Only set starting status if tracking (i.e., has command
                # topic)
                if track_status:
                    self.state = self.state.set_component_status(
                        process_name, ComponentStatus(state="starting")
                    )
            process.start()
            # Post-crash recovery trace: the record is removed only once
            # this env confirms the process dead (close()/kill_process);
            # whatever survives an abrupt env death stays findable via
            # `python -m flowgames.pids`.
            pids.register(f"{self.name}:{process_name}", pid=process.pid)

            logger.info(
                f"Started process '{process_name}' "
                f"(type='{process_cfg['type']}', pid={process.pid})."
            )
        components_startup_time = time.perf_counter() - start_time_components
        logger.info("Component processes startup initiated.")

        # Wait for all processes to report ready via info messages before
        # proceeding with setup
        # If one or more crash, raise a RuntimeError with the crash details if
        # available.
        logger.info("Waiting for all components to report ready.")
        components_ready_time = self._wait_for_initial_components()
        logger.info("All components reported ready.")

        # Now that all components are ready, start agent processes.
        logger.info("All components are ready. Starting agent processes.")
        start_time_agents = time.perf_counter()
        for process_name, process_cfg in self.process_configs.items():
            if process_cfg["type"] != "agent":
                # Non-agent processes are already started.
                continue
            process = self._create_process(process_name)
            with self.state_lock:
                self.state = self.state.add_process(
                    process_name, process, process_type="agent"
                )
            process.start()
            pids.register(f"{self.name}:{process_name}", pid=process.pid)

            logger.info(
                f"Started process '{process_name}' "
                f"(type='{process_cfg['type']}', pid={process.pid})."
            )
        agents_startup_time = time.perf_counter() - start_time_agents

        with self._episode_startup() as active:
            if not active:
                return
            # Reset all components to ensure they are in the right initial state
            self.reset()
            if self._shutdown_requested.is_set() or self._closing.is_set():
                return

            # Polls made during reset count because readiness means reaching the
            # observation boundary, not receiving post-reset episode data. Wait
            # before creating the episode clock so agent initialization time is
            # not included in episode 0.
            self._wait_for_episode_readiness()
            if self._shutdown_requested.is_set() or self._closing.is_set():
                return

            logger.info("Sending start_episode to all components.")
            self._suspend_episode_gc()
            # Single-episode runs never reach a reset boundary, so sample the
            # components here, once they are up and after the collection.
            self._log_process_memory()
            episode_start_time = time.perf_counter()
            self._t0_episode = episode_start_time
            start_episode_cmd = FlowGamesCmd(
                command="start_episode",
                data={"episode_start_time": episode_start_time},
            )
            start_episode_transition_start = time.perf_counter()
            self._dispatch_component_command(
                cmd=start_episode_cmd, wait_for_ready=True
            )
            self._log(
                logger_id=self.name,
                level="summary",
                prefix="timing",
                values={
                    "start_ep_cmd_s": time.perf_counter()
                    - start_episode_transition_start
                },
            )

            # Environment setup complete
            log_dict = {
                "env_setup_s": time.perf_counter() - start_time_setup,
                "components_startup_s": components_startup_time,
                "components_ready_s": components_ready_time,
                "agents_startup_s": agents_startup_time,
            }
            self._log(
                logger_id=self.name,
                level="summary",
                prefix="timing",
                values=log_dict,
            )
            logger.info("FlowGames environment setup complete.")
            self._log_lifecycle_banner(
                f"EPISODE {self.current_episode_number} START"
            )

            # Resume RPC calls after setup completes
            # Start episodic custom_step right before enabling RPC calls.
            self._resume_episode_transition()

    @contextmanager
    def _episode_startup(self) -> Iterator[bool]:
        """Keep teardown waiting until reset, publication and resume finish."""
        with self._rpc_calls_drained:
            active = not (
                self._shutdown_requested.is_set() or self._closing.is_set()
            )
            if active:
                self._rpc_calls_active += 1
        try:
            yield active
        except _ResetCancelledError:
            loggers[self.name].summary.info(
                "Episode startup cancelled by shutdown."
            )
        finally:
            if active:
                with self._rpc_calls_drained:
                    self._rpc_calls_active -= 1
                    self._rpc_calls_drained.notify_all()

    def _raise_if_reset_cancelled(self) -> None:
        """Stop reset work as soon as shutdown has been requested."""
        if self._shutdown_requested.is_set() or self._closing.is_set():
            raise _ResetCancelledError

    def reset(self) -> None:
        """Run fixed steps and wait at each agent insertion point."""
        with self._rpc_calls_drained:
            if self._shutdown_requested.is_set() or self._closing.is_set():
                return
            # Teardown drains reset work alongside active RPC calls.
            self._rpc_calls_active += 1
        try:
            validate_reset_spec(
                self.reset_spec,
                command_nodes=set(self.command_topics) | {self.name},
                agents=set(self.agents_config.agents),
                env_node_name=self.name,
                command_validators=self.reset_command_validators,
            )
            started = time.perf_counter()
            step_idx = 0
            for entry in self.reset_spec:
                self._raise_if_reset_cancelled()
                steps = (
                    self._wait_for_reset_steps(entry["from_agent"])
                    if isinstance(entry, dict)
                    else [entry]
                )
                for step in steps:
                    self._execute_reset_step(step, step_idx)
                    step_idx += 1
            self._log(
                logger_id=self.name,
                level="summary",
                prefix="timing",
                values={"env_reset_s": time.perf_counter() - started},
            )
        except _ResetCancelledError:
            loggers[self.name].summary.info("Reset cancelled by shutdown.")
        finally:
            with self._rpc_calls_drained:
                self._rpc_calls_active -= 1
                self._rpc_calls_drained.notify_all()

    def _execute_reset_step(self, step: list, step_idx: int) -> None:
        """Dispatch a reset step and wait for its components to become ready."""
        dispatched: set[str] = set()
        for node_name, cmd in step:
            self._raise_if_reset_cancelled()
            if node_name in dispatched:
                self._wait_for_component_ready(
                    node_name, cancel_on_shutdown=True
                )
            if node_name == self.name:
                self._execute_local_command(cmd, step_idx)
            else:
                # Serialize publication with shutdown requests and close().
                with self._rpc_calls_drained:
                    self._raise_if_reset_cancelled()
                    with self.state_lock:
                        status = self.state.component_status[node_name]
                        if status.state in ("fatal", "terminated"):
                            raise RuntimeError(
                                f"Component '{node_name}' is in state "
                                f"'{status.state}' and cannot be reset."
                            )
                        self.state = self.state.set_component_status(
                            node_name, ComponentStatus(state="processing")
                        )
                    self.publish(self.command_topics[node_name], cmd.to_dict())
                    dispatched.add(node_name)
        for node_name in dispatched:
            self._wait_for_component_ready(node_name, cancel_on_shutdown=True)
        self._raise_if_reset_cancelled()

    def _wait_for_reset_steps(self, agent_id: str) -> list:
        """Wait only for the agent whose insertion point has been reached."""
        started = time.perf_counter()
        deadline = started + self.agent_reset_timeout_s
        with self._episode_ready_condition:
            while agent_id not in self._reset_steps:
                self._raise_if_reset_cancelled()
                process = self.state.processes.get(agent_id)
                if process is None or not process.running:
                    raise RuntimeError(
                        f"Reset requires running agent '{agent_id}'."
                    )
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                self._episode_ready_condition.wait(timeout=min(0.1, remaining))
            else:
                self._raise_if_reset_cancelled()
                return self._reset_steps[agent_id]
        message = (
            f"Timed out waiting for reset steps from agent '{agent_id}' "
            f"after {self.agent_reset_timeout_s:.2f}s."
        )
        self._lifecycle_error = message
        self._log_wait_timeout(
            message=message,
            metric_name="agent_reset_timeout_s",
            elapsed_s=time.perf_counter() - started,
        )
        raise RuntimeError(message)

    def _component_wait_context(
        self, node_name: str, status: ComponentStatus
    ) -> str:
        """Describe status and process liveness for a terminal wait log."""
        process = self.state.processes.get(node_name)
        running = bool(process is not None and process.running)
        pid = getattr(process, "pid", None)
        return (
            f"{node_name}(state='{status.state}', running={running}, "
            f"pid={pid}, last_error={status.error_message!r})"
        )

    def _mark_components_fatal(
        self, node_names: list[str], error_message: str
    ) -> None:
        """Persist a terminal orchestration failure in component state."""
        with self.state_lock:
            for node_name in node_names:
                if node_name not in self.state.component_status:
                    continue
                self.state = self.state.set_component_status(
                    node_name,
                    ComponentStatus(state="fatal", error_message=error_message),
                )
        self._lifecycle_error = error_message

    def _log_wait_timeout(
        self, *, message: str, metric_name: str, elapsed_s: float
    ) -> None:
        """Send both human and machine-readable timeout diagnostics."""
        loggers[self.name].summary.error(message)
        self._log(
            logger_id=self.name,
            level="summary",
            prefix="timing",
            values={metric_name: elapsed_s},
        )
        # The shutdown worker is already designed to run concurrently with
        # lifecycle callbacks (component-reported fatal states use this same
        # path). Request cleanup after the terminal event and metric have been
        # queued so direct environment users get the same cleanup guarantee as
        # the shared experiment runner's finally block.
        if hasattr(self, "_shutdown_requested"):
            self.request_shutdown(wait=False)

    def _topic_producer_context(self, topic: str) -> str:
        """Describe configured producers and their current process states."""
        network_config = getattr(self, "network_config", None)
        connections = getattr(network_config, "connections", {})
        producers: list[str] = []
        for node_name, topics in connections.items():
            if topic not in topics:
                continue
            if not any(
                subscription.actor == self.name
                for subscription in topics[topic]
            ):
                continue
            process = self.state.processes.get(node_name)
            status = self.state.component_status.get(node_name)
            producers.append(
                f"{node_name}(running="
                f"{bool(process is not None and process.running)}, "
                f"pid={getattr(process, 'pid', None)}, "
                f"state={getattr(status, 'state', None)!r}, "
                f"last_error={getattr(status, 'error_message', None)!r})"
            )
        return ", ".join(producers) if producers else "unknown"

    def _wait_for_initial_components(self) -> float:
        """Wait for startup acknowledgements within the configured budget.

        Returns:
            Elapsed startup-readiness time in seconds.

        Raises:
            RuntimeError: If a component reports fatal, crashes, or times out.
        """
        logger = loggers[self.name].summary
        started = time.perf_counter()
        deadline = started + self.component_startup_timeout_s
        last_log_time = started

        while True:
            pending = {
                name: status
                for name, status in self.state.component_status.items()
                if name in self.state.processes
                and status.state not in ("ready", "terminated")
            }
            if not pending:
                return time.perf_counter() - started

            for name, status in pending.items():
                if status.state == "fatal":
                    raise RuntimeError(
                        f"Process '{name}' encountered a fatal error at "
                        f"startup: {status.error_message}"
                    )

            crashed = self.state.crashed_processes()
            crashed_lines = [
                f"{name} (pid={self.state.processes[name].pid}): {reason}"
                for name, reason in crashed.items()
                if name not in self.state.component_status
                or self.state.component_status[name].state != "terminated"
            ]
            if crashed_lines:
                raise RuntimeError(
                    "One or more processes crashed during startup without "
                    "sending details:\n" + "\n".join(crashed_lines)
                )

            now = time.perf_counter()
            if now >= deadline:
                elapsed = now - started
                contexts = ", ".join(
                    self._component_wait_context(name, status)
                    for name, status in pending.items()
                )
                message = (
                    f"Component startup timed out after {elapsed:.2f}s "
                    f"(budget={self.component_startup_timeout_s:.2f}s): "
                    f"{contexts}."
                )
                self._mark_components_fatal(list(pending), message)
                self._log_wait_timeout(
                    message=message,
                    metric_name="component_startup_timeout_s",
                    elapsed_s=elapsed,
                )
                raise RuntimeError(message)

            if now - last_log_time >= LOGGING_INTERVAL_WHILE_WAITING_S:
                logger.info(
                    "Waiting for processes to become ready: "
                    + ", ".join(
                        f"{name}={status.state}"
                        for name, status in pending.items()
                    )
                )
                last_log_time = now
            time.sleep(POLLING_TIME_S)

    def _wait_for_component_ready(
        self, node_name: str, *, cancel_on_shutdown: bool = False
    ) -> None:
        """Block until the component reports ``'ready'`` status.

        Args:
            node_name: Name of the component to wait for.
            cancel_on_shutdown: Interrupt reset waits when shutdown begins.

        Raises:
            RuntimeError: If the component enters a fatal or terminated state.
        """
        logger = loggers[self.name].summary
        logger.debug(
            f"Waiting for component '{node_name}' to report ready status."
        )
        started = time.perf_counter()
        deadline = started + self.component_ready_timeout_s
        last_log_time = started
        while True:
            if cancel_on_shutdown:
                self._raise_if_reset_cancelled()
            status = self.state.component_status[node_name]
            running = self.state.processes[node_name].running
            if status.state == "ready":
                return
            if status.state in ("fatal", "terminated"):
                raise RuntimeError(
                    f"Component '{node_name}' entered state '{status.state}' "
                    f"while waiting for ready: {status.error_message}"
                )
            if not running:
                raise RuntimeError(
                    f"Component '{node_name}' process is not running while "
                    f"waiting for ready."
                )

            now = time.perf_counter()
            if now >= deadline:
                elapsed = now - started
                context = self._component_wait_context(node_name, status)
                message = (
                    f"Component '{node_name}' timed out waiting for ready "
                    f"after {elapsed:.2f}s "
                    f"(budget={self.component_ready_timeout_s:.2f}s): "
                    f"{context}."
                )
                self._mark_components_fatal([node_name], message)
                self._log_wait_timeout(
                    message=message,
                    metric_name="component_ready_timeout_s",
                    elapsed_s=elapsed,
                )
                raise RuntimeError(message)
            if now - last_log_time >= LOGGING_INTERVAL_WHILE_WAITING_S:
                logger.info(
                    f"Waiting for component '{node_name}' to become ready "
                    f"(current state: '{status.state}')."
                )
                last_log_time = now
            time.sleep(POLLING_TIME_S)  # avoid busy waiting

    def _dispatch_component_command(
        self,
        *,
        cmd: FlowGamesCmd,
        wait_for_ready: bool,
    ) -> None:
        """Dispatch a command to all command-topic components.

        Args:
            cmd: Command to publish to all components in
            ``self.command_topics``.
            wait_for_ready: If True, block until all dispatched components
            report
                ``ready``.

        """
        logger = loggers[self.name].summary
        dispatched: set[str] = set()

        for process_name, cmd_topic in self.command_topics.items():
            with self._rpc_calls_drained:
                self._raise_if_reset_cancelled()
                with self.state_lock:
                    self.state = self.state.set_component_status(
                        process_name, ComponentStatus(state="processing")
                    )
                logger.debug(
                    f"Publishing '{cmd.command}' to '{process_name}' on topic "
                    f"'{cmd_topic}'."
                )
                self.publish(cmd_topic, cmd.to_dict())
                dispatched.add(process_name)

        if wait_for_ready:
            for process_name in dispatched:
                self._wait_for_component_ready(
                    process_name, cancel_on_shutdown=True
                )

    def _execute_local_command(self, cmd: FlowGamesCmd, step_idx: int) -> None:
        """Execute an environment-local command during reset.

        Args:
            cmd: The command to execute.
            step_idx: The reset step index (for error messages).

        Raises:
            ValueError: If the command is not recognized.
        """
        logger = loggers[self.name].summary

        self._raise_if_reset_cancelled()
        validate_reset_command(cmd, local=True)

        if cmd.command == "data_collection":
            self._execute_data_collection(cmd, step_idx)
        elif cmd.command == "sleep":
            duration = cmd.data.get("duration", 0)
            logger.info(f"Environment sleeping for {duration}s.")
            deadline = time.perf_counter() + duration
            while True:
                self._raise_if_reset_cancelled()
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                self._shutdown_requested.wait(timeout=min(0.05, remaining))

    def _execute_data_collection(
        self, cmd: FlowGamesCmd, step_idx: int
    ) -> None:
        """Collect and log reset measurements from one topic.

        With a duration, fn aggregates the complete batch into named metrics.
        Without a duration, fn receives (state, message) until it sets ready.

        Args:
            cmd: The command to execute. Must contain:
                - topic: The topic to listen to for data collection.
                - duration: Optional collection interval in seconds.
                - fn: Batch aggregation or stateful readiness callback.
            step_idx: The reset step index (for error messages).
        """
        topic = cmd.data["topic"]
        collection_fn = cmd.data["fn"]
        started = time.perf_counter()
        progress = _DataCollectionProgress()
        logger = loggers[self.name].summary
        logger.info(
            f"Starting data collection on topic '{topic}' at reset step "
            f"{step_idx}."
        )
        if "duration" in cmd.data:
            metrics = self.collect_data(
                topic, cmd.data["duration"], collection_fn
            )
            if not isinstance(metrics, dict):
                raise TypeError(
                    "Timed data_collection fn must return a dict of metrics"
                )
            with self.state_lock:
                self._raise_if_reset_cancelled()
                self.state = self.state.update_extra(**metrics)
            self._complete_data_collection(
                topic=topic, step_idx=step_idx, started=started, metrics=metrics
            )
            return
        if not hasattr(self, "_data_collection_callbacks"):
            self._data_collection_callbacks = {}
        self._data_collection_callbacks[topic] = (
            self._make_data_collection_callback(
                collection_fn=collection_fn,
                step_idx=step_idx,
                progress=progress,
            )
        )

        try:
            self._wait_for_data_collection(
                topic=topic,
                step_idx=step_idx,
                started=started,
                progress=progress,
            )
        finally:
            with self.state_lock:
                progress.active = False
                self._data_collection_callbacks.pop(topic, None)
        self._complete_data_collection(
            topic=topic,
            step_idx=step_idx,
            started=started,
            metrics=progress.metrics,
        )

    def collect_data(
        self,
        topic: str,
        duration: float,
        aggregate: Callable[[list[Any]], Any],
    ) -> Any:
        """Collect topic messages for duration seconds and aggregate them once.

        The interval starts at registration and ends without needing another
        message. The aggregation receives copied payloads in arrival order,
        including an empty list if none arrive. Shutdown cancels collection.
        """
        if not is_number(duration) or duration <= 0:
            raise ValueError("Collection duration must be positive and finite")
        if not isinstance(topic, str) or not topic:
            raise ValueError("Collection topic must be a nonempty string")
        if not callable(aggregate):
            raise TypeError("Collection aggregate must be callable")
        self._raise_if_reset_cancelled()
        samples: list[Any] = []
        progress = _DataCollectionProgress()

        def receive(message: Any) -> None:
            with self.state_lock:
                if progress.active and time.perf_counter() < deadline:
                    try:
                        samples.append(deepcopy(message))
                    except Exception as error:
                        progress.error = RuntimeError(
                            f"Could not collect sample from '{topic}': {error}"
                        )

        with self.state_lock:
            if not hasattr(self, "_data_collection_callbacks"):
                self._data_collection_callbacks = {}
            if topic in self._data_collection_callbacks:
                raise RuntimeError(f"Collection already active on '{topic}'")
            deadline = time.perf_counter() + duration
            self._data_collection_callbacks[topic] = receive
        try:
            while True:
                self._raise_if_reset_cancelled()
                if progress.error is not None:
                    raise progress.error
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                time.sleep(min(POLLING_TIME_S, remaining))
        finally:
            with self.state_lock:
                progress.active = False
                self._data_collection_callbacks.pop(topic, None)
        self._raise_if_reset_cancelled()
        if progress.error is not None:
            raise progress.error
        return aggregate(samples)

    def _make_data_collection_callback(
        self,
        *,
        collection_fn: Callable[[FlowGamesEnvironmentState, Any], Any],
        step_idx: int,
        progress: _DataCollectionProgress,
    ) -> Callable[[Any], None]:
        """Build the temporary callback used by a reset collection step.

        Args:
            collection_fn: User callback that transforms environment state and
                returns metrics for each received message.
            step_idx: Reset-step index included in callback errors.
            progress: Shared collection state updated by the callback.

        Returns:
            A topic callback that records metrics or captures callback errors.
        """

        def callback(message: Any) -> None:
            """Process one collection-topic message.

            Args:
                message: Payload delivered on the configured collection topic.
            """
            try:
                with self.state_lock:
                    if (
                        not progress.active
                        or self._shutdown_requested.is_set()
                        or self._closing.is_set()
                        or self.state.extra.get("ready", False)
                    ):
                        return
                    result = collection_fn(self.state, message)
                    if (
                        not isinstance(result, tuple)
                        or len(result) != 2
                        or not isinstance(result[0], FlowGamesEnvironmentState)
                        or not isinstance(result[1], dict)
                    ):
                        raise TypeError(
                            "data_collection fn must return "
                            "(FlowGamesEnvironmentState, dict[str, Any])."
                        )
                    self.state, metric_dict = result
                    progress.metrics = dict(metric_dict)
            except Exception as error:
                progress.error = RuntimeError(
                    f"Error in data collection function at reset step "
                    f"{step_idx}: {error}"
                )

        return callback

    def _wait_for_data_collection(
        self,
        *,
        topic: str,
        step_idx: int,
        started: float,
        progress: _DataCollectionProgress,
    ) -> None:
        """Wait for callback readiness while enforcing the collection budget.

        Args:
            topic: Topic being observed for collection messages.
            step_idx: Reset-step index included in progress and error logs.
            started: Monotonic start time of the collection step.
            progress: Shared callback state containing metrics or an error.

        Raises:
            RuntimeError: If the callback fails or the collection deadline
                expires before readiness.
        """
        logger = loggers[self.name].summary
        deadline = started + self.data_collection_timeout_s
        last_log_time = time.perf_counter()
        while True:
            self._raise_if_reset_cancelled()
            if progress.error is not None:
                self._lifecycle_error = str(progress.error)
                logger.error(str(progress.error))
                raise progress.error
            if self.state.extra.get("ready", False):
                return

            now = time.perf_counter()
            if now >= deadline:
                elapsed = now - started
                last_message_time = self._last_on_topic_time.get(topic)
                last_message = (
                    "never"
                    if last_message_time is None
                    else f"{now - last_message_time:.2f}s ago"
                )
                producers = self._topic_producer_context(topic)
                message = (
                    f"Timed out waiting for data collection on topic '{topic}' "
                    f"at reset step {step_idx} after {elapsed:.2f}s "
                    f"(budget={self.data_collection_timeout_s:.2f}s, "
                    f"last_message={last_message}, producers={producers})."
                )
                self._lifecycle_error = message
                self._log_wait_timeout(
                    message=message,
                    metric_name="data_collection_timeout_s",
                    elapsed_s=elapsed,
                )
                raise RuntimeError(message)

            if now - last_log_time >= LOGGING_INTERVAL_WHILE_WAITING_S:
                logger.info(
                    f"Waiting for data collection to complete on topic "
                    f"'{topic}' at reset step {step_idx}. "
                )
                last_log_time = now
            time.sleep(POLLING_TIME_S)

    def _complete_data_collection(
        self,
        *,
        topic: str,
        step_idx: int,
        started: float,
        metrics: dict[str, Any],
    ) -> None:
        """Clear readiness and record a completed collection step.

        Args:
            topic: Topic used for the completed collection.
            step_idx: Reset-step index included in the completion log.
            started: Monotonic start time used to report elapsed duration.
            metrics: Final user-provided collection metrics to log.
        """
        with self.state_lock:
            self.state = self.state.remove_extra_keys(["ready"])
        self._log(
            logger_id=self.name,
            level="summary",
            prefix="timing",
            values={"data_collection_s": time.perf_counter() - started},
        )
        if metrics:
            self._log(
                logger_id=self.name,
                level="summary",
                prefix="data_collection",
                values=metrics,
            )
        loggers[self.name].summary.info(
            f"Data collection completed on topic '{topic}' at reset step "
            f"{step_idx}."
        )

    def _prepare_episode_transition(
        self,
        *,
        wait_for_done_delivery: bool = True,
        startup_transition: bool = False,
    ) -> None:
        """Prepare for episode transition by draining RPC calls.

        This method:
        - Sets the episode transition flag to reject new RPC calls
        - Waits for active RPCs and measurement callbacks to complete
        - Blocks new RPC calls until explicitly resumed

        After calling this, you must call _resume_episode_transition() to
        resume
        RPC calls.

        Args:
            wait_for_done_delivery: If True, also waits until agents observe
            the
                episode done flag at least once (bounded by timeout). Set to
                False for setup-time transitions before agents are started.
            startup_transition: Whether this transition precedes episode 0 and
                therefore has no prior episode-done flag to deliver.
        """
        logger = loggers[self.name].summary
        start_prepare = time.perf_counter()
        logger.info("Preparing for episode transition: draining RPC calls.")

        # Start a fresh delivery window for episode_done notifications.
        with self._done_flags_condition:
            self._episode_done_seen_agents.clear()
        with self._episode_ready_condition:
            self._episode_ready_agents.clear()
            self._reset_steps = {}

        # Block new RPC calls and topic processing immediately. Publish the
        # startup semantics together with the transition flag so get_obs()
        # cannot observe an active transition with the wrong transition kind.
        with self._rpc_calls_drained:
            self._startup_transition = startup_transition
            self._episode_transition.set()
            self._rpc_calls_drained.notify_all()

        # Reset per-topic timing trackers
        for topic, topic_lock in self._last_on_topic_time_locks.items():
            with topic_lock:
                self._last_on_topic_time[topic] = None

        start_rpc_drain = time.perf_counter()
        with self._rpc_calls_drained:
            while self._rpc_calls_active > 0:
                logger.info(
                    f"Waiting for {self._rpc_calls_active} active RPC call(s) "
                    f"to complete."
                )
                self._rpc_calls_drained.wait()
        rpc_drain_time = time.perf_counter() - start_rpc_drain
        logger.info("All RPC calls drained, episode transition ready.")

        done_delivery_wait_time = 0.0
        if wait_for_done_delivery:
            # Ensure agents observed episode_done=True.
            start_done_delivery = time.perf_counter()
            self._wait_for_done_flag_delivery(done_flag="episode")
            done_delivery_wait_time = time.perf_counter() - start_done_delivery

        log_dict = {
            "episode_transition_rpc_drain_s": rpc_drain_time,
            "episode_transition_done_delivery_wait_s": done_delivery_wait_time,
            "episode_transition_prepare_s": time.perf_counter() - start_prepare,
        }
        if self.gc_off_during_episodes:
            gc.enable()
            log_dict.update(_collect_garbage("reset"))
        self._log(
            logger_id=self.name,
            level="summary",
            prefix="timing",
            values=log_dict,
        )
        self._log_process_memory()

    def _log_process_memory(self) -> None:
        """Log RSS/USS of the environment and each spawned process.

        Sampled at every episode boundary, after any collection, so growth
        across episodes shows leaks in component processes that the
        environment's own GC counts cannot see.
        """
        targets = {self.name: os.getpid()}
        for name, process in self.state.processes.items():
            pid = getattr(process, "pid", None)
            if pid:
                targets[name] = pid
        values: dict[str, int] = {}
        for name, pid in targets.items():
            memory = read_process_memory(pid)
            if memory is not None:
                values.update({f"{name}_{k}": v for k, v in memory.items()})
        self._log(
            logger_id=self.name,
            level="summary",
            prefix="memory",
            values=values,
        )

    def _suspend_episode_gc(self) -> None:
        """Collect and disable GC before the episode clock starts.

        Does nothing once shutdown has restored GC, so a reset that outlives
        shutdown cannot leave automatic collection disabled.
        """
        if not self.gc_off_during_episodes:
            return
        with self._gc_lock:
            if self._gc_shutdown:
                return
            # Disabling automatic GC is sufficient; freezing the heap would
            # also hide these objects from explicit collections by callers.
            gc.disable()
            values = _collect_garbage("episode_start")
        self._log(
            logger_id=self.name,
            level="summary",
            prefix="timing",
            values=values,
        )

    def _resume_episode_transition(self) -> None:
        """Resume RPC calls after episode transition.

        This should be called after new_episode() completes to allow
        agents to resume sending actions and requesting observations.
        """
        logger = loggers[self.name].summary
        with self._rpc_calls_drained:
            self._raise_if_reset_cancelled()
            # Clear both pieces of transition state atomically so get_obs()
            # cannot apply startup semantics after RPC traffic is resumed.
            self._startup_transition = False
            self._episode_transition.clear()
        logger.info("Episode transition complete, RPC calls resumed.")

    def _wait_for_done_flag_delivery(
        self, *, done_flag: Literal["episode", "shutdown"]
    ) -> None:
        """Wait until configured agents have observed the requested done flag.

        Args:
            done_flag: Which done signal to wait for:
                - "episode": wait for episode_done=True observations.
                - "shutdown": wait for run_done=True observations.
        """
        logger = loggers[self.name].summary
        missing: set[str] = set()
        wait_start = time.perf_counter()
        deadline = wait_start + DONE_FLAG_DELIVERY_TIMEOUT_S
        last_log_time = wait_start - LOGGING_INTERVAL_WHILE_WAITING_S

        with self._done_flags_condition:
            expected_agents = set(self.agents_config.agents.keys())
            if not expected_agents:
                logger.info(
                    f"No configured agents to verify {done_flag}_done delivery."
                )
                return

            while True:
                seen_agents = (
                    self._episode_done_seen_agents
                    if done_flag == "episode"
                    else self._shutdown_done_seen_agents
                )
                missing = expected_agents - seen_agents
                if not missing:
                    break

                now = time.perf_counter()
                wait_remaining = deadline - now
                if wait_remaining <= 0:
                    stale_agents = sorted(missing)
                    logger.warning(
                        f"Timed out after {DONE_FLAG_DELIVERY_TIMEOUT_S:.2f}s "
                        f"waiting for {done_flag}_done delivery; proceeding "
                        f"without agents: " + ", ".join(stale_agents)
                    )
                    return

                if now - last_log_time >= LOGGING_INTERVAL_WHILE_WAITING_S:
                    logger.info(
                        "Waiting for done-flag delivery to agents: "
                        + ", ".join(sorted(missing))
                    )
                    last_log_time = now

                # get_obs/perform_action notify_all on this condition as soon
                # as each agent is seen, so responsiveness is immediate and we
                # do not need to poll. A moderate timeout (10x/s) still bounds
                # us to the deadline and keeps the periodic "still missing" log
                # above ticking, without pegging a core at ~100 kHz.
                self._done_flags_condition.wait(
                    timeout=min(0.1, wait_remaining)
                )

        logger.info(
            f"All agents observed {done_flag}_done "
            f"(waited {time.perf_counter() - wait_start:.2f}s)."
        )

    def _wait_for_episode_readiness(self) -> None:
        """Wait for managed agents' initial observation requests."""
        required = {
            agent_id
            for agent_id in self.agents_config.agents
            if self.process_configs.get(agent_id, {}).get("type") == "agent"
        }
        logger = loggers[self.name].summary
        last_log_time = float("-inf")
        with self._episode_ready_condition:
            while True:
                missing = required - self._episode_ready_agents
                if not missing:
                    return
                if self._shutdown_requested.is_set() or self._closing.is_set():
                    return
                for agent_id in sorted(missing):
                    process = self.state.processes.get(agent_id)
                    if process is None or not process.running:
                        raise RuntimeError(
                            "Episode transition requires running agent "
                            f"'{agent_id}'."
                        )
                now = time.perf_counter()
                if now - last_log_time >= LOGGING_INTERVAL_WHILE_WAITING_S:
                    logger.info(
                        "Waiting for agents to become episode-ready: "
                        + ", ".join(sorted(missing))
                    )
                    last_log_time = now
                self._episode_ready_condition.wait(timeout=0.1)

    def new_episode(self) -> None:
        """Advance the environment and all components to a new episode.

        This method guarantees:
        - RPC calls are drained before component reset
        - The reset procedure is executed and all components report ready.
        - The episode number is incremented in all nodes inside
        self.command_topics.
        - If any component reports a fatal error during the reset, a
        RuntimeError is raised with the error details.
        - RPC calls are resumed after transition is complete
        """
        logger = loggers[self.name].summary
        start_time_new_episode = time.perf_counter()
        timing_log_dict: dict[str, float] = {}

        # 0. Check if max_episodes has been reached before doing new episode
        # work
        if (
            self.max_episodes is not None
            and self.current_episode_number + 1
            >= self.first_episode_number + self.max_episodes
        ):
            self._log_final_score = True
            logger.info(
                f"Maximum episodes ({self.max_episodes}) reached. Initiating "
                f"shutdown instead of new episode."
            )
            self.request_shutdown(wait=False)
            return

        self._log_lifecycle_banner(
            f"EPISODE {self.current_episode_number + 1} PREP",
            border_char="-",
        )

        # 1. Drain RPCs and measurement callbacks before reset
        self._prepare_episode_transition(wait_for_done_delivery=True)

        with self._episode_startup() as active:
            if not active:
                return
            # 2. Stop episodic logging for components so reset
            # work is not logged.
            logger.info(
                "Stopping episodic logging for components during episode "
                "transition."
            )
            stop_episode_transition_start = time.perf_counter()
            stop_episode_cmd = FlowGamesCmd(
                command="stop_episode",
                data={},
            )
            self._dispatch_component_command(
                cmd=stop_episode_cmd, wait_for_ready=True
            )

            timing_log_dict["stop_ep_cmd_s"] = (
                time.perf_counter() - stop_episode_transition_start
            )

            # 3. Log and reset agent state
            self._reset_and_log_agents()
            self._finish_episode_scopes()

            # 4. Clear latest measurements to start fresh collection
            with self.state_lock:
                self.state = self.state.update(
                    latest_measurements={}, measurement_times={}
                )

            # 5. Reset components
            self.reset()
            if self._shutdown_requested.is_set() or self._closing.is_set():
                return

            # 6. Wait for agents to finish between-episode work.
            self._wait_for_episode_readiness()
            if self._shutdown_requested.is_set() or self._closing.is_set():
                return

            # 7. Reset FSM to initial state for new episode
            start_fsm = time.perf_counter()
            self.fsm.reset()
            for gate in (
                *self._obs_gates.values(),
                *self._action_gates.values(),
            ):
                gate.reset()
            timing_log_dict["fsm_reset_s"] = time.perf_counter() - start_fsm

            # 8. Finish collection before starting the episode clock/components.
            self._suspend_episode_gc()

            # Start episodic logging for components.
            start_episode_time = time.perf_counter()
            # Episode custom-step origin is the exact start signal timestamp.
            self._t0_episode = start_episode_time
            start_episode_cmd = FlowGamesCmd(
                command="start_episode",
                data={"episode_start_time": start_episode_time},
            )
            start_episode_transition_start = time.perf_counter()
            self._dispatch_component_command(
                cmd=start_episode_cmd, wait_for_ready=True
            )

            timing_log_dict["start_ep_cmd_s"] = (
                time.perf_counter() - start_episode_transition_start
            )

            # 9. Update episodic loggers for the new episode
            self.current_episode_number += 1
            self._update_episodic_loggers()

            timing_log_dict["env_new_episode_s"] = (
                time.perf_counter() - start_time_new_episode
            )
            self._log(
                logger_id=self.name,
                level="summary",
                prefix="timing",
                values=timing_log_dict,
            )
            logger.info("New episode started.")
            self._log_lifecycle_banner(
                f"EPISODE {self.current_episode_number} START"
            )

            # Resume RPC calls after transition completes
            self._resume_episode_transition()

    def _spawn_config(self, process_name: str) -> dict[str, Any]:
        """Build the config dict a spawned process receives.

        Starts from the user config in ``process_configs`` and injects the
        orchestration keys every component needs (identity, command/info
        topics, episode numbering, time base). The injected key names are
        recorded in the config itself under ``INJECTED_KEYS_KEY`` (merged
        with any names an upstream assembler already recorded there), so a
        component config validator can accept them without hardcoding what
        the environment injects.

        Args:
            process_name: The name of the process, which must be a key in
            self.process_configs.

        Returns:
            The config dict to pass to the process launch function.
        """
        config = dict(self.process_configs[process_name]["config"])
        injected: dict[str, Any] = {
            "env_node_name": self.name,
            "command_topic": self.command_topics.get(process_name, ""),
            "info_topic": self.info_topic,
            "first_episode_number": self.first_episode_number,
            "run_start_time": self._t0_general,
            "name": process_name,
        }
        config.update(injected)
        config[INJECTED_KEYS_KEY] = sorted(
            set(config.get(INJECTED_KEYS_KEY, ())) | set(injected)
        )
        return config

    def _create_process(self, process_name: str) -> portal.Process:
        """Starts a process and updates the environment state.

        Args:
            process_name: The name of the process to start, which must be a key
            in self.process_configs.
        """
        logger = loggers[self.name].summary
        process_cfg = self.process_configs[process_name]
        component_type = process_cfg["type"]
        launch_fn_name = process_cfg["launch_fn_name"]
        config = self._spawn_config(process_name)

        launch_fn = self.process_launcher_fns[launch_fn_name]
        logger.info(
            f"Starting process '{process_name}' (type='{component_type}', "
            f"launch_fn='{launch_fn_name}', env='{self.name}')."
        )
        # Portal cloudpickles the target. Bind the config here so its
        # read-only network mappings travel with the target.
        target = functools.partial(
            launch_fn, config, self.agents_config, self.network_config
        )
        return portal.Process(target, name=process_name, start=False)

    def close(self) -> None:  # noqa: PLR0912, PLR0915 - ordered teardown
        """Shuts down the environment and its processes."""
        logger = loggers[self.name].summary
        self._log_lifecycle_banner("SHUTDOWN START")
        logger.info("Shutting down the FlowGames environment.")
        start_time_close = time.perf_counter()

        # Stop admitting RPCs and measurements, then drain admitted work.
        logger.info("Draining RPC and measurement callbacks before shutdown.")
        with self._done_flags_condition:
            self._shutdown_done_seen_agents.clear()
        start_time_rpc_drain = time.perf_counter()
        with self._rpc_calls_drained:
            self._closing.set()
            self._rpc_calls_drained.notify_all()
            while self._rpc_calls_active > 0:
                self._rpc_calls_drained.wait(timeout=0.5)
        rpc_drain_time = time.perf_counter() - start_time_rpc_drain
        logger.info("Active RPC and measurement callbacks have finished.")

        if self.gc_off_during_episodes:
            with self._gc_lock:
                self._gc_shutdown = True
                gc.enable()
                # The last episode has no reset to reclaim its cyclic garbage.
                shutdown_gc = _collect_garbage("shutdown")
            self._log(
                logger_id=self.name,
                level="summary",
                prefix="timing",
                values=shutdown_gc,
            )
            self._log_process_memory()

        # Ensure all agents observed run_done=True.
        self._wait_for_done_flag_delivery(done_flag="shutdown")

        # Send stop signal to eligible running processes.
        start_time_stop_signal = time.perf_counter()
        logger.info("Publishing stop command.")
        stop_cmd = FlowGamesCmd(command="stop")
        futures: list[concurrent.futures.Future] = []
        for process_name, cmd_topic in self.command_topics.items():
            process = self.state.processes.get(process_name)
            if process is None or not process.running:
                continue

            status = self.state.component_status.get(
                process_name, ComponentStatus()
            )
            if status.state in ("error", "fatal", "terminated"):
                logger.info(
                    f"Skipping stop for process '{process_name}' in state "
                    f"'{status.state}'."
                )
                continue

            try:
                futures.extend(self.publish(cmd_topic, stop_cmd.to_dict()))
            except Exception as e:
                logger.warning(
                    f"Failed to publish stop command for process "
                    f"'{process_name}': {e}"
                )

        # Every subscriber shares one stop-delivery budget. The independent
        # dispatchers keep one stalled component from delaying the others.
        stop_delivery = wait_for_delivery(
            futures,
            timeout_s=5.0,
            logger=logger,
            context="environment stop commands",
        )
        logger.debug(
            "Stop delivery result: "
            f"completed={stop_delivery.completed}, "
            f"failed={stop_delivery.failed}, "
            f"timed_out={stop_delivery.timed_out}."
        )

        stop_signal_time = time.perf_counter() - start_time_stop_signal
        logger.info("Stop signal processing completed.")

        # Wait until all agent processes are terminated.
        logger.info("Waiting for all agent processes to terminate.")
        start_time_agents_termination = time.perf_counter()
        for process_name, process in self.state.processes.items():
            if self.state.processes_types.get(process_name) != "agent":
                continue
            if not process.running:
                continue
            process.join(timeout=120.0)
        agents_termination_time = (
            time.perf_counter() - start_time_agents_termination
        )
        not_terminated_agents = [
            process_name
            for process_name, process in self.state.processes.items()
            if self.state.processes_types.get(process_name) == "agent"
            and process.running
        ]
        if len(not_terminated_agents) == 0:
            logger.info("All agent processes have terminated.")

        # Kill agent processes that are still alive (e.g. hung) to allow
        # environment shutdown to proceed.
        for process_name in not_terminated_agents:
            logger.warning(
                f"Agent process '{process_name}' did not terminate in time; "
                f"killing it."
            )
            self.kill_process(process_name)

        # Log final episode scores before shutdown if the flag is set.
        if self._log_final_score:
            logger.info("Logging final episode scores before shutdown.")
            try:
                self._log_episode_scores()
            except Exception as e:
                logger.warning(f"Failed to log final episode scores: {e}")
        self._finish_episode_scopes()

        # Wait for all processes to stop running.
        logger.info("Waiting for all components to stop running.")
        start_time_components_shutdown = time.perf_counter()
        for process_name, process in self.state.processes.items():
            if not process.running:
                continue
            # NOTE: 120s is a temporary increase wait time to accommodate slow
            # log flushing
            # in the current Goggles version.
            process.join(timeout=120.0)

        # If a process is still alive, kill it to allow shutdown to proceed.
        for process_name, process in self.state.processes.items():
            if process.running:
                logger.warning(
                    f"Process '{process_name}' did not stop in time; killing "
                    f"it."
                )
                self.kill_process(process_name)

        # Every process confirmed dead leaves the PID registry; a record
        # that survives this sweep marks a process close() failed to
        # reap, left for `python -m flowgames.pids` to recover.
        for process in self.state.processes.values():
            pid = getattr(process, "pid", None)
            if pid is not None and not process.running:
                pids.unregister(pid)
        components_shutdown_time = (
            time.perf_counter() - start_time_components_shutdown
        )

        # Log before shutdown because after shutdown loggers are closed
        log_dict = {
            "env_close_s": time.perf_counter() - start_time_close,
            "rpc_drain_time_s": rpc_drain_time,
            "agents_termination_time_s": agents_termination_time,
            "stop_cmd_s": stop_signal_time,
            "components_shutdown_time_s": components_shutdown_time,
            "env_total_lifetime_s": time.perf_counter() - self._init_time,
        }
        self._log(
            logger_id=self.name,
            level="summary",
            prefix="timing",
            values=log_dict,
        )
        logger.info("FlowGames environment shut down completed.")
        self._log_lifecycle_banner("SHUTDOWN COMPLETE", border_char="-")

        # Shutdown servers and clients
        self.shutdown()

    def kill_process(self, process_name: str) -> None:
        """Kills a specific running process.

        Args:
            process_name: The name of the process to kill.
        """
        loggers[self.name].summary.info(f"Killing process {process_name}.")
        process = self.state.processes.get(process_name)
        pid = getattr(process, "pid", None)
        try:
            with self.state_lock:
                self.state = self.state.kill_process(process_name)
            # Unregister checks OS liveness even if portal reports success;
            # an unconfirmed kill must retain the recovery record.
            if pid is not None:
                pids.unregister(pid)
        except AssertionError:
            # portal.Process.kill asserts started; ignore non-started
            # processes
            loggers[self.name].summary.warning(
                f"Process {process_name} not started; cannot kill."
            )
        except Exception as e:
            loggers[self.name].summary.warning(
                f"Failed to kill process {process_name}: {e}"
            )

    def shutdown(self) -> None:
        """Idempotent shutdown of the FlowGamesEnvironment.

        Shutdown the environment, closing all servers and clients.

        Note: TinyNode registers shutdown() via atexit, so this must be safe to
        call
        multiple times (manual close + interpreter exit).
        """
        logger = loggers[self.name].summary
        # Close agent RPC server (perform_action/get_obs)
        try:
            if hasattr(self, "agent_server") and self.agent_server is not None:
                self.agent_server.close()
        except AssertionError:
            # portal.Server.close() asserts running; ignore double-close
            logger.debug("agent_server already closed; ignoring.")
        except Exception as e:
            logger.warning(f"Error closing agent_server: {e}")

        # Close TinyROS server + clients
        try:
            super().shutdown()
        except AssertionError:
            logger.debug("TinyNode server already closed; ignoring.")
        except Exception as e:
            logger.warning(f"Error in TinyNode shutdown: {e}")

    def _apply_filters(
        self,
        filters: dict[str, Callable],
        values: dict[str, Any],
    ) -> dict[str, Any]:
        """Apply filters to a generic dictionary of values.

        Args:
            filters: A dictionary mapping topic names to filter functions.
            values: A dictionary of raw values to be filtered.

        Returns:
            The filtered values as a dictionary.
        """
        values = dict(values)  # work on a copy
        for topic in values.keys():
            if topic in filters:
                filter_fn = filters[topic]
                original_value = values[topic]
                filtered_value = filter_fn(original_value)
                values[topic] = filtered_value
                loggers[self.name].episode.debug(
                    f"Applied observation filter on topic '{topic}'."
                )
        return values

    @staticmethod
    def _should_log_measurement(value: ObservationValue) -> bool:
        """Skip duplicate summaries for full array observations.

        Component nodes own image/flow statistics and optional full-payload
        logging. Recomputing reductions after those arrays reach the
        environment duplicates data and adds work to the transport callback.
        Scalars, mappings, and 1D feedback remain logged sample-for-sample.
        """
        return not (isinstance(value, np.ndarray) and value.ndim >= 2)

    def _sanitize_log_value(self, value: ObservationValue) -> Any:
        """Return a compact logging representation for heavy payloads.

        Image arrays and vectors longer than 64 values are summarized, so
        packed observations cannot emit thousands of scalar log events.

        Raises:
            TypeError: If an array requiring summaries is neither numeric
                nor boolean.
        """
        if isinstance(value, np.ndarray):
            if value.ndim == 0 or (
                value.ndim == 1 and value.size <= _MAX_LOG_VECTOR_SIZE
            ):
                return value

            if np.issubdtype(value.dtype, np.number) or np.issubdtype(
                value.dtype, np.bool_
            ):
                stats: dict[str, float] = {
                    # numpy stub FP (value is np.number); reductions are safe.
                    "mean": float(np.mean(value)),  # pyright: ignore
                    "min": float(np.min(value)),
                    "max": float(np.max(value)),
                }

                shape = value.shape
                # Median/std are acceptable while they stay below 100us,
                # so we gate them by shape.
                # Policy:
                # - 1D (N,): use the corresponding 2D element-count budget.
                # - 2D (H, W): check H/W.
                # - 3D (H, W, C): check H/W, ignore C.
                # - 4D (B, H, W, C): check H/W (2nd and 3rd dims).
                median_allowed = (
                    (value.ndim == 1 and value.size <= 128 * 128)
                    or (value.ndim == 2 and shape[0] <= 128 and shape[1] <= 128)
                    or (value.ndim == 3 and shape[0] <= 128 and shape[1] <= 128)
                    or (value.ndim == 4 and shape[1] <= 128 and shape[2] <= 128)
                )
                if median_allowed:
                    stats["median"] = float(np.median(value))  # pyright: ignore

                std_allowed = (
                    (value.ndim == 1 and value.size <= 256 * 256)
                    or (value.ndim == 2 and shape[0] <= 256 and shape[1] <= 256)
                    or (value.ndim == 3 and shape[0] <= 256 and shape[1] <= 256)
                    or (value.ndim == 4 and shape[1] <= 256 and shape[2] <= 256)
                )
                if std_allowed:
                    stats["std"] = float(np.std(value))  # pyright: ignore

                return stats

            raise TypeError(
                "Non-numeric numpy arrays requiring summaries are "
                "not supported in "
                "observation logging"
            )

        return value

    def _sanitize_log_dict(
        self, values: dict[str, ObservationValue]
    ) -> dict[str, Any]:
        """Sanitize a dictionary before sending it to logging backends."""
        sanitized: dict[str, Any] = {}
        for key, value in values.items():
            sanitized_value = self._sanitize_log_value(value)
            if isinstance(sanitized_value, dict) and isinstance(
                value, np.ndarray
            ):
                for stat_name, stat_value in sanitized_value.items():
                    sanitized[f"{key}_{stat_name}"] = stat_value
                continue
            sanitized[key] = sanitized_value
        return sanitized

    def prepare_episode(self, agent_id: str, reset_steps: list) -> bool:
        """Accept command steps for the agent's place in the reset sequence.

        Each episode requires a fresh submission. Steps use the same
        (node, command) pairs as the environment's fixed reset specification.
        """
        with self._rpc_calls_drained:
            if self._closing.is_set() or self._shutdown_requested.is_set():
                return False
            if not self._episode_transition.is_set():
                raise ValueError(
                    "Reset steps are accepted only at episode boundaries"
                )
            if agent_id not in reset_step_agents(self.reset_spec):
                raise ValueError(f"Unknown reset agent: {agent_id}")
            steps = deepcopy(reset_steps)
            validate_reset_spec(
                steps,
                command_nodes=set(self.command_topics) | {self.name},
                agents=set(),
                env_node_name=self.name,
                agent_supplied=True,
                command_validators=self.reset_command_validators,
            )
            with self._episode_ready_condition:
                if agent_id in self._reset_steps:
                    raise ValueError(
                        f"Reset steps already submitted by {agent_id}"
                    )
                self._reset_steps[agent_id] = convert_reset_spec_dicts_to_cmd(
                    steps
                )
                self._episode_ready_condition.notify_all()
        return True

    def perform_action(self, action_dict: dict[str, Any]) -> bool:
        """Method called by agents to send their actions.

        Note: it's important that the action is stored before notifying
        the FSM, otherwise another thread could try to access the action
        before it is stored.
        (e.g., if two agents submit actions at the same time, in sync_action
        mode, the second
        agent's thread could notify the FSM and cause both agents to be
        processed before
        the first agent's action is stored).

        Args:
            action_dict: A dictionary representation of the action.

        Returns:
            bool: Whether the action was accepted.
        """
        agent_id = action_dict["agent_id"]
        with self._rpc_calls_drained:
            if self._closing.is_set():
                loggers[self.name].summary.warning(
                    f"Rejecting action from {agent_id} during shutdown."
                )
                return False
            if self._episode_transition.is_set():
                loggers[self.name].summary.debug(
                    f"Rejecting action from {agent_id} during episode "
                    f"transition."
                )
                return False
            loggers[self.name].episode.debug(
                f"Received action from {agent_id}: {action_dict}"
            )
            gate = self._action_gates[agent_id]
            self._rpc_calls_active += 1

        acquired = False
        try:
            acquired = gate.acquire()
            if not acquired:
                return False
            # Apply the filters to the action if any
            agent_cfg = self.agents_config.agents[agent_id]
            action_filters = agent_cfg.action_filters
            total_time_action_filters = 0.0
            if action_filters:
                start_time_action_filters = time.perf_counter()
                action_dict["actions"] = self._apply_filters(
                    action_filters, action_dict["actions"]
                )
                total_time_action_filters = (
                    time.perf_counter() - start_time_action_filters
                )

            log_dict = {
                f"{agent_id}_action_filters_s": total_time_action_filters
            }
            self._log(
                logger_id=agent_id,
                level="episodic",
                prefix="timing",
                values=log_dict,
            )

            # Convert action dict to FlowGamesAction
            action = FlowGamesAction.from_dict(action_dict)

            return self._submit_paced_action(action, gate)

        finally:
            if acquired:
                gate.release()
            # Decrement active RPC calls and notify if drained
            with self._rpc_calls_drained:
                self._rpc_calls_active -= 1
                if self._rpc_calls_active == 0 and (
                    self._episode_transition.is_set() or self._closing.is_set()
                ):
                    self._rpc_calls_drained.notify_all()

    def _submit_paced_action(
        self, action: FlowGamesAction, gate: IntervalGate
    ) -> bool:
        """Recheck timing after any earlier sync batch finished dispatching.

        A previous pending action can be applied by another agent while this
        call filters its next action. Its dispatch updates the gate deadline,
        so admission alone cannot guarantee spacing. Never hold the batch lock
        while waiting for the updated deadline.
        """
        while True:
            with self._action_batch_lock:
                if self._rpc_pacing_cancelled():
                    return False
                if gate.remaining_s() <= 0.0:
                    return self._accept_action(action)
            with self._rpc_calls_drained:
                if self._rpc_pacing_cancelled():
                    return False
                self._rpc_calls_drained.wait(gate.remaining_s())

    def _accept_action(self, action: FlowGamesAction) -> bool:
        """Store and apply an FSM action batch under the action-batch lock."""
        agent_id = action.agent_id
        # If action for that agent is already stored, reject new action
        # and log error
        agent_state = self.state.agents[action.agent_id]
        if agent_state.pending_action is not None:
            loggers[self.name].episode.error(
                f"Agent {agent_id} tried to submit a new action "
                "before the previous one was applied."
            )
            return False

        # Update agent state with the new action
        with self.state_lock:
            self.state = self.state.update_agent(
                agent_id,
                pending_action=action,
            )

        # Notify FSM of received action
        start_fsm = time.perf_counter()
        outcome = self.fsm.on_action_received(agent_id)
        fsm_time = time.perf_counter() - start_fsm
        log_dict = {"fsm_on_action_received_s": fsm_time}
        self._log(
            logger_id=self.name,
            level="episodic",
            prefix="timing",
            values=log_dict,
        )

        # Handle denied actions
        if any(o.type == FSMOutcomeType.DENY for o in outcome):
            deny = next(o for o in outcome if o.type == FSMOutcomeType.DENY)
            loggers[self.name].episode.error(
                f"Action from agent {agent_id} denied in current state, "
                f"reason: {deny.reason}."
            )

            # Clear stored action
            with self.state_lock:
                self.state = self.state.update_agent(
                    agent_id,
                    pending_action=None,
                )
            return False

        # If the finite state machine indicates to apply actions, do it
        for o in outcome:
            if o.type == FSMOutcomeType.APPLY_ACTION and o.agent_id is not None:
                self._apply_action(o.agent_id)

        return True

    def _dispatch_action(self, agent_id: str, action: FlowGamesAction) -> None:
        """Publish each action topic and record it as a readable observation.

        Publishing drives the hardware/sim; caching it in latest_measurements
        and notifying the FSM (as ``on_topic`` does for bus topics) let agents
        that observe an action topic track its freshness like any measurement.
        """
        for topic, value in action.actions.items():
            if topic not in self.allowed_action_topics:
                raise ValueError(
                    f"Agent {agent_id} tried to publish to unauthorized topic "
                    f"'{topic}'."
                )
            self.publish(topic, value)

        # Cache the action (dict -> positional array) as a readable obs.
        with self.state_lock:
            for topic, value in action.actions.items():
                cached = (
                    np.array(list(value.values()))
                    if isinstance(value, dict)
                    else value
                )
                self.state = self.state.update_latest_measure(
                    measure_name=topic, value=cached
                )
        for topic in action.actions:
            self.fsm.on_observation_received(topic)

    def _apply_action(self, agent_id: str) -> None:
        """Apply stored action to hardware/sim systems.

        Args:
            agent_id: The ID of the agent whose action is to be applied.
        """
        loggers[self.name].episode.debug(
            f"Applying action for agent {agent_id}."
        )

        start_time_apply_action = time.perf_counter()

        # Apply stored action for the agent
        agent_state = self.state.agents[agent_id]
        action = agent_state.pending_action
        if action is None:
            loggers[self.name].episode.error(
                f"No pending action for agent {agent_id} but _apply_action "
                f"was called."
            )
            return

        self._dispatch_action(agent_id, action)
        self._action_gates[agent_id].mark()

        log_dict = {}
        for k, v in action.actions.items():
            if v is None:
                continue
            # Convert dict action values to arrays for logging
            if isinstance(v, dict):
                log_dict[k] = np.array(list(v.values()))
            else:
                log_dict[k] = v

        log_dict["n_steps"] = agent_state.n_steps + 1

        # Log cycle time if cycle_start_time was recorded
        cycle_time = None
        if agent_state.cycle_start_time is not None:
            cycle_time = time.perf_counter() - agent_state.cycle_start_time

        self._log(
            logger_id=agent_id,
            level="episodic",
            prefix=f"{agent_id}",
            values=log_dict,
        )

        # Clear action after applying and reset step timer for next cycle
        with self.state_lock:
            self.state = self.state.update_agent(
                agent_id,
                action=action,
                pending_action=None,
                n_steps=agent_state.n_steps + 1,
                cycle_start_time=time.perf_counter(),
            )
            agent_state = self.state.agents[agent_id]  # get updated state

        # Notify FSM that this agent's action was applied
        start_fsm = time.perf_counter()
        outcome = self.fsm.on_action_applied(agent_id)
        log_dict = {"fsm_on_action_applied_s": time.perf_counter() - start_fsm}
        self._log(
            logger_id=self.name,
            level="episodic",
            prefix="timing",
            values=log_dict,
        )
        if outcome.type == FSMOutcomeType.DENY:
            loggers[self.name].episode.error(
                f"FSM denied on_action_applied({agent_id}): {outcome.reason}"
            )

        log_dict = {
            f"{agent_id}_apply_action_s": time.perf_counter()
            - start_time_apply_action
        }
        if cycle_time is not None:
            log_dict[f"{agent_id}_cycle_time_s"] = cycle_time
        self._log(
            logger_id=agent_id,
            level="episodic",
            prefix="timing",
            values=log_dict,
        )

        # Check if max_steps_per_episode has been reached and trigger new
        # episode if so
        if (
            self.max_steps_per_episode is not None
            and agent_state.n_steps >= self.max_steps_per_episode
        ):
            loggers[self.name].episode.info(
                f"Maximum steps per episode ({self.max_steps_per_episode}) "
                f"reached for agent {agent_id}. Requesting new episode."
            )
            self._new_episode_requested.set()

    def _assemble_obs(
        self,
        agent_id: str,
        agent_cfg: AgentConfig,
        state: FlowGamesEnvironmentState,
        *,
        strict: bool,
    ) -> dict:
        """Build the obs dict from latest_measurements for an agent's spec.

        strict raises on a missing required topic (sync agents, where the
        barrier guarantees completeness); otherwise missing topics are simply
        omitted (async-obs agents proceed on what has arrived).
        """
        obs = {}
        now = time.perf_counter()
        for entry in agent_cfg.obs_spec:
            topic = entry["topic"]
            if topic in state.latest_measurements:
                obs[topic] = state.latest_measurements[topic]
                if entry["include_age"]:
                    obs[observation_age_key(topic)] = max(
                        0.0, now - state.measurement_times[topic]
                    )
            elif strict:
                raise ValueError(
                    f"Latest measurements do not contain required topic "
                    f"'{topic}' for agent '{agent_id}'."
                )
        return obs

    def _append_phase_clock(
        self, obs: dict[str, Any], agent_cfg: AgentConfig
    ) -> None:
        """Append the configured clock using the existing episode epoch.

        Args:
            obs: The observation dictionary to append the phase clock to.
            agent_cfg: The configuration for the agent, which may specify a
                phase clock frequency.

        Raises:
            RuntimeError: If the phase clock observation is requested before
                the episode start time is initialized.
        """
        if agent_cfg.phase_clock_hz is None:
            return
        if self._t0_episode is None:
            raise RuntimeError(
                "Phase-clock observation requested before episode start time "
                "was initialized."
            )
        obs[PHASE_CLOCK_OBS_KEY] = phase_clock_observation(
            agent_cfg.phase_clock_hz,
            time.perf_counter() - self._t0_episode,
        )

    def _rpc_pacing_cancelled(self) -> bool:
        """Whether shutdown or an episode transition should interrupt waits."""
        return self._closing.is_set() or self._episode_transition.is_set()

    def _lifecycle_feedback(self, agent_id: str) -> dict | None:
        """Deliver lifecycle flags while holding the RPC-drain condition."""
        if self._closing.is_set():
            with self._done_flags_condition:
                if agent_id not in self._shutdown_done_seen_agents:
                    self._shutdown_done_seen_agents.add(agent_id)
                    self._done_flags_condition.notify_all()
            return FlowGamesFeedback(
                ready=False, observation=None, reward=None, run_done=True
            ).to_dict()
        if self._episode_transition.is_set():
            loggers[self.name].summary.debug(
                f"Returning not ready for {agent_id} during episode "
                f"transition."
            )
            if self._startup_transition:
                # Episode 0 has no preceding done signal to acknowledge,
                # so one poll is sufficient to prove that the agent has
                # reached the observation boundary. Keep the request
                # blocked until setup starts and resumes the episode.
                with self._episode_ready_condition:
                    self._episode_ready_agents.add(agent_id)
                    self._episode_ready_condition.notify_all()
                return FlowGamesFeedback(
                    ready=False,
                    observation=None,
                    reward=None,
                    episode_done=False,
                    run_done=False,
                ).to_dict()
            with self._done_flags_condition:
                first_done_delivery = (
                    agent_id not in self._episode_done_seen_agents
                )

                if first_done_delivery:
                    self._episode_done_seen_agents.add(agent_id)
                    self._done_flags_condition.notify_all()

            if not first_done_delivery:
                with self._episode_ready_condition:
                    self._episode_ready_agents.add(agent_id)
                    self._episode_ready_condition.notify_all()
            return FlowGamesFeedback(
                ready=False,
                observation=None,
                reward=None,
                episode_done=True,
            ).to_dict()
        return None

    # One scope per agent: the freshness bookkeeping and the reward it
    # gates read the same locals, and splitting them would publish that
    # state.
    def get_obs(self, agent_id: str) -> dict:  # noqa: PLR0915
        """Method called by agents to get their observations & rewards.

        Args:
            agent_id: The ID of the requesting agent.

        Returns:
            A dictionary containing:
                - ready (bool): Whether the observation is ready.
                - observation (dict | None): The observation data, or None if
                not ready.
                - reward (float | None): The reward value, or None if not
                ready.
        """
        with self._rpc_calls_drained:
            feedback = self._lifecycle_feedback(agent_id)
            if feedback is not None:
                return feedback
            loggers[self.name].episode.debug(
                f"Agent {agent_id} requested observation."
            )
            gate = self._obs_gates[agent_id]
            self._rpc_calls_active += 1

        start_time_get_obs = time.perf_counter()

        acquired = False
        try:
            acquired = gate.acquire(mark=True)
            if not acquired:
                with self._rpc_calls_drained:
                    # Active RPCs keep the transition set until they drain.
                    feedback = self._lifecycle_feedback(agent_id)
                    assert (
                        feedback is not None
                    ), "A cancelled RPC must deliver lifecycle feedback"
                    return feedback
            agent_cfg = self.agents_config.agents[agent_id]

            start_fsm = time.perf_counter()
            outcome = self.fsm.on_obs_requested(agent_id)
            # Snapshot after readiness to include confirmed measurements.
            state = self.state

            log_dict = {
                "fsm_on_obs_requested_s": time.perf_counter() - start_fsm
            }
            self._log(
                logger_id=self.name,
                level="episodic",
                prefix="timing",
                values=log_dict,
            )
            # Readiness includes observation barriers and pending synchronous
            # action dispatch, including for agents using cached observations.
            if outcome.type == FSMOutcomeType.DENY:
                loggers[self.name].episode.debug(
                    f"get_obs agent={agent_id} status=denied "
                    f"({outcome.reason})"
                )
                return FlowGamesFeedback(
                    ready=False, observation=None, reward=None
                ).to_dict()

            # Async-obs agents proceed on partial obs (missing topics omitted);
            # the barrier guarantees sync agents the full spec.
            obs = self._assemble_obs(
                agent_id, agent_cfg, state, strict=not agent_cfg.async_obs
            )

            # Apply observation filters if any
            obs_filters = agent_cfg.obs_filters
            total_time_obs_filters = 0.0
            if obs_filters:
                start_time_obs_filters = time.perf_counter()
                obs = self._apply_filters(obs_filters, obs)
                total_time_obs_filters = (
                    time.perf_counter() - start_time_obs_filters
                )

            # Per-topic freshness: the FSM flags fresh topics (unshown vs shown
            # in a prior incomplete poll); any other delivered topic is a stale
            # carry-over from the last complete delivery.
            fresh_set = set(outcome.fresh or ())
            pending_set = set(outcome.pending or ())
            obs_freshness = tuple(
                (
                    topic,
                    (
                        ObsFreshness.FRESH.value
                        if topic in fresh_set
                        else (
                            ObsFreshness.PENDING.value
                            if topic in pending_set
                            else ObsFreshness.STALE.value
                        )
                    ),
                )
                for topic in sorted(obs)
                if topic in agent_cfg.obs_topics
            )

            loggers[self.name].episode.debug(
                f"get_obs agent={agent_id} "
                f"status={'complete' if outcome.complete else 'partial'}"
            )

            # Incomplete (async): deliver the partial obs and log an
            # obs-not-ready event, but do not step — no reward, video, state
            # update, or phase consume.
            if not outcome.complete:
                loggers[self.name].episode.debug(
                    f"obs not ready for {agent_id}: have {sorted(obs)}, "
                    f"need {sorted(agent_cfg.obs_topics)}"
                )
                self._log(
                    logger_id=agent_id,
                    level="episodic",
                    prefix="timing",
                    values={
                        f"{agent_id}_obs_filters_s": total_time_obs_filters,
                        f"{agent_id}_get_obs_s": time.perf_counter()
                        - start_time_get_obs,
                    },
                )
                return FlowGamesFeedback(
                    ready=True,
                    complete=False,
                    observation=obs or None,
                    reward=None,
                    obs_freshness=obs_freshness,
                    obs_counts=outcome.obs_counts,
                ).to_dict()

            # --- Complete delivery: a step (reward, logging, state update). ---
            self._append_phase_clock(obs, agent_cfg)

            # Log video frames if configured
            total_time_video_log = 0.0
            if agent_cfg.video_log:
                start_time_video_log = time.perf_counter()
                self._log_video(agent_id, obs)
                total_time_video_log = (
                    time.perf_counter() - start_time_video_log
                )

            # Compute reward
            t_reward = time.perf_counter()
            reward = self.reward_fns[agent_cfg.reward_fn](state)
            total_time_reward = time.perf_counter() - t_reward
            observation = FlowGamesFeedback(
                ready=True,
                complete=True,
                observation=obs,
                reward=reward,
                episode_started_s=self._t0_episode,
                episode_elapsed_s=(
                    None
                    if self._t0_episode is None
                    else time.monotonic() - self._t0_episode
                ),
                obs_freshness=obs_freshness,
                obs_counts=outcome.obs_counts,
            )

            # Log observation and reward metrics in goggles
            log_dict = obs.copy()
            log_dict["reward"] = float(reward)
            log_dict["cumulative_reward"] = float(
                state.agents[agent_id].cumulative_reward + reward
            )
            log_dict["running_avg_reward"] = (
                float(state.agents[agent_id].cumulative_reward + reward)
            ) / (state.agents[agent_id].n_steps + 1)
            start_sanitize_log_dict = time.perf_counter()
            sanitized_log_dict = self._sanitize_log_dict(log_dict)
            total_time_sanitize_log_dict = (
                time.perf_counter() - start_sanitize_log_dict
            )
            self._log(
                logger_id=agent_id,
                level="episodic",
                prefix=f"{agent_id}",
                values=sanitized_log_dict,
            )

            # Update agent state and reward
            with self.state_lock:
                self.state = self.state.update_agent(
                    agent_id,
                    reward=reward,
                    observation=obs,
                    n_observations=state.agents[agent_id].n_observations + 1,
                    cumulative_reward=state.agents[agent_id].cumulative_reward
                    + reward,
                )

            # Notify FSM that observation has been consumed. Async-obs agents
            # are phase-decoupled (they never sit in the obs phase), so only
            # sync agents advance here.
            if not agent_cfg.async_obs:
                start_fsm = time.perf_counter()
                outcome = self.fsm.on_obs_consumed(agent_id)
                log_dict = {
                    "fsm_on_obs_consumed_s": time.perf_counter() - start_fsm
                }
                self._log(
                    logger_id=self.name,
                    level="episodic",
                    prefix="timing",
                    values=log_dict,
                )
                if outcome.type == FSMOutcomeType.DENY:
                    # This should never happen unless env/FSM are out of sync
                    loggers[self.name].episode.error(
                        f"The observation should not be consumed: "
                        f"{outcome.reason}."
                    )

            # Log timing metrics
            log_dict = {
                f"{agent_id}_obs_filters_s": total_time_obs_filters,
                f"{agent_id}_reward_fn_s": total_time_reward,
                f"{agent_id}_video_log_s": total_time_video_log,
                f"{agent_id}_sanitize_log_dict_s": total_time_sanitize_log_dict,
                f"{agent_id}_get_obs_s": time.perf_counter()
                - start_time_get_obs,
            }
            self._log(
                logger_id=agent_id,
                level="episodic",
                prefix="timing",
                values=log_dict,
            )

            return observation.to_dict()

        finally:
            if acquired:
                gate.release()
            # Decrement active RPC calls and notify if drained
            with self._rpc_calls_drained:
                self._rpc_calls_active -= 1
                if self._rpc_calls_active == 0 and (
                    self._episode_transition.is_set() or self._closing.is_set()
                ):
                    self._rpc_calls_drained.notify_all()

    def on_topic(self, topic: str, data: Any) -> bool:
        """Callback to handle incoming topic messages.

        Args:
            topic: The topic name.
            data: The data payload.

        Returns:
            True if the value was accepted and stored in latest measurements
            (making it
            available for agents); False if the value was rejected and not
            stored.
        """
        with self._rpc_calls_drained:
            active = not (
                self._episode_transition.is_set() or self._closing.is_set()
            )
            if active:
                self._rpc_calls_active += 1
        try:
            return self._on_topic(topic, data, active=active)
        finally:
            if active:
                with self._rpc_calls_drained:
                    self._rpc_calls_active -= 1
                    if self._rpc_calls_active == 0:
                        self._rpc_calls_drained.notify_all()

    def _on_topic(self, topic: str, data: Any, *, active: bool) -> bool:
        log = loggers[self.name]
        logger = log.episode if active else log.summary
        logger.debug(f"Received data from topic {topic}")

        # Apply topic filters if configured
        if topic in self.topic_filters:
            filter_fn = self.topic_filters[topic]
            original_data = data
            data = filter_fn(data)
            logger.debug(
                f"Applied filters on topic '{topic}': {original_data} -> {data}"
            )

        # Stamp the arrival before any early return: the data-collection
        # timeout reports the age of the last message, so a message
        # consumed by a collection (or dropped in a transition) must
        # still count as received.
        now = time.perf_counter()
        topic_lock = self._last_on_topic_time_locks[topic]
        with topic_lock:
            last_on_topic_time = self._last_on_topic_time[topic]
            self._last_on_topic_time[topic] = now

        # A captured callback remains safe if reset unregisters it meanwhile.
        callback = getattr(self, "_data_collection_callbacks", {}).get(topic)
        if callback is not None:
            callback(data)
            return False

        # Reset collectors still receive data while episode logging is paused.
        if not active or self._episode_transition.is_set():
            logger.debug(
                f"Ignoring topic data outside the active episode: {topic}"
            )
            return False

        metric_name = topic.strip("/").replace("/", "_")
        start_on_topic = time.perf_counter()

        timing_log_dict: dict[str, float] = {}
        if last_on_topic_time is not None:
            timing_log_dict[f"dt_on_{metric_name}_s"] = now - last_on_topic_time

        # Update latest measurements
        with self.state_lock:
            self.state = self.state.update_latest_measure(
                measure_name=topic, value=data, received_at=now
            )

        # Component nodes already own statistics and full-payload logging for
        # image/flow arrays. Keep every scalar/mapping sample here, but avoid
        # recomputing duplicate reductions on the transport callback path.
        if self._should_log_measurement(data):
            log_dict = {metric_name: data}
            start_sanitize_log_dict = time.perf_counter()
            sanitized_log_dict = self._sanitize_log_dict(log_dict)
            timing_log_dict[f"sanitize_on_{metric_name}_s"] = (
                time.perf_counter() - start_sanitize_log_dict
            )
            self._log(
                logger_id=self.name,
                level="episodic",
                prefix="measurements",
                values=sanitized_log_dict,
            )

        # Notify FSM of received observation
        start_fsm = time.perf_counter()
        outcomes = self.fsm.on_observation_received(topic)
        timing_log_dict["fsm_on_observation_received_s"] = (
            time.perf_counter() - start_fsm
        )
        timing_log_dict[f"on_{metric_name}_s"] = (
            time.perf_counter() - start_on_topic
        )
        self._log(
            logger_id=self.name,
            level="episodic",
            prefix="timing",
            values=timing_log_dict,
        )

        # Log which agents have observations ready
        for outcome in outcomes:
            logger.debug(f"Observation ready for agent {outcome.agent_id}")

        return True

    def on_info(self, msg: dict[str, Any]) -> None:
        """Callback to handle incoming info messages.

        Args:
            msg: The info message.

        """
        logger = loggers[self.name].summary
        msg_info = FlowGamesInfo.from_dict(msg)
        if msg_info.node_id not in self.state.component_status:
            logger.warning(
                f"Received info message from unknown node_id "
                f"'{msg_info.node_id}': {msg_info}"
            )
            return
        if self.state.component_status[msg_info.node_id].state in (
            "terminated",
            "fatal",
            "error",
        ):
            state = self.state.component_status[msg_info.node_id].state
            logger.warning(
                f"Received info message from node_id '{msg_info.node_id}' in "
                f"state '{state}'."
            )
            return
        logger.info(
            f"Component {msg_info.node_id} is in state {msg_info.state}"
        )
        if msg_info.error_message:
            logger.error(
                f"Component {msg_info.node_id} reported fatal error: "
                f"{msg_info.error_message}"
            )
        with self.state_lock:
            self.state = self.state.set_component_status(
                msg_info.node_id,
                ComponentStatus(
                    state=msg_info.state, error_message=msg_info.error_message
                ),
            )
        if msg_info.state == "fatal":
            logger.error(
                f"Fatal component error in node_id '{msg_info.node_id}', "
                f"requesting env shutdown"
            )
            self.request_shutdown(wait=False)

    def _log(
        self,
        *,
        logger_id: str,
        level: Literal["summary", "episodic"],
        prefix: str,
        values: dict[str, Any],
    ) -> None:
        """Log a dictionary of values to the appropriate logger.

        Dispatches per-type handling based on the value type.

        Args:
            logger_id: The ID of the logger to use (either env name or
                agent id).
            level: Whether to log to the summary or episodic logger.
            prefix: Prefix for the log.
            values: A dictionary mapping topic names to their values to be
                logged.
        """
        state = self.log_state[logger_id]
        log_time = time.perf_counter()

        level_cfg = {
            "summary": (
                loggers[logger_id].summary,
                "summary_step",
            ),
            "episodic": (
                loggers[logger_id].episode,
                "episodic_step",
            ),
        }

        logger, step_attr = level_cfg[level]
        if level == "summary":
            start_time = self._t0_general
        else:
            if self._t0_episode is None:
                raise RuntimeError(
                    "Episodic logging requested before episode start time was "
                    "initialized."
                )
            start_time = self._t0_episode
        custom_step = {"time": log_time - start_time}

        with state.lock:
            step = getattr(state, step_attr) + 1
            setattr(state, step_attr, step)

            logger.dictionary(
                name=prefix,
                data=values,
                step=step,
                custom_step=custom_step,
            )

    def _log_lifecycle_banner(
        self,
        title: str,
        *,
        border_char: str = "=",
    ) -> None:
        """Log a visible lifecycle banner on a fresh line in general logs."""
        logger = loggers[self.name].summary
        text = f"{self.name} | {title.strip().upper()}"
        width = max(36, len(text) + 8)
        border = border_char * width
        centered_text = f"{text:^{width}}"
        logger.info(f"\n{border}\n{centered_text}\n{border}")

    def _reset_video_buffer(
        self,
        *,
        video_buffers: dict[str, np.ndarray],
        video_frame_index: dict[str, int],
        topic: str,
    ) -> None:
        """Reset the per-topic video buffer + index.

        Args:
            video_buffers: The dictionary of video buffers for the agent.
            video_frame_index: The dictionary of current frame indices for each
            topic.
            topic: The topic for which to reset the buffer and index.
        """
        buf = video_buffers.get(topic)
        if buf is None:
            video_frame_index.pop(topic, None)
            return

        video_frame_index[topic] = 0
        buf.fill(0)

    def _log_video(self, agent_id: str, obs: dict[str, Any]) -> None:
        """Logs video frames for a given agent.

        Args:
            agent_id: The ID of the agent for which to log video frames.
            obs: The observation dictionary containing the frames.
        """
        agent_cfg = self.agents_config.agents[agent_id]
        agent_logger = loggers[agent_id].episode
        env_logger = loggers[self.name].episode

        agent_lock = self.log_state[agent_id].lock
        video_buffers = self.video_buffers[agent_id]
        video_frame_index = self.video_frame_index[agent_id]

        for topic, spec in agent_cfg.video_log.items():
            try:
                if topic not in obs:
                    raise ValueError(
                        f"Observation does not contain video topic '{topic}' "
                        f"for agent '{agent_id}'."
                    )
                if topic not in video_buffers:
                    raise ValueError(
                        f"Video buffer not initialized for topic '{topic}' "
                        f"(agent '{agent_id}')."
                    )

                frame = obs[topic]  # (H,W) or (H,W,C)
                if spec.transform is not None:
                    frame = spec.transform(frame)

                buf = video_buffers[topic]
                out_shape = buf.shape[1:]  # per-frame shape (H,W) or (H,W,C)
                frame_np = prepare_video(
                    frame, out_shape=out_shape, topic=topic
                )

                idx = video_frame_index.get(topic, 0)

                # Guard against invalid index due to previous errors; reset if
                # out of bounds.
                if idx < 0 or idx >= buf.shape[0]:
                    env_logger.warning(
                        f"Video frame index {idx} out of bounds for topic "
                        f"'{topic}' (agent '{agent_id}'), resetting buffer"
                        " and index."
                    )
                    self._reset_video_buffer(
                        video_buffers=video_buffers,
                        video_frame_index=video_frame_index,
                        topic=topic,
                    )
                    idx = 0

                buf[idx] = frame_np
                idx += 1
                video_frame_index[topic] = idx

                # Flush if full
                if idx >= buf.shape[0]:
                    with agent_lock:
                        self.log_state[agent_id].episodic_step += 1
                        name = (
                            f"{agent_id}{topic}"
                            if topic.startswith("/")
                            else f"{agent_id}/{topic}"
                        )
                        fps = spec.fps
                        fmt = spec.format
                        video = np.ascontiguousarray(
                            np.transpose(buf, (0, 3, 1, 2))
                        )  # (F,C,H,W), C-contiguous
                        env_logger.info(
                            f"Logging video for agent '{agent_id}', topic "
                            f"'{topic}' with shape {video.shape}."
                        )
                        agent_logger.video(
                            video,
                            step=self.log_state[agent_id].episodic_step,
                            name=name,
                            fps=fps,
                            format=fmt,
                        )
                    self._reset_video_buffer(
                        video_buffers=video_buffers,
                        video_frame_index=video_frame_index,
                        topic=topic,
                    )

            except Exception as e:
                # Reset to avoid repeated failures on a bad state.
                self._reset_video_buffer(
                    video_buffers=video_buffers,
                    video_frame_index=video_frame_index,
                    topic=topic,
                )
                env_logger.warning(
                    f"Video logging failed for agent={agent_id}, "
                    f"topic={topic}: {type(e).__name__}: {e}"
                )

    def _log_episode_scores(self) -> None:
        """Log end-of-episode agent metrics, including average episode score.

        Logs:
            - n_steps: Number of steps taken by the agent in the episode
            - cumulative_reward: Total reward accumulated by the agent in the
            episode
            - score: Average reward over all steps in the episode

        Notes:
            - score is defined as cumulative_reward / n_steps.
            - If n_steps == 0, score is logged as 0.0.
        """
        with self.state_lock:
            agent_stats = {
                agent_id: (agent_state.n_steps, agent_state.cumulative_reward)
                for agent_id, agent_state in self.state.agents.items()
            }

        for agent_id, (n_steps, cumulative_reward) in agent_stats.items():
            score = float(cumulative_reward / n_steps) if n_steps > 0 else 0.0
            log_dict = {
                "n_steps": n_steps,
                "cumulative_reward": cumulative_reward,
                "score": score,
            }
            self._log(
                logger_id=agent_id,
                level="summary",
                prefix=f"{agent_id}",
                values=log_dict,
            )

    def _reset_and_log_agents(self) -> None:
        """Log agent metrics and reset their state for the new episode.

        Logs:
            - n_steps: Number of steps taken by the agent in the episode
            - cumulative_reward: Total reward accumulated by the agent in the
            episode
            - score: Average reward over all steps in the episode

        Resets:
            - action, pending_action: Cleared
            - observation: Reset to empty dict
            - reward: Reset to 0.0
            - video logging buffers and frame indices
        """
        logger = loggers[self.name].summary

        self._log_episode_scores()

        for agent_id, _ in self.state.agents.items():
            # Reset agent state for new episode
            with self.state_lock:
                self.state = self.state.update_agent(
                    agent_id,
                    action=None,
                    pending_action=None,
                    observation={},
                    n_observations=0,
                    reward=0.0,
                    n_steps=0,
                    cumulative_reward=0.0,
                    cycle_start_time=None,
                )

            # Reset video logging buffers for this agent
            agent_cfg = self.agents_config.agents[agent_id]
            for topic in agent_cfg.video_log.keys():
                self._reset_video_buffer(
                    video_buffers=self.video_buffers[agent_id],
                    video_frame_index=self.video_frame_index[agent_id],
                    topic=topic,
                )

        logger.info("Agent states reset for new episode.")

    def _finish_episode_scopes(self) -> None:
        """Finalize episodic runs after callbacks and episode scores drain."""
        if self._t0_episode is None:
            return
        self._t0_episode = None
        for node_id in (self.name, *self.agents_config.agents):
            gg.finish_scope(
                f"flowgames.episode{self.current_episode_number}.{node_id}"
            )

    def _update_episodic_loggers(self) -> None:
        """Update episodic loggers to use the current episode number.

        This should be called when advancing to a new episode to ensure
        the episodic loggers are scoped to the current episode.
        """
        logger = loggers[self.name].summary

        logger.info(
            f"Updating episodic loggers to episode "
            f"{self.current_episode_number}."
        )

        # Update environment episodic logger
        loggers[self.name] = Loggers(
            loggers[self.name].summary,  # keep summary logger
            gg.get_logger(
                f"flowgames.episode{self.current_episode_number}.{self.name}",
                scope=f"flowgames.episode{self.current_episode_number}.{self.name}",
                with_metrics=True,
                config_wandb={"node_id": self.name, "type": "episodes"},
            ),
        )

        # Update agent episodic loggers
        for agent_id in self.agents_config.agents.keys():
            loggers[agent_id] = Loggers(
                loggers[agent_id].summary,  # keep summary logger
                gg.get_logger(
                    f"flowgames.episode{self.current_episode_number}.{agent_id}",
                    scope=f"flowgames.episode{self.current_episode_number}.{agent_id}",
                    with_metrics=True,
                    config_wandb={"node_id": agent_id, "type": "episodes"},
                ),
            )

        # Reset episodic step counters for all loggers (env + agents)
        for key in self.log_state.keys():
            self.log_state[key].episodic_step = 0

        logger.info(
            f"Episodic loggers updated for episode "
            f"{self.current_episode_number}."
        )

    def _init_loggers(self) -> None:
        """Initialize loggers for the environment and agents."""
        # Create goggles loggers

        loggers[self.name] = Loggers(
            gg.get_logger(
                f"flowgames.summary.{self.name}",
                scope=f"flowgames.summary.{self.name}",
                with_metrics=True,
                config_wandb={"node_id": self.name, "type": "summary"},
            ),
            gg.get_logger(
                f"flowgames.episode{self.first_episode_number}.{self.name}",
                scope=f"flowgames.episode{self.first_episode_number}.{self.name}",
                with_metrics=True,
                config_wandb={"node_id": self.name, "type": "episodes"},
            ),
        )

        for agent_id in self.agents_config.agents.keys():
            loggers[agent_id] = Loggers(
                gg.get_logger(
                    f"flowgames.summary.{agent_id}",
                    scope=f"flowgames.summary.{agent_id}",
                    with_metrics=True,
                    config_wandb={"node_id": agent_id, "type": "summary"},
                ),
                gg.get_logger(
                    f"flowgames.episode{self.first_episode_number}.{agent_id}",
                    scope=f"flowgames.episode{self.first_episode_number}.{agent_id}",
                    with_metrics=True,
                    config_wandb={"node_id": agent_id, "type": "episodes"},
                ),
            )

        # The environment is the only attach point for the flowgames scope's
        # W&B handler: a second one is a second W&B run receiving every event.
        # Experiment entry points contribute their run-identifying fields via
        # ``wandb_extras`` instead of attaching a handler of their own.
        #
        # The name is a constructor argument because goggles serializes the
        # handler to the bus process and rebuilds it from those arguments
        # alone. Handler draining and finalization belong to ``gg.finish()``
        # (and its atexit backstop), after every producer has disconnected.
        self._wandb_handler_name: str | None = None
        if self.use_wandb:
            self._wandb_handler_name = f"flowgames_wandb_{self.name}"
            gg.attach(
                gg.WandBHandler(
                    name=self._wandb_handler_name,
                    project=WANDB_PROJECT,
                    console_scopes=[f"flowgames.summary.{self.name}"],
                    system_metrics_scopes=[f"flowgames.summary.{self.name}"],
                    config={
                        "experiment": self.experiment,
                        "training_run": self.training_run_name,
                        **self.wandb_extras,
                    },
                ),
                scopes=["flowgames"],
            )

        # Console output is independent of W&B: the node reports on stdout
        # whether or not metrics are also streamed to a W&B run.
        attach_console()

        # Step counter and lock
        self.log_state = {
            key: LoggingState() for key in loggers.keys()
        }  # key -> [summary_step, episodic_step]

    def _init_video_logging(self) -> None:
        """Initialize per-agent video logging buffers and counters."""
        self.video_buffers: dict[str, dict[str, np.ndarray]] = {}
        self.video_frame_index: dict[str, dict[str, int]] = {}

        for agent_id, agent_cfg in self.agents_config.agents.items():
            self.video_buffers[agent_id] = {}
            self.video_frame_index[agent_id] = {}

            for topic, spec in agent_cfg.video_log.items():
                frame_shape = tuple(spec.frame_shape)

                if len(frame_shape) == 2:
                    height, width = frame_shape
                    channels = 1
                else:
                    height, width, channels = frame_shape

                self.video_buffers[agent_id][topic] = np.zeros(
                    (spec.num_frames, height, width, channels),
                    dtype=np.uint8,
                )
                self.video_frame_index[agent_id][topic] = 0

    def _new_episode_worker(self) -> None:
        """Wait for new episode requests and perform clean transitions.

        This worker runs in a background thread to avoid deadlocks that
        would occur if new_episode() was called directly from an RPC
        handler (_apply_action).
        """
        logger = loggers[self.name].summary
        logger.debug(
            "New episode worker started, waiting for episode transition "
            "requests."
        )

        while True:
            self._new_episode_requested.wait()

            # Check if we're shutting down; if so, exit the worker
            if self._shutdown_requested.is_set():
                logger.debug("Shutdown requested, exiting new episode worker.")
                break

            try:
                logger.debug(
                    "New episode transition requested, executing new_episode()."
                )
                self.new_episode()
            except Exception as e:
                self._lifecycle_error = str(e)
                logger.error(
                    "Exception in new_episode worker; requesting bounded "
                    f"shutdown: {e}"
                )
                self.request_shutdown(wait=False)
            finally:
                # Clear the flag at the end to catch any requests that came in
                # during execution
                self._new_episode_requested.clear()

    def _episode_running(self) -> bool:
        """Whether an episode is live (started and not in transition)."""
        return (
            self._t0_episode is not None
            and not self._episode_transition.is_set()
        )

    def _on_clock_budget_exhausted(self) -> None:
        """Request a new episode when the clock's tick budget runs out."""
        with self._rpc_calls_drained:
            if self._closing.is_set() or not self._episode_running():
                return
            loggers[self.name].episode.info(
                f"Episode tick budget ({self.max_steps_per_episode}) reached. "
                f"Requesting new episode."
            )
            self._new_episode_requested.set()

    def _shutdown_worker(self) -> None:
        """Wait for a shutdown request and perform a clean env shutdown."""
        logger = loggers[self.name].summary
        logger.debug("Shutdown worker started, waiting for shutdown request.")

        self._shutdown_requested.wait()

        # Ensure shutdown runs only once
        if self._shutdown_completed.is_set():
            return

        logger.info("Shutdown requested--starting environment teardown.")
        try:
            self.close()
        except Exception as e:
            logger.error(f"Exception during environment shutdown: {e}")
        finally:
            # Do not queue a handler DETACH here. The shared goggles host may
            # already be finalizing after the component clients disconnected;
            # gg.finish() owns the ordered drain and handler close lifecycle.
            self._shutdown_completed.set()

    def finish_run(self) -> None:
        """Request normal shutdown when an agent has completed its run.

        This RPC ends the whole run. Agents must continue polling until they
        receive ``run_done`` so shutdown can acknowledge delivery.
        """
        self.request_shutdown(wait=False)

    def request_shutdown(
        self, *, wait: bool = False, timeout: float | None = None
    ) -> None:
        """Request a clean environment shutdown.

        Args:
            wait: If True, block until shutdown is completed.
            timeout: Optional timeout when waiting.
        """
        logger = loggers[self.name].summary
        logger.debug("request_shutdown called.")

        with self._rpc_calls_drained:
            if not self._shutdown_requested.is_set():
                logger.info("Shutdown requested via request_shutdown().")
                self._shutdown_requested.set()

        if wait:
            logger.info("Waiting for shutdown to complete.")
            self._shutdown_completed.wait(timeout=timeout)

    def is_shutdown_complete(self) -> bool:
        """Check if the environment shutdown is fully complete.

        Returns:
            bool: True if shutdown has completed, False otherwise.
        """
        return self._shutdown_completed.is_set()

    def wait_for_shutdown(self, timeout: float | None = None) -> bool:
        """Wait for the environment to fully shut down.

        Args:
            timeout: Optional timeout in seconds to wait. If None, waits
            indefinitely.

        Returns:
            bool: True if shutdown completed within the timeout, False if
            timeout was reached.
        """
        return self._shutdown_completed.wait(timeout=timeout)
