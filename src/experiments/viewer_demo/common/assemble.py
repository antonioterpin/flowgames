"""Assemble and run the viewer demo from a list of component specs.

This module is setup-agnostic: ``setup_v0`` / ``setup_v1`` describe their nodes
as :class:`ComponentSpec` / :class:`AgentSpec` values and call :func:`run_demo`.
The wiring (network, env config, agents, launcher registry) is built here so the
per-setup code stays a thin description of *what* runs, not *how* it is wired.
"""

from __future__ import annotations

import gc
import os
import signal
import socket
import time
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import goggles as gg
import psutil
from tinyros import TinyNetworkConfig

from experiments.shared.agents.sine import launch_sine_agent
from flowgames.actuation.actuator_launcher import launch_actuator
from flowgames.agents.types import AgentConfig, AgentsConfig
from flowgames.environment.env import FlowGamesEnvironment
from flowgames.logging import attach_console
from flowgames.torque.torque_sensor_launcher import launch_torque_sensor
from flowgames.vision.camera_launcher import launch_camera

# Shared info/lifecycle topic. The env forces every component onto its own
# info_topic (see FlowGamesEnvironment._create_process), so this is the single
# value the env subscribes to for "ready"/"fatal"/"terminated" messages.
INFO_TOPIC = "system.info"

# Viewer pull-rate headroom over the fastest topic: the env's freshness
# protocol delivers at most one fresh sample per poll, so the measured topic
# rate is capped by the pull rate; the margin absorbs poll-gap jitter.
PULL_HEADROOM = 1.6

# Topic the env publishes the *orchestration* command to, per component (reset /
# start_episode); distinct from the agent action topic below.
_CMD_SUFFIX = "/cmd"


def _cmd_topic(name: str) -> str:
    """Orchestration-command topic the env publishes to component ``name``."""
    return f"/{name}{_CMD_SUFFIX}"


def _obs_cb(topic: str) -> str:
    """Env-side callback name for an observation topic (must be unique)."""
    return "on" + "".join(c if c.isalnum() else "_" for c in topic)


# Launcher registry: every launch_fn_name a component/agent spec may reference.
LAUNCHER_FNS: dict[str, Any] = {
    "launch_camera": launch_camera,
    "launch_actuator": launch_actuator,
    "launch_torque_sensor": launch_torque_sensor,
    "launch_sine_agent": launch_sine_agent,
}


def zero_reward(_state: Any) -> float:
    """Reward used by the demo: the run streams, it does not optimize."""
    return 0.0


REWARD_FNS: dict[str, Any] = {"zero_reward": zero_reward}


@dataclass
class ComponentSpec:
    """One bus node the env orchestrates (vision, actuator, or torque).

    Attributes:
        name: Node name; also the process-config key and the network node.
        type: Component category passed to the env (``"vision"``,
            ``"actuator"``, ``"torque"``).
        launch_fn_name: Key into :data:`LAUNCHER_FNS`.
        config: Component config dict (the env injects ``name``/``info_topic``/
            ``command_topic``/``first_episode_number``/``run_start_time``).
        port: TinyROS port for the node.
        data_topics: Topics this node publishes (used for viewer taps).
        action_topic: Agent action topic the env publishes to this node, or
            ``None`` if the node takes no agent action.
        action_cb: Node callback that receives the action.
        observe_topics: Subset of ``data_topics`` (values) the env subscribes
            to so they are available as agent observations.
    """

    name: str
    type: str
    launch_fn_name: str
    config: dict[str, Any]
    port: int
    data_topics: dict[str, str] = field(default_factory=dict)
    action_topic: str | None = None
    action_cb: str = "on_actuation_command"
    observe_topics: list[str] = field(default_factory=list)


@dataclass
class AgentSpec:
    """An agent on the env RPC plane (a controller, or the async viewer).

    Attributes:
        agent_id: Agent identifier (also its process-config key).
        config: Agent config (controller params, or viewer_config/poll_hz).
        obs_spec: Observation topics the env must deliver before each step.
        is_async: Register as async on obs and actions: excluded from the sync
            barriers, takes anything that has arrived, never blocks other
            agents. The viewer (a non-acting monitor) is one such use case.
        launch_fn_name: Launcher key override (default ``launch_sine_agent``).
    """

    agent_id: str
    config: dict[str, Any]
    obs_spec: list[str] = field(default_factory=list)
    is_async: bool = False
    launch_fn_name: str | None = None


def _build_network(
    components: list[ComponentSpec],
    env_name: str,
    env_port: int,
) -> dict[str, Any]:
    """Build the raw network dict (nodes + connections) for the demo."""
    nodes: dict[str, Any] = {env_name: {"host": "localhost", "port": env_port}}
    connections: dict[str, Any] = {env_name: {}}

    for comp in components:
        nodes[comp.name] = {"host": "localhost", "port": comp.port}
        # env -> component: orchestration command (reset/start_episode).
        connections[env_name][_cmd_topic(comp.name)] = [
            {"actor": comp.name, "cb_name": "on_cmd"}
        ]
        # env -> component: agent action (optional).
        if comp.action_topic is not None:
            connections[env_name][comp.action_topic] = [
                {"actor": comp.name, "cb_name": comp.action_cb}
            ]
        # component -> env: lifecycle info, plus each published data topic
        # (declared so the publisher is known; the viewer taps these later).
        comp_conns: dict[str, list[dict[str, str]]] = {
            INFO_TOPIC: [{"actor": env_name, "cb_name": "on_info"}]
        }
        for topic in comp.data_topics.values():
            subs: list[dict[str, str]] = []
            if topic in comp.observe_topics:
                subs.append({"actor": env_name, "cb_name": _obs_cb(topic)})
            comp_conns[topic] = subs
        connections[comp.name] = comp_conns

    return {"nodes": nodes, "connections": connections}


def _build_env_config(
    components: list[ComponentSpec],
    env_name: str,
    experiment: str,
    training_run_name: str,
    max_episodes: int | None = None,
    max_steps_per_episode: int | None = None,
    reset_spec: list | None = None,
) -> dict[str, Any]:
    """Build the env config (defaults: zero reward, no resets, run forever)."""
    return {
        "env_node_name": env_name,
        "command_topics": {c.name: _cmd_topic(c.name) for c in components},
        "reset_spec": reset_spec if reset_spec is not None else [],
        "info_topic": INFO_TOPIC,
        "first_episode_number": 0,
        "experiment": experiment,
        "training_run_name": training_run_name,
        # Off by default (the demo just streams); opt in to W&B so the
        # timing/dt metrics also land in the flowgames W&B project.
        "use_wandb": os.environ.get("FLOWGAMES_USE_WANDB", "").lower()
        in ("1", "true", "yes"),
        "max_episodes": max_episodes,
        "max_steps_per_episode": max_steps_per_episode,
    }


def _build_agents_config(agents: list[AgentSpec]) -> AgentsConfig:
    """Build the AgentsConfig (single, unsynchronized sine agent by default)."""
    return AgentsConfig(
        obs_barrier=False,
        env_agent_rpc_port=2222,
        env_agent_server_name="flowgames_viewer_demo",
        agents={
            spec.agent_id: AgentConfig(
                obs_spec=list(spec.obs_spec),
                reward_fn="zero_reward",
                async_obs=spec.is_async,
                async_actions=spec.is_async,
            )
            for spec in agents
        },
    )


def _build_process_configs(
    components: list[ComponentSpec],
    agents: list[AgentSpec],
) -> dict[str, dict[str, Any]]:
    """Build process_configs for components (started first) and agents."""
    procs: dict[str, dict[str, Any]] = {}
    for comp in components:
        procs[comp.name] = {
            "type": comp.type,
            "launch_fn_name": comp.launch_fn_name,
            "config": dict(comp.config),
        }
    for spec in agents:
        procs[spec.agent_id] = {
            "type": "agent",
            "launch_fn_name": spec.launch_fn_name or "launch_sine_agent",
            "config": {"agent_id": spec.agent_id, **spec.config},
        }
    return procs


def _add_viewer_agent(
    components: list[ComponentSpec],
    agents: list[AgentSpec],
    viewer_config: str | dict[str, Any],
) -> tuple[list[ComponentSpec], list[AgentSpec]]:
    """Register the viewer as an async, non-acting agent.

    Subscribes the env to each viewer topic a component publishes (via
    ``observe_topics``); env-published topics (the action) need none.
    """
    # the viewer pulls in flask/cv2; import only when wiring the viewer
    from flowgames.viewer.app import build_stream_config  # noqa: PLC0415

    cfg = (
        gg.load_configuration(viewer_config)
        if isinstance(viewer_config, str)
        else viewer_config
    )
    stream_cfg = build_stream_config(cfg)
    obs_topics = sorted(stream_cfg.topics)

    published = {
        topic: comp
        for comp in components
        for topic in comp.data_topics.values()
    }
    for topic in obs_topics:
        comp = published.get(topic)
        if comp is not None and topic not in comp.observe_topics:
            comp.observe_topics.append(topic)

    image_topics = {s.topic for s in stream_cfg.streams if s.kind == "image"}
    disp_shape = list(cfg.get("image_obs_shape", (96, 96)))
    for comp in components:
        if image_topics & set(comp.data_topics.values()):
            comp.config["image_display_shape"] = disp_shape

    viewer_agent = AgentSpec(
        agent_id="viewer",
        config={"viewer_config": viewer_config},
        obs_spec=obs_topics,
        is_async=True,
        launch_fn_name="launch_viewer_agent",
    )
    return components, [*agents, viewer_agent]


def _collect_ports(
    network: dict[str, Any],
    agents_config: AgentsConfig,
    viewer_config: str | dict[str, Any] | None,
) -> dict[int, str]:
    """Map every port the demo will bind to a human label (for diagnostics)."""
    ports: dict[int, str] = {
        int(node["port"]): name
        for name, node in network.get("nodes", {}).items()
    }
    ports[int(agents_config.env_agent_rpc_port)] = "agent RPC"
    if viewer_config is not None:
        cfg = (
            gg.load_configuration(viewer_config)
            if isinstance(viewer_config, str)
            else viewer_config
        )
        ports[int(cfg.get("port", 9925))] = "viewer HTTP"
    return ports


def _occupied_ports(ports: dict[int, str]) -> list[int]:
    """Return the ports with a *live listener*, by trying to bind each one.

    We set ``SO_REUSEADDR`` exactly like portal's server (server_socket.py), so
    this matches what the real component servers tolerate: a live listener
    still fails (two listeners are never allowed), but a lingering ``TIME_WAIT``
    socket from a previous run -- which portal binds straight over -- does not
    count as occupied. Without ``SO_REUSEADDR`` the check false-positives on
    ``TIME_WAIT`` (kernel-owned, no process), blocking a perfectly fine start.
    """
    busy: list[int] = []
    for port in sorted(ports):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("0.0.0.0", port))
        except OSError:
            busy.append(port)
        finally:
            sock.close()
    return busy


def _preflight_ports(ports: dict[int, str]) -> None:
    """Abort before spawning anything if a port the demo needs is taken.

    Without this the env spawns component processes that each crash on
    ``bind()`` with a noisy traceback. A taken port almost always means an
    orphaned process from a previous run (e.g. one killed with ``kill -9``,
    which skips the graceful teardown), so we point at the exact fix.

    Raises:
        SystemExit: If any required port is already in use.
    """
    busy = _occupied_ports(ports)
    if not busy:
        return
    listing = "\n".join(f"  - {p} ({ports[p]})" for p in busy)
    kill_cmd = (
        "for p in "
        + " ".join(str(p) for p in busy)
        + "; do pids=$(lsof -ti tcp:$p); "
        '[ -n "$pids" ] && kill -9 $pids; done'
    )
    raise SystemExit(
        f"Cannot start: {len(busy)} port(s) already in use:\n{listing}\n\n"
        "This is usually an orphaned process from a previous run. Free them "
        f"with:\n\n  {kill_cmd}\n"
    )


def run_demo(
    components: list[ComponentSpec],
    agents: list[AgentSpec],
    *,
    viewer_config: str | dict[str, Any] | None = None,
    env_name: str = "env",
    env_port: int = 2000,
    experiment: str = "viewer_demo",
    training_run_name: str | None = None,
    max_episodes: int | None = None,
    max_steps_per_episode: int | None = None,
    reset_spec: list | None = None,
) -> None:
    """Wire the network + env and run the demo until interrupted.

    Args:
        components: Bus nodes the env orchestrates.
        agents: Sine agents commanding the components.
        viewer_config: Viewer config path/dict to tap the bus, or ``None``.
        env_name: Environment node name.
        env_port: Environment node TinyROS port.
        experiment: Experiment name (logging).
        training_run_name: Run name (logging); defaults to a timestamp.
        max_episodes: End the run after this many episodes (None = unbounded).
        max_steps_per_episode: Agent steps per episode (None = unbounded).
        reset_spec: Reset steps run at each episode transition (e.g. an
            env-local sleep as an inter-episode gap); None = no resets.
    """
    # Assembly adds viewer observation topics and display settings to component
    # specs.  Isolate those mutations from caller-owned templates while the
    # input graph still contains only dataclasses and configuration containers.
    components, agents = deepcopy((components, agents))

    # Resolve the run identity once so the on-disk log dir and the logged
    # training-run name match. Every run leaves an inspectable JSONL log under
    # results/viewer_demo/<run>/ (no W&B account needed); set
    # FLOWGAMES_USE_WANDB=true to additionally stream to W&B.
    run_name = training_run_name or time.strftime("%Y%m%d-%H%M%S")
    results_dir = Path("results") / "viewer_demo" / run_name
    results_dir.mkdir(parents=True, exist_ok=True)

    attach_console(scopes=["flowgames", "experiments"])
    gg.attach(
        gg.LocalStorageHandler(path=results_dir, name="jsonl"),
        scopes=["flowgames", "experiments"],
    )

    if viewer_config is not None:
        # the viewer pulls in flask/cv2; import only when wiring the viewer
        from flowgames.viewer.app import (  # noqa: PLC0415
            launch_viewer_agent,
        )

        LAUNCHER_FNS["launch_viewer_agent"] = launch_viewer_agent
        components, agents = _add_viewer_agent(
            components, agents, viewer_config
        )

    network = _build_network(components, env_name, env_port)
    process_configs = _build_process_configs(components, agents)

    network_config = TinyNetworkConfig.load_from_config(config=network)
    env_config = _build_env_config(
        components,
        env_name,
        experiment,
        run_name,
        max_episodes=max_episodes,
        max_steps_per_episode=max_steps_per_episode,
        reset_spec=reset_spec,
    )
    agents_config = _build_agents_config(agents)

    # Every port the demo binds (nodes + agent RPC + viewer HTTP). Used both to
    # fail fast if one is taken and to guarantee they are freed on teardown.
    ports = _collect_ports(network, agents_config, viewer_config)
    _preflight_ports(ports)

    env = FlowGamesEnvironment(
        config=env_config,
        agents_config=agents_config,
        network_config=network_config,
        process_configs=process_configs,
        launcher_fns=LAUNCHER_FNS,
        reward_fns=REWARD_FNS,
    )

    # SIGTERM behaves like Ctrl-C so a `kill` unwinds cleanly through the
    # finally below (otherwise component/viewer processes are orphaned).
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)

    try:
        env.setup()
        # Freeze the warmed heap so periodic gen2 GC never rescans it.
        gc.collect()
        gc.freeze()
        env.wait_for_shutdown()
    except KeyboardInterrupt:
        pass
    finally:
        # Ignore further interrupts so teardown always runs to completion --
        # impatient repeated Ctrl-C must not abort the reap below.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            env.request_shutdown(wait=True, timeout=30.0)
        finally:
            # Force-kill every process the env spawned (and its tree). The
            # cooperative "stop" can miss a node still starting up, and is
            # never sent to the viewer. Lingering TIME_WAIT sockets on the
            # ports are harmless -- portal's servers bind over them.
            try:
                _force_kill_spawned(env)
            finally:
                # Always finish goggles last, even if reaping raised: this is
                # what drains the bus and flushes/finalizes the W&B run(s).
                gg.finish()


def _force_kill_spawned(env: FlowGamesEnvironment) -> None:
    """Force-kill every process the env spawned (and its whole tree).

    Belt and suspenders: call ``portal.Process.kill()`` (its own bookkeeping)
    AND SIGKILL the recorded OS pid + descendants directly via psutil. We do
    not trust ``process.running`` -- ``portal`` can report ``False`` for a
    process still alive in teardown (e.g. blocked closing a server), and that
    is exactly the one that would otherwise orphan and hold a port.
    """
    processes = getattr(getattr(env, "state", None), "processes", {}) or {}
    if not processes:
        return
    # stdout, not goggles: the reap below SIGKILLs process trees that can
    # contain the goggles host, and ``gg.finish()`` runs right after. See
    # the logging rule in docs/standards/code-organization.md.
    print(f"[viewer_demo] reaping {len(processes)} spawned process(es)...")
    for name, process in processes.items():
        pid = getattr(process, "pid", None)
        try:
            process.kill()
        except Exception as exc:  # never let cleanup raise out of finally
            print(f"[viewer_demo] portal kill of '{name}' failed: {exc}")
        if pid:
            _sigkill_tree(pid, name)


def _sigkill_tree(pid: int, name: str) -> None:
    """SIGKILL ``pid`` and all its descendants directly (idempotent)."""
    try:
        proc = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return  # already gone; nothing to kill
    except psutil.Error as exc:
        print(f"[viewer_demo] accessing process '{name}' failed: {exc}")
        return  # no valid process handle; let the outer reap continue

    try:
        # ``children()`` re-validates the process, so it raises NoSuchProcess
        # when ``pid`` exits between the lookup and here -- a normal teardown
        # race. Guard it: an unhandled raise here escapes the run's finally
        # and skips ``gg.finish()``, leaving the W&B run unflushed.
        children = proc.children(recursive=True)
    except psutil.NoSuchProcess:
        return  # exited after lookup; nothing remains to kill
    except psutil.Error as exc:  # AccessDenied/Zombie: still kill the root
        print(f"[viewer_demo] enumerating tree of '{name}' failed: {exc}")
        children = []
    for victim in [*children, proc]:
        try:
            victim.kill()
        except psutil.NoSuchProcess:
            pass
        except Exception as exc:
            print(
                f"[viewer_demo] SIGKILL of '{name}' (pid {victim.pid}) "
                f"failed: {exc}"
            )


def _raise_keyboard_interrupt(_signum: int, _frame: Any) -> None:
    """SIGTERM handler: re-raise as KeyboardInterrupt to unwind the run."""
    raise KeyboardInterrupt
