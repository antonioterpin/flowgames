"""Assemble a ``FlowGamesEnvironment`` from component and agent specs.

Entry points that run the environment interactively (the viewer demos, the
dashboard) describe their nodes as :class:`ComponentSpec` / :class:`AgentSpec`
values; this module builds the wiring those descriptions imply -- the TinyROS
network, the env config, the agents config, the process configs -- plus the
port preflight and the teardown helpers every such entry point needs. The
per-app code stays a thin description of *what* runs, not *how* it is wired.
"""

from __future__ import annotations

import socket
import sys
from dataclasses import dataclass, field
from typing import Any

import psutil

from flowgames import pids
from flowgames.agents.types import AgentConfig, AgentsConfig, ObservationSpec
from flowgames.environment.network import offset_port

# Shared info/lifecycle topic. The env forces every component onto its own
# info_topic (see FlowGamesEnvironment._create_process), so this is the single
# value the env subscribes to for "ready"/"fatal"/"terminated" messages.
INFO_TOPIC = "system.info"


# Topic the env publishes the *orchestration* command to, per component (reset /
# start_episode); distinct from the agent action topic.
_CMD_SUFFIX = "/cmd"


def cmd_topic(name: str) -> str:
    """Orchestration-command topic the env publishes to component ``name``."""
    return f"/{name}{_CMD_SUFFIX}"


def observation_cb_name(topic: str) -> str:
    """Env-side callback name for an observation topic (must be unique)."""
    return "on" + "".join(c if c.isalnum() else "_" for c in topic)


def zero_reward(_state: Any) -> float:
    """Reward for runs that stream rather than optimize (demos, dashboard)."""
    return 0.0


@dataclass
class ComponentSpec:
    """One bus node the env orchestrates (vision, actuator, or torque).

    Attributes:
        name: Node name; also the process-config key and the network node.
        type: Component category passed to the env (``"vision"``,
            ``"actuator"``, ``"torque"``).
        launch_fn_name: Key into the caller's launcher registry.
        config: Component config dict (the env injects ``name``/``info_topic``/
            ``command_topic``/``first_episode_number``/``run_start_time``).
        port: TinyROS port; zero selects an available local port.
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
    port: int = 0
    data_topics: dict[str, str] = field(default_factory=dict)
    action_topic: str | None = None
    action_cb: str = "on_actuation_command"
    observe_topics: list[str] = field(default_factory=list)


@dataclass
class AgentSpec:
    """An agent on the env RPC plane (a controller, or an async monitor).

    Attributes:
        agent_id: Agent identifier (also its process-config key).
        config: Agent config (controller params, or viewer_config/pull_hz).
        obs_spec: List of ``topic``/``include_age`` observation dictionaries.
        is_async: Register as async on obs and actions: excluded from the sync
            barriers, takes anything that has arrived, never blocks other
            agents. A non-acting monitor (the viewer) is one such use case.
        launch_fn_name: Launcher key, or ``None`` for the caller's default.
        min_obs_interval_s: Minimum wall seconds between observation requests.
        min_action_interval_s: Minimum wall seconds between applied actions.
        reuse_observations: Allow complete cached observations (async only).
    """

    agent_id: str
    config: dict[str, Any]
    obs_spec: ObservationSpec = field(default_factory=list)
    is_async: bool = False
    launch_fn_name: str | None = None
    min_obs_interval_s: float = 0.0
    min_action_interval_s: float = 0.0
    reuse_observations: bool = False


def build_network(
    components: list[ComponentSpec],
    env_name: str,
    env_port: int = 0,
) -> dict[str, Any]:
    """Build the raw network dict (nodes + connections) for the env."""
    nodes: dict[str, Any] = {env_name: {"host": "localhost", "port": env_port}}
    connections: dict[str, Any] = {env_name: {}}

    for comp in components:
        nodes[comp.name] = {"host": "localhost", "port": comp.port}
        # env -> component: orchestration command (reset/start_episode).
        connections[env_name][cmd_topic(comp.name)] = [
            {"actor": comp.name, "cb_name": "on_cmd"}
        ]
        # env -> component: agent action (optional).
        if comp.action_topic is not None:
            connections[env_name][comp.action_topic] = [
                {"actor": comp.name, "cb_name": comp.action_cb}
            ]
        # component -> env: lifecycle info, plus each published data topic
        # (declared so the publisher is known; observers tap these later).
        comp_conns: dict[str, list[dict[str, str]]] = {
            INFO_TOPIC: [{"actor": env_name, "cb_name": "on_info"}]
        }
        for topic in comp.data_topics.values():
            subs: list[dict[str, str]] = []
            if topic in comp.observe_topics:
                subs.append(
                    {"actor": env_name, "cb_name": observation_cb_name(topic)}
                )
            comp_conns[topic] = subs
        connections[comp.name] = comp_conns

    return {"nodes": nodes, "connections": connections}


def build_env_config(
    components: list[ComponentSpec],
    env_name: str,
    *,
    experiment: str,
    training_run_name: str,
    use_wandb: bool,
    wandb_extras: dict[str, Any] | None = None,
    max_episodes: int | None = None,
    max_steps_per_episode: int | None = None,
    reset_spec: list | None = None,
) -> dict[str, Any]:
    """Build the env config (defaults: no resets, run forever)."""
    config: dict[str, Any] = {
        "env_node_name": env_name,
        "command_topics": {c.name: cmd_topic(c.name) for c in components},
        "reset_spec": reset_spec if reset_spec is not None else [],
        "info_topic": INFO_TOPIC,
        "first_episode_number": 0,
        "experiment": experiment,
        "training_run_name": training_run_name,
        "use_wandb": use_wandb,
        "max_episodes": max_episodes,
        "max_steps_per_episode": max_steps_per_episode,
    }
    if wandb_extras:
        config["wandb_extras"] = dict(wandb_extras)
    return config


def build_agents_config(
    agents: list[AgentSpec],
    *,
    rpc_port: int = 0,
    server_name: str,
) -> AgentsConfig:
    """Build the AgentsConfig (unsynchronized zero-reward agents)."""
    return AgentsConfig(
        obs_barrier=False,
        env_agent_rpc_port=rpc_port,
        env_agent_server_name=server_name,
        agents={
            spec.agent_id: AgentConfig(
                obs_spec=[entry.copy() for entry in spec.obs_spec],
                reward_fn="zero_reward",
                async_obs=spec.is_async,
                async_actions=spec.is_async,
                min_obs_interval_s=spec.min_obs_interval_s,
                min_action_interval_s=spec.min_action_interval_s,
                reuse_observations=spec.reuse_observations,
            )
            for spec in agents
        },
    )


def build_process_configs(
    components: list[ComponentSpec],
    agents: list[AgentSpec],
    *,
    default_agent_launch_fn: str,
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
            "launch_fn_name": spec.launch_fn_name or default_agent_launch_fn,
            "config": {"agent_id": spec.agent_id, **spec.config},
        }
    return procs


def collect_ports(
    network: dict[str, Any],
    agents_config: AgentsConfig,
    extra_ports: dict[int, str] | None = None,
) -> dict[int, str]:
    """Label configured endpoints for preflight, applying the network offset.

    Node and agent ports are unresolved inputs, as passed to the environment.
    Extra ports are concrete endpoints, such as the viewer HTTP port.
    """
    ports: dict[int, str] = {
        offset_port(node["port"], name=name): name
        for name, node in network.get("nodes", {}).items()
        if node["port"]
    }
    if agents_config.env_agent_rpc_port:
        ports[
            offset_port(agents_config.env_agent_rpc_port, name="agent RPC")
        ] = "agent RPC"
    for port, label in (extra_ports or {}).items():
        ports[int(port)] = label
    return ports


def occupied_ports(ports: dict[int, str]) -> list[int]:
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


def preflight_ports(ports: dict[int, str]) -> None:
    """Abort before spawning anything if a port the run needs is taken.

    Without this the env spawns component processes that each crash on
    ``bind()`` with a noisy traceback. A taken port almost always means an
    orphaned process from a previous run (e.g. one killed with ``kill -9``,
    which skips the graceful teardown), so we point at the exact fix.

    Raises:
        SystemExit: If any required port is already in use.
    """
    busy = occupied_ports(ports)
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


def force_kill_spawned(env: Any, *, tag: str) -> None:
    """Force-kill every process the env spawned (and its whole tree).

    Belt and suspenders: call ``portal.Process.kill()`` (its own bookkeeping)
    AND SIGKILL the recorded OS pid + descendants directly via psutil. We do
    not trust ``process.running`` -- ``portal`` can report ``False`` for a
    process still alive in teardown (e.g. blocked closing a server), and that
    is exactly the one that would otherwise orphan and hold a port.

    Args:
        env: The environment whose spawned processes to reap.
        tag: Short entry-point label prefixed to the stderr recovery messages.
    """
    processes = getattr(getattr(env, "state", None), "processes", {}) or {}
    if not processes:
        return
    # The reaper can kill the logging host; write directly to stderr.
    print(
        f"[{tag}] reaping {len(processes)} spawned process(es)...",
        file=sys.stderr,
    )
    for name, process in processes.items():
        pid = getattr(process, "pid", None)
        try:
            process.kill()
        except Exception as exc:  # never let cleanup raise out of finally
            print(
                f"[{tag}] portal kill of '{name}' failed: {exc}",
                file=sys.stderr,
            )
        if pid:
            _sigkill_tree(pid, name, tag=tag)
            # Unregister verifies exit; an attempted SIGKILL alone is not proof.
            pids.unregister(pid)


def _sigkill_tree(pid: int, name: str, *, tag: str) -> None:
    """SIGKILL ``pid`` and all its descendants directly (idempotent)."""
    try:
        proc = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return  # already gone; nothing to kill
    except psutil.Error as exc:
        print(
            f"[{tag}] accessing process '{name}' failed: {exc}", file=sys.stderr
        )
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
        print(
            f"[{tag}] enumerating tree of '{name}' failed: {exc}",
            file=sys.stderr,
        )
        children = []
    for victim in [*children, proc]:
        try:
            victim.kill()
        except psutil.NoSuchProcess:
            pass
        except Exception as exc:
            print(
                f"[{tag}] SIGKILL of '{name}' (pid {victim.pid}) failed: {exc}",
                file=sys.stderr,
            )
