"""Resolve automatic endpoints before the environment starts its processes."""

from __future__ import annotations

import socket
from contextlib import ExitStack

from tinyros import TinyNetworkConfig, TinyNodeDescription

from flowgames.agents.types import AgentsConfig

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1"}


def resolve_network_ports(
    network: TinyNetworkConfig,
    agents: AgentsConfig,
    *,
    env_name: str,
) -> tuple[TinyNetworkConfig, AgentsConfig]:
    """Replace port zero with an available local port, preserving fixed ports.

    Node and agent RPC endpoints are resolved together. Temporary sockets
    keep automatic selections distinct until the complete assignment is
    ready. Inputs are unchanged; every child receives the returned configs.

    Args:
        network: Component endpoints and topic subscriptions.
        agents: Agent configuration including the RPC endpoint.
        env_name: Network node hosting the agent RPC server.

    Returns:
        Network and agent configurations with concrete ports.

    Raises:
        ValueError: If a port is invalid, fixed endpoints collide, or a
            remote host requests automatic allocation.
    """
    endpoints = [
        (name, node.host, node.port) for name, node in network.nodes.items()
    ]
    endpoints.append(
        ("agent RPC", network.nodes[env_name].host, agents.env_agent_rpc_port)
    )
    fixed: dict[tuple[str, int], str] = {}
    for name, host, port in endpoints:
        if (
            isinstance(port, bool)
            or not isinstance(port, int)
            or not 0 <= port <= 65535
        ):
            raise ValueError(f"{name} port must be an integer from 0 to 65535")
        local = host in _LOCAL_HOSTS
        if port == 0:
            if not local:
                raise ValueError(
                    f"{name}: automatic ports require a local host"
                )
            continue
        key = ("localhost" if local else host, port)
        if key in fixed:
            raise ValueError(
                f"{fixed[key]} and {name} share endpoint {host}:{port}"
            )
        fixed[key] = name

    assigned: list[int] = []
    excluded = {port for _, _, port in endpoints if port}
    with ExitStack() as sockets:
        for _, _, requested in endpoints:
            port = requested
            if port == 0:
                while True:
                    candidate = sockets.enter_context(
                        socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    )
                    candidate.bind(("0.0.0.0", 0))
                    port = candidate.getsockname()[1]
                    if port not in excluded:
                        break
                excluded.add(port)
            assigned.append(port)
    nodes = {
        name: TinyNodeDescription(host=node.host, port=port)
        for (name, node), port in zip(
            network.nodes.items(), assigned[:-1], strict=True
        )
    }
    return (
        TinyNetworkConfig(nodes=nodes, connections=network.connections),
        agents.update(env_agent_rpc_port=assigned[-1]),
    )
