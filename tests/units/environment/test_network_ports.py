"""Automatic endpoints preserve wiring and explicit ports across a run."""

import select
import socket
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from tinyros import TinyNetworkConfig, TinyNodeDescription, TinySubscription

import flowgames.environment.env as module
import flowgames.environment.network as network_module
from flowgames.agents.types import AgentsConfig
from flowgames.environment.env import FlowGamesEnvironment
from flowgames.environment.network import resolve_network_ports
from tests.support.null_logger import NullLogger


@pytest.fixture(autouse=True)
def clear_port_offset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep port expectations independent of the invoking shell."""
    monkeypatch.delenv("FLOWGAMES_PORT_OFFSET", raising=False)


@pytest.fixture
def socket_factory(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Mock allocator sockets while other RPC threads keep real sockets."""
    factory = MagicMock()
    monkeypatch.setattr(
        network_module,
        "socket",
        SimpleNamespace(
            socket=factory,
            AF_INET=socket.AF_INET,
            SOCK_STREAM=socket.SOCK_STREAM,
        ),
    )
    with socket.socket() as unrelated:
        select.poll().register(unrelated, select.POLLIN)
    return factory


def _network(*ports: int, host: str = "localhost") -> TinyNetworkConfig:
    return TinyNetworkConfig(
        nodes={
            name: TinyNodeDescription(port=port, host=host)
            for name, port in zip(("env", "sensor"), ports, strict=True)
        },
        connections={
            "sensor": {
                "data": [TinySubscription(actor="env", cb_name="on_data")]
            }
        },
    )


def _agents(port: int = 0) -> AgentsConfig:
    return AgentsConfig(
        obs_barrier=False,
        env_agent_rpc_port=port,
        env_agent_server_name="test",
        agents={},
    )


def test_automatic_endpoints_are_distinct_and_available() -> None:
    """Node and RPC ports exclude live listeners and preserve the input."""
    with socket.socket() as occupied:
        occupied.bind(("0.0.0.0", 0))
        occupied.listen()
        fixed = occupied.getsockname()[1]
        original, agents = _network(0, fixed), _agents()
        network, resolved = resolve_network_ports(
            original, agents, env_name="env"
        )
        ports = [node.port for node in network.nodes.values()]
        ports.append(resolved.env_agent_rpc_port)
        assert (
            len(set(ports)) == 3
        ), "Every local server needs a distinct endpoint"
        assert network.nodes["sensor"].port == fixed, "Preserve explicit ports"
        with ExitStack() as stack:
            for port in (ports[0], ports[2]):
                listener = stack.enter_context(socket.socket())
                listener.bind(("0.0.0.0", port))
        assert (
            original.nodes["env"].port == 0
        ), "Do not rewrite reusable input wiring"
        assert (
            agents.env_agent_rpc_port == 0
        ), "Do not rewrite reusable agent configs"
        assert (
            network.connections == original.connections
        ), "Keep subscriptions intact"


@pytest.mark.parametrize("port", [True, -1, 65536, 1.5])
@pytest.mark.parametrize("endpoint", ["node", "rpc"])
def test_invalid_ports_fail_before_binding(port: Any, endpoint: str) -> None:
    """Every endpoint uses the same integer port contract."""
    with pytest.raises(ValueError, match=r"integer.*0.*65535"):
        resolve_network_ports(
            _network(port if endpoint == "node" else 0, 0),
            _agents(port if endpoint == "rpc" else 0),
            env_name="env",
        )


def test_fixed_rpc_cannot_share_a_local_node_port() -> None:
    """Loopback aliases describe the same machine for collision checks."""
    network = _network(21000, 21001)
    network.nodes["sensor"] = TinyNodeDescription(port=21001, host="127.0.0.1")
    with pytest.raises(ValueError, match=r"share.*21001"):
        resolve_network_ports(network, _agents(21001), env_name="env")


def test_remote_endpoints_require_fixed_ports() -> None:
    """Local allocation cannot select an available port on a remote host."""
    with pytest.raises(ValueError, match=r"automatic.*local"):
        resolve_network_ports(
            _network(0, 21001, host="camera.example"), _agents(), env_name="env"
        )


def test_fixed_ports_can_repeat_on_different_hosts() -> None:
    """Remote endpoints retain their configured host and port."""
    network = _network(21000, 21000)
    network.nodes["sensor"] = TinyNodeDescription(
        port=21000, host="camera.example"
    )
    resolved, agents = resolve_network_ports(
        network, _agents(21001), env_name="env"
    )
    assert resolved == network, "Independent hosts may use the same port number"
    assert (
        agents.env_agent_rpc_port == 21001
    ), "Preserve the fixed agent endpoint"


@pytest.mark.parametrize(
    ("node_port", "rpc_port", "offset"),
    [(0, 0, 0), (21000, 21001, 1000), (0, 21001, -1000)],
)
def test_environment_passes_resolved_endpoints_to_children(
    monkeypatch: pytest.MonkeyPatch,
    base_env_config: dict,
    node_port: int,
    rpc_port: int,
    offset: int,
) -> None:
    """Resolve the shared network before initializing or spawning any server."""
    monkeypatch.setenv("FLOWGAMES_PORT_OFFSET", str(offset))
    network = TinyNetworkConfig(
        nodes={"env": TinyNodeDescription(port=node_port, host="localhost")},
        connections={},
    )
    monkeypatch.setattr(module, "RUN_ON_HARDWARE", True)
    node = MagicMock(
        side_effect=lambda self, **kw: setattr(
            self, "port", kw["network_config"].nodes["env"].port
        )
    )
    monkeypatch.setattr(
        module.FlowGamesNode, "__init__", lambda self, **kw: node(self, **kw)
    )
    monkeypatch.setattr(FlowGamesEnvironment, "_log", lambda *a, **kw: None)
    server = MagicMock()
    monkeypatch.setattr(module.portal, "Server", server)
    monkeypatch.setattr(module.threading.Thread, "start", lambda self: None)
    monkeypatch.setattr(
        FlowGamesEnvironment, "_init_loggers", lambda self: None
    )
    monkeypatch.setattr(
        module, "loggers", {"env": module.Loggers(NullLogger(), NullLogger())}
    )

    def launch(*_: Any) -> None:
        pass

    agents = _agents(rpc_port)
    env = FlowGamesEnvironment(
        base_env_config, agents, network, {}, {}, {"zero": lambda _: 0.0}
    )
    if node_port:
        assert env.port == node_port + offset, "Shift the node listener once"
    if rpc_port:
        assert (
            env.agents_port == rpc_port + offset
        ), "Shift the agent listener once"
    assert env.port > 0, "The environment bus cannot retain an unresolved port"
    assert env.agents_port > 0, "Agent RPC cannot retain an unresolved port"
    assert (
        env.agents_port != env.port
    ), "Bus and agent RPC have separate listeners"
    assert (
        server.call_args.kwargs["port"] == env.agents_port
    ), "Bind the resolved RPC endpoint"
    process = MagicMock()
    monkeypatch.setattr(module.portal, "Process", process)
    env.process_configs["probe"] = {
        "type": "agent",
        "launch_fn_name": "probe",
        "config": {},
    }
    env.process_launcher_fns["probe"] = launch
    env._create_process("probe")
    assert (
        process.call_args.args[2] is env.agents_config
    ), "Children share the resolved agent config"
    assert (
        process.call_args.args[3] is env.network_config
    ), "Children share the resolved network"


@pytest.mark.parametrize("offset", [-1000, 1000])
def test_offset_shifts_all_fixed_endpoints_without_mutating_inputs(
    monkeypatch: pytest.MonkeyPatch, offset: int
) -> None:
    """Local nodes, remote nodes and agent RPC use one common offset."""
    monkeypatch.setenv("FLOWGAMES_PORT_OFFSET", str(offset))
    original = _network(21000, 21001)
    original.nodes["sensor"] = TinyNodeDescription(
        host="sensor.example", port=21001
    )
    agents = _agents(21002)
    for _ in range(2):
        resolved, assigned = resolve_network_ports(
            original, agents, env_name="env"
        )
        assert [node.port for node in resolved.nodes.values()] == [
            21000 + offset,
            21001 + offset,
        ], "Shift every fixed node endpoint"
        assert (
            assigned.env_agent_rpc_port == 21002 + offset
        ), "Apply the same offset to RPC"
        assert (
            resolved.nodes["sensor"].host == "sensor.example"
        ), "Preserve remote routing"
        assert (
            resolved.connections == original.connections
        ), "Preserve subscriptions"
    assert [node.port for node in original.nodes.values()] == [
        21000,
        21001,
    ], "Reuse unshifted input configs across runs"
    assert agents.env_agent_rpc_port == 21002, "Keep the original agent config"


def test_automatic_ports_exclude_shifted_fixed_endpoints(
    monkeypatch: pytest.MonkeyPatch,
    socket_factory: MagicMock,
) -> None:
    """Zero stays automatic, and allocation avoids the translated endpoint."""
    monkeypatch.setenv("FLOWGAMES_PORT_OFFSET", "1000")
    candidates = [22001, 31001, 31002]
    sockets = []
    for candidate in candidates:
        sock = MagicMock()
        sock.__enter__.return_value = sock
        sock.getsockname.return_value = ("0.0.0.0", candidate)
        sockets.append(sock)
    socket_factory.side_effect = sockets
    network, agents = resolve_network_ports(
        _network(0, 21001), _agents(), env_name="env"
    )
    assert [node.port for node in network.nodes.values()] == [
        31001,
        22001,
    ], "Reject a candidate that collides with the shifted fixed port"
    assert (
        agents.env_agent_rpc_port == 31002
    ), "Do not offset an automatically chosen RPC port"
    for sock in sockets:
        sock.bind.assert_called_once_with(("0.0.0.0", 0))
        sock.__exit__.assert_called_once()


@pytest.mark.parametrize("offset", ["bad", "1.5", ""])
def test_invalid_offset_fails_before_binding(
    monkeypatch: pytest.MonkeyPatch, socket_factory: MagicMock, offset: str
) -> None:
    """Reject a malformed offset before allocating automatic ports."""
    monkeypatch.setenv("FLOWGAMES_PORT_OFFSET", offset)
    with pytest.raises(
        ValueError, match="FLOWGAMES_PORT_OFFSET must be an integer"
    ):
        resolve_network_ports(_network(0, 0), _agents(), env_name="env")
    socket_factory.assert_not_called()


@pytest.mark.parametrize(("port", "offset"), [(1, -1), (1, -2), (65535, 1)])
@pytest.mark.parametrize("endpoint", ["node", "rpc"])
def test_shifted_fixed_ports_must_remain_in_range(
    monkeypatch: pytest.MonkeyPatch,
    socket_factory: MagicMock,
    port: int,
    offset: int,
    endpoint: str,
) -> None:
    """A shifted fixed port must remain a concrete, valid endpoint."""
    monkeypatch.setenv("FLOWGAMES_PORT_OFFSET", str(offset))
    with pytest.raises(ValueError, match=r"FLOWGAMES_PORT_OFFSET.*1 to 65535"):
        resolve_network_ports(
            _network(port if endpoint == "node" else 0, 0),
            _agents(port if endpoint == "rpc" else 0),
            env_name="env",
        )
    socket_factory.assert_not_called()


def test_fixed_collision_is_reported_at_the_shifted_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The collision diagnostic identifies the endpoint that would bind."""
    monkeypatch.setenv("FLOWGAMES_PORT_OFFSET", "1000")
    with pytest.raises(ValueError, match=r"share endpoint localhost:22001"):
        resolve_network_ports(
            _network(21000, 21001), _agents(21001), env_name="env"
        )
