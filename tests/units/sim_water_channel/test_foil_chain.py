"""End-to-end: the simulated foil's joints drive the load cell's forces.

Drives the real chain a simulated foil run uses, over
``settings.CHANNEL_RPC``: the simulated KSTX06plus pushes the foil's
shape to a ``ChannelStateServer`` running the ``foil_force`` law, and the
load cell node, built off hardware by its own factory, reads the forces
through the simulated load cell. Only the node's runtime is bypassed.

With fixed coefficients the forces are exact: the neutral foil's, from
the startup, then scaled by the chord as the joints bend. With NeuralFoil
(the ``sim-foil`` extra), bending every joint +3 deg in FlowGames' frame
lifts and -3 deg pushes down: the twin's frame, the law and the load cell
agree on which way is positive.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Generator
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from tinyros import TinyNetworkConfig

from flowgames import settings
from flowgames.actuation.hw.kstx06plus.config import ActuatorConfigKstx06Plus
from flowgames.actuation.sim.kstx06plus.actuator import ActuatorSimKstx06Plus
from flowgames.actuation.sim.kstx06plus.foil import foil_shape
from flowgames.loadcell.load_cell import LoadCellConfig
from flowgames.loadcell.publisher import LoadCellPublisher
from flowgames.loadcell.sim.sim_load_cell import SimLoadCell
from flowgames.sim_water_channel.foil_force import foil_force_law
from flowgames.sim_water_channel.rpc import ChannelStateServer

_NODES = (101, 102, 103, 104, 105, 106, 107)
_SPEED_M_S = 0.2
# The neutral foil's forces with CL 0.5 and CD 0.05 at 0.2 m/s: q = 19.964
# Pa, S = 0.086 m x 0.125 m.
_NEUTRAL_MN = (
    0.5 * 19.964 * 0.01075 * 1000.0,
    0.05 * 19.964 * 0.01075 * 1000.0,
)


def _wait_until(
    predicate: Callable[[], bool], what: str, timeout: float = 5.0
) -> None:
    """Poll ``predicate`` until it holds, failing after ``timeout``."""
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(
                f"Timed out after {timeout}s waiting for {what}"
            )
        time.sleep(0.01)


@pytest.fixture
def make_chain(
    pick_free_port: Callable[[], int],
    empty_network_config: TinyNetworkConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[Callable[..., tuple[ActuatorSimKstx06Plus, LoadCellPublisher]]]:
    """Build the chain with the law's settings given; tear it all down."""
    built: list[Any] = []

    def _make(
        **law: Any,
    ) -> tuple[ActuatorSimKstx06Plus, LoadCellPublisher]:
        server = ChannelStateServer(
            update_state_fn=foil_force_law,
            sim_params={
                "actuator_key": "foil",
                "water_speed_m_s": _SPEED_M_S,
                "update_hz": 100.0,
                **law,
            },
            sensor_topics=["loadcell"],
            port=pick_free_port(),
        )
        server.start()
        built.append(server)
        monkeypatch.setattr(settings, "CHANNEL_RPC", f"127.0.0.1:{server.port}")
        monkeypatch.setattr("flowgames.loadcell.factory.RUN_ON_HARDWARE", False)

        twin = ActuatorSimKstx06Plus(
            ActuatorConfigKstx06Plus(
                name="foil", actuator_model="KSTX06plus", joint_nodes=_NODES
            )
        )
        built.append(twin)
        with patch(
            "flowgames.loadcell.publisher.ComponentNode.__init__",
            return_value=None,
        ):
            node = LoadCellPublisher(
                LoadCellConfig.from_config({"name": "load_cell"}),
                empty_network_config,
                topic="loadcell.forces",
            )
        node.name = "load_cell"
        node.publish = MagicMock()  # type: ignore[method-assign]
        node._summary_logger = MagicMock()
        built.append(node)
        node.startup()
        return twin, node

    yield _make
    # The node, then the twin, then the channel they both talk to.
    for part in reversed(built):
        if isinstance(part, ChannelStateServer):
            part.close()
        else:
            part.stop()


def test_the_node_reads_the_simulated_load_cell(
    make_chain: Callable[..., tuple[ActuatorSimKstx06Plus, LoadCellPublisher]],
) -> None:
    """Off hardware, the load cell node gets its forces from the channel."""
    _, node = make_chain(aero_model="constant", cl=0.5, cd=0.05)

    assert isinstance(
        node.load_cell, SimLoadCell
    ), f"Off hardware the node must read a SimLoadCell, got {node.load_cell}"
    assert node.get_forces() == pytest.approx(
        list(_NEUTRAL_MN)
    ), f"From startup, the neutral foil's forces, got {node.get_forces()}"


def test_the_forces_follow_the_joints(
    make_chain: Callable[..., tuple[ActuatorSimKstx06Plus, LoadCellPublisher]],
) -> None:
    """Bent 3 deg at every joint, the foil's chord, and so its force, shrink.

    With fixed coefficients the force goes with the area, span x chord.
    """
    twin, node = make_chain(aero_model="constant", cl=0.5, cd=0.05)
    ratio = foil_shape([-3.0] * 7).chord_m / 0.125

    twin.apply({joint: 0.6 for joint in range(7)}, wait=True)

    _wait_until(
        lambda: node.get_forces()[0]
        == pytest.approx(_NEUTRAL_MN[0] * ratio, rel=1e-6),
        "the lift to follow the bent foil's chord",
    )
    assert node.get_forces()[1] == pytest.approx(
        _NEUTRAL_MN[1] * ratio, rel=1e-6
    ), "Drag must follow the chord too"


def test_positive_joint_angles_lift_through_the_whole_chain(
    make_chain: Callable[..., tuple[ActuatorSimKstx06Plus, LoadCellPublisher]],
) -> None:
    """With NeuralFoil: +3 deg on every joint lifts, -3 deg pushes down.

    The twin builds the shape from the negated angles, in the hydrofoil
    repository's frame; the law and the load cell must still read a
    positive command as positive lift.
    """
    pytest.importorskip("neuralfoil")
    twin, node = make_chain()

    twin.apply({joint: 0.6 for joint in range(7)}, wait=True)
    _wait_until(lambda: node.get_forces()[0] > 50.0, "positive lift")

    twin.apply({joint: -0.6 for joint in range(7)}, wait=True)
    _wait_until(lambda: node.get_forces()[0] < -50.0, "negative lift")
