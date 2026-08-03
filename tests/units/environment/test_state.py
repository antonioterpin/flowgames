"""Test suite for the FlowGames environment state."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from flowgames.environment.state import AgentState, FlowGamesEnvironmentState


def test_add_process_rejects_duplicate_process_name() -> None:
    """Test that adding a process with a duplicate name raises ValueError."""
    proc = MagicMock()  # stand-in for portal.Process

    state = FlowGamesEnvironmentState(
        agents={},
        processes={"nodeA": proc},
    )

    with pytest.raises(ValueError, match="already exists"):
        state.add_process("nodeA", MagicMock(), "dummy_type")


def test_add_process_adds_new_process_and_is_immutable() -> None:
    """Test that adding a new process works and maintains immutability."""
    proc1 = MagicMock()
    proc2 = MagicMock()

    state = FlowGamesEnvironmentState(
        agents={},
        processes={"nodeA": proc1},
    )

    new_state = state.add_process("nodeB", proc2, "dummy_type")

    # original state unchanged
    assert (
        "nodeB" not in state.processes
    ), "original state should not have new process"

    # new state contains both
    assert (
        new_state.processes["nodeA"] is proc1
    ), "original process should be unchanged"
    assert new_state.processes["nodeB"] is proc2, "new process should be added"


def test_update_latest_measure_adds_measure_and_is_immutable() -> None:
    """Test that updating latest measures works and maintains immutability."""
    state = FlowGamesEnvironmentState(
        agents={},
        processes={},
        latest_measurements={},
    )

    new_state = state.update_latest_measure("pressure", 42.0)

    # original unchanged
    assert (
        "pressure" not in state.latest_measurements
    ), "original state should not have new measure"

    # new state updated
    assert (
        new_state.latest_measurements["pressure"] == 42.0
    ), "new state should have updated measure"


def test_update_latest_measure_shares_unmodified_fields() -> None:
    """Test that updating latest measures shares unmodified fields."""
    agents = {"A": AgentState()}
    processes = MagicMock()

    state = FlowGamesEnvironmentState(
        agents=agents,
        processes=processes,
        latest_measurements={},
    )

    new_state = state.update_latest_measure("pressure", 1.0)

    # structural sharing (no copies)
    assert (
        new_state.agents is state.agents
    ), "agents dict should be shared between states"
    assert (
        new_state.processes is state.processes
    ), "processes dict should be shared between states"


def test_update_latest_measure_overwrites_existing_value() -> None:
    """Test that updating an existing measure overwrites its value."""
    state = FlowGamesEnvironmentState(
        agents={},
        processes={},
        latest_measurements={"pressure": 1.0},
    )

    new_state = state.update_latest_measure("pressure", 2.0)

    # old state unchanged
    assert (
        state.latest_measurements["pressure"] == 1.0
    ), "original state should not be modified"

    # new value updated
    assert (
        new_state.latest_measurements["pressure"] == 2.0
    ), "new state should have updated measure"


def test_update_latest_measure_does_not_copy_measure_value() -> None:
    """Test that the measure value is not copied when updated."""
    image = np.zeros((1024, 1024))
    state = FlowGamesEnvironmentState(
        agents={},
        processes={},
        latest_measurements={},
    )

    new_state = state.update_latest_measure("image", image)

    # exact same object, no copy
    assert (
        new_state.latest_measurements["image"] is image
    ), "measure value should not be copied"


def test_update_latest_measure_replaces_image_without_copying() -> None:
    """Test that updating an image measure replaces it without copying."""
    image1 = np.zeros((512, 512))
    image2 = np.ones((512, 512))

    state = FlowGamesEnvironmentState(
        agents={},
        processes={},
        latest_measurements={"image": image1},
    )

    new_state = state.update_latest_measure("image", image2)

    # old state unchanged
    assert (
        state.latest_measurements["image"] is image1
    ), "original state should not be modified"

    # new state points to new image (no copy)
    assert (
        new_state.latest_measurements["image"] is image2
    ), "new state should point to new image without copying"
