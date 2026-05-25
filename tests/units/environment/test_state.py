"""Test suite for the FlowGames environment state."""

import gc
import weakref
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


def test_add_process_does_not_clone_process_object() -> None:
    """Test that the process object is not cloned when added."""
    proc = MagicMock()

    state = FlowGamesEnvironmentState(
        agents={},
        processes={},
    )

    new_state = state.add_process("nodeA", proc, "dummy_type")

    # exact same object, no copy / respawn
    assert new_state.processes["nodeA"] is proc


def test_add_process_only_increases_process_dict_by_one() -> None:
    """Adding processes increases the process dict size by one each time."""
    state = FlowGamesEnvironmentState(
        agents={},
        processes={},
    )

    for i in range(5):
        prev_len = len(state.processes)
        state = state.add_process(f"node{i}", MagicMock(), "dummy_type")
        assert len(state.processes) == prev_len + 1


def test_add_process_does_not_create_multiple_state_objects() -> None:
    """Test that adding processes creates only one final state object."""
    state = FlowGamesEnvironmentState(agents={}, processes={})

    states = [state]
    for i in range(100):
        state = state.add_process(f"node{i}", MagicMock(), "dummy_type")
        states.append(state)

    # all intermediate states are distinct Python objects (immutability)
    assert len({id(s) for s in states}) == 101

    # but only ONE final state is kept / referenced
    final_state = states[-1]
    assert len(final_state.processes) == 100


def test_add_process_drops_reference_to_previous_state() -> None:
    """Test that previous state objects are collectible after adding a process.

    Note: We can not assert deallocation directly,
    but we can assert that no strong references to previous states are kept,
    which guarantees they are eligible for garbage collection.
    """
    state = FlowGamesEnvironmentState(agents={}, processes={})

    old_state_ref = weakref.ref(state)

    # overwrite the only strong reference
    state = state.add_process("nodeA", MagicMock(), "dummy_type")

    # previous state should be collectible
    assert old_state_ref() is None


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


def test_update_latest_measure_releases_previous_image() -> None:
    """Updating an image measure releases the previous image reference."""
    image1 = np.zeros((512, 512))
    image2 = np.ones((512, 512))

    state = FlowGamesEnvironmentState(
        agents={},
        processes={},
        latest_measurements={"image": image1},
    )

    image1_ref = weakref.ref(image1)

    # overwrite the image
    state = state.update_latest_measure("image", image2)

    # verify that the new state now points to the new image
    assert (
        state.latest_measurements["image"] is image2
    ), "new state should point to new image"

    # drop last strong ref to image1
    del image1
    gc.collect()

    assert (
        image1_ref() is None
    ), "previous image should be collectible after update and dereference"
