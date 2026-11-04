"""PyTree structure and serialization tests for FlowGames types.

Covers the contracts FlowGames relies on when its containers cross the
JAX boundary:

- ``FlowGamesAction`` / ``FlowGamesFeedback`` are registered PyTrees, so
  they can be inputs and outputs of jitted functions.
- ``FlowGamesAction.agent_id`` is PyTree aux_data (static): it lives in
  the treedef, not the leaves, so changing it changes the tree structure
  and would trigger a recompile under ``jax.jit``.
- Changing the action dict keys, or toggling
  ``FlowGamesFeedback.observation`` between a dict and ``None``, changes
  the PyTree structure -- neither is jit-stable.
- The recommended jit-stable pattern keeps a stable observation dict and
  uses ``ready`` (a leaf) as a mask: structure is identical for ready
  and not-ready feedback.
- ``FlowGamesInfo`` / ``FlowGamesCmd`` are *not* PyTrees (single leaf)
  and enforce their state/command semantics through their dict
  round-trips and ``update`` methods.

Structure is asserted directly on treedefs (``jax.jit`` keys its
compilation cache on the treedef), which is deterministic, instead of
timing compilations against wall-clock ratios.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray

from flowgames.environment.types import (
    FlowGamesAction,
    FlowGamesCmd,
    FlowGamesFeedback,
    FlowGamesInfo,
)
from flowgames.types import ActionValue

ArrayAction = jax.Array | NDArray[np.float32]


def _flowgames_action(
    agent_id: str, actions: Mapping[str, ArrayAction]
) -> FlowGamesAction:
    """Build an action through the production union-typed boundary."""
    payload: dict[str, ActionValue] = {}
    for key, value in actions.items():
        payload[key] = value
    return FlowGamesAction(agent_id=agent_id, actions=payload)


def _jax_actions(action: FlowGamesAction) -> dict[str, jax.Array]:
    """Return this test's action payload after validating its JAX leaves."""
    actions: dict[str, jax.Array] = {}
    for key, value in action.actions.items():
        assert isinstance(value, jax.Array), f"{key} is not a JAX array."
        actions[key] = value
    return actions


def _numpy_actions(
    action: FlowGamesAction,
) -> dict[str, NDArray[np.float32]]:
    """Return this test's action payload after validating NumPy leaves."""
    actions: dict[str, NDArray[np.float32]] = {}
    for key, value in action.actions.items():
        assert isinstance(value, np.ndarray), f"{key} is not a NumPy array."
        assert value.dtype == np.float32, f"{key} is not float32."
        actions[key] = np.asarray(value, dtype=np.float32)
    return actions


def _sync_tree(x: Any) -> None:
    """Block until all JAX arrays in a pytree are ready."""
    for leaf in jax.tree_util.tree_leaves(x):
        # jax.Array supports block_until_ready; tolerate non-arrays
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()


@pytest.fixture
def action_payload_numpy() -> dict[str, NDArray[np.float32]]:
    """A stable NumPy-backed action dict for conversion tests."""
    return {
        "u": np.ones((16,), dtype=np.float32),
        "v": np.arange(16, dtype=np.float32),
    }


@pytest.fixture
def action_payload() -> dict[str, jax.Array]:
    """A stable action dict (fixed keys + shapes) for PyTree tests."""
    return {
        "u": jnp.ones((16,), dtype=jnp.float32),
        "v": jnp.arange(16, dtype=jnp.float32),
    }


@pytest.fixture
def action_agent0(action_payload: dict[str, jax.Array]) -> FlowGamesAction:
    """FlowGamesAction for agent0 with stable dict keys/shapes."""
    return _flowgames_action("agent0", action_payload)


@pytest.fixture
def action_agent1(action_payload: dict[str, jax.Array]) -> FlowGamesAction:
    """FlowGamesAction for agent1 (aux_data differs only by agent_id)."""
    return _flowgames_action("agent1", action_payload)


@pytest.fixture
def observation_stable0() -> FlowGamesFeedback:
    """FlowGamesFeedback with stable structure and JAX leaves (ready=False)."""
    return FlowGamesFeedback(
        ready=False,
        observation={"o": jnp.zeros((8, 8), dtype=jnp.float32)},
        reward=0.0,
    )


@pytest.fixture
def observation_stable1() -> FlowGamesFeedback:
    """FlowGamesFeedback with stable structure and JAX leaves (ready=True)."""
    return FlowGamesFeedback(
        ready=True,
        observation={"o": jnp.ones((8, 8), dtype=jnp.float32)},
        reward=0.0,
    )


@pytest.fixture
def observation_none() -> FlowGamesFeedback:
    """FlowGamesFeedback with observation=None (differs from dict-case)."""
    return FlowGamesFeedback(
        ready=True,
        observation=None,
        reward=0.0,
    )


# --------------------------------------------------------------------- #
# FlowGamesAction: JAX boundary
# --------------------------------------------------------------------- #
def test_flowgames_action_as_jax_and_as_numpy_roundtrip(
    action_payload_numpy: dict[str, NDArray[np.float32]],
) -> None:
    """FlowGamesAction.as_jax()/as_numpy() round-trip device put/get."""
    a_np = _flowgames_action("agent0", action_payload_numpy)

    a_jax = a_np.as_jax()
    jax_actions = _jax_actions(a_jax)

    # Values preserved
    assert jnp.all(
        jax_actions["u"] == jnp.asarray(action_payload_numpy["u"])
    ), "u values differ"
    assert jnp.all(
        jax_actions["v"] == jnp.asarray(action_payload_numpy["v"])
    ), "v values differ"

    a_np2 = a_jax.as_numpy()
    numpy_actions = _numpy_actions(a_np2)

    # Back on host and equal
    np.testing.assert_allclose(numpy_actions["u"], action_payload_numpy["u"])
    np.testing.assert_allclose(numpy_actions["v"], action_payload_numpy["v"])


def test_jit_accepts_and_returns_flowgames_action(
    action_agent0: FlowGamesAction,
) -> None:
    """FlowGamesAction works as input and output of a jitted function."""

    def _fn(a: FlowGamesAction) -> FlowGamesAction:
        scaled = {k: v * 2.0 for k, v in _jax_actions(a).items()}
        return _flowgames_action(a.agent_id, scaled)

    jit_fn = jax.jit(_fn)

    out = jit_fn(action_agent0)
    _sync_tree(out)

    assert isinstance(out, FlowGamesAction), "output not FlowGamesAction"
    assert out.agent_id == "agent0", "agent_id changed"
    assert "u" in out.actions, "missing action key 'u'"
    assert "v" in out.actions, "missing action key 'v'"
    assert jnp.all(out.actions["u"] == 2.0), "u values incorrect"


# --------------------------------------------------------------------- #
# PyTree structure (what jax.jit keys its compilation cache on)
# --------------------------------------------------------------------- #
def test_action_tree_flatten_exposes_leaves_and_static_agent_id(
    action_agent0: FlowGamesAction,
    action_payload: dict[str, jax.Array],
) -> None:
    """tree_flatten yields the action arrays as leaves; agent_id is static."""
    leaves, _ = jax.tree_util.tree_flatten(action_agent0)

    assert len(leaves) == len(action_payload), (
        f"Expected one leaf per action entry ({len(action_payload)}), "
        f"got {len(leaves)}: agent_id must not appear as a leaf."
    )
    # Dict children flatten in sorted-key order ("u", then "v").
    assert jnp.array_equal(
        leaves[0], action_payload["u"]
    ), "First leaf must be the 'u' array."
    assert jnp.array_equal(
        leaves[1], action_payload["v"]
    ), "Second leaf must be the 'v' array."

    children, aux_data = action_agent0.tree_flatten()
    assert aux_data == "agent0", (
        "agent_id must be carried as static aux_data, got "
        f"aux_data={aux_data!r}."
    )
    assert children == (
        action_agent0.actions,
    ), "The only PyTree child must be the actions dict."


def test_action_tree_unflatten_roundtrips(
    action_agent0: FlowGamesAction,
) -> None:
    """tree_unflatten(tree_flatten(a)) reconstructs an equivalent action."""
    leaves, treedef = jax.tree_util.tree_flatten(action_agent0)
    restored = jax.tree_util.tree_unflatten(treedef, leaves)

    assert isinstance(
        restored, FlowGamesAction
    ), f"Unflatten must rebuild a FlowGamesAction, got {type(restored)}."
    assert (
        restored.agent_id == action_agent0.agent_id
    ), "agent_id (aux_data) must survive the flatten/unflatten round-trip."
    assert set(restored.actions) == set(
        action_agent0.actions
    ), "Action dict keys must survive the flatten/unflatten round-trip."
    restored_actions = _jax_actions(restored)
    for key, value in _jax_actions(action_agent0).items():
        assert jnp.array_equal(
            restored_actions[key], value
        ), f"Action values for {key!r} must survive the round-trip."


def test_action_treedef_differs_between_agent_ids(
    action_agent0: FlowGamesAction, action_agent1: FlowGamesAction
) -> None:
    """Different agent_id (aux_data) means a different treedef.

    ``jax.jit`` keys its compilation cache on the treedef, so this is
    exactly the property that forces a recompile per agent id.
    """
    treedef0 = jax.tree_util.tree_structure(action_agent0)
    treedef1 = jax.tree_util.tree_structure(action_agent1)

    assert treedef0 != treedef1, (
        "Actions that differ only in agent_id must have different "
        "treedefs (agent_id is static aux_data)."
    )

    same = _flowgames_action("agent0", _jax_actions(action_agent0))
    assert jax.tree_util.tree_structure(same) == treedef0, (
        "Same agent_id and same action keys must produce an identical "
        "treedef (no recompilation on repeated calls)."
    )


def test_action_treedef_differs_when_dict_keys_change(
    action_payload: dict[str, jax.Array],
) -> None:
    """Changing the action dict keys changes the PyTree structure."""
    a1 = FlowGamesAction(agent_id="agent0", actions={"u": action_payload["u"]})
    a2 = FlowGamesAction(
        agent_id="agent0",
        actions={"u": action_payload["u"], "v": action_payload["v"]},
    )

    assert jax.tree_util.tree_structure(a1) != jax.tree_util.tree_structure(
        a2
    ), (
        "Actions with different dict keys must have different treedefs "
        "(structure change forces recompilation)."
    )


def test_observation_none_vs_dict_changes_tree_structure(
    observation_stable1: FlowGamesFeedback,
    observation_none: FlowGamesFeedback,
) -> None:
    """Toggling observation between dict and None is not jit-stable.

    The two feedbacks flatten to different treedefs, so using ``None``
    as a "not ready" signal inside jitted code either recompiles on
    every toggle or errors when the function assumes dict contents.
    """
    treedef_dict = jax.tree_util.tree_structure(observation_stable1)
    treedef_none = jax.tree_util.tree_structure(observation_none)

    assert treedef_dict != treedef_none, (
        "Feedback with observation dict and observation=None must have "
        "different treedefs (dict/None toggling is not jit-stable)."
    )


def test_observation_mask_pattern_keeps_tree_structure_stable(
    observation_stable0: FlowGamesFeedback,
    observation_stable1: FlowGamesFeedback,
) -> None:
    """Recommended jit-stable pattern: stable dict structure + ready mask.

    ``ready`` is a PyTree leaf (not aux_data), so ready=False and
    ready=True feedback share one treedef and one compilation.
    """
    treedef0 = jax.tree_util.tree_structure(observation_stable0)
    treedef1 = jax.tree_util.tree_structure(observation_stable1)

    assert treedef0 == treedef1, (
        "Feedback differing only in leaf values (ready flag, "
        "observation contents) must share a treedef -- this is the "
        "jit-stable masking pattern."
    )


# --------------------------------------------------------------------- #
# FlowGamesInfo: state semantics
# --------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "state", ["ready", "terminated", "fatal", "processing"]
)
def test_flowgames_info_valid_states_roundtrip(state: str) -> None:
    """FlowGamesInfo round-trips to_dict/from_dict for all states."""
    info = FlowGamesInfo(node_id="node0", state=state)  # type: ignore
    d = info.to_dict()
    info2 = FlowGamesInfo.from_dict(d)

    assert info2.node_id == "node0", f"node_id mismatch for state {state}"
    assert info2.state == state, f"state mismatch for state {state}"
    assert (
        info2.error_message is None
    ), f"error_message should be None for state {state}"


def test_flowgames_info_error_state_requires_error_message() -> None:
    """state='error' must require a non-None error_message."""
    with pytest.raises(ValueError, match="error_message must be set"):
        FlowGamesInfo(node_id="node0", state="error")

    info = FlowGamesInfo(
        node_id="node0", state="error", error_message="something went wrong"
    )
    assert (
        info.error_message == "something went wrong"
    ), "error_message not set correctly"


def test_flowgames_info_non_error_state_forbids_error_message() -> None:
    """error_message must be None unless state == 'error'."""
    with pytest.raises(ValueError, match="error_message must be None"):
        FlowGamesInfo(
            node_id="node0",
            state="ready",
            error_message="should not be set",
        )


def test_flowgames_info_rejects_invalid_state() -> None:
    """Invalid state strings must be rejected."""
    with pytest.raises(ValueError, match="state must be one of"):
        FlowGamesInfo(node_id="node0", state="unknown")  # type: ignore[arg-type]


def test_flowgames_info_update_basic_fields() -> None:
    """update() should correctly override provided fields."""
    info = FlowGamesInfo(node_id="node0", state="ready")

    info2 = info.update(node_id="node1", state="terminated")

    assert info2.node_id == "node1", "node_id not updated correctly"
    assert info2.state == "terminated", "state not updated correctly"
    assert (
        info2.error_message is None
    ), "error_message should be None when not provided"

    # original is unchanged (frozen dataclass semantics)
    assert info.node_id == "node0", "original node_id should be unchanged"
    assert info.state == "ready", "original state should be unchanged"


def test_flowgames_info_update_error_message_semantics() -> None:
    """update() must respect sentinel semantics for error_message."""
    info = FlowGamesInfo(
        node_id="node0",
        state="error",
        error_message="initial error",
    )

    # If error_message is not provided, it should be preserved
    info2 = info.update(state="error")
    assert (
        info2.error_message == "initial error"
    ), "error_message should be preserved when not provided"

    # Explicitly change error_message
    info3 = info.update(error_message="new error")
    assert (
        info3.error_message == "new error"
    ), "error_message should be updated to new value"

    # Switching away from error state requires error_message=None
    info4 = info.update(state="ready", error_message=None)
    assert info4.state == "ready", "state should be updated to ready"
    assert (
        info4.error_message is None
    ), "error_message should be None when switching away from error state"


def test_flowgames_info_from_dict_missing_optional_error_message() -> None:
    """from_dict should tolerate missing error_message for non-error states."""
    data = {
        "node_id": "node0",
        "state": "ready",
        # no error_message key
    }

    info = FlowGamesInfo.from_dict(data)

    assert info.node_id == "node0", "node_id not set correctly"
    assert info.state == "ready", "state not set correctly"
    assert (
        info.error_message is None
    ), "error_message should be None when not provided for non-error state"


# --------------------------------------------------------------------- #
# FlowGamesCmd: serialization and update semantics
# --------------------------------------------------------------------- #
def test_flowgames_cmd_to_dict() -> None:
    """to_dict should produce a faithful dictionary representation."""
    cmd = FlowGamesCmd(command="reset_state", data={"key": "val"})
    d = cmd.to_dict()
    assert d == {
        "command": "reset_state",
        "data": {"key": "val"},
    }, "to_dict output mismatch"


def test_flowgames_cmd_from_dict_roundtrip() -> None:
    """from_dict(to_dict(cmd)) should recreate an equal FlowGamesCmd."""
    cmd = FlowGamesCmd(command="new_episode", data={"episode": 5})
    cmd2 = FlowGamesCmd.from_dict(cmd.to_dict())
    assert (
        cmd2.command == cmd.command
    ), "command not preserved through roundtrip"
    assert cmd2.data == cmd.data, "data not preserved through roundtrip"


def test_flowgames_cmd_from_dict_missing_data() -> None:
    """from_dict should default data to {} when the key is absent."""
    cmd = FlowGamesCmd.from_dict({"command": "stop"})
    assert cmd.command == "stop", "command not set correctly from dict"
    assert cmd.data == {}, "data should default to empty dict when key absent"


def test_flowgames_cmd_update_command() -> None:
    """update() should override the command when provided."""
    cmd = FlowGamesCmd(command="stop")
    cmd2 = cmd.update(command="reset_state")
    assert cmd2.command == "reset_state", "command not updated correctly"
    assert cmd2.data == {}, "data should be unchanged after updating command"
    # original is unchanged (frozen dataclass)
    assert cmd.command == "stop", "original command should be unchanged"


def test_flowgames_cmd_update_data() -> None:
    """update() should override data when provided."""
    cmd = FlowGamesCmd(command="set_actuators", data={"value": 1})
    cmd2 = cmd.update(data={"value": 2, "extra": True})
    assert (
        cmd2.command == "set_actuators"
    ), "command should be unchanged after updating data"
    assert cmd2.data == {
        "value": 2,
        "extra": True,
    }, "data not updated correctly"


# --------------------------------------------------------------------- #
# Non-PyTree types
# --------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "obj",
    [
        FlowGamesInfo(node_id="node0", state="ready"),
        FlowGamesCmd(command="stop", data={"key": "val"}),
    ],
    ids=["FlowGamesInfo", "FlowGamesCmd"],
)
def test_non_pytree_types_flatten_to_single_leaf(obj: Any) -> None:
    """FlowGamesInfo/FlowGamesCmd are not PyTrees: each is one opaque leaf."""
    leaves, treedef = jax.tree_util.tree_flatten(obj)

    assert leaves == [
        obj
    ], f"{type(obj).__name__} should be a single leaf in tree_flatten"
    assert (
        treedef.num_leaves == 1
    ), f"{type(obj).__name__} should have exactly one leaf in its treedef"


def test_feedback_conversions_preserve_obs_counts() -> None:
    """update()/as_numpy()/as_jax()/dict round-trips carry the counts.

    The viewer measures topic rates from these counts; a conversion that
    silently drops them would blank the rate badges.
    """
    feedback = FlowGamesFeedback(
        ready=True,
        observation={"x": np.zeros(2, dtype=np.float32)},
        reward=None,
        obs_freshness=(("x", "fresh"),),
        obs_counts=(("x", 7),),
    )

    assert feedback.as_numpy().obs_counts == (
        ("x", 7),
    ), "as_numpy must preserve obs_counts"
    assert feedback.as_jax().obs_counts == (
        ("x", 7),
    ), "as_jax must preserve obs_counts"
    assert feedback.update(ready=False).obs_counts == (
        ("x", 7),
    ), "update must preserve obs_counts"
    assert FlowGamesFeedback.from_dict(feedback.to_dict()).obs_counts == (
        ("x", 7),
    ), "the dict round-trip must preserve obs_counts"


def test_feedback_preserves_episode_origin() -> None:
    """Preserve the episode clock through transport and array conversions."""
    feedback = FlowGamesFeedback(
        ready=True,
        observation={"x": np.array([1.0])},
        reward=2.0,
        episode_started_s=123.4,
        episode_elapsed_s=2.5,
    )
    leaves, structure = jax.tree_util.tree_flatten(feedback)
    copies = [
        FlowGamesFeedback.from_dict(feedback.to_dict()),
        feedback.as_jax().as_numpy(),
        jax.tree_util.tree_unflatten(structure, leaves),
    ]
    assert all(
        item.episode_started_s == 123.4 and item.episode_elapsed_s == 2.5
        for item in copies
    ), "Keep the episode origin"
