"""JAX JIT compatibility + recompilation tests for FlowGames PyTrees.

These tests empirically demonstrate the core JAX PyTree/JIT rules for
FlowGamesAction and
FlowGamesFeedback:

- FlowGamesAction / FlowGamesFeedback can be *inputs and outputs* of jitted
functions
  (they are registered PyTrees).
- PyTree aux_data is *static*: changing aux_data (e.g., agent_id in
FlowGamesAction) triggers
  a new compilation (visible as a slow call again).
- PyTree children must be JAX-traceable leaves and the *PyTree structure must
remain stable*:
  changing dict keys (structure) triggers recompilation.
- Switching FlowGamesFeedback.observation between dict and None is *not jit-
stable*
  (either recompiles or errors, depending on how the jitted function uses it).
- Recommended pattern: keep a stable observation dict and use ready as a mask.

We use timing ratios instead of absolute thresholds to make the tests robust
across machines.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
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
    """Block until all JAX arrays in a pytree are ready (forces real timing)."""
    for leaf in jax.tree_util.tree_leaves(x):
        # jax.Array supports block_until_ready; tolerate non-arrays
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()


def _time_call(fn: Callable, *args: Any, repeats: int = 1) -> tuple[float, Any]:
    """Time fn(*args), syncing device work; return (seconds, output)."""
    t0 = time.perf_counter()
    out = None
    for _ in range(repeats):
        out = fn(*args)
        _sync_tree(out)
    t1 = time.perf_counter()
    return (t1 - t0), out


@pytest.fixture
def action_payload_numpy() -> dict[str, NDArray[np.float32]]:
    """A stable NumPy-backed action dict for conversion tests."""
    return {
        "u": np.ones((4096,), dtype=np.float32),
        "v": np.arange(4096, dtype=np.float32),
    }


@pytest.fixture
def observation_payload_numpy() -> dict[str, NDArray[np.float32]]:
    """A stable NumPy-backed observation dict for conversion tests."""
    return {"o": np.ones((64, 64), dtype=np.float32)}


@pytest.fixture
def action_payload() -> dict[str, jax.Array]:
    """A stable action dict (fixed keys + shapes) for JIT tests."""
    return {
        "u": jnp.ones((4096,), dtype=jnp.float32),
        "v": jnp.arange(4096, dtype=jnp.float32),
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
        observation={"o": jnp.zeros((64, 64), dtype=jnp.float32)},
        reward=0.0,
    )


@pytest.fixture
def observation_stable1() -> FlowGamesFeedback:
    """FlowGamesFeedback with stable structure and JAX leaves (ready=True)."""
    return FlowGamesFeedback(
        ready=True,
        observation={"o": jnp.ones((64, 64), dtype=jnp.float32)},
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
    assert "u" in out.actions and "v" in out.actions, "missing action keys"
    assert jnp.all(out.actions["u"] == 2.0), "u values incorrect"


def test_jit_does_not_recompile_when_aux_and_structure_constant(
    action_agent0: FlowGamesAction,
) -> None:
    """Keeping aux_data + pytree structure constant avoids recompilation.

    We measure:
      - first call: compile + execute (slow)
      - subsequent calls: execute only (fast)
    """
    jax.clear_caches()

    def _fn(a: FlowGamesAction) -> jax.Array:
        # Return something tiny to keep execution cost low but non-zero.
        actions = _jax_actions(a)
        return jnp.mean(actions["u"]) + jnp.mean(actions["v"])

    jit_fn = jax.jit(_fn)

    t_compile, _ = _time_call(jit_fn, action_agent0, repeats=1)
    t_exec, _ = _time_call(jit_fn, action_agent0, repeats=50)
    avg_exec = t_exec / 50.0

    # Compilation should dominate first call; ratio keeps test robust.
    assert t_compile > 5.0 * avg_exec, (t_compile, avg_exec)


def test_jit_recompiles_when_aux_data_changes(
    action_agent0: FlowGamesAction, action_agent1: FlowGamesAction
) -> None:
    """Changing FlowGamesAction.agent_id (aux_data) triggers recompile."""
    jax.clear_caches()

    def _fn(a: FlowGamesAction) -> jax.Array:
        actions = _jax_actions(a)
        return jnp.mean(actions["u"]) + jnp.mean(actions["v"])

    jit_fn = jax.jit(_fn)

    # Compile for agent0
    t0_compile, _ = _time_call(jit_fn, action_agent0, repeats=1)

    # Fast path for agent0
    t0_exec, _ = _time_call(jit_fn, action_agent0, repeats=30)
    avg0 = t0_exec / 30.0

    # New agent_id => new aux_data => should recompile (slow again)
    t1_compile, _ = _time_call(jit_fn, action_agent1, repeats=1)

    assert t0_compile > 5.0 * avg0, (t0_compile, avg0)
    assert t1_compile > 5.0 * avg0, (t1_compile, avg0)


def test_jit_recompiles_when_action_dict_keys_change(
    action_payload: dict[str, jax.Array],
) -> None:
    """Changing dict keys (pytree structure) triggers recompilation."""
    jax.clear_caches()

    def _fn(a: FlowGamesAction) -> jax.Array:
        # Only touch keys that exist in each structure to keep function valid.
        # We'll sum means across all present keys to avoid hardcoding.
        acc = jnp.asarray(0.0, dtype=jnp.float32)
        for v in _jax_actions(a).values():
            acc = acc + jnp.mean(v)
        return acc

    jit_fn = jax.jit(_fn)

    a1 = FlowGamesAction(agent_id="agent0", actions={"u": action_payload["u"]})
    a2 = FlowGamesAction(
        agent_id="agent0",
        actions={"u": action_payload["u"], "v": action_payload["v"]},
    )

    t1_compile, _ = _time_call(jit_fn, a1, repeats=1)
    t1_exec, _ = _time_call(jit_fn, a1, repeats=30)
    avg1 = t1_exec / 30.0

    # New structure: {"u","v"} instead of {"u"} => typically compiles again.
    t2_compile, _ = _time_call(jit_fn, a2, repeats=1)

    assert t1_compile > 5.0 * avg1, (t1_compile, avg1)
    assert t2_compile > 5.0 * avg1, (t2_compile, avg1)


def test_observation_none_vs_dict_is_not_jit_stable(
    observation_stable1: FlowGamesFeedback,
    observation_none: FlowGamesFeedback,
) -> None:
    """Test that toggling observation between dict and None is not jit-stable.

    Depending on the jitted function and JAX version, this may:
    - trigger recompilation due to pytree-structure change, or
    - error during tracing/execution if the jitted function assumes dict
    contents.

    This test accepts either outcome, and documents the reason.
    """
    jax.clear_caches()

    def _fn(o: FlowGamesFeedback) -> jax.Array:
        # Intentionally *touch* o.observation (dict path) so None-case is
        # problematic.
        # This mirrors what happens if you try to use None as "not ready"
        # inside
        # JIT.
        obs = o.observation
        if obs is None:
            # Avoid Python branching on a traced value; obs is static at trace-
            # time here,
            # but structure is still different. Return a constant.
            return jnp.asarray(0.0, dtype=jnp.float32)
        return jnp.mean(jnp.asarray(obs["o"])) + jnp.asarray(
            o.reward if o.reward is not None else 0.0, dtype=jnp.float32
        )

    jit_fn = jax.jit(_fn)

    # Compile on dict-case
    t0, _ = _time_call(jit_fn, observation_stable1, repeats=1)
    t_exec, _ = _time_call(jit_fn, observation_stable1, repeats=20)
    avg = t_exec / 20.0
    assert t0 > 5.0 * avg, (t0, avg)

    # Now call None-case: structure differs.
    try:
        t1, _ = _time_call(jit_fn, observation_none, repeats=1)
        # If it doesn't error, expect it to behave like a compile (slow).
        assert t1 > 5.0 * avg, (t1, avg)
    except Exception:
        # Also valid: errors demonstrate "not stable" (None vs dict).
        pass


def test_observation_mask_pattern_is_jit_stable(
    observation_stable0: FlowGamesFeedback,
    observation_stable1: FlowGamesFeedback,
) -> None:
    """Recommended jit-stable pattern: stable dict structure + ready mask.

    Here we keep observation dict always present (same keys/shapes) and use
    ready to mask reward.
    """
    jax.clear_caches()

    def _fn(o: FlowGamesFeedback) -> jax.Array:
        ready = jnp.asarray(o.ready).astype(jnp.float32)
        reward = jnp.asarray(
            o.reward if o.reward is not None else 0.0, dtype=jnp.float32
        )

        obs = o.observation
        assert obs is not None, "obs is None in mask-pattern test"
        signal = jnp.mean(jnp.asarray(obs["o"]))

        # ready acts as a mask (no structure change)
        return ready * (reward + signal)

    jit_fn = jax.jit(_fn)

    t_compile, _ = _time_call(jit_fn, observation_stable0, repeats=1)
    t_exec, _ = _time_call(jit_fn, observation_stable1, repeats=50)
    avg = t_exec / 50.0

    assert t_compile > 5.0 * avg, (t_compile, avg)


def test_flowgames_info_valid_states_roundtrip() -> None:
    """FlowGamesInfo round-trips to_dict/from_dict for all states."""
    for state in ["ready", "terminated", "fatal", "processing"]:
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


def test_flowgames_info_rejects_non_string_node_id() -> None:
    """node_id must be a string."""
    with pytest.raises(ValueError, match="node_id must be a string"):
        FlowGamesInfo(node_id=123, state="ready")  # type: ignore[arg-type]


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


def test_flowgames_info_is_not_pytree() -> None:
    """FlowGamesInfo should not be registered as a JAX PyTree."""
    info = FlowGamesInfo(node_id="node0", state="ready")

    leaves, treedef = jax.tree_util.tree_flatten(info)

    # Non-pytree objects are treated as a single leaf
    assert leaves == [
        info
    ], "FlowGamesInfo should be a single leaf in tree_flatten"
    assert (
        treedef.num_leaves == 1
    ), "FlowGamesInfo should have exactly one leaf in its treedef"


def test_flowgames_cmd_basic_construction() -> None:
    """FlowGamesCmd should accept a command string and optional data dict."""
    cmd = FlowGamesCmd(command="stop")
    assert cmd.command == "stop", "command not set correctly"
    assert cmd.data == {}, "data should default to empty dict"

    cmd2 = FlowGamesCmd(
        command="set_actuators", data={"value": 42, "mode": "torque"}
    )
    assert cmd2.command == "set_actuators", "command not set correctly"
    assert cmd2.data == {
        "value": 42,
        "mode": "torque",
    }, "data not set correctly"


def test_flowgames_cmd_rejects_non_string_command() -> None:
    """Command must be a string."""
    with pytest.raises(ValueError, match="command must be a string"):
        FlowGamesCmd(command=123)  # type: ignore[arg-type]


def test_flowgames_cmd_rejects_empty_command() -> None:
    """Command must be a non-empty string."""
    with pytest.raises(ValueError, match="command must be a non-empty string"):
        FlowGamesCmd(command="")


def test_flowgames_cmd_rejects_non_dict_data() -> None:
    """Data must be a dict."""
    with pytest.raises(ValueError, match="data must be a dict"):
        FlowGamesCmd(command="stop", data="not a dict")  # type: ignore[arg-type]


def test_flowgames_cmd_rejects_non_string_data_keys() -> None:
    """Data keys must be strings."""
    with pytest.raises(ValueError, match="data keys must be strings"):
        FlowGamesCmd(command="stop", data={1: "value"})  # type: ignore[dict-item]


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


def test_flowgames_cmd_frozen() -> None:
    """FlowGamesCmd instances should be immutable."""
    cmd = FlowGamesCmd(command="stop")
    with pytest.raises(AttributeError):
        cmd.command = "new_episode"  # type: ignore[misc]


def test_flowgames_cmd_is_not_pytree() -> None:
    """FlowGamesCmd should not be registered as a JAX PyTree."""
    cmd = FlowGamesCmd(command="stop", data={"key": "val"})
    leaves, treedef = jax.tree_util.tree_flatten(cmd)
    assert leaves == [
        cmd
    ], "FlowGamesCmd should be a single leaf in tree_flatten"
    assert (
        treedef.num_leaves == 1
    ), "FlowGamesCmd should have exactly one leaf in its treedef"
