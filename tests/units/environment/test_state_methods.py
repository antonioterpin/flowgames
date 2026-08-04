"""Tests for FlowGamesEnvironmentState mutation and inspection methods.

Covers the crash-reason mapping of ``crashed_processes``, process
removal via ``kill_process``, component status updates, per-agent
updates, the ``extra`` dict helpers, and untracked process addition
(``add_process(track_status=False)``).
"""

from unittest.mock import MagicMock

import pytest

from flowgames.environment.state import (
    AgentState,
    ComponentStatus,
    FlowGamesEnvironmentState,
)


def _state_with_process(
    process_name: str = "nodeA",
    *,
    track_status: bool = True,
) -> tuple[FlowGamesEnvironmentState, MagicMock]:
    """Build a state holding one mocked process; return (state, process)."""
    proc = MagicMock()  # stand-in for portal.Process
    state = FlowGamesEnvironmentState(agents={}).add_process(
        process_name, proc, "dummy_type", track_status=track_status
    )
    return state, proc


# ──────────────────────────────────────────────────────────────────────
# crashed_processes
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("exitcode", "expected_reason"),
    [
        (None, "stopped (exitcode not observed yet)"),
        (1, "crashed with exception"),
        (2, "SystemExit / KeyboardInterrupt"),
        (-9, "killed (SIGKILL)"),
        (-15, "terminated (SIGTERM)"),
        (0, "exited cleanly"),
        (7, "exitcode=7"),
    ],
)
def test_crashed_processes_maps_exitcode_to_reason(
    exitcode: int | None, expected_reason: str
) -> None:
    """crashed_processes maps each exitcode to its diagnostic reason."""
    proc = MagicMock(running=False, exitcode=exitcode)
    state = FlowGamesEnvironmentState(agents={}, processes={"nodeA": proc})

    crashed = state.crashed_processes()

    assert crashed == {"nodeA": expected_reason}, (
        f"exitcode {exitcode!r} should map to reason "
        f"'{expected_reason}', got {crashed}."
    )


def test_crashed_processes_ignores_running_processes() -> None:
    """crashed_processes reports only processes that are not running."""
    running = MagicMock(running=True, exitcode=None)
    dead = MagicMock(running=False, exitcode=1)
    state = FlowGamesEnvironmentState(
        agents={}, processes={"alive": running, "dead": dead}
    )

    crashed = state.crashed_processes()

    assert (
        "alive" not in crashed
    ), f"Running processes must not be reported as crashed, got {crashed}."
    assert crashed == {
        "dead": "crashed with exception"
    }, f"Only the dead process should be reported, got {crashed}."


def test_crashed_processes_empty_when_all_running() -> None:
    """crashed_processes returns an empty dict when nothing crashed."""
    state = FlowGamesEnvironmentState(
        agents={},
        processes={"a": MagicMock(running=True), "b": MagicMock(running=True)},
    )

    crashed = state.crashed_processes()

    assert (
        crashed == {}
    ), f"No process crashed, so the result should be empty, got {crashed}."


# ──────────────────────────────────────────────────────────────────────
# kill_process
# ──────────────────────────────────────────────────────────────────────


def test_kill_process_kills_handle_and_prunes_all_dicts() -> None:
    """kill_process kills the handle and removes it from all three dicts."""
    state, proc = _state_with_process("nodeA")

    new_state = state.kill_process("nodeA")

    proc.kill.assert_called_once()
    assert "nodeA" not in new_state.processes, (
        "Killed process should be removed from processes, got "
        f"{list(new_state.processes)}."
    )
    assert "nodeA" not in new_state.processes_types, (
        "Killed process should be removed from processes_types, got "
        f"{list(new_state.processes_types)}."
    )
    assert "nodeA" not in new_state.component_status, (
        "Killed process should be removed from component_status, got "
        f"{list(new_state.component_status)}."
    )


def test_kill_process_leaves_original_state_untouched() -> None:
    """kill_process returns a new state and preserves the original."""
    state, _proc = _state_with_process("nodeA")

    state.kill_process("nodeA")

    assert (
        "nodeA" in state.processes
    ), "Original state must keep the process entry (immutability)."
    assert (
        "nodeA" in state.component_status
    ), "Original state must keep the component status (immutability)."


def test_kill_process_raises_on_unknown_process() -> None:
    """kill_process raises ValueError for an unknown process name."""
    state = FlowGamesEnvironmentState(agents={})

    with pytest.raises(ValueError, match=r"'ghost' does not exist"):
        state.kill_process("ghost")


# ──────────────────────────────────────────────────────────────────────
# set_component_status
# ──────────────────────────────────────────────────────────────────────


def test_set_component_status_updates_status_immutably() -> None:
    """set_component_status stores the new status without mutating self."""
    state, _proc = _state_with_process("nodeA")
    error_status = ComponentStatus(state="error", error_message="boom")

    new_state = state.set_component_status("nodeA", error_status)

    assert new_state.component_status["nodeA"] is error_status, (
        "New state should hold the provided status object, got "
        f"{new_state.component_status['nodeA']}."
    )
    assert state.component_status["nodeA"].state == "ready", (
        "Original state's status must remain unchanged, got "
        f"{state.component_status['nodeA']}."
    )


def test_set_component_status_can_add_new_component_entry() -> None:
    """set_component_status can register a status for a new component."""
    state = FlowGamesEnvironmentState(agents={})

    new_state = state.set_component_status(
        "late_node", ComponentStatus(state="processing")
    )

    assert new_state.component_status["late_node"].state == "processing", (
        "Status for a previously unknown component should be stored, got "
        f"{new_state.component_status}."
    )


# ──────────────────────────────────────────────────────────────────────
# update_agent
# ──────────────────────────────────────────────────────────────────────


def test_update_agent_replaces_fields_immutably() -> None:
    """update_agent updates the given fields on a fresh agent state."""
    state = FlowGamesEnvironmentState(agents={"A": AgentState()})

    new_state = state.update_agent("A", reward=1.5, n_steps=3)

    assert (
        new_state.agents["A"].reward == 1.5
    ), f"reward should be updated to 1.5, got {new_state.agents['A'].reward}."
    assert (
        new_state.agents["A"].n_steps == 3
    ), f"n_steps should be updated to 3, got {new_state.agents['A'].n_steps}."
    assert state.agents["A"].reward == 0.0, (
        "Original agent state must remain unchanged, got "
        f"{state.agents['A'].reward}."
    )


def test_update_agent_preserves_other_agents() -> None:
    """update_agent leaves the other agents' states untouched."""
    agent_b = AgentState(reward=2.0)
    state = FlowGamesEnvironmentState(agents={"A": AgentState(), "B": agent_b})

    new_state = state.update_agent("A", n_steps=1)

    assert (
        new_state.agents["B"] is agent_b
    ), "Untouched agents should keep the exact same state object."


# ──────────────────────────────────────────────────────────────────────
# extra helpers
# ──────────────────────────────────────────────────────────────────────


def test_update_extra_merges_new_keys_immutably() -> None:
    """update_extra merges keys into extra without mutating the original."""
    state = FlowGamesEnvironmentState(agents={}, extra={"kept": 1})

    new_state = state.update_extra(added=2, kept=10)

    assert new_state.extra == {
        "kept": 10,
        "added": 2,
    }, f"extra should merge and overwrite keys, got {new_state.extra}."
    assert state.extra == {
        "kept": 1
    }, f"Original extra must remain unchanged, got {state.extra}."


def test_clear_extra_empties_extra() -> None:
    """clear_extra returns a state with an empty extra dict."""
    state = FlowGamesEnvironmentState(agents={}, extra={"a": 1, "b": 2})

    new_state = state.clear_extra()

    assert (
        new_state.extra == {}
    ), f"extra should be empty after clear_extra, got {new_state.extra}."
    assert state.extra == {
        "a": 1,
        "b": 2,
    }, f"Original extra must remain unchanged, got {state.extra}."


def test_remove_extra_keys_removes_listed_and_ignores_missing() -> None:
    """remove_extra_keys drops listed keys and ignores absent ones."""
    state = FlowGamesEnvironmentState(agents={}, extra={"a": 1, "b": 2})

    new_state = state.remove_extra_keys(["a", "missing"])

    assert new_state.extra == {"b": 2}, (
        "Listed keys should be removed and missing keys ignored, got "
        f"{new_state.extra}."
    )


# ──────────────────────────────────────────────────────────────────────
# add_process(track_status=False)
# ──────────────────────────────────────────────────────────────────────


def test_add_process_untracked_skips_component_status() -> None:
    """add_process(track_status=False) registers no component status."""
    state, _proc = _state_with_process("streamer", track_status=False)

    assert "streamer" in state.processes, (
        f"Untracked process should still be stored, got "
        f"{list(state.processes)}."
    )
    assert state.processes_types["streamer"] == "dummy_type", (
        "Untracked process should still record its type, got "
        f"{state.processes_types}."
    )
    assert "streamer" not in state.component_status, (
        "Untracked process must not get a component_status entry, got "
        f"{list(state.component_status)}."
    )


def test_add_process_tracked_starts_ready() -> None:
    """add_process(track_status=True) registers a 'ready' status."""
    state, _proc = _state_with_process("nodeA", track_status=True)

    assert state.component_status["nodeA"].state == "ready", (
        "Tracked process should start with a 'ready' status, got "
        f"{state.component_status['nodeA']}."
    )
