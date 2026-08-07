"""Cursor and retention tests for dashboard plot state."""

from flowgames.dashboard.state import DashboardState


def test_history_cursor_is_global_across_independent_streams() -> None:
    """One atomic cursor slices torque and motor histories without gaps."""
    state = DashboardState(torque_window=8, motor_window=8)
    state.push_torque("left", 1.0)
    history_id, first_cursor, torque, motors = state.history_snapshot()
    assert history_id, "a dashboard state must expose a stable history ID"
    assert [sample[1] for sample in torque["left"]] == [
        1.0
    ], "the initial snapshot must include retained torque"
    assert motors == {}, "an absent motor stream must stay independent"

    state.push_motor("maxon", 1, 2.0, 1.5)
    next_history_id, second_cursor, torque, motors = state.history_snapshot(
        first_cursor
    )
    assert (
        next_history_id == history_id
    ), "the history ID must remain stable for one dashboard state"
    assert second_cursor > first_cursor, "a new sample must advance the cursor"
    assert torque["left"] == [], "the cursor boundary must exclude old torque"
    assert [sample[1:] for sample in motors["maxon/1"]] == [
        [2.0, 1.5]
    ], "the first motor sample after the cursor must be included"


def test_incremental_polling_and_retention_stay_bounded() -> None:
    """Deltas stay one interval wide after a 20-second window fills."""
    observer_hz = 10
    retained_samples = 20 * observer_hz
    state = DashboardState(
        torque_window=retained_samples,
        motor_window=retained_samples,
    )
    cursor = 0

    for step in range(retained_samples * 3):
        state.push_torque("torque_1", float(step))
        state.push_motor("maxon", 1, float(step), float(step))
        _, cursor, torque, motors = state.history_snapshot(cursor)
        assert (
            len(torque["torque_1"]) == 1
        ), "an incremental response must contain only this polling interval"
        assert (
            len(motors["maxon/1"]) == 1
        ), "motor response size must not grow with retained history"

    _, _, torque, motors = state.history_snapshot()
    assert (
        len(torque["torque_1"]) == retained_samples
    ), "torque history must remain at the configured 20-second capacity"
    assert (
        len(motors["maxon/1"]) == retained_samples
    ), "motor history must remain at the configured 20-second capacity"


def test_each_dashboard_state_has_a_unique_history_id() -> None:
    """A replacement backend is identifiable independently of its cursor."""
    first = DashboardState(torque_window=1, motor_window=1)
    second = DashboardState(torque_window=1, motor_window=1)
    first_id, _, _, _ = first.history_snapshot()
    second_id, _, _, _ = second.history_snapshot()
    assert (
        first_id != second_id
    ), "replacement dashboard states must have distinct history IDs"
