"""Euclidean pose projection, feasibility checks and failure handling."""

from itertools import product
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from flowgames.actuation.shared import kstx06plus_wall as wall
from flowgames.actuation.shared.kstx06plus import link_tip_mm
from flowgames.actuation.shared.kstx06plus_actions import JointActionMap

POSE = np.array([9.0, 6.0, 8.0, 3.0, 7.0, 2.0, 5.0])
LIMITS = np.full(7, 10.0)
WALL_MM = 25.0


def test_projection_uses_joint_degrees_as_the_euclidean_metric(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A planar constraint has an independently known orthogonal projection."""
    normal = np.array([1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    monkeypatch.setattr(wall, "_lateral_tip_mm", lambda q: float(normal @ q))
    limits = np.array([10.0, 7.0, 9.0, 4.0, 8.0, 3.0, 6.0])
    expected = POSE - ((normal @ POSE - 10.0) / (normal @ normal)) * normal

    projected = wall.project_into_wall(POSE, 10.0, limits)

    np.testing.assert_allclose(projected, expected, atol=1e-6)


def test_feasible_pose_is_returned_unchanged_without_optimizing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid poses do not incur an optimization or mutate the caller's array."""
    optimizer = MagicMock()
    monkeypatch.setattr(wall, "minimize", optimizer)
    requested = np.array([8.0, -9.0, 9.0, -8.0, 7.0, -6.0, 5.0])

    projected = wall.project_into_wall(requested, WALL_MM, LIMITS)

    np.testing.assert_array_equal(projected, requested)
    assert projected is not requested, "Return an independent pose array"
    optimizer.assert_not_called()


def test_foil_projection_is_closer_than_scaling_and_normal_to_boundary() -> (
    None
):
    """An unconstrained-joint solution has a normal correction at the wall."""
    requested = POSE.copy()
    projected = wall.project_into_wall(requested, WALL_MM, LIMITS)
    scaled, _ = wall.scale_into_wall(requested, WALL_MM)

    assert abs(link_tip_mm(projected)[1]) <= WALL_MM, "Respect tip clearance"
    assert np.linalg.norm(projected - requested) < np.linalg.norm(
        scaled - requested
    ), "Projection should improve on radial scaling for this pose"
    step = 1e-5 * np.eye(len(POSE))
    gradient = np.array(
        [
            (link_tip_mm(projected + h)[1] - link_tip_mm(projected - h)[1])
            / (2e-5)
            for h in step
        ]
    )
    correction = projected - requested
    np.testing.assert_allclose(
        correction / np.linalg.norm(correction),
        gradient / np.linalg.norm(gradient),
        atol=1e-5,
    )
    np.testing.assert_array_equal(requested, POSE)
    np.testing.assert_allclose(
        wall.project_into_wall(-requested, WALL_MM, LIMITS),
        -projected,
        atol=1e-6,
    )


def test_projection_respects_joint_bounds_even_when_the_tip_already_fits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Projection considers the intersection of clearance and joint bounds."""
    monkeypatch.setattr(wall, "_lateral_tip_mm", lambda q: float(q[0] + q[1]))
    requested = np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    limits = np.array([2.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])

    projected = wall.project_into_wall(requested, 20.0, limits)

    np.testing.assert_allclose(projected, [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


def test_varied_poses_obey_clearance_and_per_joint_limits() -> None:
    """Check mirrored and mixed-sign poses with unequal joint limits."""
    limits = np.array([3.0, 4.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    poses = np.random.default_rng(7).uniform(-limits, limits, size=(80, 7))
    for requested in poses:
        projected = wall.project_into_wall(requested, 12.0, limits)
        scaled, _ = wall.scale_into_wall(requested, 12.0)
        assert abs(link_tip_mm(projected)[1]) <= 12.0, "Respect tip clearance"
        assert np.all(np.abs(projected) <= limits), "Respect each joint limit"
        assert (
            np.linalg.norm(projected - requested)
            <= np.linalg.norm(scaled - requested) + 1e-6
        ), "Projection must not worsen the radial correction"


@pytest.mark.parametrize("limits", [[1.0] * 6, [0.0] * 7, [np.nan] * 7])
def test_invalid_joint_limits_are_rejected(limits: list[float]) -> None:
    """Projection requires one positive finite travel limit per joint."""
    with pytest.raises(ValueError, match="max_angle_deg"):
        wall.project_into_wall(POSE, WALL_MM, limits)


@pytest.mark.parametrize(
    ("success", "result_pose"),
    [
        (False, np.zeros(7)),
        (True, np.full(7, np.nan)),
        (True, np.zeros(6)),
        (True, POSE),
        (True, np.array([11.0, -11.0, 0.0, 0.0, 0.0, 0.0, 0.0])),
        (True, np.zeros(7)),
    ],
    ids=[
        "nonconvergence",
        "nan",
        "shape",
        "clearance",
        "joint-bound",
        "worse-distance",
    ],
)
def test_failed_or_invalid_optimizer_results_fall_back_to_scaling(
    monkeypatch: pytest.MonkeyPatch, success: bool, result_pose: np.ndarray
) -> None:
    """An unusable solve returns a feasible scaled pose without aborting."""
    monkeypatch.setattr(
        wall,
        "minimize",
        lambda *args, **kwargs: SimpleNamespace(
            success=success, x=result_pose, message="test optimizer result"
        ),
    )
    requested = POSE.copy()
    fitted = wall.project_into_wall(requested, WALL_MM, LIMITS)
    scaled, _ = wall.scale_into_wall(requested, WALL_MM)

    np.testing.assert_allclose(fitted, scaled, atol=1e-6)
    assert abs(link_tip_mm(fitted)[1]) <= WALL_MM, "Respect tip clearance"
    assert np.all(np.abs(fitted) <= LIMITS), "Respect each joint limit"
    np.testing.assert_array_equal(requested, POSE)


def test_projection_fallback_clips_joint_limits_before_scaling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fallback respects unequal joint limits even for out-of-range poses."""
    monkeypatch.setattr(
        wall,
        "minimize",
        lambda *args, **kwargs: SimpleNamespace(
            success=False, x=POSE, message="iteration limit"
        ),
    )
    limits = np.array([3.0, 4.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    fitted = wall.project_into_wall(POSE, 12.0, limits)
    scaled, _ = wall.scale_into_wall(np.clip(POSE, -limits, limits), 12.0)

    np.testing.assert_allclose(fitted, scaled, atol=1e-6)
    assert abs(link_tip_mm(fitted)[1]) <= 12.0, "Respect tip clearance"
    assert np.all(np.abs(fitted) <= limits), "Respect each joint limit"


@pytest.mark.parametrize("fails", [False, True], ids=["projection", "fallback"])
def test_projection_logs_a_correction_distance_without_a_scale_factor(
    monkeypatch: pytest.MonkeyPatch,
    fails: bool,
) -> None:
    """A nonuniform correction must not be reported as radial scaling."""
    log = MagicMock()
    monkeypatch.setattr(wall, "log_value", log)
    monkeypatch.setattr(wall.logging_state, "episode_start_time", 0.0)
    if fails:
        monkeypatch.setattr(
            wall,
            "minimize",
            lambda *args, **kwargs: SimpleNamespace(
                success=False, x=np.zeros(7), message="iteration limit"
            ),
        )
    handler = wall.SoftWall(
        "foil",
        WALL_MM,
        MagicMock(),
        wall_violation="project",
        max_angle_deg=LIMITS,
    )

    projected, factor = handler.fit(POSE)

    assert factor is None, "A projection has no uniform scale factor"
    log.assert_called_once_with(
        value=float(np.linalg.norm(projected - POSE)),
        prefix="foil/wall_correction_deg",
        logger_type="episodic",
    )


@pytest.mark.parametrize("method", ["invalid", "project"])
def test_wall_rejects_an_unknown_method_or_missing_projection_limits(
    method: str,
) -> None:
    """Invalid configuration fails before a target is fitted."""
    with pytest.raises(ValueError, match=r"wall_violation|max_angle_deg"):
        wall.SoftWall("foil", WALL_MM, MagicMock(), wall_violation=method)


@pytest.mark.parametrize("method", ["scale", "project"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_centered_wall_correction_preserves_the_local_action_box(
    method: str, sign: int
) -> None:
    """Correct corner and interior targets without moving a frozen joint."""
    center = sign * np.array([3.0, -2.0, 3.0, -2.0, 3.0, -2.0, 3.0])
    radius = np.array([0.5, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5])
    clearance = abs(float(link_tip_mm(center)[1])) + 0.1
    mapper = JointActionMap(
        [5.0] * 7,
        action_mapping="centered",
        wall_limit_mm=clearance,
        action_center_deg=center,
        action_radius_deg=radius,
    )
    guard = wall.SoftWall(
        "foil",
        clearance,
        MagicMock(),
        wall_violation=method,
        max_angle_deg=[5.0] * 7,
        center_deg=center,
        radius_deg=radius,
    )
    actions = np.vstack(
        [
            list(product([-1.0, 1.0], repeat=7)),
            np.random.default_rng(4).uniform(-1, 1, (30, 7)),
        ]
    )
    corrected = 0
    for action in actions:
        requested = mapper.decode(action)
        fitted, factor = guard.fit(requested)
        corrected += factor != 1.0
        assert np.all(
            (fitted >= mapper.lower) & (fitted <= mapper.upper)
        ), "Wall correction must stay inside the local action box"
        assert abs(link_tip_mm(fitted)[1]) <= clearance, "Respect tip clearance"
        assert fitted[1] == center[1], "Zero radius must freeze the joint"
        if method == "scale" and factor is not None:
            np.testing.assert_allclose(
                fitted, center + factor * (requested - center)
            )
    assert corrected > 0, "Exercise targets that need correction"
    np.testing.assert_array_equal(guard.fit(center)[0], center)


@pytest.mark.parametrize("success", [False, True])
def test_centered_projection_failure_falls_back_toward_the_center(
    monkeypatch: pytest.MonkeyPatch, success: bool
) -> None:
    """An invalid solver result cannot leave the local bounds."""
    center = np.array([3.0, -2.0, 3.0, -2.0, 3.0, -2.0, 3.0])
    clearance = abs(float(link_tip_mm(center)[1])) + 0.1
    requested = center + 0.5
    monkeypatch.setattr(
        wall,
        "minimize",
        lambda *args, **kwargs: SimpleNamespace(success=success, x=np.zeros(7)),
    )
    fitted = wall.project_into_wall(
        requested, clearance, [5.0] * 7, center_deg=center, radius_deg=0.5
    )
    expected, _ = wall.scale_into_wall(requested, clearance, center_deg=center)
    np.testing.assert_allclose(fitted, expected, atol=1e-6)
    assert np.all(np.abs(fitted - center) <= 0.5), "Fallback stays local"


def test_projection_accepts_a_frozen_center_on_the_wall() -> None:
    """A feasible center need not have extra margin from the wall."""
    center = np.full(7, 2.0)
    clearance = abs(float(link_tip_mm(center)[1]))
    fitted = wall.project_into_wall(
        center + 0.5, clearance, [5.0] * 7, center_deg=center, radius_deg=0.0
    )
    np.testing.assert_array_equal(fitted, center)
