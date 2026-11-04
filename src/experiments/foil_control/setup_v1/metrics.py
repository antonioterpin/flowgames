"""Force objectives shared by foil agents and reports."""

DRAG_FLOOR_MN = 1.0


def lift_to_drag(lift_mn: float, drag_mn: float) -> float:
    """Compute lift-to-drag with a positive drag floor, in mN."""
    return lift_mn / max(drag_mn, DRAG_FLOOR_MN)
