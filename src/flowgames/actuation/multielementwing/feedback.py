"""Published wing pose, calibrated forces and firmware status fields."""

# Layout of the published feedback: one flat array per sample, because the
# actuator launcher publishes exactly one feedback topic. It holds the
# applied pose, the forces, four flags and the last status.
FEEDBACK_NAMES: tuple[str, ...] = (
    *(f"{axis}{element}" for element in range(1, 5) for axis in "xyt"),
    *(f"{force}{element}" for element in range(1, 5) for force in "LD"),
    "target_refused",
    "moving",
    "path_blocked",
    "adc_error",
    "last_status",
)
FEEDBACK_SIZE = len(FEEDBACK_NAMES)
