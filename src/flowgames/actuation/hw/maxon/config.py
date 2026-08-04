"""Configuration for the Maxon actuator."""

from dataclasses import dataclass

from flowgames.actuation.actuator import ActuatorConfig


@dataclass(frozen=True)
class ActuatorConfigMaxon(ActuatorConfig):
    """Configuration for the Maxon motor."""

    port: str = "/dev/ttyUSB0"
    epos_library_path: str = (
        "/opt/EposCmdLib_6.8.1.0/lib/x86_64/libEposCmd.so.6.8.1.0"
    )
    protocol_stack_name: str = "MAXON SERIAL V2"
    device_name: str = "EPOS2"
    max_actuation_current: float = 50.0  # Unnormalized max command in mA
    max_actuation_speed: float = 100.0  # Unnormalized max speed command in RPM
    node_id: int = 1
    counts_per_rev: int = 2560
    # Per-call communication timeout in milliseconds. Used by the
    # ``timeout(strategy="thread")`` wrapper on the EPOS read/write calls. Must
    # leave generous headroom over a real EPOS serial round-trip: too tight (the
    # old 8 ms) makes normal calls spuriously time out, which abandons worker
    # threads still holding the synchronization lock and can wedge shutdown.
    timeout: float = 100.0
    # Whether to use real position mode (True) or velocity mode (False)
    use_real_position_mode: bool = True
    position_min: float = 0.0
    position_max: float = 1.0
    wait_timeout_s: float = 5.0  # Upper bound for apply(wait=True)

    def __post_init__(self) -> None:  # noqa: PLR0912
        """Validates the configuration parameters."""
        super().__post_init__()
        if not isinstance(self.port, str) or len(self.port) == 0:
            raise ValueError("port must be a non-empty string.")
        if (
            not isinstance(self.epos_library_path, str)
            or len(self.epos_library_path) == 0
        ):
            raise ValueError("epos_library_path must be a non-empty string.")
        if (
            not isinstance(self.protocol_stack_name, str)
            or len(self.protocol_stack_name) == 0
        ):
            raise ValueError("protocol_stack_name must be a non-empty string.")
        if not isinstance(self.device_name, str) or len(self.device_name) == 0:
            raise ValueError("device_name must be a non-empty string.")
        if not isinstance(self.position_min, (int, float)):
            raise ValueError("position_min must be an integer or float.")
        if not isinstance(self.position_max, (int, float)):
            raise ValueError("position_max must be an integer or float.")
        # ActuatorMaxon maps normalized [-1, 1] into [position_min,
        # position_max] and requires both within the unit interval;
        # enforce it here so a bad YAML fails at config time, not on the
        # bench.
        if not (0.0 <= self.position_min < self.position_max <= 1.0):
            raise ValueError(
                "Require 0.0 <= position_min < position_max <= 1.0, got "
                f"position_min={self.position_min}, "
                f"position_max={self.position_max}."
            )
        # EPOS speed API is integer-RPM: a sub-1-RPM max silently floors
        # every command to 0 RPM, so reject it loudly.
        if (
            not isinstance(self.max_actuation_speed, (int, float))
            or self.max_actuation_speed < 1.0
        ):
            raise ValueError(
                "max_actuation_speed must be a number >= 1.0 RPM "
                "(EPOS speed control is integer-RPM)."
            )
        if (
            not isinstance(self.max_actuation_current, (int, float))
            or self.max_actuation_current <= 0
        ):
            raise ValueError("max_actuation_current must be a positive number.")
        if not isinstance(self.node_id, int) or self.node_id <= 0:
            raise ValueError("node_id must be a positive integer.")
        if not isinstance(self.counts_per_rev, int) or self.counts_per_rev <= 0:
            raise ValueError("counts_per_rev must be a positive integer.")
        if (
            not isinstance(self.timeout, (int, float))
            or isinstance(self.timeout, bool)
            or self.timeout <= 0
        ):
            raise ValueError("timeout must be a positive number.")
        if not isinstance(self.use_real_position_mode, bool):
            raise ValueError("use_real_position_mode must be a boolean.")
        if (
            not isinstance(self.wait_timeout_s, (int, float))
            or isinstance(self.wait_timeout_s, bool)
            or self.wait_timeout_s <= 0
        ):
            raise ValueError("wait_timeout_s must be a positive number.")
