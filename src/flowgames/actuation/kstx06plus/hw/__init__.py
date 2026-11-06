"""KSTX06plus joint CAN actuator module."""

from ..config import (
    JOINT_ANGLE_DEFAULT_DEG,
    JOINT_ANGLE_LIMIT_DEG,
    ActuatorConfigKstx06Plus,
)
from ..timing import SETPOINT_PERIOD_S
from .actuator import ActuatorKstx06Plus
from .protocol import (
    Kstx06PlusActivateCommand,
    Kstx06PlusAngleTelemetry,
    Kstx06PlusDiagnosticCommand,
    Kstx06PlusHeartbeatCommand,
    Kstx06PlusReply,
    Kstx06PlusSetAngleCommand,
    MessageType,
    arbitration_id,
    decode_reply,
    parse_arbitration_id,
)

__all__ = [
    "JOINT_ANGLE_DEFAULT_DEG",
    "JOINT_ANGLE_LIMIT_DEG",
    "SETPOINT_PERIOD_S",
    "ActuatorConfigKstx06Plus",
    "ActuatorKstx06Plus",
    "Kstx06PlusActivateCommand",
    "Kstx06PlusAngleTelemetry",
    "Kstx06PlusDiagnosticCommand",
    "Kstx06PlusHeartbeatCommand",
    "Kstx06PlusReply",
    "Kstx06PlusSetAngleCommand",
    "MessageType",
    "arbitration_id",
    "decode_reply",
    "parse_arbitration_id",
]
