"""The simulated KSTX06plus hydrofoil joints.

``foil`` turns the seven joint angles into the foil's shape: its chord, its
span and its profile at unit chord, for the water channel's force law.
``actuator`` is the joints' twin, which moves like the hardware and pushes
that shape to the water channel.
"""

from .actuator import ActuatorSimKstx06Plus
from .foil import FoilShape, foil_shape

__all__ = ["ActuatorSimKstx06Plus", "FoilShape", "foil_shape"]
