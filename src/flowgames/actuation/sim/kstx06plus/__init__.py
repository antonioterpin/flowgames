"""The simulated KSTX06plus hydrofoil joints.

``foil`` turns the seven joint angles into the foil's shape: its chord, its
span and its profile at unit chord, for the water channel's force law.
"""

from .foil import FoilShape, foil_shape

__all__ = ["FoilShape", "foil_shape"]
