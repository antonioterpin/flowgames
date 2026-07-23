"""Type aliases used in FlowGames."""

from typing import TypeAlias

import jax
import numpy as np
from numpy.typing import NDArray

PRNGKey: TypeAlias = jax.Array

Scalar: TypeAlias = int | float | bool
ActionValue: TypeAlias = (
    Scalar | NDArray[np.generic] | jax.Array | dict[str, float]
)
ObservationValue: TypeAlias = Scalar | NDArray[np.generic] | jax.Array | None
