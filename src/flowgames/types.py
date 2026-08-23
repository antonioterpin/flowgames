"""Type aliases used in FlowGames."""

from typing import TypeAlias

import jax
import numpy as np
from numpy.typing import NDArray

PHASE_CLOCK_OBS_KEY = "phase_clock"

# We use a sentinel (https://en.wikipedia.org/wiki/Sentinel_value) to mark
# "error_message was not provided"
# so that update() can distinguish from "error_message=None".
# Unlike None, this explicitly means "do not change the existing value".
# object() is unique (https://www.w3schools.com/python/ref_func_object.asp)
UNSPECIFIED = object()

PRNGKey: TypeAlias = jax.Array

Scalar: TypeAlias = int | float | bool
ActionValue: TypeAlias = (
    Scalar | NDArray[np.generic] | jax.Array | dict[str, float]
)
ObservationValue: TypeAlias = Scalar | NDArray[np.generic] | jax.Array | None
