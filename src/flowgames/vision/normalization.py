"""Optional flow scaling, with the physical range retained separately."""

import numpy as np


def normalize_flow(flow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map the whole field (both components) to [-1, 1].

    Return the original [minimum, maximum] in displacement units. A constant
    field maps to zero; its constant value is retained in both range entries.
    No spatial or component-dependent scaling is applied.
    """
    flow = np.asarray(flow, dtype=np.float32)
    if not flow.size or not np.isfinite(flow).all():
        raise ValueError("Flow normalization requires a nonempty finite field.")
    bounds = np.asarray([flow.min(), flow.max()], dtype=np.float32)
    span = float(bounds[1]) - float(bounds[0])
    normalized = (2 * (flow - bounds[0]) / span - 1
                  if span > 1e-6 else np.zeros_like(flow))
    return np.clip(normalized, -1, 1).astype(np.float32), bounds
