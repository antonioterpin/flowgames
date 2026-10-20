"""The closed natural cubic spline the foil outline is fitted with.

A port of ``hydrofoil.geometry.spline`` from the hydrofoil repository: x
and y are each a natural cubic spline (zero curvature at both ends) of the
cumulative distance between consecutive points, solved with the Thomas
algorithm. Plain NumPy, as there, so it gives the same curve.
"""

import numpy as np


def sample_closed_spline(points: np.ndarray, num_samples: int) -> np.ndarray:
    """Fits a closed spline through ``points`` and samples it evenly.

    The loop is closed by repeating the first point at the end; the curve
    is natural there too, so it has zero curvature where it closes.

    Args:
        points: The points to pass through, in order, shape ``(n, 2)``. No
            two consecutive points may coincide.
        num_samples: How many points to sample, evenly spaced along the
            spline's parameter.

    Returns:
        The sampled curve, shape ``(num_samples, 2)``. Its first and last
        samples are the same point, where the loop closes.
    """
    closed = np.vstack([points, points[:1]])
    segment_lengths = np.sqrt(np.sum(np.diff(closed, axis=0) ** 2, axis=1))
    t = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    tq = np.linspace(t[0], t[-1], num_samples)
    return np.column_stack(
        [
            _evaluate(
                t, closed[:, axis], _second_derivatives(t, closed[:, axis]), tq
            )
            for axis in (0, 1)
        ]
    )


def _second_derivatives(t: np.ndarray, values: np.ndarray) -> np.ndarray:
    """A natural cubic spline's second derivative at each knot.

    Args:
        t: Knot parameters, strictly increasing, shape ``(n,)``.
        values: Knot values, shape ``(n,)``.

    Returns:
        Second derivatives, shape ``(n,)``, zero at both ends.
    """
    h = np.diff(t)
    rhs = 6.0 * (
        (values[2:] - values[1:-1]) / h[1:]
        - (values[1:-1] - values[:-2]) / h[:-1]
    )
    inner = _solve_tridiagonal(h[1:-1], 2.0 * (h[:-1] + h[1:]), h[1:-1], rhs)
    return np.concatenate(([0.0], inner, [0.0]))


def _solve_tridiagonal(
    lower: np.ndarray, diagonal: np.ndarray, upper: np.ndarray, rhs: np.ndarray
) -> np.ndarray:
    """Solves a tridiagonal system with the Thomas algorithm.

    The spline's system is diagonally dominant, so no pivot is zero.

    Args:
        lower: Subdiagonal, shape ``(n - 1,)``.
        diagonal: Main diagonal, shape ``(n,)``.
        upper: Superdiagonal, shape ``(n - 1,)``.
        rhs: Right-hand side, shape ``(n,)``.

    Returns:
        The solution, shape ``(n,)``.
    """
    n = len(diagonal)
    pivots = diagonal.copy()
    eliminated = rhs.copy()
    for i in range(1, n):
        w = lower[i - 1] / pivots[i - 1]
        pivots[i] -= w * upper[i - 1]
        eliminated[i] -= w * eliminated[i - 1]
    x = np.zeros(n)
    x[-1] = eliminated[-1] / pivots[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (eliminated[i] - upper[i] * x[i + 1]) / pivots[i]
    return x


def _evaluate(
    t: np.ndarray, values: np.ndarray, m: np.ndarray, tq: np.ndarray
) -> np.ndarray:
    """Evaluates a natural cubic spline at query parameters.

    Args:
        t: Knot parameters, shape ``(n,)``.
        values: Knot values, shape ``(n,)``.
        m: Knot second derivatives, from :func:`_second_derivatives`.
        tq: Query parameters within ``[t[0], t[-1]]``.

    Returns:
        The spline's values at ``tq``.
    """
    # Each query's interval; the last query sits on the last knot, which
    # belongs to the last interval.
    i = np.minimum(np.searchsorted(t, tq, side="right") - 1, len(t) - 2)
    h = t[i + 1] - t[i]
    a = (t[i + 1] - tq) / h
    b = (tq - t[i]) / h
    return (
        m[i] * (a**3) * h**2 / 6.0
        + m[i + 1] * (b**3) * h**2 / 6.0
        + (values[i] - m[i] * h**2 / 6.0) * a
        + (values[i + 1] - m[i + 1] * h**2 / 6.0) * b
    )
