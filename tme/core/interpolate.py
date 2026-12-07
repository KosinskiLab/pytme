"""
Interpolation weights, the cubic B-spline prefilter and d-linear splatting.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from functools import cache
from itertools import product

import jax.numpy as jnp
import numpy as np
from jax import Array, lax

__all__ = ["linear_weights", "splat", "spline_filter", "spline_weights"]

# Single pole of the order-n B-spline transfer function.
_POLES = {2: np.sqrt(8.0) - 3.0, 3: np.sqrt(3.0) - 2.0}


def spline_weights(t: Array) -> Array:
    """
    Cubic B-spline weights at fractional offset ``t`` for taps -1, 0, 1, 2.

    Parameters
    ----------
    t : Array
        Offset in [0, 1) from the tap at index 0.

    Returns
    -------
    Array
        Weights stacked along a new leading axis of length four.
    """
    t2 = t * t
    t3 = t * t2
    return jnp.stack(
        [
            (1.0 - 3.0 * t + 3.0 * t2 - t3) / 6.0,
            (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
            (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
            t3 / 6.0,
        ]
    )


def _causal_weights(n: int, pole: float) -> np.ndarray:
    """
    Weights of the exact causal initialisation under mirror extension.

    Parameters
    ----------
    n : int
        Samples along the filtered axis, at least two.
    pole : float
        Pole of the recursion, inside the unit circle.

    Returns
    -------
    np.ndarray
        ``(n,)`` weights whose dot product with the input gives ``c+[0]``.
    """
    # Sum over one period and divide out periodicity to obtain c+[0].
    j = np.arange(n)
    weights = pole**j + pole ** (2 * n - 2 - j)
    weights[0] -= pole ** (2 * n - 2)
    weights[n - 1] = pole ** (n - 1)
    return weights / (1.0 - pole ** (2 * n - 2))


@cache
def _filter_matrix(n: int, pole: float, dtype: np.dtype) -> np.ndarray:
    """
    Dense operator of the gain, causal and anticausal recursions along one axis.

    Parameters
    ----------
    n : int
        Samples along the filtered axis, at least two.
    pole : float
        Pole of the recursion, inside the unit circle.
    dtype : np.dtype
        Dtype of the returned matrix.

    Returns
    -------
    np.ndarray
        ``(n, n)`` matrix mapping samples to spline coefficients along the axis.
    """
    x = np.eye(n, dtype=np.float64) * ((1.0 - pole) * (1.0 - 1.0 / pole))

    forward = np.empty_like(x)
    forward[0] = _causal_weights(n, pole) @ x
    for i in range(1, n):
        forward[i] = x[i] + pole * forward[i - 1]

    out = np.empty_like(x)
    out[n - 1] = pole / (pole * pole - 1.0) * (forward[n - 1] + pole * forward[n - 2])
    for i in range(n - 2, -1, -1):
        out[i] = pole * (out[i + 1] - forward[i])
    return out.astype(dtype)


def spline_filter(x: Array, order: int = 3) -> Array:
    """
    B-spline coefficients of ``x`` under mirror boundary conditions.

    Parameters
    ----------
    x : Array
        Input of arbitrary rank.
    order : int
        Spline order. Orders below two need no prefiltering and pass through.

    Returns
    -------
    Array
        Coefficients suitable for order-``order`` sampling, shaped like ``x``.

    Raises
    ------
    NotImplementedError
        If ``order`` is not supported.
    """
    if order < 2:
        return x
    if order not in _POLES:
        raise NotImplementedError(f"Spline order {order} is not supported.")

    pole = _POLES[order]
    for axis in range(x.ndim):
        n = x.shape[axis]
        if n == 1:
            continue
        matrix = jnp.asarray(_filter_matrix(n, pole, np.dtype(x.dtype)))

        # Avoid precision loss from XLA lowering F32 dot to TF32 on Ampere and later.
        x = jnp.moveaxis(
            jnp.tensordot(matrix, x, axes=(1, axis), precision=lax.Precision.HIGHEST),
            0,
            axis,
        )
    return x


def linear_weights(
    points: Array | np.ndarray,
) -> tuple[Array | np.ndarray, Array | np.ndarray]:
    """
    Grid corners around each point and their d-linear weights.

    Parameters
    ----------
    points : Array or np.ndarray
        Fractional grid positions (n, d).

    Returns
    -------
    tuple of Array or np.ndarray
        Integer corners (2**d, n, d) and weights (2**d, n). The weights of a point
        sum to one. NumPy points give NumPy arrays computed on the host.
    """
    # Host geometry stays in float64 and off the device, where every op compiles.
    xp = np if isinstance(points, np.ndarray) else jnp
    points = xp.asarray(points)
    base = xp.floor(points)
    fraction = points - base
    offsets = xp.asarray(list(product((0, 1), repeat=points.shape[-1])))

    corners = base.astype(xp.int32)[None] + offsets[:, None]
    weights = xp.where(offsets[:, None], fraction[None], 1 - fraction[None])
    return corners, weights.prod(axis=-1)


def splat(points: Array, values: Array, shape: tuple[int, ...]) -> Array:
    """
    Add ``values`` at fractional ``points`` to a grid by d-linear interpolation.

    Parameters
    ----------
    points : Array
        Fractional grid positions (n, d).
    values : Array
        Value of each point (n,).
    shape : tuple of int
        Grid shape. Corners outside the grid are dropped.

    Returns
    -------
    Array
        Float32 grid (``shape``).
    """
    corners, weights = linear_weights(points)
    upper = jnp.asarray(shape) - 1
    inside = jnp.all((corners >= 0) & (corners <= upper), axis=-1)

    # Negative indices would wrap, so outside corners add zero at a clipped index.
    index = tuple(jnp.moveaxis(jnp.clip(corners, 0, upper), -1, 0))
    added = jnp.where(inside, weights * jnp.asarray(values), 0)
    return jnp.zeros(shape, dtype=jnp.float32).at[index].add(added)
