"""
Euclidean distance transform.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import jax.numpy as jnp
from jax import Array, lax

__all__ = ["distance_transform"]

# Byte budget for the ``(chunk, n, n)`` intermediate of :func:`_min_plus`.
_CHUNK_BYTES = 64 << 20
_MIN_STEPS = 4


def _chunk_size(lines: int, n: int, itemsize: int) -> int:
    """Lines per :func:`_min_plus` call, split evenly to keep the pad copy small."""
    cap = max(1, _CHUNK_BYTES // (n * n * itemsize))
    steps = max(min(lines, _MIN_STEPS), -(-lines // cap))
    return max(1, -(-lines // steps))


def _min_plus(f: Array) -> Array:
    """
    ``min_y f[..., y] + (x - y)**2`` evaluated directly, for every line of ``f``.

    Quadratic in the line length, but faster than the linear lower-envelope
    algorithm at typical sizes.
    """
    q = jnp.arange(f.shape[-1], dtype=f.dtype)
    d = q[:, None] - q[None, :]
    return jnp.min(f[..., None, :] + d * d, axis=-1)


def _along_axis(f: Array, axis: int) -> Array:
    """Apply :func:`_min_plus` to every line of ``f`` along ``axis``, in blocks."""
    f = jnp.moveaxis(f, axis, -1)
    shape = f.shape
    lines = f.reshape(-1, shape[-1])

    chunk = _chunk_size(lines.shape[0], shape[-1], f.dtype.itemsize)
    if chunk >= lines.shape[0]:
        out = _min_plus(lines)
    else:
        count = lines.shape[0]
        pad = (-count) % chunk
        if pad:
            lines = jnp.concatenate(
                [lines, jnp.zeros((pad, shape[-1]), lines.dtype)], axis=0
            )
        blocks = lines.reshape(-1, chunk, shape[-1])
        out = lax.map(_min_plus, blocks).reshape(-1, shape[-1])[:count]

    return jnp.moveaxis(out.reshape(shape), -1, axis)


def _binary_axis(f: Array, axis: int, empty: float) -> Array:
    """
    First pass over a 0/``empty`` input, using two cumulative scans instead of the
    min-plus.

    With ``empty`` above every attainable squared distance, the result is the
    squared distance to the nearest zero along the line.
    """
    f = jnp.moveaxis(f, axis, -1)
    idx = jnp.arange(f.shape[-1], dtype=f.dtype)
    hit = f == 0.0

    last = f.ndim - 1
    left = lax.cummax(jnp.where(hit, idx, -jnp.inf), axis=last)
    right = lax.cummin(jnp.where(hit, idx, jnp.inf), axis=last, reverse=True)

    d = jnp.minimum(idx - left, right - idx)
    return jnp.moveaxis(jnp.where(jnp.isinf(d), empty, d * d), -1, axis)


def distance_transform(mask: Array) -> Array:
    """
    Compute Euclidean distances to the nearest nonzero voxel.

    Parameters
    ----------
    mask : array_like
        Input grid whose nonzero elements mark the feature voxels.

    Returns
    -------
    Array
        Distance field with the same shape as `mask`. A mask without feature
        voxels yields a large finite value everywhere.

    See Also
    --------
    scipy.ndimage.distance_transform_edt : Compute distances to zero-valued voxels.

    Examples
    --------
    >>> distance_transform([0, 1, 0, 0]).tolist()
    [1.0, 0.0, 1.0, 2.0]
    """
    mask = jnp.asarray(mask) != 0

    # Above any attainable squared distance.
    empty = float(sum(s * s for s in mask.shape)) + 1.0

    out = _binary_axis(jnp.where(mask, 0.0, empty), 0, empty)
    for axis in range(1, mask.ndim):
        out = _along_axis(out, axis)
    return jnp.sqrt(out)
