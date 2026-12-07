"""
Masked normalisation of template densities.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import jax.numpy as jnp
from jax import Array, lax

__all__ = ["standardize"]


def standardize(
    data: Array,
    mask: Array,
    n_obs: Array,
    axis: int | tuple[int, ...] | None = None,
) -> Array:
    """
    Normalise ``data`` to zero mean and unit variance over the masked region.

    Parameters
    ----------
    data : Array
        Input array.
    mask : Array
        Weights defining the region the moments are computed over.
    n_obs : Array
        Sum of ``mask`` over ``axis``, with ``keepdims=True``.
    axis : int or tuple of int, optional
        Axes to reduce over. Defaults to all of them.

    Returns
    -------
    Array
        Standardised array, shaped like ``data`` and multiplied by ``mask``.
    """
    mean = jnp.sum(data * mask, axis=axis, keepdims=True) / n_obs
    centered = data - mean
    var = jnp.sum(centered * centered * mask, axis=axis, keepdims=True) / n_obs

    # Avoid zero variance in constant regions.
    out = centered * lax.rsqrt(jnp.maximum(var, 1e-12))
    return out * mask
