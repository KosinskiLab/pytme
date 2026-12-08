"""
Phase-scrambled null templates for empirical background correction.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import jax
import jax.numpy as jnp
from jax import Array

__all__ = ["scramble_phases"]


def scramble_phases(template: Array, key: Array) -> Array:
    """
    Randomise the phases of ``template`` while preserving its amplitude spectrum.

    Parameters
    ----------
    template : Array
        Input density.
    key : Array
        PRNG key.

    Returns
    -------
    Array
        Phase-scrambled density, shaped like ``template``.
    """
    template = jnp.asarray(template)
    amp = jnp.abs(jnp.fft.rfftn(template))
    eps = jnp.finfo(amp.dtype).resolution

    noise = jnp.fft.rfftn(jax.random.normal(key, template.shape, dtype=amp.dtype))
    noise = noise / jnp.maximum(jnp.abs(noise), eps)
    out = jnp.fft.irfftn(noise * amp, s=template.shape)

    flip = jnp.sign(jnp.sum(out)) != jnp.sign(jnp.sum(template))
    return jnp.where(flip, -out, out).astype(template.dtype)
