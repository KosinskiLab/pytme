"""
Real-space views of half-grid spectra and a stand-in spec shared by the spectral score tests.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import jax.numpy as jnp
import numpy as np

from tme.core.fourier import inverse_scale, irfftn_at, rfftn_at
from tme.core.scores import SpectralScore
from tme.core.transform import half_grid, in_range

LIKE_CC = SpectralScore(response=lambda m: m.cross)


def _rshape(shape):
    return tuple(shape[:-1]) + (shape[-1] // 2 + 1,)


def to_real(v, shape):
    ft = jnp.asarray(v).reshape(_rshape(shape)) * inverse_scale(shape)
    return np.asarray(irfftn_at(ft, shape))


def range_limit(x, shape):
    keep = in_range(half_grid(shape), shape).reshape(_rshape(shape))
    ft = rfftn_at(jnp.asarray(x, dtype=jnp.float32), shape)
    return to_real(jnp.where(keep, ft, 0), shape)
