"""
Tests for the Laplace filter.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import jax.numpy as jnp
import numpy as np
import pytest

from tme.core.transform import apply_filter
from tme.filters import Laplace


def _stencil(x):
    out = -2.0 * x.ndim * x
    for axis in range(x.ndim):
        out = out + np.roll(x, 1, axis) + np.roll(x, -1, axis)
    return out


@pytest.mark.parametrize("shape", [(12, 9), (8, 11, 10)])
def test_laplace_matches_circular_stencil(shape):
    x = np.random.default_rng(0).normal(size=shape).astype(np.float32)
    response = Laplace()(shape=shape, real=True)["data"]
    got = apply_filter(jnp.asarray(x), jnp.asarray(response))
    np.testing.assert_allclose(got, _stencil(x), atol=1e-4)
