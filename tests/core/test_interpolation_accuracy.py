"""
Tests for the interpolation error of template rotation.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import jax.numpy as jnp
import numpy as np
from scipy.ndimage import affine_transform

from tme._testing.fixtures import blob_template
from tme.core.transform import rotate


def _err(a, ref):
    a, ref = np.asarray(a).ravel(), ref.ravel()
    return 1 - np.corrcoef(a, ref)[0, 1]


def test_linear_and_cubic_rotation_accuracy():
    v = blob_template(64)
    theta = np.deg2rad(45)
    R = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1.0],
        ]
    )
    c = np.floor_divide(np.array(v.shape), 2)
    ref = affine_transform(v, R, offset=c - R @ c, order=5, mode="constant")
    e1 = _err(rotate(jnp.asarray(v), jnp.asarray(R), 1), ref)
    e3 = _err(rotate(jnp.asarray(v), jnp.asarray(R), 3), ref)
    assert e1 < 1e-3, f"order-1 unexpectedly poor: {e1}"
    assert e3 < 1e-5, f"order-3 unexpectedly poor: {e3}"
    assert e3 < e1
