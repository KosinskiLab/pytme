"""
Tests for the rotation exponential map and retraction.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import jax
import jax.numpy as jnp
import pytest

from tme.core.rotation import exp_so, retract
from tme.core.types import Poses


@pytest.mark.parametrize("ndim", [2, 3])
def test_exp_of_zero_is_identity(ndim):
    w = jnp.zeros(1 if ndim == 2 else 3)
    assert jnp.allclose(exp_so(w, ndim), jnp.eye(ndim), atol=1e-6)


@pytest.mark.parametrize("ndim", [2, 3])
def test_exp_produces_a_rotation(ndim):
    w = jnp.asarray([0.3]) if ndim == 2 else jnp.asarray([0.3, -0.7, 0.2])
    R = exp_so(w, ndim)
    assert jnp.allclose(R @ R.T, jnp.eye(ndim), atol=1e-5)
    assert jnp.allclose(jnp.linalg.det(R), 1.0, atol=1e-5)


def test_exp_is_differentiable_at_zero():
    g = jax.grad(lambda w: exp_so(w, 3)[0, 1])(jnp.zeros(3))
    assert jnp.all(jnp.isfinite(g)), "series expansion must cover the w=0 singularity"


def test_exp_matches_rodrigues_away_from_zero():
    w = jnp.asarray([0.2, 0.5, -0.3])
    theta = jnp.linalg.norm(w)
    axis = w / theta
    K = jnp.asarray(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    expected = jnp.eye(3) + jnp.sin(theta) * K + (1 - jnp.cos(theta)) * (K @ K)
    assert jnp.allclose(exp_so(w, 3), expected, atol=1e-5)


def test_retract_composes_on_the_left():
    # An identity base commutes with anything and cannot tell left from right.
    base = exp_so(jnp.asarray([0.0, 0.9, 0.0]), 3)
    p = Poses(rotation=base, translation=jnp.zeros(3))
    d = jnp.asarray([0.1, 0.0, 0.0, 1.0, 2.0, 3.0])
    out = retract(p, d)
    assert jnp.allclose(out.translation, jnp.asarray([1.0, 2.0, 3.0]))
    assert jnp.allclose(out.rotation, exp_so(d[:3], 3) @ base, atol=1e-6)
    assert not jnp.allclose(out.rotation, base @ exp_so(d[:3], 3), atol=1e-3)


def test_retract_2d_uses_a_single_angle_dof():
    p = Poses(rotation=jnp.eye(2), translation=jnp.zeros(2))
    d = jnp.asarray([0.4, 1.0, -2.0])
    out = retract(p, d)
    assert jnp.allclose(out.translation, jnp.asarray([1.0, -2.0]))
    assert jnp.allclose(out.rotation, exp_so(d[:1], 2))
