"""
Tests for the B-spline prefilter, d-linear weights and splatting.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.ndimage import spline_filter as scipy_spline_filter

from tme.core.interpolate import linear_weights, splat, spline_filter, spline_weights


@pytest.mark.parametrize(
    "shape", [(17,), (16, 16), (8, 9, 10), (1,), (2,), (3,), (1, 5), (2, 3, 4)]
)
def test_prefilter_matches_scipy(shape):
    x = np.random.default_rng(0).normal(size=shape).astype(np.float32)
    want = scipy_spline_filter(x, order=3, mode="mirror")
    got = np.asarray(spline_filter(jnp.asarray(x), order=3))
    assert np.allclose(got, want, atol=1e-4), np.abs(got - want).max()


def test_cubic_weights_sum_to_one():
    for t in (0.0, 0.25, 0.5, 0.9):
        assert np.isclose(float(jnp.sum(spline_weights(jnp.asarray(t)))), 1.0)


def test_order_one_is_identity():
    x = jnp.arange(10.0)
    assert jnp.allclose(spline_filter(x, order=1), x)


def test_recursive_filter_gradients():
    def objective(a):
        return jnp.sum(spline_filter(a) ** 2)

    x = jnp.asarray(np.random.default_rng(2).normal(size=(5,)).astype(np.float32))
    assert np.all(np.isfinite(np.asarray(jax.grad(objective)(x))))
    assert np.all(np.isfinite(np.asarray(jax.hessian(objective)(x))))


def test_filter_is_linear():
    rng = np.random.default_rng(3)
    a, b = (jnp.asarray(rng.normal(size=(9, 9)).astype(np.float32)) for _ in range(2))
    combined = spline_filter(a + 2.0 * b)
    separate = spline_filter(a) + 2.0 * spline_filter(b)
    assert np.allclose(np.asarray(combined), np.asarray(separate), atol=1e-4)


def test_unsupported_order_raises():
    with pytest.raises(NotImplementedError):
        spline_filter(jnp.arange(5.0), order=5)


def test_prefilter_precision_matches_dtype():
    jaxpr = jax.make_jaxpr(lambda x: spline_filter(x, 3))(jnp.ones((5, 4, 3)))
    dots = [e for e in jaxpr.eqns if e.primitive.name == "dot_general"]
    assert len(dots) == 3
    for eqn in dots:
        assert eqn.params["precision"] == (
            jax.lax.Precision.HIGHEST,
            jax.lax.Precision.HIGHEST,
        )


@pytest.mark.parametrize("ndim", (2, 3))
def test_splat_preserves_mass_and_center(ndim):
    rng = np.random.default_rng(0)
    points = rng.uniform(1, 8, size=(5, ndim))
    values = rng.uniform(0.5, 2, size=5)

    grid = splat(points, values, (10,) * ndim)

    coordinates = np.indices(grid.shape).reshape(ndim, -1)
    np.testing.assert_allclose(grid.sum(), values.sum(), rtol=1e-6)
    np.testing.assert_allclose(coordinates @ grid.ravel(), values @ points, rtol=1e-5)


def test_outside_corners_dropped():
    grid = splat(np.array([[-0.25, 2.0], [3.5, 3.0]]), np.ones(2), (4, 4))

    np.testing.assert_allclose(grid.sum(), 0.75 + 0.5)
    assert grid[0, 2] == pytest.approx(0.75)
    assert grid[3, 3] == pytest.approx(0.5)


def test_linear_weights_keep_numpy_on_the_host():
    points = np.random.default_rng(0).uniform(-3, 3, size=(50, 3))
    corners, weights = linear_weights(points)
    assert isinstance(corners, np.ndarray) and isinstance(weights, np.ndarray)
    assert weights.dtype == np.float64
    expect_corners, expect_weights = linear_weights(jnp.asarray(points))
    np.testing.assert_array_equal(corners, expect_corners)
    np.testing.assert_allclose(weights, expect_weights, atol=1e-6)
