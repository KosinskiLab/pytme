"""
Tests for template rotation, resampling, rendering and standardization.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.ndimage import affine_transform

from tme._testing.fixtures import blob_template
from tme.core.rotation import exp_so
from tme.core.standardize import standardize
from tme.core.transform import half_grid, in_range, render, resample, rotate


def _scipy_rotate(volume, R, order):
    c = np.floor_divide(np.array(volume.shape), 2)
    return affine_transform(volume, R, offset=c - R @ c, order=order, mode="constant")


@pytest.mark.parametrize("order", [1, 3])
def test_identity_rotation_preserves_input(order):
    v = blob_template(24)
    assert jnp.allclose(rotate(jnp.asarray(v), jnp.eye(3), order), v, atol=1e-4)


def test_order3_agrees_with_scipy():
    v = blob_template(24)
    R = np.asarray(exp_so(jnp.asarray([0.3, -0.2, 0.5]), 3))
    want = _scipy_rotate(v, R, 3)
    got = np.asarray(rotate(jnp.asarray(v), jnp.asarray(R), 3))
    assert np.corrcoef(got.ravel(), want.ravel())[0, 1] > 0.999


@pytest.mark.parametrize(
    "shape",
    [
        (9, 9, 9),
        (7, 8, 9),
        # An axis shorter than the four-tap kernel folds the mirror reflection onto
        # itself.
        (2, 3, 4),
        (1, 5, 6),
        (3, 3, 3),
        (2, 2, 2),
    ],
)
def test_order3_matches_scipy_at_the_boundary(shape):
    v = np.random.default_rng(0).normal(size=shape).astype(np.float32)
    R = np.asarray(exp_so(jnp.asarray([0.05, -0.03, 0.02]), 3), dtype=np.float64)
    want = _scipy_rotate(v, R, 3)
    got = np.asarray(rotate(jnp.asarray(v), jnp.asarray(R), 3))
    assert np.allclose(got, want, atol=1e-5), np.abs(got - want).max()


def test_outside_volume_samples_zeroed():
    v = jnp.ones((6, 6, 6))
    coords = jnp.asarray([[-0.5, 0.0, 5.0, 5.5], [1.0] * 4, [1.0] * 4])
    for order in (0, 1, 3):
        got = np.asarray(resample(v, coords, order))
        assert got[0] == 0.0 and got[3] == 0.0
        assert np.allclose(got[1:3], 1.0, atol=1e-5)


@pytest.mark.parametrize("order", [-1, 2, 4, 5])
def test_resample_rejects_unsupported_orders(order: int):
    volume = jnp.ones((4, 4))
    coords = jnp.asarray([[1.0], [1.0]])

    with pytest.raises(ValueError):
        resample(volume, coords, order)


def test_standardize_masked_mean_and_variance():
    x = jnp.asarray(np.random.default_rng(0).normal(size=(8, 8, 8)))
    m = jnp.zeros((8, 8, 8)).at[2:6, 2:6, 2:6].set(1.0)
    out = standardize(x, m, jnp.sum(m))
    assert jnp.allclose(jnp.sum(out * m) / jnp.sum(m), 0.0, atol=1e-5)
    assert jnp.allclose(jnp.sum(out**2 * m) / jnp.sum(m), 1.0, atol=1e-5)


def test_rotation_matmul_runs_at_highest_precision():
    jaxpr = jax.make_jaxpr(lambda x: rotate(x, jnp.eye(3), 1))(jnp.ones((5, 4, 3)))
    dots = [e for e in jaxpr.eqns if e.primitive.name == "dot_general"]
    assert len(dots) == 1
    assert dots[0].params["precision"] == (jax.lax.Precision.HIGHEST,) * 2


@pytest.mark.parametrize("masked", [False, True], ids=["default-mask", "box-mask"])
def test_render_preserves_the_rotated_template(masked):
    t = jnp.asarray(blob_template(10))
    m = jnp.zeros((10, 10, 10)).at[2:8, 2:8, 2:8].set(1.0) if masked else None
    rotation = jnp.eye(3)
    g, mm, n = render(t, m, rotation, None, 3)
    assert g.shape == (10, 10, 10) and mm.shape == (10, 10, 10)
    assert jnp.allclose(g, t, atol=1e-4)
    assert jnp.allclose(n, 216.0 if masked else 1000.0)


def test_render_applies_the_template_filter():
    t, m = jnp.asarray(blob_template(8)), jnp.ones((8, 8, 8))
    rotation = jnp.eye(3)
    lowpass = jnp.zeros((8, 8, 5)).at[:2, :2, :2].set(1.0)
    plain, _, _ = render(t, m, rotation, None, 3)
    filtered, _, _ = render(t, m, rotation, lowpass, 3)
    assert not jnp.allclose(plain, filtered, atol=1e-3)


def test_standardize_zeroes_outside_mask():
    x = jnp.asarray(np.random.default_rng(1).normal(size=(8, 8, 8))) + 5.0
    m = jnp.zeros((8, 8, 8)).at[2:6, 2:6, 2:6].set(1.0)
    out = standardize(x, m, jnp.sum(m))
    assert jnp.allclose(out * (1 - m), 0.0)


def test_standardize_soft_mask_weights_moments():
    rng = np.random.default_rng(2)
    x = jnp.asarray(rng.normal(size=(8, 8, 8)))
    m = jnp.asarray(rng.uniform(0.2, 1.0, size=(8, 8, 8)))
    n_obs = jnp.sum(m)
    scaled = standardize(x, m, n_obs) / m
    assert jnp.allclose(jnp.sum(scaled * m) / n_obs, 0.0, atol=1e-5)
    assert jnp.allclose(jnp.sum(scaled**2 * m) / n_obs, 1.0, atol=1e-5)


@pytest.mark.parametrize("offset", [-10000.0, -1000.0, 0.0, 1000.0, 10000.0])
@pytest.mark.parametrize("axis", [None, 0, (1, 2)])
@pytest.mark.parametrize("soft_mask", [False, True])
def test_standardize_large_offset_matches_float64(
    offset: float, axis: int | tuple[int, ...] | None, soft_mask: bool
):
    rng = np.random.default_rng(3)
    data = (rng.normal(size=(9, 5, 7)) + offset).astype(np.float32)
    mask = rng.uniform(0.2, 1.0, size=data.shape).astype(np.float32)
    if not soft_mask:
        mask[:] = 1
    mask[1:3, 1:3, 2:4] = 0

    x, weights = data.astype(np.float64), mask.astype(np.float64)
    mean = np.average(x, weights=weights, axis=axis, keepdims=True)
    variance = np.average((x - mean) ** 2, weights=weights, axis=axis, keepdims=True)
    expected = (x - mean) / np.sqrt(np.maximum(variance, 1e-12)) * weights

    mask = jnp.asarray(mask)
    n_obs = jnp.sum(mask, axis=axis, keepdims=True)
    result = jax.jit(standardize, static_argnames=("axis",))(
        jnp.asarray(data), mask, n_obs, axis=axis
    )

    # The float32 mean still rounds at the input's magnitude.
    atol = 5e-3 if offset else 2e-5
    np.testing.assert_allclose(result, expected, rtol=2e-5, atol=atol)


def test_render_filter_uses_unit_gain():
    rng = np.random.default_rng(0)
    box = (9, 10, 11)
    template = jnp.asarray(rng.normal(size=box), jnp.float32)
    rotation = jnp.eye(3)
    crop = tuple(slice(n) for n in box)

    # Varying across frequency, so a dropped multiply is visible as well as a gain.
    filt = jnp.asarray(rng.uniform(0.1, 0.9, size=(9, 10, 6)), jnp.float32)

    rotated, _, _ = render(template, None, rotation, None, 1)
    got, _, _ = render(template, None, rotation, filt, 1)
    want = jnp.fft.irfftn(jnp.fft.rfftn(rotated[crop]) * filt, s=box)

    np.testing.assert_allclose(got[crop], want, atol=1e-4)


def test_cubic_range_rule_matches_relion():
    shape = (48, 48, 48)
    kept = {
        (24, 0, 0): True,
        (17, 17, 0): True,
        (17, 17, 4): True,
        (17, 17, 5): False,
        (0, 0, 24): True,
        (-24, 0, 0): True,
    }
    index = np.array(list(kept))
    assert in_range(index, shape).tolist() == list(kept.values())


def test_non_cubic_range_uses_physical_frequency():
    shape = (48, 32, 24)
    index = np.array([[0, 16, 0], [0, 0, 12], [24, 0, 0], [12, 8, 6], [0, 16, 12]])
    assert in_range(index, shape).tolist() == [True, True, True, True, False]


def test_range_scale_uses_longest_axis():
    index = np.array([[14, 0, 10], [15, 0, 10]])
    assert in_range(index, (32, 24, 48)).tolist() == [True, False]
    assert in_range(index[:, ::-1], (48, 24, 32)).tolist() == [True, False]


def test_range_rule_jit_invariant():
    shape = (48, 48, 48)
    index = half_grid(shape)
    traced = jax.jit(lambda i: in_range(i, shape))(index)
    assert np.array_equal(np.asarray(traced), np.asarray(in_range(index, shape)))


@pytest.mark.parametrize("shape", [(16,) * 3, (15,) * 3, (16, 12), (9, 8)])
def test_half_grid_matches_rfft_raster_order(shape):
    index = half_grid(shape)
    rfft = shape[:-1] + (shape[-1] // 2 + 1,)
    assert index.shape == (int(np.prod(rfft)), len(shape))
    assert index[1].tolist() == [0] * (len(shape) - 1) + [1]
    assert index[:, -1].min() == 0 and index[:, 0].min() == -(shape[0] // 2)


@pytest.mark.parametrize("shape", [(9, 10), (9, 10, 11)])
def test_cubic_sampler_derivatives_match_autodiff(shape):
    from tme.core.transform import _cubic_rows, _cubic_sample

    rng = np.random.default_rng(len(shape))
    coeffs = jnp.asarray(rng.standard_normal(shape), jnp.float32)
    coords = jnp.asarray(rng.uniform(0.5, 7.5, (len(shape), 40)), jnp.float32)

    def loss(sample):
        return lambda c, x: jnp.sum(jnp.sin(sample(c, x)))

    got = jax.grad(loss(_cubic_sample), argnums=(0, 1))(coeffs, coords)
    want = jax.grad(loss(_cubic_rows), argnums=(0, 1))(coeffs, coords)
    for a, b in zip(got, want):
        np.testing.assert_allclose(a, b, atol=2e-6)
    assert float(jnp.abs(want[1]).max()) > 0.1

    def curvature(sample):
        flat = coords[:, :3].reshape(-1)
        return jax.hessian(lambda x: loss(sample)(coeffs, x.reshape(len(shape), 3)))(
            flat
        )

    np.testing.assert_allclose(
        curvature(_cubic_sample), curvature(_cubic_rows), atol=1e-5
    )
