"""
Tests for the Fourier rotation of a prepared reference.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _spectral import range_limit, to_real

from tme.core.fourier import physical, rfftn_at
from tme.core.transform import (
    gridding_correction,
    half_grid,
    in_range,
    prepare_spectrum,
    rotate,
    rotate_spectrum,
)

SHAPES = [(24, 24, 24), (23, 23, 23), (24, 20, 18), (20, 20), (21, 20)]


def _random_rotation(rng, ndim):
    q, r = np.linalg.qr(rng.normal(size=(ndim, ndim)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _blobs(shape, seed):
    rng = np.random.default_rng([7, seed])
    ndim = len(shape)
    center = np.floor_divide(shape, 2)
    blobs = []
    for _ in range(3):
        amplitude = rng.uniform(0.5, 1.5)
        direction = rng.normal(size=ndim)
        direction /= np.linalg.norm(direction)
        mean = center + direction * rng.uniform(0, 0.25 * min(shape))
        axes = _random_rotation(rng, ndim)
        sigma = rng.uniform(1.5, 3.0, size=ndim)
        blobs.append((amplitude, mean, axes @ np.diag(sigma**2) @ axes.T))
    return blobs, _random_rotation(rng, ndim)


def _evaluate(blobs, points):
    total = np.zeros(points.shape[:-1])
    for amplitude, mean, covariance in blobs:
        diff = points - mean
        quad = np.einsum("...i,ij,...j->...", diff, np.linalg.inv(covariance), diff)
        total += amplitude * np.exp(-0.5 * quad)
    return total


def _points(shape):
    return np.stack(np.indices(shape), axis=-1).astype(np.float64)


def _closed_form(shape, seed):
    blobs, rotation = _blobs(shape, seed)
    blob = _evaluate(blobs, _points(shape)).astype(np.float32)

    ndim = len(shape)
    center = np.floor_divide(shape, 2)
    nu = half_grid(shape) / np.asarray(shape, dtype=np.float64)
    expected = np.zeros(len(nu), dtype=np.complex128)
    for amplitude, mean, covariance in blobs:
        moved = rotation.T @ (mean - center) + center
        turned = rotation.T @ covariance @ rotation
        norm = (
            amplitude * (2 * np.pi) ** (ndim / 2) * np.sqrt(np.linalg.det(covariance))
        )
        decay = np.exp(-2 * np.pi**2 * np.einsum("fi,ij,fj->f", nu, turned, nu))
        expected += norm * decay * np.exp(-2j * np.pi * nu @ moved)
    return blob, rotation, expected


def _real(shape, seed):
    blobs, rotation = _blobs(shape, seed)
    center = np.floor_divide(shape, 2)
    return _evaluate(blobs, (_points(shape) - center) @ rotation.T + center)


def _rotate(spectrum, rotation, shape, center=None, index=None, pad=2):
    if center is None:
        center = np.floor_divide(shape, 2)
    return rotate_spectrum(spectrum, rotation, shape, pad, center, index)


def _spectrum(template, pad=2, center=None):
    if center is None:
        center = np.floor_divide(template.shape, 2)
    return prepare_spectrum(template, pad, center)


def _uncorrected(template, pad, center=None):
    divisor = gridding_correction(template.shape, pad)
    return _spectrum(jnp.asarray(template) * divisor, pad, center)


def _spectral_error(reference, rotation, shape, expected):
    got = np.asarray(_rotate(reference, rotation, shape)).reshape(-1)
    keep = np.asarray(in_range(half_grid(shape), shape))
    return np.linalg.norm(got[keep] - expected[keep]) / np.linalg.norm(expected[keep])


def _quarter_turn(axis):
    i, j = [a for a in range(3) if a != axis]
    rotation = np.eye(3)
    rotation[i, i] = rotation[j, j] = 0
    rotation[i, j], rotation[j, i] = -1, 1
    return rotation


def _centroid(v):
    v = np.clip(v, 0, None)
    return np.array([(v * g).sum() / v.sum() for g in np.indices(v.shape)])


def _compact_noise(shape, seed):
    center = np.floor_divide(shape, 2)
    radius = np.linalg.norm(np.moveaxis(np.indices(shape), 0, -1) - center, axis=-1)
    noise = np.random.default_rng(seed).normal(size=shape)
    return (noise * (radius < 0.35 * min(shape))).astype(np.float32)


def _corners(rotation, index, shape, pad):
    nu = np.asarray(physical(index, shape), dtype=np.float64)
    coords = nu @ np.asarray(rotation, dtype=np.float32).astype(np.float64).T
    coords = coords * pad * np.asarray(shape)
    base = np.floor(coords)
    frac = coords - base
    for corner in product((0, 1), repeat=len(shape)):
        weight = np.prod(np.where(corner, frac, 1 - frac), axis=-1)
        yield base.astype(int) + corner, weight


def _periodic_sample(x, rotation, index, pad, center=None):
    shape = x.shape
    if center is None:
        center = np.floor_divide(shape, 2)
    center = np.asarray(center, dtype=np.float64)
    voxels = np.argwhere(x != 0)
    values = x[tuple(voxels.T)].astype(np.float64)
    period = pad * np.asarray(shape)
    out = 0
    for q, weight in _corners(rotation, index, shape, pad):
        dtft = np.exp(-2j * np.pi * (q / period) @ (voxels - center).T) @ values
        out = out + weight * dtft
    nu = np.asarray(index) / np.asarray(shape)
    return out * np.exp(-2j * np.pi * nu @ center)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("seed", range(3))
def test_fourier_rotation_improves_on_linear_spline(shape, seed):
    blob, rotation, expected = _closed_form(shape, seed)
    reference = _spectrum(blob)
    spectral = _spectral_error(reference, rotation, shape, expected)
    real_form = _real(shape, seed)
    spline = np.linalg.norm(np.asarray(rotate(blob, rotation, 1)) - real_form)
    fourier = np.linalg.norm(
        to_real(_rotate(reference, rotation, shape), shape) - real_form
    )
    assert fourier < spline
    assert spectral < 0.03


def test_identity_returns_corrected_range_limited_template():
    blob = _closed_form((24, 24, 24), 0)[0]
    corrected = blob / np.asarray(gridding_correction(blob.shape, 2))
    expected = range_limit(corrected, blob.shape)
    got = to_real(_rotate(_spectrum(blob), jnp.eye(3), blob.shape), blob.shape)
    np.testing.assert_allclose(got, expected, atol=1e-6 * np.abs(expected).max())


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_even_box_quarter_turn_matches_rotate(axis):
    shape = (24, 24, 24)
    blob = _closed_form(shape, 1)[0]
    rotation = _quarter_turn(axis)
    got = to_real(_rotate(_uncorrected(blob, 2), rotation, shape), shape)
    want = np.asarray(rotate(jnp.asarray(blob), rotation, 1))
    assert np.abs(_centroid(got) - _centroid(want)).max() < 1e-3

    # About shape // 2 an even box draws one face plane from outside itself,
    # zero in real space but periodic in Fourier space.
    inside = np.asarray(rotate(jnp.ones(shape), rotation, 0)) > 0.5
    assert np.abs(got - want)[inside].max() < 1e-5 * want.max()


@pytest.mark.parametrize("shape", SHAPES)
def test_random_rotation_matches_cubic_spline(shape):
    blob, rotation, _ = _closed_form(shape, 2)
    got = to_real(_rotate(_spectrum(blob), rotation, shape), shape)
    want = np.asarray(rotate(jnp.asarray(blob), rotation, 3))
    assert np.linalg.norm(got - want) / np.linalg.norm(want) < 0.03


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_white_noise_quarter_turn_matches_rotate(axis):
    shape = (24, 24, 24)
    noise = _compact_noise(shape, 11)
    rotation = _quarter_turn(axis)
    index = half_grid(shape)
    keep = np.asarray(in_range(index, shape))
    got = np.asarray(_rotate(_uncorrected(noise, 2), rotation, shape)).reshape(-1)
    rotated = rotate(jnp.asarray(noise), rotation, 1)
    want = np.asarray(rfftn_at(rotated, shape)).reshape(-1)
    assert np.abs(got[~keep]).max() == 0
    error = np.linalg.norm(got[keep] - want[keep]) / np.linalg.norm(want[keep])
    assert error < 1e-5


@pytest.mark.parametrize("seed", range(3))
def test_half_spectrum_corners_use_periodic_extension(seed):
    shape, pad = (24, 24, 24), 2
    noise = _compact_noise(shape, seed)
    rotation = _random_rotation(np.random.default_rng([13, seed]), 3)
    index = half_grid(shape)
    index = index[np.asarray(in_range(index, shape))]

    period = pad * np.asarray(shape)
    past_half = np.zeros(len(index), dtype=bool)
    wrapped = np.zeros(len(index), dtype=bool)
    for q, weight in _corners(rotation, index, shape, pad):
        hit = weight > 1e-3
        past_half |= hit & (np.abs(q[:, -1]) > period[-1] // 2)
        lead = q[:, :-1]
        wrapped |= hit & ((lead >= period[:-1] // 2) | (lead < -period[:-1] // 2)).any(
            1
        )
    assert past_half.sum() > 0 and wrapped.sum() > 0

    reference = _uncorrected(noise, pad)
    for subset in (past_half, wrapped):
        got = np.asarray(
            _rotate(reference, rotation, shape, index=index[subset], pad=pad)
        )
        want = _periodic_sample(noise, rotation, index[subset], pad)
        assert np.linalg.norm(got - want) / np.linalg.norm(want) < 1e-5


def test_off_grid_center_uses_periodic_spectrum():
    shape, pad = (24, 24, 24), 2
    noise = _compact_noise(shape, 5)
    center = np.asarray(shape) / 2 - 0.3
    rotation = _random_rotation(np.random.default_rng(17), 3)
    index = half_grid(shape)
    index = index[np.asarray(in_range(index, shape))]
    reference = _uncorrected(noise, pad, center)
    got = np.asarray(_rotate(reference, rotation, shape, center, index, pad))
    want = _periodic_sample(noise, rotation, index, pad, center)
    assert np.linalg.norm(got - want) / np.linalg.norm(want) < 1e-5


def test_rotate_spectrum_accepts_a_traced_index():
    blob, rotation, _ = _closed_form((24, 24, 24), 2)
    reference = _spectrum(blob)
    index = half_grid(blob.shape)
    eager = np.asarray(_rotate(reference, rotation, blob.shape, index=index))
    traced = np.asarray(
        jax.jit(lambda r, ix: _rotate(reference, r, blob.shape, index=ix))(
            rotation, jnp.asarray(index)
        )
    )
    np.testing.assert_allclose(traced, eager, atol=1e-5 * np.abs(eager).max())


@pytest.mark.parametrize("factor", [2, 3, 4])
def test_gridding_correction_on_cropped_and_padded_grids_match(factor):
    original = (8, 8, 8)
    padded = tuple(s * factor for s in original)
    start = tuple(p // 2 - o // 2 for p, o in zip(padded, original))
    central = tuple(slice(b, b + o) for b, o in zip(start, original))
    np.testing.assert_allclose(
        gridding_correction(original, factor),
        np.asarray(gridding_correction(padded, 1))[central],
        rtol=1e-6,
    )
