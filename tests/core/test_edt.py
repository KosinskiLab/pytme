"""
Tests for the Euclidean distance transform.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt as scipy_edt

from tme.core import edt
from tme.core.edt import distance_transform


def test_matches_scipy_in_2d_and_3d():
    rng = np.random.default_rng(0)
    for shape in [(24, 24), (12, 13, 14)]:
        m = rng.random(shape) > 0.85
        want = scipy_edt(~m)
        got = np.asarray(distance_transform(jnp.asarray(m)))
        assert np.allclose(got, want, atol=1e-4), np.abs(got - want).max()


@pytest.mark.parametrize("axis", (0, 1, 2))
def test_single_feature_all_axes(axis):
    shape = (7, 9, 11)
    m = np.zeros(shape, bool)
    m[2, 3, 4] = True

    got = np.asarray(distance_transform(jnp.asarray(m)))
    assert np.allclose(got, scipy_edt(~m), atol=1e-4)

    assert np.ptp(got, axis=axis).max() > 0


def test_blocky_mask_distances_match_scipy():
    m = np.zeros((13, 17), bool)
    m[0, :] = True

    got = np.asarray(distance_transform(jnp.asarray(m)))
    assert np.allclose(got, np.arange(13)[:, None] * np.ones((1, 17)), atol=1e-5)


def test_scan_direction_preserves_asymmetry():
    m = np.zeros((5, 6), bool)
    m[1, 1] = True

    got = np.asarray(distance_transform(jnp.asarray(m)))
    assert not np.allclose(got, got[::-1], atol=1e-4)
    assert np.allclose(got, scipy_edt(~m), atol=1e-4)


def test_dense_mask_zero_at_features():
    rng = np.random.default_rng(3)
    m = rng.random((9, 8, 10)) > 0.3

    got = np.asarray(distance_transform(jnp.asarray(m)))
    assert np.array_equal(got == 0, m)


def test_transform_traces():
    import jax

    m = np.zeros((6, 7), bool)
    m[1, 2] = True
    got = np.asarray(jax.jit(distance_transform)(jnp.asarray(m)))
    assert np.allclose(got, scipy_edt(~m), atol=1e-4)


def test_full_mask_zero_distances():
    got = np.asarray(distance_transform(jnp.ones((5, 6, 7), bool)))
    assert np.array_equal(got, np.zeros((5, 6, 7)))


@pytest.mark.parametrize("where", [(0, 0, 0), (6, 8, 10), (3, 1, 7)])
def test_single_voxel_exact_distances(where):
    m = np.zeros((7, 9, 11), bool)
    m[where] = True

    got = np.asarray(distance_transform(jnp.asarray(m)))
    assert np.allclose(got, scipy_edt(~m), atol=1e-4), np.abs(got - scipy_edt(~m)).max()


def test_partial_chunk_matches_scipy():
    assert edt._chunk_size(7 * 9, 11, 4) == 16
    assert edt._chunk_size(7 * 11, 9, 4) == 20

    rng = np.random.default_rng(5)
    m = rng.random((7, 9, 11)) > 0.9

    got = np.asarray(distance_transform(jnp.asarray(m)))
    assert np.allclose(got, scipy_edt(~m), atol=1e-4), np.abs(got - scipy_edt(~m)).max()


def test_binary_first_axis_matches_general():
    rng = np.random.default_rng(7)
    m = jnp.asarray(rng.random((6, 9, 13)) > 0.9)
    empty = 6**2 + 9**2 + 13**2 + 1.0
    f = jnp.where(m, 0.0, empty)

    for axis in range(3):
        shortcut = np.asarray(edt._binary_axis(f, axis, empty))
        general = np.asarray(edt._along_axis(f, axis))
        assert np.allclose(shortcut, general, atol=1e-4), np.abs(
            shortcut - general
        ).max()


def test_unreachable_voxel_exceeds_max_distance():
    got = np.asarray(distance_transform(jnp.zeros((4, 5), bool)))
    assert np.all(np.isfinite(got))
    assert got.min() > np.hypot(4, 5)


def test_chunk_rule_splits_batch():
    for n in (8, 11, 64, 192, 256, 1024, 4096):
        for lines in (1, 2, 5, 63, 1000, 4096, 65536, 262144):
            chunk = edt._chunk_size(lines, n, 4)
            steps = -(-lines // chunk)

            assert chunk >= 1
            # A literal, so raising the budget changes the contract.
            assert chunk * n * n * 4 <= 64 << 20 or chunk == 1
            assert steps >= 2 or lines == 1
            assert chunk * steps >= lines
            assert (chunk - 1) * steps < lines


def test_cube_lines_are_split_across_chunks():
    assert edt._chunk_size(64 * 64, 64, 4) < 64 * 64
