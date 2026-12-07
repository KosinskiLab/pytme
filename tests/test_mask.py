"""
Tests for the mask constructors.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import numpy as np
import pytest

from tme.filters import apply_lowpass
from tme.mask import (
    core_mask,
    elliptical_mask,
    envelope_mask,
    soft_edge,
    tube_mask,
)


def test_soft_edge_zero_width():
    binary = np.zeros((20, 20), dtype=np.float32)
    binary[5:15, 5:15] = 1.0
    result = soft_edge(binary, soft_edge_width=0)
    np.testing.assert_array_equal(result, binary)


@pytest.mark.parametrize("width", [1, 2, 3])
@pytest.mark.parametrize("ndim", [2, 3])
def test_soft_edge_of_a_thresholded_box(ndim, width):
    shape, box = (30,) * ndim, (slice(10, 20),) * ndim
    data = np.zeros(shape, dtype=np.float32)
    data[box] = 2.0

    binary = envelope_mask(data, threshold=1.0)
    np.testing.assert_array_equal(binary > 0.5, data > 1.0)

    result = soft_edge(binary, soft_edge_width=width)
    assert result.shape == shape
    np.testing.assert_array_equal(result[box], 1.0)
    assert 0 < result[(9,) + (15,) * (ndim - 1)] < 1.0
    assert result[(0,) * ndim] == 0.0


def test_soft_edge_falloff_normalised_at_zero_distance():
    # A missing peak at zero distance silently scales every score through the mask.
    binary = np.zeros((5, 5), dtype=np.float32)
    binary[2, 2] = 1.0
    result = soft_edge(binary, soft_edge_width=4)
    assert result[2, 2] == pytest.approx(1.0)


def test_soft_edge_band_half_voxel_extension():
    # The band ends at width + 0.5, which only a diagonal voxel can tell apart.
    binary = np.zeros((21, 21), dtype=np.float32)
    binary[7:14, 7:14] = 1.0

    soft = soft_edge(binary, soft_edge_width=1)

    assert soft[6, 6] > 0.0
    assert soft[5, 5] == 0.0


def test_unit_cosine_soft_edge_remains_soft():
    # Measured from EDT distance 1, a width-1 edge would land on cos(pi) and be hard.
    binary = np.zeros((21, 21), dtype=np.float32)
    binary[7:14, 7:14] = 1.0

    hard = soft_edge(binary, soft_edge_width=0)
    soft = soft_edge(binary, soft_edge_width=1)

    assert not np.array_equal(soft, hard)
    assert 0.0 < soft[6, 10] < 1.0
    assert soft[7, 10] == 1.0
    assert soft[0, 0] == 0.0


@pytest.mark.parametrize("width", [1, 2, 3])
def test_soft_edge_is_monotone_in_distance(width):
    binary = np.zeros((31, 31), dtype=np.float32)
    binary[12:19, 12:19] = 1.0
    profile = soft_edge(binary, soft_edge_width=width)[:16, 15]
    assert np.all(np.diff(profile) >= 0)
    assert profile[-1] == 1.0
    assert profile[0] == 0.0


def test_envelope_mask_extend():
    data = np.zeros((30, 30), dtype=np.float32)
    data[10:20, 10:20] = 1.0
    mask = soft_edge(envelope_mask(data, threshold=0.5), extend=2)
    assert mask[15, 15] == 1.0
    assert mask[8, 15] == 1.0
    assert mask[0, 0] == 0.0


def test_elliptical_mask_interior_and_exterior():
    # A symmetric fixture would not catch swapped radius axes.
    shape, center, radius = (40, 30), (12, 21), (4, 9)
    mask = elliptical_mask(shape=shape, radius=radius, center=center)
    assert mask[center] == 1.0
    assert mask[center[0], center[1] + 7] == 1.0
    assert mask[center[0] + 3, center[1]] == 1.0
    assert mask[0, 0] == 0.0
    assert mask[center[0] + 7, center[1]] == 0.0


def test_elliptical_mask_matches_analytic_rotation():
    shape = (41, 31)
    center = ((shape[0] - 1) / 2.0, (shape[1] - 1) / 2.0)
    radius = (3.0, 12.0)
    theta = np.deg2rad(37.0)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])

    mask = elliptical_mask(shape=shape, radius=radius, center=center, rotation=R)

    grid = np.indices(shape, dtype=np.float64)
    centered = grid - np.array(center).reshape(2, 1, 1)
    rotated = np.einsum("ij,jkl->ikl", R, centered)
    expected = np.linalg.norm(rotated / np.array(radius).reshape(2, 1, 1), axis=0) <= 1

    np.testing.assert_array_equal(mask > 0.5, expected)
    unrotated = elliptical_mask(shape=shape, radius=radius, center=center)
    assert not np.array_equal(mask > 0.5, unrotated > 0.5)


def _euler_matrix(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Intrinsic z-y-z rotation matrix."""

    def _about(axis, angle):
        c, s = np.cos(angle), np.sin(angle)
        i, j = [k for k in range(3) if k != axis]
        R = np.eye(3)
        R[i, i] = c
        R[i, j] = -s
        R[j, i] = s
        R[j, j] = c
        return R

    return _about(2, alpha) @ _about(1, beta) @ _about(2, gamma)


def test_elliptical_mask_quarter_turn_swaps_axes():
    # A quarter turn about x swaps the last two radii.
    shape, center = (25, 25, 25), (12, 12, 12)
    radius = (9.3, 5.7, 3.1)
    R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])

    rotated = elliptical_mask(shape=shape, radius=radius, center=center, rotation=R)
    swapped = elliptical_mask(shape=shape, radius=(9.3, 3.1, 5.7), center=center)

    np.testing.assert_array_equal(rotated, swapped)

    plain = elliptical_mask(shape=shape, radius=radius, center=center)
    assert not np.array_equal(swapped, plain)


@pytest.mark.parametrize(
    "shape,center,radius,euler,runs_off_edge",
    [
        # 0.3.4 pivoted on the array center and displaced off-center ellipsoids.
        pytest.param(
            (37, 29, 31),
            (11.0, 19.0, 14.0),
            (4.3, 9.7, 6.1),
            (23.0, 41.0, 67.0),
            False,
            id="off-center",
        ),
        # The ellipsoid runs off both a low face and a high face.
        pytest.param(
            (31, 27, 29),
            (2.6, 4.0, 24.6),
            (17.3, 13.7, 19.1),
            (19.0, 52.0, 74.0),
            True,
            id="past-the-edge",
        ),
    ],
)
def test_elliptical_mask_rotates_about_its_center(
    shape, center, radius, euler, runs_off_edge
):
    R = _euler_matrix(*np.deg2rad(euler))

    mask = elliptical_mask(shape=shape, radius=radius, center=center, rotation=R)

    rshape = (3, 1, 1, 1)
    grid = np.indices(shape, dtype=np.float32) - np.reshape(center, rshape)
    rotated = (R @ grid.reshape(3, -1)).reshape(grid.shape)
    expected = np.linalg.norm(rotated / np.reshape(radius, rshape), axis=0) <= 1

    np.testing.assert_array_equal(mask > 0.5, expected)

    if runs_off_edge:
        assert expected[0].any() and expected[:, 0].any(), "must run off a low face"
        assert expected[:, :, -1].any(), "must run off a high face"
        assert 0.0 < expected.mean() < 0.5
    else:
        com = np.array(np.nonzero(mask > 0.5)).mean(axis=1)
        np.testing.assert_allclose(com, center, atol=0.5)

        plain = elliptical_mask(shape=shape, radius=radius, center=center)
        assert not np.array_equal(mask > 0.5, plain > 0.5)


def test_outside_elliptical_mask_is_empty():
    shape, radius = (24, 24, 24), (4.0, 3.0, 5.0)

    mask = elliptical_mask(shape=shape, radius=radius, center=(-40.0, 12.0, 12.0))

    assert mask.sum() == 0.0

    inside = elliptical_mask(shape=shape, radius=radius, center=(12.0, 12.0, 12.0))
    assert inside.sum() > 0.0


def test_elliptical_mask_radius_length_mismatch_raises():
    with pytest.raises(ValueError):
        elliptical_mask(shape=(10, 10, 10), radius=(1, 2))


def test_elliptical_mask_center_length_mismatch_raises():
    with pytest.raises(ValueError):
        elliptical_mask(shape=(10, 10, 10), radius=1, center=(1, 2))


def test_tube_mask_interior_and_exterior():
    shape = (20, 26, 16)
    symmetry_axis = 1
    center = (9, 14, 6)
    inner_radius, outer_radius, height = 3, 8, 10
    mask = tube_mask(
        shape=shape,
        symmetry_axis=symmetry_axis,
        center=center,
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        height=height,
    )
    ring_point = (center[0] + 5, center[1], center[2])
    assert mask[ring_point] == 1.0
    assert mask[center] == 0.0
    assert mask[center[0] + 10, center[1], center[2]] == 0.0
    assert mask[center[0] + 5, center[1] + 11, center[2]] == 0.0
    # Inside a tube but outside a sphere of the same radius.
    assert mask[center[0] + 7, center[1] + 4, center[2]] == 1.0


def test_tube_mask_solid_keeps_its_axis():
    shape, center = (21, 21, 21), (10, 10, 10)

    mask = tube_mask(
        shape=shape,
        symmetry_axis=2,
        center=center,
        inner_radius=0,
        outer_radius=6,
        height=9,
    )

    assert mask[center] == 1.0
    assert mask[10, 10, 6] == 1.0
    hollow = tube_mask(
        shape=shape,
        symmetry_axis=2,
        center=center,
        inner_radius=3,
        outer_radius=6,
        height=9,
    )
    assert hollow[center] == 0.0


def test_tube_rotation_matches_axis_permutation():
    # An even height makes the included end voxel depend on the axis direction.
    shape, center = (21, 21, 21), (10, 10, 10)
    R = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    kw = dict(shape=shape, center=center, inner_radius=3, outer_radius=7, height=10)

    rotated = tube_mask(symmetry_axis=0, rotation=R, **kw)
    relabelled = tube_mask(symmetry_axis=1, **kw)

    np.testing.assert_array_equal(rotated, relabelled)
    assert not np.array_equal(relabelled, tube_mask(symmetry_axis=0, **kw))


def test_tube_mask_matches_rotated_coordinates():
    # The expectation takes the perpendicular component explicitly, unlike the
    # cancellation form in the implementation.
    shape, center = (29, 27, 31), (14, 13, 15)
    inner, outer, height = 3.4, 8.6, 11
    R = _euler_matrix(np.deg2rad(28.0), np.deg2rad(49.0), np.deg2rad(71.0))

    mask = tube_mask(
        shape=shape,
        symmetry_axis=1,
        center=center,
        inner_radius=inner,
        outer_radius=outer,
        height=height,
        rotation=R,
    )

    axis = R[1]
    grid = np.indices(shape, dtype=np.float64) - np.reshape(center, (3, 1, 1, 1))
    axial = np.einsum("i,ijkl->jkl", axis, grid)
    perp = grid - axial * axis.reshape(3, 1, 1, 1)
    radial = np.linalg.norm(perp, axis=0)
    expected = (radial <= outer) & (radial > inner)
    expected &= (axial >= -height / 2) & (axial < height / 2)

    np.testing.assert_array_equal(mask > 0.5, expected)

    assert not np.array_equal(
        mask > 0.5,
        tube_mask(
            shape=shape,
            symmetry_axis=1,
            center=center,
            inner_radius=inner,
            outer_radius=outer,
            height=height,
        )
        > 0.5,
    )


def test_tube_mask_rotates_about_the_tube_center():
    shape, center = (31, 31, 31), (9, 20, 11)
    R = _euler_matrix(np.deg2rad(35.0), np.deg2rad(20.0), np.deg2rad(50.0))

    mask = tube_mask(
        shape=shape,
        symmetry_axis=2,
        center=center,
        inner_radius=0,
        outer_radius=5,
        height=13,
        rotation=R,
    )

    com = np.array(np.nonzero(mask)).mean(axis=1)
    np.testing.assert_allclose(com, center, atol=0.5)


def test_tube_mask_inner_larger_than_outer_raises():
    with pytest.raises(ValueError):
        tube_mask(
            shape=(10, 10, 10),
            symmetry_axis=0,
            center=(5, 5, 5),
            inner_radius=8,
            outer_radius=4,
            height=4,
        )


@pytest.mark.parametrize("symmetry_axis", [3, 4])
def test_tube_mask_symmetry_axis_out_of_bounds_raises(symmetry_axis):
    # The bounds check has to run before anything indexes shape[symmetry_axis].
    with pytest.raises(ValueError):
        tube_mask(
            shape=(10, 10, 10),
            symmetry_axis=symmetry_axis,
            center=(5, 5, 5),
            inner_radius=1,
            outer_radius=4,
            height=4,
        )


def _noisy_blob(shape=(48, 48, 48), sigma=6.0, noise=0.15, seed=0):
    grid = np.indices(shape, dtype=np.float32)
    center = np.asarray(shape, dtype=np.float32).reshape(3, 1, 1, 1) / 2
    dist = np.linalg.norm(grid - center, axis=0)
    blob = np.exp(-(dist**2) / (2 * sigma**2))
    rng = np.random.default_rng(seed)
    return blob + rng.normal(0, noise, shape).astype(np.float32)


def _components(mask):
    from scipy.ndimage import label

    return label(mask > 0.5)[1]


def _overlap(a, b):
    a, b = a > 0.5, b > 0.5
    return (a & b).sum() / (a | b).sum()


def test_envelope_mask_lowpass_recovers_the_outline():
    clean = envelope_mask(_noisy_blob(noise=0.0), threshold=0.5)
    data = _noisy_blob()

    raw = envelope_mask(data, threshold=0.5)
    filtered = envelope_mask(data, threshold=0.5, lowpass=8, spacing=1.0)

    assert _overlap(filtered, clean) > 0.8 > _overlap(raw, clean)


@pytest.mark.parametrize("noise", [0.0, 0.1], ids=["two-level", "bimodal"])
def test_envelope_mask_without_threshold_uses_otsu(noise):
    rng = np.random.default_rng(1)
    data = rng.normal(0.0, noise, (32, 32, 32)).astype(np.float32)
    box = np.zeros(data.shape, dtype=bool)
    box[10:22, 10:22, 10:22] = True
    data[box] += 3.0
    mask = envelope_mask(data)
    np.testing.assert_array_equal(mask > 0.5, box)


def test_envelope_mask_keeps_the_largest_component():
    shape = (48, 48, 48)
    grid = np.indices(shape, dtype=np.float32)
    data = np.zeros(shape, dtype=np.float32)
    for center, sigma in (((24, 24, 24), 6.0), ((8, 8, 8), 3.0)):
        offset = grid - np.asarray(center, dtype=np.float32).reshape(3, 1, 1, 1)
        data += np.exp(-np.sum(offset**2, axis=0) / (2 * sigma**2))

    mask = envelope_mask(data, threshold=0.5)

    assert _components(data >= 0.5) == 2
    assert _components(mask) == 1
    assert mask[24, 24, 24] == 1.0
    assert mask[8, 8, 8] == 0.0


def test_envelope_mask_fills_holes():
    data = np.zeros((24, 24, 24), dtype=np.float32)
    data[6:18, 6:18, 6:18] = 1.0
    solid = data.copy()
    data[10:14, 10:14, 10:14] = 0.0

    np.testing.assert_array_equal(envelope_mask(data, threshold=0.5), solid)


def test_lowpass_preserves_the_density_mean():
    # evaluate_filter zeroes DC, which would shift every threshold.
    data = _noisy_blob() + 50.0

    filtered = apply_lowpass(data, 8, 2.0)

    assert filtered.mean() == pytest.approx(data.mean(), rel=1e-5)

    assert not np.allclose(filtered, data)


def test_threshold_lowpass_uses_spacing():
    data = _noisy_blob()
    threshold = float(data.mean() + data.std())
    fine = envelope_mask(data, threshold=threshold, lowpass=8, spacing=1.0)
    coarse = envelope_mask(data, threshold=threshold, lowpass=8, spacing=4.0)
    assert not np.array_equal(fine, coarse)


def test_envelope_mask_returns_hard_geometry():
    data = np.zeros((30, 30), dtype=np.float32)
    data[10:20, 10:20] = 1.0

    mask = envelope_mask(data, threshold=0.5, lowpass=None)

    assert set(np.unique(mask)) == {0.0, 1.0}


def test_core_mask_counts_erosion_depth():
    array = np.zeros((15, 15, 15), dtype=np.float32)
    array[4:11, 4:11, 4:11] = 1.0

    mask = core_mask(array)
    assert mask.shape == array.shape
    assert mask[7, 7, 7] == 4
    assert mask[4, 4, 4] == 1
    assert mask[0, 0, 0] == 0


def test_core_mask_is_zero_outside_the_density():
    array = np.zeros((9, 9, 9), dtype=np.float32)
    array[3:6, 3:6, 3:6] = 1.0

    mask = core_mask(array)
    assert np.array_equal(mask > 0, array > 0)


def test_core_mask_grades_an_anisotropic_box():
    array = np.zeros((15, 15, 15), dtype=np.float32)
    array[6:9, 2:13, 2:13] = 1.0

    assert core_mask(array).max() == 2


@pytest.mark.parametrize("width, extend", [(3, 0), (0, 1), (3, 1)])
def test_empty_mask_preserved(width, extend):
    out = soft_edge(np.zeros((8, 8, 8)), soft_edge_width=width, extend=extend)
    assert out.dtype == np.float32
    assert not out.any()


@pytest.mark.parametrize("height", [7, 8, 9])
def test_a_rotated_tube_is_centred_on_its_axis(height):
    center = (15, 15, 15)
    mask = tube_mask(
        shape=(31, 31, 31),
        symmetry_axis=2,
        center=center,
        inner_radius=0,
        outer_radius=4,
        height=height,
        rotation=_euler_matrix(np.deg2rad(30.0), np.deg2rad(40.0), np.deg2rad(10.0)),
    )
    np.testing.assert_allclose(np.argwhere(mask > 0).mean(axis=0), center, atol=0.05)
