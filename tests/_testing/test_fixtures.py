"""
Tests for the synthetic fixtures.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import numpy as np
import pytest

from tme._testing.fixtures import ArrayReader, blob_template, random_poses
from tme._testing.invariants import assert_asymmetric_under_reversal, asymmetry

BOX_SIZES = (6, 7, 8, 9, 10, 11, 12, 16, 24, 32, 64)


@pytest.mark.parametrize("ndim", (2, 3))
@pytest.mark.parametrize("n", BOX_SIZES)
def test_blob_template_is_asymmetric(n: int, ndim: int):
    assert_asymmetric_under_reversal(blob_template(n, ndim=ndim))


@pytest.mark.parametrize("ndim", (2, 3))
@pytest.mark.parametrize("seed", range(6))
def test_asymmetry_seed_invariant(seed: int, ndim: int):
    assert_asymmetric_under_reversal(blob_template(8, seed=seed, ndim=ndim))


@pytest.mark.parametrize("ndim", (2, 3))
def test_asymmetry_box_size_invariant(ndim: int):
    measured = [asymmetry(blob_template(n, ndim=ndim)) for n in BOX_SIZES]
    assert max(measured) / min(measured) < 3.0


@pytest.mark.parametrize("ndim", (2, 3))
def test_random_poses_are_rotations(ndim: int):
    rotation = np.asarray(random_poses(8, ndim, seed=1).rotation, np.float64)
    identity = np.einsum("nij,nkj->nik", rotation, rotation)
    assert np.allclose(identity, np.eye(ndim), atol=1e-5)
    assert np.allclose(np.linalg.det(rotation), 1.0, atol=1e-5)


def test_random_poses_are_distinct():
    rotation = np.asarray(random_poses(16, 3, seed=1).rotation, np.float64)
    assert np.abs(rotation - rotation[0]).max() > 0.1


def test_random_poses_cover_the_sphere():
    axis = np.asarray(random_poses(400, 3, seed=2).rotation, np.float64)[:, :, 2]
    assert np.abs(axis.mean(axis=0)).max() < 0.15
    assert np.abs(np.cov(axis.T) - np.eye(3) / 3.0).max() < 0.06


def test_array_reader_serves_and_records_regions():
    data = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    reader = ArrayReader(data)
    region = (slice(1, 3), slice(0, 2), slice(2, 5))

    assert reader.shape == data.shape
    assert np.array_equal(reader[region], data[region])
    assert reader.reads == [region]
