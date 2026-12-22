"""
Tests for peak calling in ``pytme pick``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import argparse

import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial.transform import Rotation

from tme._testing.fixtures import match_result
from tme.cli import pick
from tme.cli.pick import (
    NO_ROTATION,
    _identity_geometry,
    _rotation_table,
    call_peaks,
)
from tme.rotations import euler_from_matrix


def _args(**kwargs):
    defaults = {
        "peak_caller": "PeakCallerMaximumFilter",
        "n_peaks": 100,
        "min_distance": 5,
        "min_boundary_distance": 0,
        "min_score": 0.0,
        "max_score": None,
    }
    return argparse.Namespace(**{**defaults, **kwargs})


def _merged(scores, rotation_index=None, rotations=None):
    if rotation_index is None:
        rotation_index = np.zeros(scores.shape, np.int32)
        rotations = np.eye(scores.ndim)[None]
    return pick._Merged([match_result(scores, rotation_index, rotations)])


@pytest.fixture
def input_file(tmp_path):
    path = tmp_path / "a.hdf5"
    path.touch()
    return str(path)


def test_peak_above_cutoff_reported():
    # A background under --min-score, so the flat region is not a plateau of candidates.
    scores = np.full((32, 32, 32), -1.0, np.float32)
    scores[10, 10, 10], scores[14, 14, 14] = 1.0, 0.9

    position, score, *_ = call_peaks(
        _args(), _merged(scores), np.ones((5, 5, 5), np.float32)
    )

    assert np.allclose(score, [1.0, 0.9])
    assert np.array_equal(position, [[10, 10, 10], [14, 14, 14]])


# Turns axis 0 onto axis 2.
ROT = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])


def _ray_fixture():
    """Claims ``(16, 16, 20)`` under ``ROT``, ``(16, 16, 12)`` under its transpose."""
    scores = np.full((32, 32, 32), -1.0, np.float32)
    scores[16, 16, 16] = 1.0
    scores[16, 16, 20] = 0.9
    scores[16, 16, 12] = 0.8
    scores[20, 16, 16] = 0.7
    scores[12, 16, 16] = 0.6

    mask = np.zeros((11, 11, 11), np.float32)
    mask[5:, 5, 5] = 1.0
    return scores, mask


def _rays(**kwargs):
    scores, mask = _ray_fixture()
    args = _args(
        peak_caller="PeakCallerRecursiveMasking", min_distance=3, min_score=0.5
    )
    position, *_ = call_peaks(args, _merged(scores, **kwargs), mask)
    return position


def test_footprint_uses_peak_pose():
    position = _rays(
        rotation_index=np.zeros((32, 32, 32), np.int32), rotations=ROT[None]
    )

    assert np.array_equal(
        position,
        [[16, 16, 16], [16, 16, 12], [20, 16, 16], [12, 16, 16]],
    )


def test_footprint_without_pose_is_unrotated():
    assert np.array_equal(
        _rays(),
        [[16, 16, 16], [16, 16, 20], [16, 16, 12], [12, 16, 16]],
    )


@pytest.mark.parametrize("caller", list(pick.PEAK_CALLERS))
def test_blocks_match_the_whole_volume(caller):
    rng = np.random.default_rng(0)
    shape = (64, 56, 48)
    scores = ndimage.gaussian_filter(rng.normal(size=shape), 1.5).astype(np.float32)
    index = rng.integers(0, 4, shape).astype(np.int32)
    rotations = Rotation.random(4, random_state=1).as_matrix()
    mask = np.zeros((7, 7, 7), np.float32)
    mask[1:6, 1:6, 1:6] = 1
    args = _args(
        peak_caller=caller,
        min_distance=3,
        min_boundary_distance=2,
        min_score=float(np.quantile(scores, 0.9)),
    )
    margin = 2 + (7 if caller == "PeakCallerRecursiveMasking" else 3)
    budget = 48 * np.prod([-(-n // 2) + 2 * margin for n in shape])
    assert pick._block_shape(shape, margin, budget) == (32, 28, 24)

    merged = _merged(scores, index, rotations)
    whole = call_peaks(args, merged, mask)
    blocks = call_peaks(args, merged, mask, budget)

    assert len(whole[0]) > 20
    np.testing.assert_array_equal(blocks[0], whole[0])
    np.testing.assert_array_equal(blocks[1], whole[1])
    np.testing.assert_array_equal(blocks[2], whole[2])
    np.testing.assert_array_equal(blocks[2], index[tuple(whole[0].T)])


def test_recursive_masking_claims_across_blocks():
    shape = (64, 8, 8)
    scores = np.full(shape, -1.0, np.float32)
    scores[30, 4, 4], scores[33, 4, 4], scores[36, 4, 4] = 1.0, 0.9, 0.8
    mask = np.zeros((7, 7, 7), np.float32)
    mask[:, 3, 3] = 1.0
    args = _args(
        peak_caller="PeakCallerRecursiveMasking",
        min_distance=1,
        min_score=0.5,
    )
    budget = 48 * (32 + 2 * 7) * 8 * 8
    assert pick._block_shape(shape, 7, budget) == (32, 8, 8)

    position, *_ = call_peaks(args, _merged(scores), mask, budget)

    assert np.array_equal(position, [[30, 4, 4], [36, 4, 4]])


def test_rotation_table_size_uses_pose_count():
    table = _rotation_table(ROT[None], 3)
    assert table.shape == (2, 3, 3)
    # The trailing slot NO_ROTATION wraps onto by negative indexing.
    assert np.array_equal(table[NO_ROTATION], np.eye(3))


def test_pick_handles_reducer_sentinel():
    from tme.core.reducer import max_over_rotations

    state = max_over_rotations(_identity_geometry((4, 4, 4))).init()

    assert int(np.asarray(state.index).flat[0]) == NO_ROTATION


def test_sentinel_pose_uses_upright_footprint():
    sentinel = np.full((32, 32, 32), NO_ROTATION, np.int32)
    assert np.array_equal(_rays(rotation_index=sentinel, rotations=ROT[None]), _rays())


def _grid(n_side, d, background=-1.0):
    size = n_side * d + d
    scores = np.full((size, size), background, np.float32)
    at = np.arange(n_side) * d + d // 2
    scores[np.ix_(at, at)] = np.linspace(1.0, 2.0, n_side * n_side).reshape(
        n_side, n_side
    )
    return scores


def test_uncapped_peaks_include_all_above_threshold():
    scores = _grid(71, 3)
    args = _args(n_peaks=100_000, min_distance=3, min_score=0.5)

    position, *_ = call_peaks(args, _merged(scores), np.ones((3, 3), np.float32))

    assert len(position) == 71 * 71 > 5_000


def test_explicit_n_peaks_caps_result():
    scores = _grid(34, 3)
    args = _args(n_peaks=10, min_distance=3, min_score=0.5)

    position, *_ = call_peaks(args, _merged(scores), np.ones((3, 3), np.float32))

    assert len(position) == 10


def test_score_only_uses_default_cap(input_file):
    args = pick.parse_args(["--input", input_file, "--min-score", "0.5"])

    assert args.n_peaks == 100_000


def test_explicit_peak_cap_preserved(input_file):
    args = pick.parse_args(["--input", input_file, "--n-peaks", "7"])

    assert args.n_peaks == 7


def test_missing_peak_criterion_rejected(input_file):
    with pytest.raises(SystemExit) as excinfo:
        pick.parse_args(["--input", input_file])
    assert excinfo.value.code == 2


def test_zero_false_positives_is_rejected(input_file):
    with pytest.raises(SystemExit) as excinfo:
        pick.parse_args(["--input", input_file, "--n-false-positives", "0"])
    assert excinfo.value.code == 2


@pytest.mark.parametrize(
    "criterion",
    [["--min-score", "0.5"], ["--n-peaks", "10"], ["--n-false-positives", "10"]],
)
def test_single_peak_criterion_accepted(criterion, input_file):
    args = pick.parse_args(["--input", input_file, *criterion])

    assert args.input_file == [input_file]


def test_vectorized_euler_gather_matches_loop():
    rng = np.random.default_rng(0)
    rotations = np.stack(
        [
            Rotation.from_euler(
                "ZYZ", rng.uniform(-180, 180, 3), degrees=True
            ).as_matrix()
            for _ in range(6)
        ]
    )
    indices = np.array([0, 5, NO_ROTATION, 3, 1, 4, NO_ROTATION, 2])

    expected = np.vstack(
        [
            euler_from_matrix(
                np.eye(3) if i == NO_ROTATION else rotations[i], seq="ZYZ"
            )
            for i in indices
        ]
    ).astype(float)

    angles = np.atleast_2d(euler_from_matrix(_rotation_table(rotations, 3), seq="ZYZ"))
    got = angles[indices].astype(float)

    assert got.shape == expected.shape
    assert np.allclose(got, expected, atol=1e-10), np.abs(got - expected).max()
