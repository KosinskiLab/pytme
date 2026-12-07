"""
Tests for the false positive cutoff of ``pytme pick``.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import numpy as np
import pytest
from scipy.stats import norm

from tme._testing.fixtures import match_result
from tme.cli.pick import _Merged, minimum_score_from_fp

BORDER = 3


def _scores(shape=(41, 37, 33), seed=0):
    return np.random.default_rng(seed).normal(size=shape).astype(np.float32)


def _merged(scores, mean_squares=(0.25,)):
    index = np.zeros(scores.shape, np.int32)
    return _Merged(
        [match_result(scores, index, np.eye(3)[None], v) for v in mean_squares]
    )


def _inner(shape):
    return tuple(slice(BORDER, x - BORDER) for x in shape)


@pytest.mark.parametrize("n_fp", (1.0, 10.0, 1000.0))
def test_threshold_matches_normal_quantile(n_fp):
    got = minimum_score_from_fp(std=0.7, n_correlations=10**6, n_fp=n_fp)
    assert got == pytest.approx(0.7 * norm.isf(n_fp / 10**6), rel=1e-9)


def test_cutoff_rejects_nan_standard_deviation():
    with pytest.raises(ValueError):
        minimum_score_from_fp(std=np.nan, n_correlations=100, n_fp=1)


@pytest.mark.parametrize("std", [0.0, 1.0])
def test_no_finite_cutoff_for_all_trials(std):
    with pytest.raises(ValueError):
        minimum_score_from_fp(std=std, n_correlations=100, n_fp=100)


def test_threshold_false_positive_count():
    scores = np.random.default_rng(7).normal(size=(100, 100, 100)).astype(np.float32)
    scored = _merged(scores).statistics(scores.shape, 0)

    cutoff = minimum_score_from_fp(1.0, scored, 100)
    assert 50 < int(np.sum(scores > cutoff)) < 200


def test_unscored_border_is_not_counted():
    scores = _scores()
    masked = np.full_like(scores, -np.inf)
    masked[_inner(scores.shape)] = scores[_inner(scores.shape)]

    assert (
        _merged(masked).statistics(scores.shape, 0) == scores[_inner(scores.shape)].size
    )


def test_boundary_distance_excludes_border_count():
    scores = _scores()
    assert (
        _merged(scores).statistics(scores.shape, BORDER)
        == scores[_inner(scores.shape)].size
    )


def test_search_mask_excludes_its_voxels_from_the_count():
    scores = _scores()
    mask = np.zeros(scores.shape, bool)
    mask[:5] = True
    merged = _merged(scores)
    merged.mask = lambda region: mask[region]

    assert merged.statistics(scores.shape, 0) == mask.sum()


@pytest.mark.parametrize("edge", (0, BORDER))
def test_count_does_not_depend_on_blocks(edge):
    scores = _scores()
    scores[::4] = -np.inf
    merged = _merged(scores)
    assert merged.statistics((7, 9, 33), edge) == merged.statistics(scores.shape, edge)


def test_mean_square_is_the_largest_of_the_inputs():
    assert _merged(_scores(), (0.5, 2.0, 1.0)).mean_square == pytest.approx(2.0)


def test_unscored_volume_has_no_threshold():
    scored = _merged(np.full((8, 8, 8), -np.inf, np.float32)).statistics((8, 8, 8), 0)
    with pytest.raises(ValueError):
        minimum_score_from_fp(1.0, scored, 1)
