"""
Tests for the peak calling reducers.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tme._testing.invariants import assert_trees_close
from tme.core.geometry import Geometry
from tme.core.reducer import (
    max_filter_peaks,
    max_over_rotations,
    recursive_masking_peaks,
)
from tme.core.reducer.peaks import _accept, _top_k

SHAPE = (16, 16)
GEOM = Geometry.build(SHAPE, (4, 4))
K, MIN_DISTANCE = 3, 2

CALLERS = [max_filter_peaks, recursive_masking_peaks]
IDS = ["max_filter", "recursive_masking"]
JITTABLE = CALLERS


def _rotations(n, ndim=2, rotation=None):
    rotation = jnp.eye(ndim) if rotation is None else rotation
    return jnp.tile(rotation, (n, 1, 1))


def _planted(peaks, n_rotations=1, shape=SHAPE, background=0.0):
    scores = jnp.full((n_rotations,) + shape, background)
    for rotation_index, position, value in peaks:
        scores = scores.at[(rotation_index,) + position].set(value)
    return scores


def _fold(red, states, origins=None):
    origins = [(0,) * len(SHAPE)] * len(states) if origins is None else origins

    out = red.allocate(states[0], SHAPE, None)
    for state, origin in zip(states, origins):
        out = red.absorb(out, state, origin)
    return red.result(out, None)


def _absorb(red, scores, n_rotations=1, base=0, rotation=None):
    return red.update(
        red.init(),
        scores,
        _rotations(n_rotations, rotation=rotation),
        jnp.arange(n_rotations) + base,
    )


def _bar(size=7):
    mask = np.zeros((size, size), np.float32)
    mask[size // 2, :] = 1.0
    return jnp.asarray(mask)


ROT90 = jnp.asarray([[0.0, -1.0], [1.0, 0.0]])


@pytest.mark.parametrize("caller", CALLERS, ids=IDS)
def test_planted_maxima_are_recovered(caller):
    red = caller(GEOM, K, MIN_DISTANCE)
    peaks = [(0, (2, 2), 5.0), (0, (9, 9), 4.0), (0, (13, 3), 3.0)]
    state = _absorb(red, _planted(peaks))

    assert np.allclose(np.asarray(state.score), [5.0, 4.0, 3.0])
    assert np.array_equal(np.asarray(state.position), [[2, 2], [9, 9], [13, 3]])
    assert np.array_equal(np.asarray(state.index), [0, 0, 0])


@pytest.mark.parametrize("caller", CALLERS, ids=IDS)
def test_loaded_volume_single_rotation_update(caller):
    rng = np.random.default_rng(4)
    scores = jnp.asarray(rng.normal(size=(6,) + SHAPE), jnp.float32)

    red = caller(GEOM, K, MIN_DISTANCE)
    in_loop = red.finalize(_absorb(red, scores, n_rotations=6))
    post_hoc = red.finalize(_absorb(red, jnp.max(scores, axis=0)[None]))

    assert np.allclose(float(in_loop.score[0]), float(post_hoc.score[0]))
    assert np.array_equal(
        np.asarray(in_loop.position[0]), np.asarray(post_hoc.position[0])
    )


@pytest.mark.parametrize("caller", CALLERS, ids=IDS)
def test_peaks_report_position_and_rotation(caller):
    scores = _planted([(0, (3, 3), 4.0), (1, (12, 12), 9.0)], n_rotations=2)

    red = caller(GEOM, K, MIN_DISTANCE)
    state = _absorb(red, scores, n_rotations=2)

    assert np.allclose(np.asarray(state.score[:2]), [9.0, 4.0])
    assert np.array_equal(np.asarray(state.position[:2]), [[12, 12], [3, 3]])
    assert np.array_equal(np.asarray(state.index[:2]), [1, 0])


@pytest.mark.parametrize("caller", CALLERS, ids=IDS)
def test_rotation_chunking_invariant(caller):
    rng = np.random.default_rng(7)
    scores = jnp.asarray(rng.normal(size=(4,) + SHAPE), jnp.float32)

    red = caller(GEOM, K, MIN_DISTANCE)
    whole = _absorb(red, scores, n_rotations=4)
    split = red.update(
        _absorb(red, scores[:2], n_rotations=2),
        scores[2:],
        _rotations(2),
        jnp.arange(2) + 2,
    )

    assert_trees_close(whole, split)


@pytest.mark.parametrize("caller", CALLERS, ids=IDS)
def test_out_of_bounds_scores_rejected(caller):
    peaks = [(0, (2, 2), 9.0), (0, (8, 8), 5.0), (0, (13, 13), 1.0)]

    red = caller(GEOM, K, MIN_DISTANCE, min_score=2.0, max_score=7.0)
    state = _absorb(red, _planted(peaks))

    assert int(jnp.sum(state.score > 0)) == 1
    assert np.array_equal(np.asarray(state.position[0]), [8, 8])


def test_max_filter_flat_map_has_no_peaks():
    scores = _planted([], background=2.0)

    red = max_filter_peaks(GEOM, K, MIN_DISTANCE)
    state = red.finalize(_absorb(red, scores))

    assert np.all(np.isneginf(np.asarray(state.score)))


def test_max_filter_equal_peaks_above_min_score_survive():
    scores = _planted([(0, (3, 3), 5.0), (0, (12, 12), 5.0)])

    red = max_filter_peaks(GEOM, K, MIN_DISTANCE, min_score=4.0)
    state = red.finalize(_absorb(red, scores))

    assert np.array_equal(np.asarray(state.score[:2]), [5.0, 5.0])


def test_max_filter_one_raised_voxel_leads():
    scores = _planted([(0, (8, 9), 3.0)], background=2.0)

    red = max_filter_peaks(GEOM, K, MIN_DISTANCE)
    state = red.finalize(_absorb(red, scores))

    assert float(state.score[0]) == 3.0
    assert np.array_equal(np.asarray(state.position[0]), [8, 9])


@pytest.mark.parametrize("caller", CALLERS, ids=IDS)
def test_nan_peaks_excluded(caller):
    scores = _planted([(0, (8, 8), 5.0), (0, (4, 4), 3.0)])
    scores = scores.at[0, 4, 5].set(jnp.nan)

    red = caller(GEOM, K, MIN_DISTANCE)
    state = _absorb(red, scores)

    assert not bool(jnp.any(jnp.isnan(state.score)))
    assert np.array_equal(np.asarray(state.position[:2]), [[8, 8], [4, 4]])


@pytest.mark.parametrize("caller", CALLERS, ids=IDS)
def test_min_distance_across_rotations(caller):
    scores = _planted([(0, (4, 4), 5.0), (1, (5, 5), 4.0)], n_rotations=2)

    red = caller(GEOM, K, MIN_DISTANCE)
    state = _absorb(red, scores, n_rotations=2)
    assert int(jnp.sum(state.score > 0)) == 1
    assert np.array_equal(np.asarray(state.position[0]), [4, 4])
    assert int(state.index[0]) == 0

    loose = caller(GEOM, K, min_distance=1)
    both = _absorb(loose, scores, n_rotations=2)
    assert int(jnp.sum(both.score > 0)) == 2


@pytest.mark.parametrize("caller", CALLERS, ids=IDS)
def test_nearby_peaks_keep_strongest(caller):
    red = caller(GEOM, K, MIN_DISTANCE)
    weak = _absorb(red, _planted([(0, (4, 4), 1.0)]))
    strong = _absorb(red, _planted([(0, (5, 5), 9.0)]), base=1)

    for merged in (_fold(red, [weak, strong]), _fold(red, [strong, weak])):
        assert float(merged.score[0]) == 9.0
        assert np.array_equal(np.asarray(merged.position[0]), [5, 5])
        assert int(np.sum(np.asarray(merged.score) > 0)) == 1


@pytest.mark.parametrize("caller", CALLERS, ids=IDS)
def test_single_box_fold_identity(caller):
    red = caller(GEOM, K, MIN_DISTANCE)
    state = _absorb(red, _planted([(0, (2, 2), 5.0), (0, (9, 9), 4.0)]))

    assert_trees_close(_fold(red, [state]), red.result(state, None))


@pytest.mark.parametrize("caller", CALLERS, ids=IDS)
def test_distinct_peaks_box_order_invariant(caller):
    red = caller(GEOM, K, MIN_DISTANCE)
    rng = np.random.default_rng(5)
    left = _absorb(red, jnp.asarray(rng.normal(size=(2,) + SHAPE)), n_rotations=2)
    right = _absorb(
        red, jnp.asarray(rng.normal(size=(2,) + SHAPE)), n_rotations=2, base=2
    )

    assert_trees_close(_fold(red, [left, right]), _fold(red, [right, left]))


@pytest.mark.parametrize("caller", CALLERS, ids=IDS)
def test_absorb_shifts_box_to_target_frame(caller):
    red = caller(GEOM, K, MIN_DISTANCE)
    origin = (5, 3)
    state = _absorb(red, _planted([(0, (2, 2), 5.0), (0, (9, 9), 4.0)]))

    got = _fold(red, [state], origins=[origin])
    want = red.result(state, None)
    real = want.score > -np.inf

    assert np.array_equal(got.score, want.score)
    assert np.array_equal(got.position[real], want.position[real] + origin)
    assert np.all(np.asarray(got.position)[~real] == -1)


@pytest.mark.parametrize("caller", CALLERS, ids=IDS)
def test_absorb_pools_every_peak(caller):
    red = caller(GEOM, K, MIN_DISTANCE, min_score=1.0)
    left = _absorb(
        red, _planted([(0, (2, 2), 5.0), (0, (2, 9), 4.0), (0, (9, 2), 3.0)])
    )
    right = _absorb(red, _planted([(0, (9, 9), 6.0), (0, (13, 13), 2.0)]))

    pooled = red.allocate(left, SHAPE, None)
    for state in (left, right):
        pooled = red.absorb(pooled, state, (0, 0))

    assert int(np.sum(np.asarray(pooled.score) > -np.inf)) == 5


@pytest.mark.parametrize("caller", CALLERS, ids=IDS)
def test_result_suppresses_pooled_peaks(caller):
    red = caller(GEOM, K, MIN_DISTANCE, min_score=1.0)
    state = _absorb(red, _planted([(0, (2, 2), 5.0), (0, (9, 9), 4.0)]))

    out = _fold(red, [state, state])

    assert np.array_equal(np.asarray(out.score), [5.0, 4.0, -np.inf])
    assert np.array_equal(np.asarray(out.position)[:2], [[2, 2], [9, 9]])


@pytest.mark.parametrize("caller", CALLERS, ids=IDS)
def test_finalize_suppresses_close_peaks(caller):
    scores = _planted([(0, (3, 4), 5.0), (1, (4, 4), 4.0)], n_rotations=2)

    red = caller(GEOM, K, MIN_DISTANCE)
    state = _absorb(red, scores, n_rotations=2)
    assert int(jnp.sum(state.score > 0)) == 2

    final = red.finalize(state)
    assert int(jnp.sum(final.score > 0)) == 1
    assert float(final.score[0]) == 5.0


@pytest.mark.parametrize("caller", CALLERS, ids=IDS)
def test_degenerate_configuration_rejected(caller):
    with pytest.raises(ValueError):
        caller(GEOM, k=0)
    with pytest.raises(ValueError):
        caller(GEOM, K, min_distance=0)


@pytest.mark.parametrize("caller", CALLERS, ids=IDS)
def test_peak_positions_index_source_volume(caller):
    geom = Geometry.build((33, 33), (7, 7))
    assert geom.fast_shape == (
        35,
        35,
    ), "the slack has to be real for this to mean anything"

    planted = (10, 12)
    scores = _planted([(0, planted, 9.0), (0, (4, 4), 1.0)], shape=geom.target_shape)

    red = caller(geom, K, MIN_DISTANCE)
    state = red.finalize(_absorb(red, scores))

    assert int(jnp.sum(state.score > 0)) == 2
    assert np.array_equal(np.asarray(state.position[0]), planted)
    assert float(state.score[0]) == 9.0


@pytest.mark.parametrize("caller", JITTABLE, ids=IDS)
@pytest.mark.parametrize("edge", [33, 34])
def test_finalize_matches_source_volume(caller, edge):
    geom = Geometry.build((edge, edge), (7, 7))
    rng = np.random.default_rng(2)
    scores = jnp.asarray(rng.normal(size=(1,) + geom.target_shape), jnp.float32)

    volume = max_over_rotations(geom)
    reference = volume.finalize(
        volume.update(volume.init(), scores, _rotations(1), jnp.arange(1))
    ).score

    red = caller(geom, k=8, min_distance=2)
    state = red.finalize(_absorb(red, scores))

    valid = np.asarray(state.score) > -np.inf
    assert valid.any()
    position = np.asarray(state.position)[valid]
    assert np.allclose(
        np.asarray(reference)[tuple(position.T)], np.asarray(state.score)[valid]
    )
    assert tuple(position[0]) == np.unravel_index(
        int(jnp.argmax(reference)), reference.shape
    )


def test_exact_filter_ignores_empty_slots():
    red = max_filter_peaks(GEOM, K, min_distance=4, min_score=1.0)
    state = _absorb(red, _planted([(0, (10, 10), 9.0), (0, (1, 1), 5.0)]))
    final = red.finalize(state)

    assert int(jnp.sum(final.score > 0)) == 2
    assert np.array_equal(np.asarray(final.position[:2]), [[10, 10], [1, 1]])


def test_candidate_pool_exceeds_result():
    red = max_filter_peaks(GEOM, k=2, min_distance=MIN_DISTANCE)
    peaks = [(0, (4, 4), 10.0), (0, (5, 5), 10.0), (0, (10, 10), 8.0)]
    state = _absorb(red, _planted(peaks))

    assert np.allclose(np.asarray(state.score), [10.0, 8.0])


def test_exact_filter_keeps_same_cell_peaks():
    peaks = [(0, (4, 4), 5.0), (0, (7, 7), 4.0)]

    grid = max_filter_peaks(GEOM, K, min_distance=4)
    final = grid.finalize(_absorb(grid, _planted(peaks)))
    assert int(jnp.sum(final.score > 0)) == 1

    red = max_filter_peaks(GEOM, K, min_distance=4, exact=True)
    final = red.finalize(_absorb(red, _planted(peaks)))

    assert np.allclose(np.asarray(final.score)[:2], [5.0, 4.0])
    assert np.array_equal(np.asarray(final.position)[:2], [[4, 4], [7, 7]])


def test_exact_filter_fills_available_slots():
    peaks = [(0, (3, 4), 5.0), (1, (4, 4), 4.0), (0, (12, 12), 3.0)]
    scores = _planted(peaks, n_rotations=2)

    grid = max_filter_peaks(GEOM, k=2, min_distance=MIN_DISTANCE)
    final = grid.finalize(_absorb(grid, scores, n_rotations=2))
    assert int(jnp.sum(final.score > 0)) == 1

    red = max_filter_peaks(GEOM, k=2, min_distance=MIN_DISTANCE, exact=True)
    final = red.finalize(_absorb(red, scores, n_rotations=2))

    assert np.allclose(np.asarray(final.score), [5.0, 3.0])
    assert np.array_equal(np.asarray(final.position), [[3, 4], [12, 12]])


def test_exact_fold_of_pieces_matches_whole_volume():
    shape, d = (16, 32), 5
    peaks = [(0, (8, 10), 8.0), (0, (8, 13), 9.0), (0, (8, 17), 10.0)]
    scores = _planted(peaks, shape=shape)

    whole = max_filter_peaks(Geometry.build(shape, (4, 4)), K, d, exact=True)
    expected = whole.finalize(_absorb(whole, scores))

    half = max_filter_peaks(Geometry.build((16, 16), (4, 4)), K, d, exact=True)
    out = half.allocate(half.init(), shape, None)
    for start in (0, 16):
        state = _absorb(half, scores[:, :, start : start + 16])
        out = half.absorb(out, state, (0, start))
    got = half.finalize(out)

    assert np.array_equal(np.asarray(expected.position)[:2], [[8, 17], [8, 10]])
    assert_trees_close(got, expected)


def test_exact_filter_preserves_positions_and_rotations():
    scores = _planted([(0, (3, 3), 4.0), (1, (12, 12), 9.0)], n_rotations=2)

    red = max_filter_peaks(GEOM, K, MIN_DISTANCE, exact=True)
    state = _absorb(red, scores, n_rotations=2)

    assert np.allclose(np.asarray(state.score[:2]), [9.0, 4.0])
    assert np.array_equal(np.asarray(state.position[:2]), [[12, 12], [3, 3]])
    assert np.array_equal(np.asarray(state.index[:2]), [1, 0])


def test_maximum_filter_pads_with_negative_infinity():
    scores = _planted([(0, (0, 0), -0.5)], background=-1.0)

    red = max_filter_peaks(GEOM, K, MIN_DISTANCE)
    state = _absorb(red, scores)

    assert float(state.score[0]) == -0.5
    assert np.array_equal(np.asarray(state.position[0]), [0, 0])


def test_nan_preserves_nearby_peaks():
    scores = _planted([(0, (8, 8), 5.0)])
    scores = scores.at[0, 8, 7].set(jnp.nan)

    red = max_filter_peaks(GEOM, K, min_distance=3)
    state = _absorb(red, scores)

    assert float(state.score[0]) == 5.0
    assert np.array_equal(np.asarray(state.position[0]), [8, 8])


def test_default_footprint_uses_min_distance():
    red = recursive_masking_peaks(GEOM, K, min_distance=5, min_score=1.0)
    peaks = [(0, (8, 8), 9.0), (0, (8, 10), 8.0), (0, (8, 14), 7.0)]
    state = _absorb(red, _planted(peaks))

    assert int(jnp.sum(state.score > 0)) == 2
    assert np.array_equal(np.asarray(state.position[:2]), [[8, 8], [8, 14]])


def test_mask_defines_suppression_footprint():
    peaks = [(0, (8, 8), 9.0), (0, (8, 10), 8.0), (0, (10, 8), 7.0)]
    red = recursive_masking_peaks(GEOM, K, MIN_DISTANCE, mask=_bar(), min_score=1.0)
    state = _absorb(red, _planted(peaks))

    assert int(jnp.sum(state.score > 0)) == 2
    assert np.array_equal(np.asarray(state.position[:2]), [[8, 8], [10, 8]])


def test_footprint_near_a_face_keeps_its_extent():
    red = recursive_masking_peaks(GEOM, K, MIN_DISTANCE, mask=_bar().T, min_score=1.0)
    state = red.finalize(_absorb(red, _planted([(0, (1, 8), 9.0), (0, (6, 8), 5.0)])))

    assert np.array_equal(np.asarray(state.position)[:2], [[1, 8], [6, 8]])


def test_rotate_mask_rotates_footprint():
    peaks = [(0, (8, 8), 9.0), (0, (8, 10), 8.0), (0, (10, 8), 7.0)]
    scores = _planted(peaks)

    red = recursive_masking_peaks(
        GEOM, K, MIN_DISTANCE, mask=_bar(), rotate_mask=True, min_score=1.0
    )
    turned = _absorb(red, scores, rotation=ROT90)
    upright = _absorb(red, scores)

    assert np.array_equal(np.asarray(turned.position[:2]), [[8, 8], [8, 10]])
    assert np.array_equal(np.asarray(upright.position[:2]), [[8, 8], [10, 8]])


def test_footprint_uses_stored_rotation():
    peaks = [
        (0, (4, 4), 9.0),
        (0, (4, 10), 8.0),
        (0, (6, 4), 7.0),
        (0, (4, 12), 6.0),
        (0, (12, 12), 5.0),
    ]
    index = np.zeros(SHAPE, np.int32)
    index[4, 4] = 1

    red = recursive_masking_peaks(
        GEOM,
        k=5,
        min_distance=MIN_DISTANCE,
        mask=_bar(),
        rotations=jnp.stack([jnp.eye(2), ROT90]),
        rotation_index=jnp.asarray(index),
        min_score=1.0,
    )
    state = red.finalize(_absorb(red, _planted(peaks)))

    assert np.array_equal(
        np.asarray(state.position)[np.asarray(state.score) > 0],
        [[4, 4], [4, 10], [12, 12]],
    )


def test_search_stops_when_volume_is_exhausted():
    red = recursive_masking_peaks(
        GEOM, K, MIN_DISTANCE, mask=jnp.ones(SHAPE), min_score=1.0
    )
    state = _absorb(red, _planted([(0, (8, 8), 9.0), (0, (0, 0), 8.0)]))

    assert int(jnp.sum(state.score > 0)) == 1
    assert np.array_equal(np.asarray(state.position[0]), [8, 8])


def test_search_refetches_exhausted_batch():
    peaks = [
        (0, (4, 4), 9.0),
        (0, (4, 5), 8.0),
        (0, (10, 10), 7.0),
        (0, (13, 13), 6.0),
    ]
    red = recursive_masking_peaks(
        GEOM, K, min_distance=3, candidate_batch=2, min_score=1.0
    )
    state = _absorb(red, _planted(peaks))

    assert int(jnp.sum(state.score > 0)) == 3
    assert np.array_equal(np.asarray(state.position), [[4, 4], [10, 10], [13, 13]])


def test_rotated_footprint_requires_mask_and_rotation_data():
    table = jnp.stack([jnp.eye(2), ROT90])
    index = jnp.zeros(SHAPE, jnp.int32)

    with pytest.raises(ValueError):
        recursive_masking_peaks(GEOM, K, MIN_DISTANCE, mask=_bar(), rotations=table)
    with pytest.raises(ValueError):
        recursive_masking_peaks(
            GEOM, K, MIN_DISTANCE, mask=_bar(), rotation_index=index
        )
    with pytest.raises(ValueError):
        recursive_masking_peaks(
            GEOM, K, MIN_DISTANCE, rotations=table, rotation_index=index
        )
    with pytest.raises(ValueError):
        recursive_masking_peaks(
            GEOM,
            K,
            MIN_DISTANCE,
            mask=_bar(),
            rotate_mask=True,
            rotations=table,
            rotation_index=index,
        )
    with pytest.raises(ValueError):
        recursive_masking_peaks(
            GEOM,
            K,
            MIN_DISTANCE,
            mask=_bar(),
            rotations=table,
            rotation_index=jnp.zeros((4, 4), jnp.int32),
        )


def test_mask_rank_mismatch_rejected():
    with pytest.raises(ValueError):
        recursive_masking_peaks(GEOM, K, MIN_DISTANCE, mask=jnp.ones((3, 3, 3)))


def _grid_peaks(n_side, d):
    size = n_side * d + d
    volume = np.full((size, size), -1.0, np.float32)
    at = np.arange(n_side) * d + d // 2
    volume[np.ix_(at, at)] = np.linspace(1.0, 2.0, n_side * n_side).reshape(
        n_side, n_side
    )
    return jnp.asarray(volume)


def _positions(caller, volume, k, d, **kwargs):
    geom = Geometry.build(volume.shape, (4, 4))
    red = caller(geom, k, d, exact=True, **kwargs)
    state = red.finalize(
        red.update(red.init(), volume[None], None, jnp.zeros((1,), jnp.int32))
    )
    keep = np.asarray(state.score) > -np.inf
    return np.asarray(state.position)[keep]


def test_exact_filter_prefix_stable_across_k():
    volume = _grid_peaks(6, 3)

    tight = _positions(max_filter_peaks, volume, 5, 3, min_score=0.5)
    loose = _positions(max_filter_peaks, volume, 36, 3, min_score=0.5)

    assert len(tight) == 5
    assert np.array_equal(tight, loose[:5])


def test_exact_filter_stops_at_empty_slot():
    score = jnp.asarray([2.0, -jnp.inf, 1.0])
    position = jnp.asarray([[0, 0], [5, 5], [9, 9]])

    keep = np.asarray(_accept(score, position, 2))

    assert np.array_equal(keep, [True, False, False])


@pytest.mark.parametrize(
    "shape", [(6, 7, 8), (4, 2)], ids=["rows", "row-shorter-than-k"]
)
def test_two_stage_top_k_matches_flat(shape):
    volume = jax.random.normal(jax.random.key(0), shape)
    score, position = _top_k(volume, 5)
    want_score, want_flat = jax.lax.top_k(volume.reshape(-1), 5)
    np.testing.assert_array_equal(score, want_score)
    np.testing.assert_array_equal(
        position, np.stack(np.unravel_index(want_flat, shape), axis=-1)
    )


def test_top_k_uses_two_stages():
    jaxpr = jax.make_jaxpr(lambda v: _top_k(v, 5))(jnp.zeros((6, 7, 8)))
    assert sum(eqn.primitive.name == "top_k" for eqn in jaxpr.jaxpr.eqns) == 2
