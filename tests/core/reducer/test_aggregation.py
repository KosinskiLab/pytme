"""
Tests for the ``max_over_rotations``, ``max_over_translations`` and
``constrained`` reducers.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import tracemalloc
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tme._testing.fixtures import named_score, planted_target
from tme._testing.invariants import assert_batching_invariant
from tme.core.evaluate.spatial import prepare_map, prepare_template, score_map
from tme.core.geometry import Geometry, target_padding
from tme.core.reducer import constrained, max_over_rotations, max_over_translations
from tme.core.reducer.aggregation import _acceptance_stamp
from tme.core.types import Poses, Specimen
from tme.rotations import euler_to_matrix
from tme.runtime.sink import ram_sink

SHAPE = (6, 6)
GEOM = Geometry.build(SHAPE, (2, 2))


def _rotations(n, ndim=2):
    return jnp.tile(jnp.eye(ndim), (n, 1, 1))


def _scores(rng, n, tied, shape=SHAPE):
    # Ties are the only place a fold can be order dependent.
    if tied:
        return jnp.asarray(rng.integers(0, 3, size=(n,) + shape), jnp.float32)
    return jnp.asarray(rng.normal(size=(n,) + shape), jnp.float32)


def _states(red, n=3, tied=True, seed=0, per=2):
    rng = np.random.default_rng(seed)
    return [
        red.update(
            red.init(),
            _scores(rng, per, tied),
            _rotations(per),
            jnp.arange(per) + per * i,
        )
        for i in range(n)
    ]


def _fold(red, states, shape=SHAPE, origins=None):
    origins = [(0,) * len(shape)] * len(states) if origins is None else origins

    out = red.allocate(states[0], shape, ram_sink)
    for state, origin in zip(states, origins):
        out = red.absorb(out, state, origin)
    return out


def _planted(peaks, n_rotations=1, shape=SHAPE):
    scores = jnp.zeros((n_rotations,) + shape)
    for rotation, position, value in peaks:
        scores = scores.at[(rotation,) + position].set(value)
    return scores


def test_split_fold_equals_whole_fold():
    red = max_over_rotations(GEOM)
    rng = np.random.default_rng(1)
    scores = _scores(rng, 6, tied=True)

    whole = red.update(red.init(), scores, _rotations(6), jnp.arange(6))
    left = red.update(red.init(), scores[:2], _rotations(2), jnp.arange(0, 2))
    right = red.update(red.init(), scores[2:], _rotations(4), jnp.arange(2, 6))
    got = _fold(red, [left, right], shape=GEOM.fast_shape)

    assert jnp.allclose(got.score, whole.score)
    assert jnp.array_equal(got.index, whole.index)
    assert np.isclose(float(got.square.total), float(whole.square.total), rtol=1e-6)
    assert float(got.square.count) == float(whole.square.count) == scores.size


def test_winner_is_maximizing_rotation():
    red = max_over_rotations(GEOM)
    rng = np.random.default_rng(2)
    scores = _scores(rng, 5, tied=False)

    state = red.update(red.init(), scores, _rotations(5), jnp.arange(5))
    got = np.asarray(scores)[np.asarray(state.index), *np.indices(GEOM.fast_shape)]
    assert np.allclose(got, np.asarray(state.score))
    assert np.array_equal(np.asarray(state.index), np.asarray(scores).argmax(axis=0))


def test_ties_report_maximizing_rotation():
    red = max_over_rotations(GEOM)
    scores = jnp.ones((4,) + SHAPE)

    whole = red.update(red.init(), scores, _rotations(4), jnp.arange(4))
    reversed_chunks = _fold(
        red,
        [
            red.update(red.init(), scores[2:], _rotations(2), jnp.arange(2, 4)),
            red.update(red.init(), scores[:2], _rotations(2), jnp.arange(0, 2)),
        ],
        shape=GEOM.fast_shape,
    )

    assert np.allclose(np.asarray(whole.score), np.asarray(reversed_chunks.score))
    assert np.array_equal(np.asarray(whole.index), np.zeros(SHAPE, np.int32))
    assert np.array_equal(
        np.asarray(reversed_chunks.index), np.full(SHAPE, 2, np.int32)
    )


def test_empty_reduction_has_no_rotation():
    red = max_over_rotations(GEOM)
    state = red.finalize(red.init())

    assert np.array_equal(np.asarray(state.index), np.full(SHAPE, -1, np.int32))
    assert np.all(np.isneginf(np.asarray(state.score)))
    assert float(state.square.count) == 0


def test_square_mean_recovers_false_positive_deviation():
    red = max_over_rotations(GEOM)
    rng = np.random.default_rng(3)
    scores = [_scores(rng, 2, tied=False) for _ in range(3)]

    state = red.init()
    for i, chunk in enumerate(scores):
        state = red.update(state, chunk, _rotations(2), jnp.arange(2) + 2 * i)

    stacked = np.concatenate([np.asarray(s, np.float64) for s in scores])
    assert np.allclose(float(state.square.total), np.sum(stacked**2), rtol=1e-5)
    assert float(state.square.count) == stacked.size
    assert np.allclose(state.square.value, np.mean(stacked**2), rtol=1e-5)


def test_fold_pools_squared_scores():
    red = max_over_rotations(GEOM)
    rng = np.random.default_rng(5)
    parts = [_scores(rng, n, tied=False) for n in (1, 2, 5)]

    states, start = [], 0
    for chunk in parts:
        n = chunk.shape[0]
        states.append(
            red.update(red.init(), chunk, _rotations(n), jnp.arange(n) + start)
        )
        start += n

    merged = _fold(red, states, shape=GEOM.fast_shape)
    stacked = np.concatenate([np.asarray(s, np.float64) for s in parts])
    assert np.allclose(merged.square.value, np.mean(stacked**2), rtol=1e-6)


@pytest.mark.parametrize("edge", [33, 34])
@pytest.mark.parametrize("box", [7, 8])
@pytest.mark.parametrize("pad_target", [False, True])
def test_finalize_peak_matches_particle(box, pad_target, edge):
    target, template, offset = planted_target((edge,) * 3, box=box, seed=0, noise=0.0)
    if pad_target:
        width = list(zip(*target_padding(template.shape, True)))
        target = np.pad(target, width, mode="symmetric")

    geom = Geometry.build((edge,) * 3, template.shape, pad_target=pad_target)
    order = 1
    spec = prepare_template(
        Specimen(data=jnp.asarray(template), mask=jnp.ones(template.shape)),
        named_score("CC"),
    )
    ctx = prepare_map(
        jnp.asarray(target),
        named_score("CC"),
        geom,
        template=spec,
    )
    scores = score_map(ctx, spec, jnp.eye(3), named_score("CC"), geom, order)

    red = max_over_rotations(geom)
    state = red.finalize(
        red.update(red.init(), scores[None], _rotations(1, 3), jnp.zeros(1, jnp.int32))
    )

    assert geom.fast_shape != (edge,) * 3
    assert state.score.shape == (edge,) * 3
    peak = tuple(o + -(-(box - 1) // 2) for o in offset)
    assert np.unravel_index(int(jnp.argmax(state.score)), state.score.shape) == peak
    assert int(state.index[peak]) == 0


def test_finalize_is_jittable_and_batches():
    red = max_over_rotations(GEOM)
    states = jax.tree.map(lambda *x: jnp.stack(x), *_states(red, n=3, tied=True))
    assert_batching_invariant(red.finalize, (states,), (0,))


def test_update_batches_over_rotation_chunks():
    red = max_over_rotations(GEOM)
    rng = np.random.default_rng(4)
    scores = _scores(rng, 6, tied=True).reshape((3, 2) + SHAPE)
    base = jnp.arange(6, dtype=jnp.int32).reshape(3, 2)
    init = jax.tree.map(lambda x: jnp.stack([x] * 3), red.init())

    def fn(state, s, b):
        return red.update(state, s, None, b)

    assert_batching_invariant(fn, (init, scores, base), (0, 0, 0))


def test_translations_report_per_volume_maximum():
    red = max_over_translations(GEOM, 6)
    rng = np.random.default_rng(4)
    scores = _scores(rng, 2, tied=False)

    state = red.update(red.init(), scores, _rotations(2), jnp.asarray([3, 5]))
    expected = np.max(np.asarray(scores), axis=(1, 2))

    assert np.allclose(np.asarray(state.score)[[3, 5]], expected)
    assert np.all(np.isneginf(np.asarray(state.score)[[0, 1, 2, 4]]))
    want = np.sum(np.asarray(scores, np.float64) ** 2)
    assert np.allclose(float(state.square.total), want)
    assert float(state.square.count) == scores.size


def test_translations_split_and_whole_folds_agree():
    red = max_over_translations(GEOM, 4)
    rng = np.random.default_rng(5)
    scores = _scores(rng, 4, tied=True)

    whole = red.update(red.init(), scores, _rotations(4), jnp.arange(4))
    split = _fold(
        red,
        [
            red.update(red.init(), scores[:1], _rotations(1), jnp.arange(0, 1)),
            red.update(red.init(), scores[1:], _rotations(3), jnp.arange(1, 4)),
        ],
    )
    assert np.allclose(np.asarray(whole.score), np.asarray(split.score))
    assert float(whole.square.count) == float(split.square.count) == scores.size


def test_translations_preserve_previous_rotation_peaks():
    red = max_over_translations(GEOM, 2)
    state = red.init()
    for value in (9.0, 3.0):
        state = red.update(
            state,
            _planted([(0, (4, 4), value)]),
            _rotations(1),
            jnp.zeros(1, jnp.int32),
        )
    assert float(state.score[0]) == 9.0


def test_translations_ignore_invalid_rotation_index():
    red = max_over_translations(GEOM, 2)
    scores = _planted([(0, (4, 4), 5.0), (1, (4, 4), 9.0)], n_rotations=2)

    state = red.update(red.init(), scores, _rotations(2), jnp.asarray([1, 7]))
    assert np.allclose(np.asarray(state.score), [-np.inf, 5.0])


SEED_POSITION = (12, 12, 12)
GEOM3 = Geometry.build((24, 24, 24), (6, 6, 6))


def _seeds(rotation=None, position=SEED_POSITION):
    rotation = np.eye(3) if rotation is None else np.asarray(rotation)
    return Poses(
        rotation=jnp.asarray(rotation.reshape(-1, 3, 3)),
        translation=jnp.asarray(np.atleast_2d(position), jnp.int32),
    )


def _tilt(degrees):
    angle = np.radians(degrees)
    return np.asarray(
        [
            [np.cos(angle), 0.0, np.sin(angle)],
            [0.0, 1.0, 0.0],
            [-np.sin(angle), 0.0, np.cos(angle)],
        ]
    )


def _accepted(red, rotation=None):
    rotation = np.eye(3) if rotation is None else rotation
    rotations = jnp.asarray(rotation)[None]
    scores = jnp.ones((1,) + GEOM3.fast_shape)
    state = red.finalize(red.update(red.init(), scores, rotations, jnp.arange(1)))
    return np.asarray(state.score) > 0


def test_constrained_split_matches_unsplit():
    red = constrained(GEOM3, _seeds(), radius=3.0)
    rng = np.random.default_rng(6)
    scores = _scores(rng, 6, tied=True, shape=GEOM3.fast_shape)
    rotations = _rotations(6, ndim=3)

    whole = red.update(red.init(), scores, rotations, jnp.arange(6))
    split = _fold(
        red,
        [
            red.update(
                red.init(),
                scores[2 * i : 2 * i + 2],
                _rotations(2, ndim=3),
                jnp.arange(2) + 2 * i,
            )
            for i in range(3)
        ],
        shape=GEOM3.fast_shape,
    )

    assert np.allclose(np.asarray(split.score), np.asarray(whole.score))
    assert np.array_equal(np.asarray(split.index), np.asarray(whole.index))
    assert np.allclose(split.square.value, whole.square.value, rtol=1e-6)


def test_cone_rejects_outside_orientation():
    rng = np.random.default_rng(7)
    scores = jnp.asarray(
        rng.uniform(1.0, 2.0, size=(2,) + GEOM3.fast_shape), jnp.float32
    )
    rotations = jnp.asarray(np.stack([_tilt(10.0), _tilt(50.0)]))

    red = constrained(GEOM3, _seeds(), radius=2.0, cone_angle=30.0)
    state = red.update(red.init(), scores, rotations, jnp.arange(2))

    accepted = np.asarray(state.score) > 0
    assert accepted.any()
    assert np.all(np.asarray(state.index)[accepted] == 0)


def test_unconstrained_accepts_all_orientations():
    red = constrained(GEOM3, _seeds(), radius=2.0)
    for degrees in (0.0, 45.0, 90.0, 179.0, 180.0):
        assert _accepted(red, _tilt(degrees)).sum() == 33


def test_unconstrained_skips_candidate_rotation():
    rotations = jnp.full((1, 3, 3), jnp.nan)
    scores = jnp.ones((1,) + GEOM3.fast_shape)

    null = constrained(GEOM3, _seeds(), radius=2.0)
    state = null.finalize(null.update(null.init(), scores, rotations, jnp.arange(1)))
    assert (np.asarray(state.score) > 0).sum() == 33

    wide = constrained(GEOM3, _seeds(), radius=2.0, cone_angle=180.0)
    state = wide.finalize(wide.update(wide.init(), scores, rotations, jnp.arange(1)))
    assert (np.asarray(state.score) > 0).sum() == 0


def test_cone_offset_requires_cone():
    with pytest.raises(ValueError):
        constrained(GEOM3, _seeds(), radius=1.0, cone_offset=40.0)


# Its two axis readings, `R.T @ reference` and `R @ reference`, are 93 degrees apart.
SPLIT_SEED = np.asarray(
    euler_to_matrix([261.106, 235.392, 155.242]), np.float64
).reshape(3, 3)
REFERENCE = np.array([0.0, 0.0, 1.0])


def _pointing_at(axis):
    """A rotation whose template axis, ``P.T @ reference``, is ``axis``."""
    return Rotation.align_vectors([REFERENCE], [axis])[0].as_matrix()


def test_cone_uses_search_axis():
    seeds = _seeds(SPLIT_SEED)
    towards = _pointing_at(SPLIT_SEED.T @ REFERENCE)
    away = _pointing_at(SPLIT_SEED @ REFERENCE)

    red = constrained(GEOM3, seeds, radius=1.0, cone_angle=10.0)
    assert _accepted(red, towards).any()
    assert not _accepted(red, away).any()


def test_anisotropic_radius_uses_search_axis():
    accepted = _accepted(constrained(GEOM3, _seeds(SPLIT_SEED), radius=(1, 1, 5)))
    reach = lambda axis: tuple(  # noqa: E731
        np.add(SEED_POSITION, np.rint(4 * axis).astype(int))
    )

    assert accepted[reach(SPLIT_SEED.T @ REFERENCE)]
    assert not accepted[reach(SPLIT_SEED @ REFERENCE)]


def test_cone_offset_selects_angular_annulus():
    red = constrained(GEOM3, _seeds(), radius=1.0, cone_angle=10.0, cone_offset=40.0)

    assert not _accepted(red, _tilt(0.0)).any()
    assert _accepted(red, _tilt(40.0)).any()
    assert not _accepted(red, _tilt(70.0)).any()


def test_nonpositive_cone_offset_is_unset():
    red = constrained(GEOM3, _seeds(), radius=1.0, cone_angle=10.0, cone_offset=-40.0)

    assert _accepted(red, _tilt(0.0)).any()
    assert not _accepted(red, _tilt(20.0)).any()


def test_zero_width_cone_accepts_seed_axis():
    red = constrained(GEOM3, _seeds(), radius=1.0, cone_angle=0.0)

    assert _accepted(red, _tilt(0.0)).any()
    assert not _accepted(red, _tilt(1.0)).any()


def test_radius_limits_seed_neighbourhood():
    rng = np.random.default_rng(8)
    scores = jnp.asarray(
        rng.uniform(1.0, 2.0, size=(1,) + GEOM3.fast_shape), jnp.float32
    )
    red = constrained(GEOM3, _seeds(), radius=2.0)
    state = red.update(red.init(), scores, _rotations(1, ndim=3), jnp.arange(1))

    accepted = np.argwhere(np.asarray(state.score) > 0)
    assert len(accepted) == 33
    assert np.all(np.max(np.abs(accepted - accepted.mean(axis=0)), axis=1) <= 2)


@pytest.mark.parametrize(
    "position",
    [(0, 12, 12), (23, 12, 12), (-1, 12, 12), (24, 12, 12), (0, 0, 0), (23, 23, 23)],
)
def test_seed_neighborhoods_clip_at_boundaries(
    position: tuple[int, ...],
):
    accepted = _accepted(constrained(GEOM3, _seeds(position=position), radius=2.0))
    grid = np.indices(GEOM3.target_shape)
    squared_distance = sum((grid[axis] - p) ** 2 for axis, p in enumerate(position))
    np.testing.assert_array_equal(accepted, squared_distance <= 4)


@pytest.mark.parametrize("radius", [None, 2.0, (1.0, 2.0, 4.0)])
@pytest.mark.parametrize("cone_angle", [None, 15.0])
def test_split_acceptance_matches_target_crop(
    radius: float | tuple[float, ...] | None, cone_angle: float | None
):
    seeds = _seeds(
        rotation=np.stack([np.eye(3), _tilt(90), _tilt(90), np.eye(3), _tilt(90)]),
        position=[(11, 11, 11), (12, 12, 12), (0, 0, 0), (23, 23, 23), (11, 12, 7)],
    )
    chunk_shape = (12, 12, 12)
    chunk_geom = Geometry.build(chunk_shape, GEOM3.template_shape)

    def acceptance(geom: Geometry, origin: tuple[int, ...], rotation: jax.Array):
        red = constrained(
            geom,
            seeds,
            radius=radius,
            cone_angle=cone_angle,
            unique_positions=radius is None,
            origin=origin,
        )
        scores = jnp.ones((1,) + geom.target_shape)
        state = red.update(red.init(), scores, rotation, jnp.array([0], jnp.int32))
        return np.isfinite(np.asarray(state.score))

    for rotation in (np.eye(3), _tilt(90)):
        rotation = jnp.asarray(rotation)[None]
        whole = acceptance(GEOM3, (0, 0, 0), rotation)
        assert whole.any()
        for origin in product((0, 12), repeat=3):
            region = tuple(
                slice(start, start + size) for start, size in zip(origin, chunk_shape)
            )
            np.testing.assert_array_equal(
                acceptance(chunk_geom, origin, rotation), whole[region]
            )


def test_missing_radius_accepts_only_seed_voxel():
    red = constrained(GEOM3, _seeds())
    accepted = _accepted(red)

    assert accepted.sum() == 1
    assert accepted[SEED_POSITION]


def test_fractional_seed_accepts_nearest_voxel():
    seeds = Poses(
        rotation=jnp.eye(3)[None], translation=jnp.asarray([[11.7, 12.2, 12.6]])
    )
    accepted = _accepted(constrained(GEOM3, seeds))

    assert accepted.sum() == 1
    assert accepted[12, 12, 13]


def test_spherical_radius_rotation_invariant():
    turned = np.asarray(euler_to_matrix([30.0, 40.0, 50.0]))
    upright = _accepted(constrained(GEOM3, _seeds(), radius=2.0))

    assert upright.sum() == 33
    assert np.array_equal(
        upright, _accepted(constrained(GEOM3, _seeds(turned), radius=2.0))
    )


def test_anisotropic_radius_follows_seed():
    along = tuple(np.add(SEED_POSITION, (0, 0, 4)))
    across = tuple(np.add(SEED_POSITION, (4, 0, 0)))

    upright = _accepted(constrained(GEOM3, _seeds(), radius=(1, 1, 4)))
    assert upright[along] and not upright[across]

    turned = _accepted(constrained(GEOM3, _seeds(_tilt(90.0)), radius=(1, 1, 4)))
    assert turned[across] and not turned[along]


def _many_seeds(n):
    rng = np.random.default_rng(12)
    return Poses(
        rotation=jnp.asarray(euler_to_matrix(rng.uniform(0.0, 360.0, size=(n, 3)))),
        translation=jnp.asarray(rng.integers(1, 23, size=(n, 3)), jnp.int32),
    )


def _held_constants(red, n_rotations=1):
    rotations = jnp.broadcast_to(jnp.eye(3), (n_rotations, 3, 3))
    jaxpr = jax.make_jaxpr(
        lambda s: red.update(red.init(), s, rotations, jnp.arange(n_rotations))
    )(jnp.ones((n_rotations,) + GEOM3.fast_shape))
    return [c.shape for c in jaxpr.consts]


def test_shared_stamp_is_unoriented():
    semi_axes = np.full(3, 2.0)
    shared = _acceptance_stamp(semi_axes, 2)
    assert shared.sum() == 33

    rng = np.random.default_rng(4)
    turned = [
        _acceptance_stamp(semi_axes, 2, rotation.T)
        for rotation in euler_to_matrix(rng.uniform(0.0, 360.0, size=(16, 3)))
    ]
    assert all(np.array_equal(shared & t, t) for t in turned)


def test_spherical_radius_stamped_once():
    n = 64
    held = _held_constants(constrained(GEOM3, _many_seeds(n), radius=2.0))

    # Each per-axis index grid holds one row of the stamp, not all 5 ** 3.
    per_seed = [shape for shape in held if shape[:1] == (n,) and len(shape) > 1]
    assert max(int(np.prod(shape)) for shape in per_seed) == n * 5
    assert (5, 5, 5) in held


def test_seeds_outside_box_are_dropped():
    n = 64
    spread = np.random.default_rng(3).integers(0, 48, size=(n, 3)).astype(np.int32)
    seeds = Poses(
        rotation=_many_seeds(n).rotation, translation=jnp.asarray(spread, jnp.int32)
    )
    extent = np.asarray(GEOM3.target_shape, np.int32)
    inside = int(np.all((spread >= -2) & (spread < extent + 2), axis=-1).sum())
    assert 0 < inside < n, "the fixture has to place seeds on both sides"

    held = _held_constants(constrained(GEOM3, seeds, radius=2.0, cone_angle=30.0))
    per_seed = [shape for shape in held if len(shape) > 1 and shape[0] not in (1, 5)]
    assert all(shape[0] <= inside for shape in per_seed), held
    assert not any(shape[0] == n for shape in per_seed), held


def test_anisotropic_radius_stamped_per_seed():
    n, extend = 400, 5
    seeds = _many_seeds(n)

    tracemalloc.start()
    try:
        constrained(GEOM3, seeds, radius=(2.0, 3.0, 5.0))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    stamps = n * (2 * extend + 1) ** 3
    assert peak < 3 * stamps, f"{peak} bytes for {stamps} bytes of stamps"


def test_seeds_use_output_frame():
    rng = np.random.default_rng(9)
    scores = jnp.asarray(
        rng.uniform(1.0, 2.0, size=(1,) + GEOM3.fast_shape), jnp.float32
    )

    volume = max_over_rotations(GEOM3)
    reference = volume.finalize(
        volume.update(volume.init(), scores, _rotations(1, ndim=3), jnp.arange(1))
    ).score
    target = tuple(
        int(x) for x in np.unravel_index(int(jnp.argmax(reference)), reference.shape)
    )

    red = constrained(GEOM3, _seeds(position=target), radius=1.0)
    state = red.finalize(
        red.update(red.init(), scores, _rotations(1, ndim=3), jnp.arange(1))
    )
    assert float(state.score[target]) == float(reference[target])

    elsewhere = tuple((x + 8) % s for x, s in zip(target, reference.shape))
    away = constrained(GEOM3, _seeds(position=elsewhere), radius=1.0)
    state = away.finalize(
        away.update(away.init(), scores, _rotations(1, ndim=3), jnp.arange(1))
    )
    assert float(state.score[target]) == -np.inf


def test_outside_seed_masks_nothing():
    outside = tuple(np.add(SEED_POSITION, (0, 0, 24)))
    red = constrained(GEOM3, _seeds(position=outside), radius=1.0)

    assert not _accepted(red).any()


def test_masking_preserves_background_estimate():
    rng = np.random.default_rng(10)
    scores = jnp.asarray(rng.normal(size=(2,) + GEOM3.fast_shape), jnp.float32)

    red = constrained(GEOM3, _seeds(), radius=2.0)
    state = red.update(red.init(), scores, _rotations(2, ndim=3), jnp.arange(2))

    assert np.allclose(
        float(state.square.total),
        np.sum(np.asarray(scores, np.float64) ** 2),
        rtol=1e-5,
    )


def _traced_run(**kwargs):
    seeds, scores = _seeds(), jnp.ones((1,) + GEOM3.fast_shape)
    rotations = jnp.asarray(_tilt(20.0))[None]

    @jax.jit
    def run(**traced):
        red = constrained(GEOM3, seeds, **kwargs, **traced)
        return red.update(red.init(), scores, rotations, jnp.arange(1))

    return run


def test_cone_angle_traces_but_radius_is_static():
    run = _traced_run(radius=3.0)
    narrow = run(cone_angle=jnp.asarray(10.0))
    wide = run(cone_angle=jnp.asarray(90.0))

    assert run._cache_size() == 1
    assert int(jnp.sum(narrow.score > 0)) == 0
    assert int(jnp.sum(wide.score > 0)) > 0

    with pytest.raises(TypeError):
        jax.jit(lambda r: constrained(GEOM3, _seeds(), radius=r).init())(
            jnp.asarray(2.0)
        )


def test_annulus_and_offset_trace():
    run = _traced_run(radius=3.0)
    inside = run(cone_angle=jnp.asarray(10.0), cone_offset=jnp.asarray(20.0))
    outside = run(cone_angle=jnp.asarray(10.0), cone_offset=jnp.asarray(60.0))

    assert run._cache_size() == 1
    assert int(jnp.sum(inside.score > 0)) > 0
    assert int(jnp.sum(outside.score > 0)) == 0


def _unique_seeds():
    """Three one-voxel seeds, the cone below accepts the first two."""
    return _seeds(
        rotation=np.stack([_tilt(0.0), _tilt(5.0), _tilt(60.0)]),
        position=[SEED_POSITION, (5, 7, 9), (20, 3, 18)],
    )


def test_unique_path_matches_general():
    general = constrained(GEOM3, _unique_seeds(), cone_angle=20.0)
    fast = constrained(GEOM3, _unique_seeds(), cone_angle=20.0, unique_positions=True)

    accepted = _accepted(fast)
    assert accepted.sum() == 2
    assert np.array_equal(accepted, _accepted(general))


def test_unique_positions_avoids_scatter_max():
    def scatters(unique):
        red = constrained(
            GEOM3, _unique_seeds(), cone_angle=20.0, unique_positions=unique
        )
        rotations = jnp.eye(3)[None]
        jaxpr = jax.make_jaxpr(
            lambda s: red.update(red.init(), s, rotations, jnp.arange(1))
        )(jnp.ones((1,) + GEOM3.fast_shape))
        return {e.primitive.name for e in jaxpr.jaxpr.eqns}

    assert "scatter-max" in scatters(False)
    assert "scatter-max" not in scatters(True)


def test_unique_positions_rejects_radius():
    with pytest.raises(ValueError):
        constrained(GEOM3, _unique_seeds(), radius=1.0, unique_positions=True)


def test_constrained_rejects_degenerate_reference():
    with pytest.raises(ValueError):
        constrained(GEOM3, _seeds(), 1.0, 30.0, reference=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        constrained(GEOM3, _seeds(), 1.0, 30.0, reference=(0.0, 1.0))
