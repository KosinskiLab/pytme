"""
Tests for the rotation loop.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tme._testing.fixtures import blob_template, named_score, planted_target
from tme.core.evaluate import spatial
from tme.core.evaluate.spatial import prepare_map, prepare_template, score_map
from tme.core.geometry import Geometry
from tme.core.loop import fold_rotations
from tme.core.reducer import Reducer, constrained, max_over_rotations
from tme.core.types import Poses, Specimen

CHUNKS = [1, 2, 3, 4, 5, 6, 8, 12]


def _rotations(n, seed=0):
    return jnp.asarray(Rotation.random(n, random_state=seed).as_matrix(), jnp.float32)


def _setup(name="CC", target=24, box=8, seed=3, order=1):
    target, template, _ = planted_target((target,) * 3, box, seed=seed)
    geom = Geometry.build(target.shape, template.shape)
    ms = named_score(name)
    spec = prepare_template(
        Specimen(
            data=jnp.asarray(template), mask=jnp.ones(template.shape, jnp.float32)
        ),
        ms,
    )
    prepared = prepare_map(
        jnp.asarray(target),
        ms,
        geom,
        template=spec,
    )
    return prepared, spec, ms, geom, order


def _fold(setup, rotations, reducer, chunk):
    prepared, spec, ms, geom, order = setup
    return fold_rotations(prepared, spec, rotations, ms, reducer, geom, order, chunk)


def _stacked(setup, rotations):
    """Scores each rotation alone, bypassing the loop."""
    prepared, spec, ms, geom, order = setup
    return jnp.stack([score_map(prepared, spec, r, ms, geom, order) for r in rotations])


def _assert_same(out, ref):
    # A different vmap width reassociates the batched transform.
    scale = float(jnp.max(jnp.abs(ref.score)))
    assert jnp.allclose(out.score, ref.score, atol=1e-6 * scale)
    assert jnp.array_equal(out.index, ref.index)


@pytest.mark.parametrize(
    ("n_rotations", "rotation_batch"),
    [pytest.param(12, c, id=f"12-rotations-batch-{c}") for c in CHUNKS]
    # 11 leaves a remainder of 3 after one batch of 8.
    + [pytest.param(11, c, id=f"11-rotations-batch-{c}") for c in (1, 8)],
)
def test_fold_matches_unchunked_reduction(n_rotations, rotation_batch):
    setup = _setup()
    rotations, red = _rotations(n_rotations), max_over_rotations(setup[3])

    ref = red.finalize(
        red.update(
            red.init(), _stacked(setup, rotations), rotations, jnp.arange(n_rotations)
        )
    )
    out = _fold(setup, rotations, red, rotation_batch)

    # If one rotation wins everywhere, comparing indices is vacuous.
    assert len(np.unique(np.asarray(ref.index))) > 1
    _assert_same(out, ref)
    assert float(out.square.count) == float(ref.square.count)
    # Loose because a wider vmap shifts the fused kernel. An invented rotation is 8% of it.
    assert out.square.value == pytest.approx(ref.square.value, rel=1e-3)


@pytest.mark.parametrize(("n_rotations", "widths"), [(12, [6]), (11, [8, 3])])
def test_rotation_batch_selects_divisor_or_tail(monkeypatch, n_rotations, widths):
    seen, original = [], spatial.score_map

    def recorded(target, template, rotations, *args, **kwargs):
        seen.append(rotations.shape[0])
        return original(target, template, rotations, *args, **kwargs)

    monkeypatch.setattr(spatial, "score_map", recorded)
    setup = _setup()
    _fold(setup, _rotations(n_rotations), max_over_rotations(setup[3]), 8)
    assert seen == widths


def test_nonpositive_rotation_batch_rejected():
    setup = _setup()
    rotations, red = _rotations(3), max_over_rotations(setup[3])

    with pytest.raises(ValueError):
        _fold(setup, rotations, red, 0)


def _lowest_score():
    return Reducer(
        init=lambda: jnp.inf,
        update=lambda state, scores, rotations, ids: jnp.minimum(
            state, jnp.min(scores)
        ),
        finalize=lambda state: state,
        allocate=lambda like, shape, alloc: jnp.inf,
        absorb=lambda state, box, origin: jnp.minimum(state, box),
    )


@pytest.mark.parametrize("rotation_batch", [2, 6])
def test_reducer_excludes_padded_rotations(rotation_batch):
    setup = _setup()
    rotations = _rotations(12)

    got = _fold(setup, rotations, _lowest_score(), rotation_batch)
    assert float(got) == pytest.approx(
        float(jnp.min(_stacked(setup, rotations))), rel=1e-5
    )


def test_reducer_comparing_across_translations_gets_scaled_scores():
    setup = _setup("FLCSphericalMask")
    rotations = _rotations(5)
    assert setup[0].scale is not None

    got = _fold(setup, rotations, _lowest_score(), 2)
    assert float(got) == pytest.approx(
        float(jnp.min(_stacked(setup, rotations))), rel=1e-5
    )


def test_background_needs_a_pointwise_reducer():
    prepared, spec, ms, geom, order = _setup()

    with pytest.raises(ValueError):
        fold_rotations(
            prepared,
            spec,
            _rotations(2),
            ms,
            _lowest_score(),
            geom,
            order,
            background=spec,
        )


@pytest.mark.parametrize("chunk", [1, 3])
@pytest.mark.parametrize("seeded", [False, True])
@pytest.mark.parametrize("corrected", [False, True])
def test_post_reduction_scaling_preserves_scores(monkeypatch, corrected, seeded, chunk):
    prepared, spec, ms, geom, order = _setup("FLCSphericalMask", target=24, box=8)
    rotations = _rotations(7)
    assert prepared.scale is not None

    reducer = max_over_rotations(geom)
    if seeded:
        seeds = Poses(
            rotation=_rotations(2, seed=5),
            translation=jnp.asarray([[6.0, 7.0, 8.0], [15.0, 12.0, 9.0]]),
        )
        reducer = constrained(geom, seeds, radius=3.0, cone_angle=75.0)
    background = None
    if corrected:
        background = replace(spec, data=jnp.asarray(blob_template(8, seed=9)))

    seen, original = [], spatial.score_map

    def recorded(target, *args, **kwargs):
        seen.append(target.scale is not None)
        return original(target, *args, **kwargs)

    monkeypatch.setattr(spatial, "score_map", recorded)

    def fold(reducer):
        del seen[:]
        return fold_rotations(
            prepared,
            spec,
            rotations,
            ms,
            reducer,
            geom,
            order,
            chunk,
            background=background,
        )

    late = fold(reducer)
    assert seen and not any(seen)
    early = fold(
        reducer._replace(
            update=lambda state, scores, rotations, ids, scale: reducer.update(
                state, scores * scale, rotations, ids
            ),
            finalize=lambda state, scale, null: reducer.finalize(state, None, null),
        )
    )

    reached = np.isfinite(early.score)
    assert reached.any() and len(np.unique(np.asarray(early.index)[reached])) > 1
    np.testing.assert_array_equal(late.index, early.index)
    np.testing.assert_array_equal(np.isfinite(late.score), reached)
    if corrected:
        # The subtraction after two multiplies may contract to a fused multiply-add.
        np.testing.assert_allclose(late.score[reached], early.score[reached], atol=1e-6)
        np.testing.assert_allclose(late.null.total, early.null.total, rtol=1e-6)
    else:
        np.testing.assert_array_equal(late.score, early.score)
    np.testing.assert_allclose(late.square.total, early.square.total, rtol=1e-6)
