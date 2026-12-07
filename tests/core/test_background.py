"""
Tests for phase-scrambled background correction.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from scipy.spatial.transform import Rotation

from tme._testing.fixtures import blob_template, planted_target
from tme._testing.invariants import assert_asymmetric_under_reversal
from tme.core.background import scramble_phases
from tme.core.geometry import Geometry, target_padding
from tme.core.match import match_single
from tme.core.reducer import (
    MaxState,
    constrained,
    max_filter_peaks,
    max_over_rotations,
    max_over_translations,
)
from tme.core.reducer.aggregation import _correct_background, _Mean
from tme.core.registry import SCORES
from tme.core.types import Poses

BOX = 12
TARGET = 32
ORDER = 1
ROTATION_BATCH = 1


def _soft_mask() -> Array:
    """Off center, so match_single's reflection changes it."""
    center = np.full(3, (BOX - 1) / 2)
    center[0] += 1.5
    radius = jnp.linalg.norm(
        jnp.indices((BOX,) * 3) - center.reshape((3,) + (1,) * 3), axis=0
    )
    return jnp.clip(4.5 - radius, 0.0, 1.0)


def _low_pass(cutoff: float = 0.3) -> Array:
    axes = [np.fft.fftfreq(BOX)] * 2 + [np.fft.rfftfreq(BOX)]
    radius = np.sqrt(sum(g**2 for g in np.meshgrid(*axes, indexing="ij")))
    return jnp.asarray(np.clip((cutoff - radius) / 0.1, 0, 1), jnp.float32)


def _rotations(n: int, seed: int = 0, identity: bool = False):
    rotation = Rotation.random(n - identity, random_state=seed).as_matrix()
    if identity:
        rotation = np.concatenate([np.eye(3)[None], rotation])
    return jnp.asarray(rotation, jnp.float32)


def _job(name: str = "FLC", seed: int = 11):
    target, template, _ = planted_target((TARGET,) * 3, BOX, seed=seed)
    geom = Geometry.build(target.shape, template.shape)
    kwargs = dict(
        ms=SCORES[name],
        reducer=max_over_rotations(geom),
        geom=geom,
        interp_order=ORDER,
        rotation_batch=ROTATION_BATCH,
    )
    return jnp.asarray(target), jnp.asarray(template), kwargs


def test_fixture_spectrum_is_nontrivial():
    amp = jnp.abs(jnp.fft.rfftn(jnp.asarray(blob_template(BOX))))
    assert float(jnp.max(amp) / jnp.median(amp)) > 100.0


def test_scrambling_preserves_amplitude_spectrum():
    t = jnp.asarray(blob_template(BOX))
    s = scramble_phases(t, jax.random.key(0))
    assert jnp.allclose(
        jnp.abs(jnp.fft.rfftn(s)), jnp.abs(jnp.fft.rfftn(t)), rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize("seed", range(8))
def test_scrambling_destroys_structure(seed: int):
    t = jnp.asarray(blob_template(BOX, seed=seed))
    s = scramble_phases(t, jax.random.key(seed))
    flat_t, flat_s = t.ravel() - t.mean(), s.ravel() - s.mean()
    corr = float(flat_t @ flat_s / (jnp.linalg.norm(flat_t) * jnp.linalg.norm(flat_s)))
    assert abs(corr) < 0.3


def test_random_keys_produce_distinct_nulls():
    t = jnp.asarray(blob_template(BOX))
    a = scramble_phases(t, jax.random.key(0))
    b = scramble_phases(t, jax.random.key(1))
    assert not jnp.allclose(a, b)


@pytest.mark.parametrize("seed", range(8))
def test_null_preserves_template_sign(seed: int):
    t = jnp.asarray(blob_template(BOX))
    s = scramble_phases(t, jax.random.key(seed))
    assert jnp.sign(jnp.sum(s)) == jnp.sign(jnp.sum(t))


def test_null_is_asymmetric():
    t = jnp.asarray(blob_template(BOX))
    assert_asymmetric_under_reversal(scramble_phases(t, jax.random.key(0)))


@pytest.mark.parametrize("seed", range(6))
def test_null_score_distribution(seed: int):
    target, template, kwargs = _job(seed=seed)
    mask = jnp.ones(template.shape, jnp.float32)
    rotations = _rotations(4, seed=seed, identity=True)
    null = scramble_phases(template, jax.random.key(seed))

    raw = match_single(target, template, mask, rotations, None, **kwargs)
    bg = match_single(target, null, mask, rotations, None, **kwargs)

    assert float(jnp.max(bg.score)) < 0.75 * float(jnp.max(raw.score))
    assert 0.6 < float(jnp.std(bg.score) / jnp.std(raw.score)) < 1.6


def _state(score) -> MaxState:
    score = jnp.asarray(score, jnp.float32)
    return MaxState(
        score=score,
        index=jnp.zeros(score.shape, jnp.int32),
        square=_Mean.empty(),
        null=_Mean.empty(),
    )


@pytest.mark.parametrize(
    ("scores", "null", "atol"),
    [
        pytest.param(
            [1.0, 2.0, 3.0, 4.0], [-3.0, -1.0, -2.0, -4.0], 0.0, id="negative"
        ),
        pytest.param([0.0] * 4, [-3.0, -1.0, 0.5, 2.0], 1e-6, id="mixed"),
    ],
)
def test_null_subtraction_and_statistics(scores, null, atol):
    out = _correct_background(_state(scores), jnp.asarray(null))

    null = np.asarray(null, np.float64)
    np.testing.assert_allclose(
        np.asarray(out.score), np.asarray(scores) - null, rtol=0, atol=atol
    )
    np.testing.assert_allclose(float(out.null.total), null.sum(), atol=atol)
    assert float(out.null.count) == null.size


def test_correction_uses_output_lags():
    target, template, _ = planted_target((TARGET,) * 3, BOX, seed=11)
    mask = _soft_mask()
    rotations = _rotations(4)
    null = scramble_phases(jnp.asarray(template), jax.random.key(0))

    geom = Geometry.build(target.shape, template.shape, pad_target=True)
    kwargs = dict(
        ms=SCORES["FLC"],
        reducer=max_over_rotations(geom),
        geom=geom,
        interp_order=ORDER,
        rotation_batch=ROTATION_BATCH,
    )
    assert np.prod(geom.fast_shape) > 1.05 * np.prod(geom.target_shape)

    width = tuple(zip(*target_padding(template.shape, True)))
    target = jnp.asarray(np.pad(target, width, mode="symmetric"))
    template = jnp.asarray(template)

    raw = match_single(target, template, mask, rotations, None, **kwargs)
    bg = match_single(target, null, mask, rotations, None, **kwargs)
    got = match_single(
        target, template, mask, rotations, None, background=null, **kwargs
    )

    after = _correct_background(raw, bg.score)
    assert np.allclose(np.asarray(got.score), np.asarray(after.score), atol=1e-5)

    null = np.asarray(bg.score)
    assert np.isclose(
        float(np.mean(null)),
        float(np.sum(null)) / int(np.prod(geom.target_shape)),
        rtol=1e-5,
    )


def test_correction_preserves_accumulated_statistics():
    target, template, kwargs = _job()
    mask = _soft_mask()
    rotations = _rotations(4)
    null = scramble_phases(template, jax.random.key(0))

    raw = match_single(target, template, mask, rotations, None, **kwargs)
    bg = match_single(target, null, mask, rotations, None, **kwargs)
    out = _correct_background(raw, bg.score)

    assert out.square == raw.square
    assert jnp.array_equal(out.index, raw.index)


@pytest.mark.parametrize("name", sorted(SCORES))
def test_fused_null_matches_separate_passes(name: str):
    target, template, kwargs = _job(name)
    mask = _soft_mask()
    target_mask = jnp.ones(target.shape, jnp.float32)
    rotations = _rotations(4)
    null = scramble_phases(template, jax.random.key(0))
    kwargs.update(target_mask=target_mask)
    low_pass = _low_pass()

    raw = match_single(target, template, mask, rotations, low_pass, **kwargs)
    bg = match_single(target, null, mask, rotations, low_pass, **kwargs)
    kwargs.update(rotation_batch=3)
    fused = match_single(
        target, template, mask, rotations, low_pass, background=null, **kwargs
    )
    reference = _correct_background(raw, bg.score)
    assert jnp.all(jnp.isfinite(fused.score))

    scale = float(jnp.max(jnp.abs(reference.score)))
    atol = 1e-5 * scale
    assert jnp.allclose(fused.score, reference.score, atol=atol)

    # Shared moments reorder the sums, so a near tie can report either rotation.
    mismatch = np.asarray(fused.index) != np.asarray(reference.index)
    close = np.abs(np.asarray(fused.score) - np.asarray(reference.score)) <= atol
    assert np.all(close[mismatch]), (
        f"{int(mismatch.sum())} of {mismatch.size} indices differ where the scores "
        "do not, so a shared moment is wrong"
    )


def _constrained_job(seed: int = 11, pad: bool = False):
    target, template, offset = planted_target((TARGET,) * 3, BOX, seed=seed)
    geom = Geometry.build(target.shape, template.shape, pad_target=pad)
    seeds = Poses(
        rotation=jnp.asarray(np.eye(3)[None], jnp.float32),
        translation=jnp.asarray([tuple(o + BOX // 2 for o in offset)], jnp.int32),
    )
    return jnp.asarray(target), jnp.asarray(template), geom, seeds


def test_constrained_rejections_remain_negative_infinity():
    target, template, geom, seeds = _constrained_job()
    mask = _soft_mask()
    rotations = _rotations(4, identity=True)
    null = scramble_phases(template, jax.random.key(0))

    kwargs = dict(
        ms=SCORES["FLC"],
        geom=geom,
        interp_order=ORDER,
        rotation_batch=ROTATION_BATCH,
    )
    got = match_single(
        target,
        template,
        mask,
        rotations,
        None,
        reducer=constrained(geom, seeds=seeds, radius=3.0),
        background=null,
        **kwargs,
    )
    free = match_single(
        target,
        template,
        mask,
        rotations,
        None,
        reducer=max_over_rotations(geom),
        background=null,
        **kwargs,
    )

    accepted = np.isfinite(np.asarray(got.score))
    assert 0 < accepted.mean() < 0.05, "the constraint has to bite"
    assert np.all(np.isneginf(np.asarray(got.score)[~accepted]))

    assert np.all(np.isfinite(np.asarray(free.score)[~accepted]))


def test_constrained_correction_applies_to_accepted_scores():
    target, template, geom, seeds = _constrained_job()
    rotations = _rotations(4, identity=True)
    null = scramble_phases(template, jax.random.key(0))

    kwargs = dict(
        ms=SCORES["FLC"],
        geom=geom,
        interp_order=ORDER,
        rotation_batch=ROTATION_BATCH,
        reducer=constrained(geom, seeds=seeds, radius=3.0),
    )
    raw = match_single(target, template, _soft_mask(), rotations, None, **kwargs)
    got = match_single(
        target, template, _soft_mask(), rotations, None, background=null, **kwargs
    )

    accepted = np.isfinite(np.asarray(raw.score))
    assert accepted.sum() > 20
    shift = np.asarray(got.score)[accepted] - np.asarray(raw.score)[accepted]
    assert np.abs(shift).max() > 0.0, "the accepted region has to have been corrected"


def test_constrained_correction_matches_unconstrained():
    target, template, geom, seeds = _constrained_job()
    null = scramble_phases(template, jax.random.key(0))
    kwargs = dict(ms=SCORES["FLC"], geom=geom, interp_order=ORDER, background=null)

    got = match_single(
        target,
        template,
        _soft_mask(),
        _rotations(4),
        None,
        reducer=constrained(geom, seeds=seeds, radius=3.0),
        **kwargs,
    )
    free = match_single(
        target,
        template,
        _soft_mask(),
        _rotations(4),
        None,
        reducer=max_over_rotations(geom),
        **kwargs,
    )

    accepted = np.isfinite(np.asarray(got.score))
    np.testing.assert_allclose(
        np.asarray(got.score)[accepted], np.asarray(free.score)[accepted], atol=1e-6
    )


@pytest.mark.parametrize(
    "factory",
    [
        lambda geom: max_over_translations(geom, n_rotations=4),
        lambda geom: max_filter_peaks(geom, k=4, min_distance=3),
    ],
    ids=["max_over_translations", "max_filter_peaks"],
)
def test_unsupported_reducer_rejects_correction(factory):
    target, template, geom, _ = _constrained_job()
    null = scramble_phases(template, jax.random.key(0))

    with pytest.raises(ValueError):
        match_single(
            target,
            template,
            _soft_mask(),
            _rotations(4),
            None,
            ms=SCORES["FLC"],
            reducer=factory(geom),
            geom=geom,
            interp_order=ORDER,
            rotation_batch=ROTATION_BATCH,
            background=null,
        )


def test_constrained_correction_with_padding():
    target, template, geom, seeds = _constrained_job(pad=True)
    assert geom.fast_shape != geom.target_shape, "this case needs real padding"

    mask = _soft_mask()
    rotations = _rotations(4)
    null = scramble_phases(template, jax.random.key(0))
    reducer = constrained(geom, seeds=seeds, radius=4.0)

    out = match_single(
        target,
        template,
        mask,
        rotations,
        None,
        ms=SCORES["FLC"],
        reducer=reducer,
        geom=geom,
        interp_order=ORDER,
        rotation_batch=ROTATION_BATCH,
        background=null,
    )
    assert out.score.shape == geom.target_shape

    score = np.asarray(out.score)
    assert not np.any(np.isnan(score))
    assert np.any(np.isfinite(score)), "the accepted region has to survive"
