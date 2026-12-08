"""
Tests for spectral moments at a given pose and over every translation.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import re
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _contract import rotation as make_rotation
from _spectral import LIKE_CC, range_limit, to_real
from jax import lax

from tme._testing.fixtures import (
    blob_template,
    named_score,
    planted_target,
    random_rotations,
)
from tme.core.background import scramble_phases
from tme.core.evaluate import frame, spatial, spectral
from tme.core.geometry import Geometry
from tme.core.refine import refine_batch, refine_pose
from tme.core.rotation import exp_so
from tme.core.scores import SpectralScore
from tme.core.transform import (
    apply_filter,
    gridding_correction,
    half_grid,
    in_range,
    rotate_spectrum,
)
from tme.core.types import MaskPolicy, Poses, Specimen
from tme.runtime.reader import read_boxes
from tme.runtime.refine import patch_origins

TF32 = lax.DotAlgorithmPreset.TF32_TF32_F32_X3
R, P, T = 7, 5, 3
EVERY = SpectralScore(response=lambda m: m)

# JAX 0.9.2 accumulates larger float32 differences between the two scoring paths.
MOMENT_TOLERANCE = 8e-6 if jax.__version__ == "0.9.2" else 2e-6


def _fixture(shape, seed):
    full = blob_template(max(shape), seed=seed, ndim=len(shape))
    start = [(max(shape) - n) // 2 for n in shape]
    template = full[tuple(slice(s, s + n) for s, n in zip(start, shape))]
    grid = np.indices(shape, dtype=np.float64)
    semi = [(n - 1) / 2 - 4 for n in shape]
    inside = sum(((g - n // 2) / a) ** 2 for g, n, a in zip(grid, shape, semi))
    template = (template * (inside <= 1)).astype(np.float32)
    box = np.random.default_rng(seed).normal(size=shape).astype(np.float32)
    return template, box


def _prepared(template):
    return spectral.prepare_template(Specimen(data=jnp.asarray(template)), EVERY)


def _rotated(template, rotation):
    return rotate_spectrum(
        template.spectrum, rotation, template.shape, template.pad, template.center
    )


def _particle(box, ms, template, window=None, template_filter=None, target_filter=None):
    box = jnp.asarray(box)
    template = replace(template, mask=window, filter=template_filter)
    return spectral.prepare_patch(
        box, ms, (0,) * box.ndim, target_filter=target_filter, template=template
    )


def _at(ms, template, rotation, target, translation=None):
    if translation is None:
        translation = jnp.zeros(len(target.shape))
    translation = jnp.asarray(translation, jnp.float32)
    return spectral.score_at(target, template, rotation, translation, ms, 1)


def _low_pass(shape, cutoff):
    axes = [np.fft.fftfreq(n) for n in shape[:-1]] + [np.fft.rfftfreq(shape[-1])]
    grid = np.meshgrid(*axes, indexing="ij")
    return jnp.asarray(np.sqrt(sum(g**2 for g in grid)) < cutoff, jnp.float32)


def _sum_squares(x):
    return float(np.sum(np.asarray(x, dtype=np.float64) ** 2))


@pytest.mark.parametrize("shape", [(24, 24, 24), (23, 23, 23), (24, 20, 18), (20, 20)])
def test_unit_filter_cross_matches_real_space(
    shape,
):
    template, box = _fixture(shape, 0)
    rotation = jnp.asarray(random_rotations(1, len(shape), 4)[0], jnp.float32)
    prepared = _prepared(template)
    target = _particle(box, LIKE_CC, prepared)
    got = _at(LIKE_CC, prepared, rotation, target)
    rotated = to_real(_rotated(prepared, rotation), shape)
    assert float(got) == pytest.approx(float(np.sum(rotated * box)), rel=2e-5)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (named_score("Likelihood").response, True),
        (named_score("GCC").response, True),
        (lambda m: m.cross, False),
        (lambda m: m, True),
        (lambda m: (m.target_power * 2, m.cross)[1], False),
        (
            lambda m: lax.cond(m.cross > 0, lambda: m.cross, lambda: m.target_power),
            True,
        ),
    ],
)
def test_target_power_dependency_detected(response, expected):
    assert spectral._uses_target_power(SpectralScore(response=response)) is expected


@pytest.mark.parametrize("shape", [(16, 14, 12), (16, 15, 13)])
def test_template_power_matches_real_space_non_cubic(
    shape,
):
    grid = np.indices(shape, dtype=np.float64)
    inside = sum((g - n // 2) ** 2 for g, n in zip(grid, shape)) <= 3.5**2
    noise = np.random.default_rng(0).normal(size=shape)
    template = jnp.asarray(noise * inside, jnp.float32)
    spec = SpectralScore(response=lambda m: m.template_power)
    prepared = _prepared(template)
    target = _particle(jnp.zeros(shape), spec, prepared)
    for rotation in random_rotations(3, 3, 7):
        rotation = jnp.asarray(rotation, jnp.float32)
        got = _at(spec, prepared, rotation, target)
        rotated = to_real(_rotated(prepared, rotation), shape)
        assert float(got) == pytest.approx(_sum_squares(rotated), rel=1e-5)


@pytest.mark.parametrize("shape", [(24, 24, 24), (24, 20, 18), (20, 20)])
def test_translation_phase_moves_particle_forward(shape):
    template, _ = _fixture(shape, 1)
    axes = tuple(range(len(shape)))
    t = np.array([3, -2, 5][: len(shape)])
    noise = 0.05 * np.random.default_rng(2).normal(size=shape)
    box = (np.roll(template, t, axis=axes) + noise).astype(np.float32)
    prepared = _prepared(template)
    target = _particle(box, LIKE_CC, prepared)
    eye = jnp.eye(len(shape))

    def at(s):
        return float(_at(LIKE_CC, prepared, eye, target, s))

    identity = to_real(_rotated(prepared, eye), shape)
    assert at(t) > 1.5 * max(at(-t), at(np.zeros_like(t)))
    want = float(np.sum(identity * np.roll(box, -t, axis=axes)))
    assert at(t) == pytest.approx(want, rel=1e-4)


def test_translation_moves_template_not_particle():
    shape = (16, 16, 16)
    template, box = _fixture(shape, 5)
    prepared = _prepared(template)
    radius = np.linalg.norm(
        np.moveaxis(np.indices(shape), 0, -1) - np.floor_divide(shape, 2), axis=-1
    )
    window = np.exp(-0.5 * (radius / 5) ** 2).astype(np.float32)
    target = _particle(box, EVERY, prepared, window=jnp.asarray(window))
    eye = jnp.eye(3)
    t = np.array([2, -1, 1])

    still = _at(EVERY, prepared, eye, target, np.zeros(3))
    moved = _at(EVERY, prepared, eye, target, t)

    rendered = to_real(_rotated(prepared, eye), shape)
    want = float(np.sum(np.roll(rendered, t, axis=(0, 1, 2)) * window * box))
    assert float(moved.target_power) == float(still.target_power)
    assert float(moved.cross) == pytest.approx(want, rel=1e-4)


def test_batched_translation_scores_match_individual():
    template, box = _fixture((24, 24, 24), 4)
    prepared = _prepared(template)
    rotation = jnp.asarray(random_rotations(1, 3, 6)[0], jnp.float32)
    target = _particle(box, EVERY, prepared)
    translations = jnp.asarray(
        np.random.default_rng(7).uniform(-4, 4, size=(4, 3)), jnp.float32
    )
    batched = jax.vmap(lambda t: _at(EVERY, prepared, rotation, target, t))(
        translations
    )
    for row, translation in enumerate(translations):
        single = _at(EVERY, prepared, rotation, target, translation)
        for got, want in zip(batched, single):
            assert float(got[row]) == pytest.approx(float(want), rel=1e-5)


def test_particle_and_translation_axes_independent():
    shape = (24, 24, 24)
    template, box = _fixture(shape, 8)
    prepared = _prepared(template)
    rotation = jnp.asarray(random_rotations(1, 3, 9)[0], jnp.float32)
    filters = jnp.stack([_low_pass(shape, c) for c in (0.15, 0.25, 0.35)])
    translations = jnp.asarray(
        np.random.default_rng(10).uniform(-4, 4, size=(5, 3)), jnp.float32
    )
    stacked = _particle(box, EVERY, prepared, template_filter=filters)

    def per_particle(cross, power):
        particle = replace(stacked, cross=cross, power=power)
        return jax.vmap(lambda t: _at(EVERY, prepared, rotation, particle, t))(
            translations
        )

    batched = jax.vmap(per_particle)(stacked.cross, stacked.power)
    for p, g in enumerate(filters):
        single = _particle(box, EVERY, prepared, template_filter=g)
        for row, translation in enumerate(translations):
            want = _at(EVERY, prepared, rotation, single, translation)
            bound = float(jnp.sqrt(want.template_power * want.target_power))
            for got, w in zip(batched, want):
                assert float(got[p, row]) == pytest.approx(float(w), abs=1e-6 * bound)


def test_filler_entries_leave_moments_unchanged():
    template, box = _fixture((24, 24, 24), 3)
    prepared = _prepared(template)
    rotation = jnp.asarray(random_rotations(1, 3, 5)[0], jnp.float32)
    target = _particle(box, named_score("Likelihood"), prepared)
    index = np.asarray(target.index)
    filler = np.asarray(target.power) == 0
    assert filler.any()
    assert np.all(np.asarray(target.cross)[filler] == 0)
    assert np.all(np.asarray(target.power)[filler] == 0)
    moved = np.array(index)
    moved[filler] = index[~filler][-1]
    other = replace(target, index=jnp.asarray(moved))
    got = _at(EVERY, prepared, rotation, target)
    want = _at(EVERY, prepared, rotation, other)
    for a, b in zip(got, want):
        assert float(a) == pytest.approx(float(b), rel=1e-6)


def test_target_power_sums_box_frequencies():
    shape = (24, 24, 24)
    template, box = _fixture(shape, 5)
    prepared = _prepared(template)
    low_pass = _low_pass(shape, 0.2)
    plain = _particle(box, named_score("Likelihood"), prepared)
    filtered = _particle(
        box, named_score("Likelihood"), prepared, target_filter=low_pass
    )
    assert float(plain.energy) == pytest.approx(_sum_squares(box), rel=1e-5)
    want = _sum_squares(apply_filter(jnp.asarray(box), low_pass))
    assert float(filtered.energy) == pytest.approx(want, rel=1e-5)


def test_patch_filter_precedes_window():
    shape = (24, 24, 24)
    template, _ = _fixture(shape, 6)
    prepared = _prepared(template)
    pad, patch_shape = spectral.patch_shape(shape, 0)
    patch = jnp.asarray(np.random.default_rng(6).normal(size=patch_shape), jnp.float32)
    radius = np.linalg.norm(
        np.moveaxis(np.indices(shape), 0, -1) - np.floor_divide(shape, 2), axis=-1
    )
    window = jnp.asarray(np.exp(-0.5 * (radius / 5) ** 2), jnp.float32)
    target = _particle(
        patch,
        named_score("Likelihood"),
        prepared,
        window=window,
        target_filter=_low_pass(patch_shape, 0.15),
    )
    cut = tuple(slice(p, p + n) for p, n in zip(pad, shape))
    first = _sum_squares(
        window * apply_filter(patch, _low_pass(patch_shape, 0.15))[cut]
    )
    last = _sum_squares(apply_filter(window * patch[cut], _low_pass(shape, 0.15)))
    assert abs(first - last) > 1e-3 * first
    assert float(target.energy) == pytest.approx(first, rel=1e-5)


def test_missing_required_energy_rejected():
    template, box = _fixture((16, 16, 16), 0)
    prepared = _prepared(template)
    target = _particle(box, named_score("Likelihood"), prepared)
    with pytest.raises(ValueError):
        _at(
            named_score("Likelihood"),
            prepared,
            jnp.eye(3),
            replace(target, energy=None),
        )


def _lower(fn, *args):
    return jax.jit(fn).trace(*args).lower(lowering_platforms=("cuda",)).as_text()


def _contraction_inputs():
    template, box = _fixture((16, 16, 16), 0)
    prepared = _prepared(template)
    target = _particle(box, EVERY, prepared)
    rotations = jnp.asarray(random_rotations(R, 3, 0), jnp.float32)
    axes = replace(
        target,
        index=None,
        antipode=None,
        cross=0,
        power=None,
        energy=None,
    )
    return prepared, target, rotations, axes, len(target.index)


def _score(template, rotation, target, translations):
    return spectral.score_at(target, template, rotation, translations, EVERY, 1, TF32)


def _paired(target, rotations, axes):
    translations = jnp.asarray(
        np.random.default_rng(1).uniform(-2, 2, size=(R, T, 3)), jnp.float32
    )
    targets = replace(target, cross=jnp.tile(target.cross, (R, 1)))
    fn = jax.vmap(_score, in_axes=(None, 0, axes, 0))
    return fn, (rotations, targets, translations)


def test_shared_rotations_use_unbatched_gemms():
    template, target, rotations, axes, F = _contraction_inputs()
    translations = np.random.default_rng(1).uniform(-2, 2, size=(P * T, 3))
    translations = jnp.asarray(translations, jnp.float32).reshape(P, T, 3)

    inner = jax.vmap(_score, in_axes=(None, 0, None, None))
    outer = jax.vmap(inner, in_axes=(None, None, None, 0))
    text = _lower(outer, template, rotations, target, translations)

    dots = re.findall(r"stablehlo\.dot_general.*", text)
    cross_dot = [d for d in dots if "tf32" in d and "num_primitive_operations = 3" in d]
    power_dot = [
        d
        for d in dots
        if f"tensor<{R}x{F}xf32>" in d
        and "precision = [HIGHEST, HIGHEST]" in d
        and "batching_dims" not in d
    ]
    assert len(cross_dot) == 1 and "batching_dims" not in cross_dot[0]
    assert len(power_dot) == 1
    gathers = re.findall(r"stablehlo\.gather.*-> (tensor<[^ ]*complex[^ ]*>)", text)
    assert gathers
    assert set(gathers) == {
        f"tensor<{R}x{F}xcomplex<f32>>",
        f"tensor<{R}x{len(target.antipode)}xcomplex<f32>>",
    }


def test_paired_rotations_use_batched_gemms():
    template, target, rotations, axes, _ = _contraction_inputs()
    fn, args = _paired(target, rotations, axes)
    text = _lower(fn, template, *args)
    dots = re.findall(r"stablehlo\.dot_general.*", text)
    cross_dot = [d for d in dots if "tf32" in d and "num_primitive_operations = 3" in d]
    assert len(cross_dot) == 1 and "batching_dims" in cross_dot[0]


def test_coordinate_product_uses_highest_precision():
    template, target, rotations, axes, F = _contraction_inputs()
    fn, args = _paired(target, rotations, axes)
    text = _lower(fn, template, *args)
    dots = re.findall(r"stablehlo\.dot_general.*", text)
    coordinate = [d for d in dots if f"tensor<3x{F}xf32>" in d]
    assert coordinate
    assert all("precision = [HIGHEST, HIGHEST]" in d for d in coordinate)


SHAPE, BOX = (40, 36, 32), 16
TRANSLATIONS = ((21, 17, 15), (14, 20, 11), (27, 12, 19))


def frame_offset(geom):
    return tuple(a - c for a, c in zip(geom.anchor, geom.crop_start))


def _spatial_cc_map(target, template, geom):
    ms = named_score("CC")
    spec = spatial.prepare_template(Specimen(data=jnp.asarray(template)), ms)
    ctx = spatial.prepare_map(jnp.asarray(target), ms, geom, template=spec)
    return np.asarray(spatial.score_map(ctx, spec, jnp.eye(3), ms, geom, 1))


def _spectral_map(
    target,
    template,
    ms,
    geom,
    rotation=None,
    mask=None,
    template_filter=None,
    target_filter=None,
):
    prepared = spectral.prepare_template(
        Specimen(data=jnp.asarray(template), mask=mask, filter=template_filter), ms
    )
    ctx = spectral.prepare_map(
        jnp.asarray(target),
        ms,
        geom,
        target_filter=target_filter,
        template=prepared,
    )
    rotation = jnp.eye(3) if rotation is None else rotation
    return np.asarray(spectral.score_map(ctx, prepared, rotation, ms, geom, 1))


def _soft_window(radius, box=BOX):
    center = np.full(3, box // 2, dtype=np.float64)
    center[0] += 1.5
    distance = np.linalg.norm(
        np.indices((box,) * 3) - center.reshape(3, 1, 1, 1), axis=0
    )
    return jnp.asarray(np.clip(radius - distance, 0, 1), jnp.float32)


def _noisy_target():
    rng = np.random.default_rng(0)
    template = blob_template(BOX, seed=3)
    target = rng.normal(size=SHAPE)
    corner = (13, 9, 7)
    target[tuple(slice(c, c + BOX) for c in corner)] += 3 * template / template.std()
    return template, target.astype(np.float32)


def test_spectral_cc_matches_spatial_at_identity():
    target, template, offset = planted_target(SHAPE, BOX, seed=1, noise=0.01)
    limited = range_limit(template, template.shape) * np.asarray(
        gridding_correction(template.shape, 2)
    )
    geom = Geometry.build(target.shape, template.shape)
    want = _spatial_cc_map(target, range_limit(template, template.shape), geom)
    got = _spectral_map(target, limited, LIKE_CC, geom)
    assert np.abs(got - want).max() < 1e-5 * np.abs(want).max()
    assert np.unravel_index(got.argmax(), got.shape) == tuple(
        o + a for o, a in zip(offset, frame_offset(geom))
    )


@pytest.mark.parametrize("window", [None, 6.5, 5.0])
@pytest.mark.parametrize("name", ["Likelihood", "GCC"])
def test_unit_filter_score_map_matches_score_at(name, window):
    template, target = _noisy_target()
    mask = None if window is None else _soft_window(window)
    geom = Geometry.build(SHAPE, template.shape)
    ms = named_score(name)
    rotation = jnp.asarray(random_rotations(1, 3, 2)[0], jnp.float32)
    score = _spectral_map(target, template, ms, geom, rotation, mask)

    windowed = template if mask is None else template * np.asarray(mask)
    prepared = _prepared(windowed)
    for translation in TRANSLATIONS:
        corner = [t - a for t, a in zip(translation, geom.anchor)]
        box = target[tuple(slice(c, c + BOX) for c in corner)]
        particle = _particle(box, ms, prepared, window=mask)
        got = float(_at(ms, prepared, rotation, particle))
        assert abs(got - score[translation]) < MOMENT_TOLERANCE * np.abs(score).max()


def test_gcc_is_bounded_by_one_in_match():
    target, template, _ = planted_target(SHAPE, BOX, seed=4, noise=1.0)
    geom = Geometry.build(SHAPE, template.shape)
    score = _spectral_map(
        target, template, named_score("GCC"), geom, mask=_soft_window(4.5)
    )
    assert np.abs(score).max() <= 1 + 1e-5


@pytest.mark.parametrize("name", ["Likelihood", "GCC"])
def test_background_map_matches_null_template(name):
    template, target = _noisy_target()
    null = np.asarray(scramble_phases(jnp.asarray(template), jax.random.key(0)))
    geom = Geometry.build(SHAPE, template.shape)
    ms = named_score(name)
    rotation = jnp.asarray(random_rotations(1, 3, 2)[0], jnp.float32)
    mask, low_pass = _soft_window(6.5), _soft_low_pass(template.shape)

    prepared = spectral.prepare_template(
        Specimen(data=jnp.asarray(template), mask=mask, filter=low_pass), ms
    )
    ctx = spectral.prepare_map(
        jnp.asarray(target),
        ms,
        geom,
        template=prepared,
    )
    background = spectral.prepare_template(
        Specimen(data=jnp.asarray(null), mask=mask, filter=low_pass), ms
    )
    _, got = spectral.score_map(
        ctx, prepared, rotation, ms, geom, 1, background=background
    )
    want = _spectral_map(target, null, ms, geom, rotation, mask, low_pass)
    assert np.abs(np.asarray(got) - want).max() < 1e-5 * np.abs(want).max()


def _soft_low_pass(shape, cutoff=0.2, edge=0.1):
    axes = [np.fft.fftfreq(n) for n in shape[:-1]] + [np.fft.rfftfreq(shape[-1])]
    radius = np.sqrt(sum(g**2 for g in np.meshgrid(*axes, indexing="ij")))
    ramp = np.clip((radius - cutoff) / edge, 0, 1)
    return jnp.asarray(0.5 + 0.5 * np.cos(ramp * np.pi), jnp.float32)


def _single(moment):
    return SpectralScore(
        response=lambda m: jnp.broadcast_to(getattr(m, moment), m.cross.shape),
    )


@pytest.mark.parametrize(
    ("moment", "bound"), [("cross", 4.5e-4), ("template_power", MOMENT_TOLERANCE)]
)
def test_filtered_score_map_matches_score_at(moment, bound):
    template, target = _noisy_target()
    geom = Geometry.build(SHAPE, template.shape)
    ms = _single(moment)
    rotation = jnp.asarray(random_rotations(1, 3, 2)[0], jnp.float32)
    low_pass = _soft_low_pass(template.shape)
    score = _spectral_map(
        target,
        template,
        ms,
        geom,
        rotation,
        template_filter=low_pass,
        target_filter=_soft_low_pass(geom.fast_shape),
    ).astype(np.float64)
    scale = np.ptp(score) or abs(float(score.flat[0]))

    prepared = _prepared(template)
    record = 0.0
    for translation in TRANSLATIONS:
        corner = [t - a for t, a in zip(translation, geom.anchor)]
        box = target[tuple(slice(c, c + BOX) for c in corner)]
        particle = _particle(
            box,
            ms,
            prepared,
            template_filter=low_pass,
            target_filter=low_pass,
        )
        got = _at(ms, prepared, rotation, particle)
        want = score[translation]
        record = max(record, abs(float(got) - want) / scale)
    assert bound < 0.01
    assert record <= bound


def test_target_power_matches_filtered_windowed_energy():
    template, target = _noisy_target()
    geom = Geometry.build(SHAPE, template.shape)
    window = _soft_window(6.5)
    low_pass = _soft_low_pass(geom.fast_shape, cutoff=0.25)
    energy = _spectral_map(
        target,
        template,
        _single("target_power"),
        geom,
        mask=window,
        target_filter=low_pass,
    )

    padded = np.zeros(geom.fast_shape)
    padded[tuple(slice(0, n) for n in SHAPE)] = target
    spectrum = np.fft.rfftn(padded) * np.asarray(low_pass)
    filtered = np.fft.irfftn(spectrum, s=geom.fast_shape, axes=(0, 1, 2))
    padded[tuple(slice(0, n) for n in SHAPE)] = filtered[
        tuple(slice(0, n) for n in SHAPE)
    ]
    weight = np.asarray(window, np.float64) ** 2

    rng = np.random.default_rng(6)
    lags = [(0, 0, 0), tuple(n - 1 for n in SHAPE), (3, 30, 1)]
    lags += [tuple(int(rng.integers(0, n)) for n in SHAPE) for _ in range(6)]
    for lag in lags:
        corner = [t + s - a for t, s, a in zip(lag, geom.crop_start, geom.anchor)]
        index = np.ix_(
            *[np.arange(c, c + BOX) % n for c, n in zip(corner, geom.fast_shape)]
        )
        want = np.sum(weight * padded[index] ** 2)
        assert abs(energy[lag] - want) < 1e-5 * energy.max()


def test_gcc_zero_region_stays_finite():
    target = 50 * np.random.default_rng(0).normal(size=(48, 48, 48))
    target[:, :, 24:] = 0
    template = blob_template(BOX, seed=3)
    geom = Geometry.build(target.shape, template.shape)
    score = _spectral_map(target.astype(np.float32), template, named_score("GCC"), geom)
    assert np.all(np.isfinite(score))


def test_box_policy_ignores_mask():
    template, target = _noisy_target()
    geom = Geometry.build(SHAPE, template.shape)
    ms = named_score("GCC")._replace(mask_policy=MaskPolicy.BOX)
    masked = _spectral_map(target, template, ms, geom, mask=_soft_window(4.5))
    plain = _spectral_map(target, template, ms, geom)
    np.testing.assert_allclose(masked, plain, rtol=1e-6, atol=1e-6)


def test_rotated_policy_rejected():
    template = jnp.asarray(blob_template(BOX, seed=3))
    ms = named_score("GCC")._replace(mask_policy=MaskPolicy.ROTATED)
    with pytest.raises(ValueError):
        spectral.prepare_template(Specimen(data=template, mask=_soft_window(4.5)), ms)


def test_patch_shape_includes_margin():
    assert spectral.patch_shape((12, 10, 8), 3) == ((8, 8, 8), (28, 26, 24))


GIVEN_POSE_SHAPE, GIVEN_POSE_BOX = (40, 36, 32), 12


def _radial_frequency(box):
    axes = [np.fft.fftfreq(box)] * 2 + [np.fft.rfftfreq(box)]
    return np.sqrt(sum(g**2 for g in np.meshgrid(*axes, indexing="ij")))


def _template_filter(box, cutoff=0.2):
    high = np.abs(np.fft.fftfreq(box))[:, None, None] > 0.2
    radius = _radial_frequency(box)
    return jnp.asarray(np.exp(-((radius / cutoff) ** 2)) + 0.1 * high, jnp.float32)


def _given_pose_fixture():
    target, template, offset = planted_target(GIVEN_POSE_SHAPE, GIVEN_POSE_BOX, seed=2)
    geom = Geometry.build(target.shape, template.shape)
    ms = named_score("GCC")
    spec = Specimen(
        data=jnp.asarray(template),
        mask=_soft_window(4.5, GIVEN_POSE_BOX),
        filter=_template_filter(GIVEN_POSE_BOX),
    )
    corners = (offset, (3, 17, 9), (22, 5, 14))
    positions = np.add(corners, frame.anchor_offset(geom)).astype(np.float64)
    origins, inside, shape = patch_origins(positions, geom, target.shape, 2, ms)
    assert inside.all()
    boxes, _ = read_boxes(target, origins, shape)
    local = (positions - origins).astype(np.float32)
    return target, geom, ms, spec, positions, boxes, local


def _score_at(box, spec, rotation, translation, ms, geom, target_filter=None):
    template = spectral.prepare_template(spec, ms)
    particle = spectral.prepare_patch(
        jnp.asarray(box),
        ms,
        frame.anchor_offset(geom),
        target_filter=target_filter,
        template=template,
    )
    return spectral.score_at(particle, template, rotation, translation, ms, 1)


def test_integer_score_at_matches_score_map():
    target, geom, ms, spec, positions, boxes, local = _given_pose_fixture()
    rotation = make_rotation(3, True)
    prepared = spectral.prepare_template(spec, ms)
    ctx = spectral.prepare_map(jnp.asarray(target), ms, geom, template=prepared)
    score = np.asarray(spectral.score_map(ctx, prepared, rotation, ms, geom, 1))
    for position, box, translation in zip(positions, boxes, local):
        got = _score_at(box, spec, rotation, jnp.asarray(translation), ms, geom)
        want = score[tuple(int(p) for p in position)]
        assert abs(float(got) - float(want)) < 1e-5 * np.abs(score).max()


def _gaussian_pass(shape, cutoff):
    axes = [np.fft.fftfreq(n) for n in shape[:-1]] + [np.fft.rfftfreq(shape[-1])]
    grid = np.meshgrid(*axes, indexing="ij")
    return jnp.asarray(np.exp(-sum(g**2 for g in grid) / cutoff**2), jnp.float32)


def test_filtered_score_at_matches_score_map():
    target, geom, ms, spec, positions, boxes, local = _given_pose_fixture()
    rotation = make_rotation(3, True)
    prepared = spectral.prepare_template(spec, ms)
    ctx = spectral.prepare_map(
        jnp.asarray(target),
        ms,
        geom,
        target_filter=_gaussian_pass(geom.fast_shape, 0.25),
        template=prepared,
    )
    score = np.asarray(spectral.score_map(ctx, prepared, rotation, ms, geom, 1))
    # Sampling the Gaussian on the volume and patch grids gives slightly different filters.
    patch_filter = _gaussian_pass(boxes.shape[1:], 0.25)
    for position, box, translation in zip(positions, boxes, local):
        got = _score_at(
            box, spec, rotation, jnp.asarray(translation), ms, geom, patch_filter
        )
        want = score[tuple(int(p) for p in position)]
        assert abs(float(got) - float(want)) < 2.5e-4 * np.abs(score).max()


def test_score_at_uses_template_box_corner():
    target, geom, _, spec, positions, _, _ = _given_pose_fixture()
    spec = replace(spec, mask=None)
    rotation = make_rotation(3, True)
    prepared = spectral.prepare_template(spec, LIKE_CC)
    ctx = spectral.prepare_map(jnp.asarray(target), LIKE_CC, geom, template=prepared)
    score = np.asarray(spectral.score_map(ctx, prepared, rotation, LIKE_CC, geom, 1))

    position = positions[0].astype(int)
    origin = position - np.asarray(frame.anchor_offset(geom)) - (1, -1, 1)
    box, _ = read_boxes(target, origin[None], (GIVEN_POSE_BOX,) * 3)
    translation = jnp.asarray(position - origin, jnp.float32)
    got = _score_at(box[0], spec, rotation, translation, LIKE_CC, geom)
    assert abs(float(got) - score[tuple(position)]) < 2e-4 * np.abs(score).max()


def test_target_filter_applies_to_particle_box():
    _, geom, ms, spec, _, _, local = _given_pose_fixture()
    spec = replace(spec, mask=None)
    shape = (GIVEN_POSE_BOX,) * 3
    box = jnp.asarray(np.random.default_rng(4).normal(size=shape), jnp.float32)
    low_pass = _template_filter(GIVEN_POSE_BOX, cutoff=0.3)
    rotation, translation = make_rotation(3, True), jnp.asarray(local[0])

    filtered = apply_filter(box, low_pass)
    want = _score_at(filtered, spec, rotation, translation, ms, geom)
    got = _score_at(box, spec, rotation, translation, ms, geom, target_filter=low_pass)
    assert float(got) == pytest.approx(float(want), rel=1e-5)


def test_mismatched_patch_shape_rejected():
    _, geom, ms, spec, _, _, _ = _given_pose_fixture()
    template = spectral.prepare_template(spec, ms)
    with pytest.raises(ValueError):
        spectral.prepare_patch(
            jnp.zeros((GIVEN_POSE_BOX + 1,) * 3),
            ms,
            frame.anchor_offset(geom),
            template=template,
        )


def test_score_at_pose_differentiable():
    _, geom, ms, spec, _, boxes, local = _given_pose_fixture()
    start = jnp.asarray(local[0]) + jnp.asarray([0.3, -0.2, 0.25])

    def score(d):
        return _score_at(boxes[0], spec, exp_so(d[:3], 3), start + d[3:], ms, geom)

    grad = jax.grad(score)(jnp.zeros(6))
    assert jnp.all(jnp.isfinite(grad))
    assert jnp.all(jnp.abs(grad[3:]) > 1e-4)


def test_refine_batch_per_particle_filter():
    _, geom, ms, spec, _, boxes, local = _given_pose_fixture()
    filters = jnp.stack(
        [_template_filter(GIVEN_POSE_BOX), _template_filter(GIVEN_POSE_BOX, 0.35)]
    )
    patches = jnp.asarray(np.stack([boxes[0], boxes[0]]))
    low_pass = _gaussian_pass(patches.shape[1:], 0.3)
    start = Poses(
        rotation=jnp.tile(make_rotation(3, True), (2, 1, 1)),
        translation=jnp.tile(jnp.asarray(local[0]) + 0.3, (2, 1)),
    )
    offset = frame.anchor_offset(geom)
    kw = dict(steps=20, target_filter=low_pass)

    out, scores, _ = refine_batch(
        patches, replace(spec, filter=filters), start, ms, offset, 1, 2, **kw
    )
    for k in range(2):
        one, score, _ = refine_pose(
            patches[k],
            replace(spec, filter=filters[k]),
            Poses(start.rotation[k], start.translation[k]),
            ms,
            offset,
            1,
            2,
            **kw,
        )
        assert float(scores[k]) == pytest.approx(float(score), abs=1e-6)
        assert jnp.allclose(out.translation[k], one.translation, atol=1e-5)
    assert abs(float(scores[0]) - float(scores[1])) > 1e-3


def _forward_transform_operands(jaxpr):
    found = []
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        forward_fft = name == "fft" and eqn.params["fft_type"] == lax.FftType.RFFT
        forward_ffi = (
            name == "ffi_call" and eqn.params["target_name"] == "pytme_host_rfft"
        )
        if forward_fft or forward_ffi:
            found.append(eqn.invars[0].aval.shape)
        for value in eqn.params.values():
            for sub in value if isinstance(value, list | tuple) else (value,):
                inner = getattr(sub, "jaxpr", sub)
                if hasattr(inner, "eqns"):
                    found += _forward_transform_operands(inner)
    return found


def test_vmap_builds_reference_once():
    _, geom, ms, spec, _, boxes, local = _given_pose_fixture()
    n, box = 4, GIVEN_POSE_BOX
    filters = jnp.stack([_template_filter(box, 0.15 + 0.05 * k) for k in range(n)])
    patches = jnp.asarray(np.stack([boxes[0]] * n))
    start = Poses(
        rotation=jnp.tile(make_rotation(3, True), (n, 1, 1)),
        translation=jnp.tile(jnp.asarray(local[0]), (n, 1)),
    )
    offset = frame.anchor_offset(geom)

    jaxpr = jax.make_jaxpr(
        lambda x, q: refine_batch(
            x, replace(spec, filter=filters), q, ms, offset, 1, 2, steps=1
        )
    )(patches, start)

    operands = _forward_transform_operands(jaxpr.jaxpr)
    assert [s for s in operands if s[-3:] == (2 * box,) * 3] == [(2 * box,) * 3]
    assert (n, box, box, box) in operands


def _per_pose_bytes(ms, box, per_particle):
    shape = (box,) * 3
    rfft = (box, box, box // 2 + 1)
    spec = Specimen(data=jnp.asarray(blob_template(box, seed=1)))

    def footprint(n):
        filt = jnp.ones((n, *rfft), jnp.float32) if per_particle else None
        poses = Poses(jnp.tile(jnp.eye(3), (n, 1, 1)), jnp.full((n, 3), box / 2))
        kernel = jax.jit(
            lambda p, s, q: refine_batch(p, s, q, ms, (box // 2,) * 3, 1, 2, steps=5)
        )
        compiled = kernel.lower(
            jnp.zeros((n, *shape)), replace(spec, filter=filt), poses
        ).compile()
        m = compiled.memory_analysis()
        return m.temp_size_in_bytes + m.argument_size_in_bytes + m.output_size_in_bytes

    return (footprint(12) - footprint(4)) / 8


@pytest.mark.parametrize("box", [16, pytest.param(24, marks=pytest.mark.slow)])
@pytest.mark.parametrize("per_particle", [False, True])
def test_pose_bytes_covers_xla_accounting(box, per_particle):
    rfft = (box, box, box // 2 + 1) if per_particle else None
    predicted = spectral.pose_bytes((box,) * 3, (box,) * 3, 1, rfft)
    measured = {
        name: _per_pose_bytes(named_score(name), box, per_particle)
        for name in ("Likelihood", "GCC")
    }
    assert all(m <= predicted for m in measured.values())
    assert predicted <= 2 * min(measured.values())


def test_frequency_list_zero_weight_filler():
    template, box = _fixture((16, 16, 16), 0)
    target = _particle(box, EVERY, _prepared(template))
    index = np.asarray(target.index)
    weight = np.asarray(target.power)
    n = int(in_range(half_grid((16,) * 3), (16,) * 3).sum())
    assert n <= len(index) < n + 128 and len(index) % 128 == 0
    assert np.all(index[n:] == 0) and np.all(weight[n:] == 0) and np.all(weight[:n] > 0)


@pytest.mark.parametrize("shape", [(16, 16, 16), (15, 12, 14)])
def test_frequency_list_paired_first(shape):
    template, box = _fixture(shape, 0)
    target = _particle(box, EVERY, _prepared(template))
    index, partner = np.asarray(target.index), np.asarray(target.antipode)
    grid = half_grid(shape)
    kept = grid[np.asarray(in_range(grid, shape))]
    paired = spectral.antipode(kept, shape) >= 0
    m = len(partner)
    assert 0 < m == paired.sum() < len(kept)
    assert np.array_equal(index[:m], kept[paired])
    assert np.array_equal(index[m : len(kept)], kept[~paired])
    assert np.array_equal(index[partner] % shape, -index[:m] % shape)


@pytest.mark.parametrize("shape", [(16, 14, 12), (15, 12, 13)])
def test_antipode_indices_row_order_invariant(shape):
    grid = half_grid(shape)
    kept = grid[np.asarray(in_range(grid, shape))]
    index = np.concatenate([kept, np.zeros((3, len(shape)), kept.dtype)])
    index = index[np.random.default_rng(0).permutation(len(index))]

    rows = spectral.antipode(index, shape)

    present = {tuple(k) for k in index % shape}
    negated = -index % shape
    found = rows >= 0
    assert 0 < found.sum() < len(rows)
    assert np.array_equal(index[rows[found]] % shape, negated[found])
    assert not any(tuple(k) in present for k in negated[~found])


def test_half_frequency_list_matches_full():
    shape = (15, 12, 13)
    template, box = _fixture(shape, 0)
    prepared = _prepared(template)
    full = _particle(box, EVERY, prepared)

    rows = np.arange(len(full.index))
    partner = rows.copy()
    partner[: len(full.antipode)] = np.asarray(full.antipode)
    pair = partner != rows
    keep = ~pair | (rows < partner)
    index = np.asarray(full.index)[keep]
    own = spectral.antipode(index, shape) >= 0
    order = np.argsort(~own, kind="stable")
    weight = jnp.where(pair[keep], 2.0, 1.0)[order]
    index = index[order]
    half = replace(
        full,
        index=jnp.asarray(index),
        antipode=jnp.asarray(spectral.antipode(index[: own.sum()], shape)),
        cross=full.cross[keep][order] * weight,
        power=full.power[keep][order] * weight,
    )

    rotation = jnp.asarray(random_rotations(1, 3, 2)[0], jnp.float32)
    translation = jnp.asarray([[0.3, -1.2, 0.7], [1.5, 0.4, -0.9]])
    want = _at(EVERY, prepared, rotation, full, translation)
    got = _at(EVERY, prepared, rotation, half, translation)
    assert pair.sum() > 0
    assert np.allclose(
        got.cross, want.cross, rtol=1e-5, atol=1e-5 * abs(want.cross).max()
    )
    assert np.allclose(got.template_power, want.template_power, rtol=1e-5)


def test_float64_target_preserves_contraction_dtype():
    shape = (16, 14, 12)
    template, box = _fixture(shape, 3)
    prepared = _prepared(template)
    rotation = jnp.asarray(random_rotations(1, 3, 4)[0], jnp.float32)
    target = _particle(box, EVERY, prepared)

    with jax.enable_x64(True):
        wide = replace(
            target,
            cross=target.cross.astype(jnp.complex128),
            power=target.power.astype(jnp.float64),
        )
        got = spectral.score_at(
            wide, prepared, rotation, jnp.zeros(3, jnp.float64), EVERY, 1
        )

    v = np.asarray(
        rotate_spectrum(
            prepared.spectrum,
            rotation,
            shape,
            prepared.pad,
            prepared.center,
            target.index,
        ),
        np.complex128,
    )
    partner = np.asarray(target.antipode)
    m = len(partner)
    v[:m] = (v[:m] + np.conj(v[:m][partner])) / 2
    power = np.sum(np.abs(v) ** 2 * np.asarray(target.power, np.float64))
    cross = np.sum(np.real(np.conj(v) * np.asarray(target.cross, np.complex128)))
    assert got.template_power.dtype == np.float64
    assert abs(float(got.template_power) - power) <= 1e-12 * power
    assert abs(float(got.cross) - cross) <= 1e-12 * np.sqrt(
        power * float(got.target_power)
    )


def _blob_score(template, box, rotation, translation):
    target = _particle(box, LIKE_CC, template)
    return float(_at(LIKE_CC, template, rotation, target, translation))


def test_template_scoring_pad_and_center_invariant():
    shape = (24, 24, 24)
    template, _ = _fixture(shape, 0)
    box = np.roll(template, (2, 1, -1), axis=(0, 1, 2))
    rotation = jnp.asarray(random_rotations(1, 3, 4)[0], jnp.float32)
    specimen = Specimen(data=jnp.asarray(template))
    default = spectral.prepare_template(specimen, EVERY)
    zero = jnp.zeros(3, jnp.float32)
    want = _blob_score(default, box, rotation, zero)

    padded = spectral.prepare_template(specimen, EVERY, pad=3)
    assert _blob_score(padded, box, rotation, zero) == pytest.approx(want, rel=0.02)

    center = np.asarray(default.center) + [2.3, -1.7, 3.1]
    moved = spectral.prepare_template(specimen, EVERY, center=center)
    shift = (np.eye(3) - np.asarray(rotation)) @ (center - np.asarray(default.center))
    got = _blob_score(moved, box, rotation, zero)
    assert got == pytest.approx(
        _blob_score(default, box, rotation, jnp.asarray(shift, jnp.float32)), rel=0.03
    )
    assert abs(got - want) > 0.1 * want

    for prepared in (padded, moved):
        rendered = spectral._render_template(prepared, rotation).data
        assert float(np.sum(rendered * box)) == pytest.approx(
            _blob_score(prepared, box, rotation, zero), rel=1e-4
        )


TILT_BOX = (16, 16, 16)
TILT_SCORE = SpectralScore(response=lambda m: (m.cross, m.template_power))
_tilt_at = jax.jit(
    spectral.score_at, static_argnames=("ms", "interp_order", "precision")
)


def _plane(target):
    index = np.asarray(target.index)
    keep = index[:, 2] == 0
    paired = int(keep[: target.antipode.shape[0]].sum())
    rows = np.flatnonzero(keep)
    kept = index[rows]
    return replace(
        target,
        index=jnp.asarray(kept),
        antipode=jnp.asarray(spectral.antipode(kept[:paired], target.shape)),
        cross=jnp.asarray(np.asarray(target.cross)[..., rows]),
        power=jnp.asarray(np.asarray(target.power)[..., rows]),
    )


def _tilted(targets):
    return replace(
        targets[0],
        cross=jnp.stack([t.cross for t in targets]),
        power=jnp.stack([t.power for t in targets]),
    )


def _tilt_fixture(count):
    template, _ = _fixture(TILT_BOX, 3)
    prepared = _prepared(template)
    prepared = replace(prepared, spectrum=prepared.spectrum * (1 + 0.5j))
    targets = []
    for seed in range(count):
        box = np.random.default_rng(seed).normal(size=TILT_BOX).astype(np.float32)
        cutoff = 0.2 + 0.1 * seed
        targets.append(
            _plane(
                _particle(
                    box,
                    TILT_SCORE,
                    prepared,
                    template_filter=_low_pass(TILT_BOX, cutoff),
                )
            )
        )
    return prepared, targets


def _agree(got, want):
    for g, w in zip(got, want):
        assert np.allclose(g, w, rtol=1e-5, atol=1e-6 * np.abs(w).max())


def test_single_identity_tilt_matches_untilted_score():
    prepared, (plane,) = _tilt_fixture(1)
    eye = jnp.eye(3, dtype=jnp.float32)
    t = jnp.asarray([1.5, -2.0, 0.0], jnp.float32)
    tilted = _tilted([plane])

    got = _tilt_at(tilted, prepared, eye[None], t[None], TILT_SCORE, 1)
    want = _tilt_at(plane, prepared, eye, t, TILT_SCORE, 1)

    _agree(got, want)


def test_tilted_moments_sum_per_tilt_moments():
    prepared, planes = _tilt_fixture(3)
    tilted = _tilted(planes)
    rotations = jnp.asarray(random_rotations(3, 3, 5), jnp.float32)
    ts = jnp.asarray(np.random.default_rng(1).uniform(-3, 3, (3, 3)), jnp.float32)

    whole = _tilt_at(tilted, prepared, rotations, ts, TILT_SCORE, 1)
    parts = [
        _tilt_at(plane, prepared, rotations[f], ts[f], TILT_SCORE, 1)
        for f, plane in enumerate(planes)
    ]

    _agree(whole, tuple(sum(p[k] for p in parts) for k in range(2)))


def test_tilted_score_batches_translations():
    prepared, planes = _tilt_fixture(3)
    tilted = _tilted(planes)
    rotations = jnp.asarray(random_rotations(3, 3, 6), jnp.float32)
    ts = jnp.asarray(np.random.default_rng(2).uniform(-3, 3, (3, 4, 3)), jnp.float32)

    whole = _tilt_at(tilted, prepared, rotations, ts, TILT_SCORE, 1)
    parts = [
        _tilt_at(plane, prepared, rotations[f], ts[f], TILT_SCORE, 1)
        for f, plane in enumerate(planes)
    ]

    assert whole[0].shape == (4,)
    _agree(whole, tuple(sum(p[k] for p in parts) for k in range(2)))


def _transposed(jaxpr):
    """Operand shapes of the transposes in a jaxpr and its sub-jaxprs."""
    shapes = []
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "transpose":
            shapes.append(eqn.invars[0].aval.shape)

        for value in eqn.params.values():
            if hasattr(value, "jaxpr"):
                shapes += _transposed(getattr(value.jaxpr, "jaxpr", value.jaxpr))

    return shapes


def test_tilted_score_avoids_transposing_frequency_rows():
    prepared, planes = _tilt_fixture(3)
    tilted = _tilted(planes)
    rotations = jnp.asarray(random_rotations(3, 3, 6), jnp.float32)
    ts = jnp.zeros((3, 4, 3), jnp.float32)

    traced = jax.make_jaxpr(
        lambda r, t: spectral.score_at(tilted, prepared, r, t, TILT_SCORE, 1)
    )(rotations, ts)

    assert (3, 4, 2 * tilted.index.shape[0]) not in _transposed(traced.jaxpr)


def test_tilt_translation_matches_shifted_image():
    template, box = _fixture(TILT_BOX, 4)
    prepared = _prepared(template)
    s = np.array([2, -3])
    shifted = np.roll(box, -s, axis=(0, 1))
    eye = jnp.eye(3, dtype=jnp.float32)
    plain = _tilted([_plane(_particle(box, TILT_SCORE, prepared))])
    moved = _tilted([_plane(_particle(shifted, TILT_SCORE, prepared))])
    s3 = jnp.asarray([[*s, 0]], jnp.float32)

    got = _tilt_at(moved, prepared, eye[None], jnp.zeros((1, 3)), TILT_SCORE, 1)
    want = _tilt_at(plain, prepared, eye[None], s3, TILT_SCORE, 1)

    assert abs(float(want[0])) > 1
    _agree(got, want)


def test_tilted_score_rejects_mismatched_tilt_counts():
    prepared, planes = _tilt_fixture(3)
    tilted = _tilted(planes)
    rotations = jnp.asarray(random_rotations(3, 3, 5), jnp.float32)
    ts = jnp.zeros((3, 3), jnp.float32)

    with pytest.raises(ValueError, match="tilt"):
        _tilt_at(tilted, prepared, rotations[:2], ts, TILT_SCORE, 1)

    with pytest.raises(ValueError, match="tilt"):
        _tilt_at(tilted, prepared, rotations, ts[:2], TILT_SCORE, 1)

    with pytest.raises(ValueError, match="tilt"):
        _tilt_at(
            replace(tilted, cross=tilted.cross[:2], power=tilted.power[:2]),
            prepared,
            rotations,
            ts,
            TILT_SCORE,
            1,
        )


def test_spatial_score_rejects_tilt_axis():
    template, box = _fixture(TILT_BOX, 2)
    ms = named_score("CC")
    spec = spatial.prepare_template(Specimen(data=jnp.asarray(template)), ms)
    target = spatial.prepare_patch(jnp.asarray(box), ms, (0, 0, 0), template=spec)
    rotations = jnp.tile(jnp.eye(3, dtype=jnp.float32), (2, 1, 1))

    with pytest.raises(ValueError, match="tilt"):
        spatial.score_at(target, spec, rotations, jnp.zeros((2, 3)), ms, 1)


def test_tilted_target_requires_one_rotation_per_tilt():
    prepared, planes = _tilt_fixture(3)
    tilted = _tilted(planes)
    eye = jnp.eye(3, dtype=jnp.float32)

    with pytest.raises(ValueError, match="tilt"):
        _tilt_at(tilted, prepared, eye, jnp.zeros(3), TILT_SCORE, 1)


@pytest.mark.parametrize("shape", [(), (3,), (3, 1), (3, 2, 3, 1)])
def test_tilted_score_rejects_invalid_translation_shapes(shape):
    prepared, planes = _tilt_fixture(3)
    rotations = jnp.asarray(random_rotations(3, 3, 5), jnp.float32)

    with pytest.raises(ValueError, match="tilt translations"):
        _tilt_at(_tilted(planes), prepared, rotations, jnp.zeros(shape), TILT_SCORE, 1)


def test_tilted_score_rejects_invalid_rotation_shape():
    prepared, planes = _tilt_fixture(2)
    with pytest.raises(ValueError, match="tilt rotations"):
        _tilt_at(
            _tilted(planes),
            prepared,
            jnp.zeros((2, 3, 4)),
            jnp.zeros((2, 3)),
            TILT_SCORE,
            1,
        )


@pytest.mark.parametrize("field", ["cross", "power"])
def test_tilted_score_rejects_invalid_moment_shapes(field):
    prepared, planes = _tilt_fixture(2)
    target = _tilted(planes)
    target = replace(target, **{field: getattr(target, field)[:, :-1]})
    rotations = jnp.broadcast_to(jnp.eye(3), (2, 3, 3))
    with pytest.raises(ValueError, match="tilt cross and power"):
        _tilt_at(target, prepared, rotations, jnp.zeros((2, 3)), TILT_SCORE, 1)


def test_tilted_score_accepts_empty_translation_batch():
    prepared, planes = _tilt_fixture(2)
    rotations = jnp.broadcast_to(jnp.eye(3), (2, 3, 3))
    ms = SpectralScore(response=lambda m: m.cross + m.template_power)
    scores = _tilt_at(_tilted(planes), prepared, rotations, jnp.zeros((2, 0, 3)), ms, 1)
    assert scores.shape == (0,)


def test_tilted_score_rejects_target_power():
    prepared, planes = _tilt_fixture(3)
    rotations = jnp.asarray(random_rotations(3, 3, 5), jnp.float32)

    with pytest.raises(ValueError, match="tilt"):
        _tilt_at(_tilted(planes), prepared, rotations, jnp.zeros((3, 3)), EVERY, 1)


def test_vmapped_tilted_scores_match_loop():
    prepared, planes = _tilt_fixture(3)
    base = _tilted(planes)
    scales = jnp.asarray([1.0, 0.5], jnp.float32)[:, None, None]
    cross, power = base.cross * scales, base.power * scales
    rotations = jnp.asarray(random_rotations(6, 3, 8), jnp.float32).reshape(2, 3, 3, 3)
    ts = jnp.asarray(np.random.default_rng(3).uniform(-3, 3, (3, 2, 3)), jnp.float32)

    def score(c, p, r):
        particle = replace(base, cross=c, power=p)
        return _tilt_at(particle, prepared, r, ts, TILT_SCORE, 1)

    batched = jax.jit(jax.vmap(jax.vmap(score, (None, None, 0)), (0, 0, None)))
    got = batched(cross, power, rotations)

    for q in range(2):
        for r in range(2):
            _agree(tuple(g[q, r] for g in got), score(cross[q], power[q], rotations[r]))
