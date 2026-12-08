"""
Tests for target preparation and the score engines.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _contract import prepared_target, score_at_target
from scipy.spatial.transform import Rotation

from tme._testing.fixtures import (
    blob_template,
    named_score,
    planted_target,
    spatial_scores,
)
from tme.core.evaluate.frame import anchor_offset, box_corner, crop
from tme.core.evaluate.spatial import (
    _moments,
    _render_template,
    _rotation_loop_bytes,
    _static_pairings,
    _uses_data,
    patch_shape,
    prepare_map,
    prepare_patch,
    prepare_template,
    score_at,
    score_map,
)
from tme.core.fourier import inverse_scale, irfftn_at, phase_ramp, rfftn_at
from tme.core.geometry import Geometry, next_fast_len
from tme.core.match import match_single
from tme.core.reducer import max_over_rotations
from tme.core.scores import SpatialScore
from tme.core.types import MaskPolicy, Poses, Specimen
from tme.runtime.reader import read_boxes
from tme.runtime.refine import patch_origins


def _setup(name="CC", tshape=(24, 24, 24), bshape=(8, 8, 8), seed=0):
    rng = np.random.default_rng(seed)
    target = jnp.asarray(rng.normal(size=tshape), dtype=jnp.float32)
    spec = Specimen(
        data=jnp.asarray(blob_template(bshape[0])), mask=jnp.ones(bshape, jnp.float32)
    )
    geom = Geometry.build(tshape, bshape)
    order = 1
    return target, spec, named_score(name), geom, order


@pytest.mark.parametrize("box", [7, 8])
def test_shifted_score_map_peaks_at_template_center(box):
    # Noise-free, so the score at the derived lag is exactly the self-energy.
    target, template, offset = planted_target(
        shape=(32,) * 3, box=box, seed=0, noise=0.0
    )
    geom = Geometry.build(target.shape, template.shape)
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
    out = score_map(ctx, spec, jnp.eye(3), named_score("CC"), geom, order)

    lag = tuple(o + box // 2 for o in offset)
    assert np.allclose(np.unravel_index(int(jnp.argmax(out)), out.shape), lag)

    energy = float(np.sum(np.asarray(template, dtype=np.float64) ** 2))
    assert np.allclose(float(out[lag]), energy, rtol=1e-4)


def test_template_terms_transformed_once():
    calls = 0

    def term(s, n):
        nonlocal calls
        calls += 1
        return s.data

    ms = SpatialScore(
        target_terms=(lambda t, m: t, lambda t, m: t * t),
        template_terms=(term,),
        pairing=((0, 0), (0, 1)),
        response=lambda m, n: m[0] + m[1],
    )
    geom = Geometry.build((16,) * 3, (4,) * 3)
    order = 1
    spec = prepare_template(
        Specimen(data=jnp.ones((4,) * 3), mask=jnp.ones((4,) * 3)), ms
    )
    ctx = prepare_map(
        jnp.ones((16,) * 3),
        ms,
        geom,
        template=spec,
    )
    calls = 0
    score_map(ctx, spec, jnp.eye(3), ms, geom, order)
    assert calls == 1


def test_cc_score_at_uses_raw_template():
    target, spec, ms, geom, order = _setup()
    at = (6, 7, 8)
    pose = Poses(rotation=jnp.eye(3), translation=jnp.asarray(at, float))
    corner = tuple(x - a + c for x, a, c in zip(at, geom.anchor, geom.crop_start))
    patch = target[tuple(slice(o, o + n) for o, n in zip(corner, geom.template_shape))]
    assert jnp.allclose(
        score_at_target(target, spec, pose, ms, geom, order),
        jnp.sum(spec.data * patch),
        rtol=1e-4,
        atol=1e-4,
    )


def test_render_template_preserves_box_and_scale():
    _, spec, ms, geom, order = _setup()
    pose = Poses(rotation=jnp.eye(3), translation=jnp.zeros(3))
    rendered, n_obs = _render_template(spec, pose.rotation, ms, order)
    assert rendered.data.shape == geom.template_shape
    assert jnp.allclose(n_obs, jnp.sum(spec.mask))
    assert jnp.allclose(rendered.data, spec.data, atol=1e-4)


def test_score_at_translation_differentiable():
    target, template, offset = planted_target(shape=(32,) * 3, box=8, seed=0)
    geom = Geometry.build(target.shape, template.shape)
    order = 1
    spec = Specimen(data=jnp.asarray(template), mask=jnp.ones(template.shape))

    def f(t):
        pose = Poses(rotation=jnp.eye(3), translation=t)
        return score_at_target(
            jnp.asarray(target), spec, pose, named_score("CC"), geom, order
        )

    grad = jax.grad(f)(jnp.asarray(offset, float) + 1.5)
    assert jnp.all(jnp.isfinite(grad))
    assert float(jnp.max(jnp.abs(grad))) > 1e-3


def test_score_at_nondegenerate_translation_hessian():
    target, template, offset = planted_target(shape=(32,) * 3, box=8, seed=0)
    geom = Geometry.build(target.shape, template.shape)
    order = 1
    spec = Specimen(data=jnp.asarray(template), mask=jnp.ones(template.shape))

    def f(t):
        pose = Poses(rotation=jnp.eye(3), translation=t)
        return score_at_target(
            jnp.asarray(target), spec, pose, named_score("CC"), geom, order
        )

    # Trilinear sampling has a zero diagonal at half a voxel, so the diagonal is what
    # tells a phase ramp from an interpolated patch.
    hess = jax.hessian(f)(jnp.asarray(offset, float) + 0.5)
    assert jnp.all(jnp.isfinite(hess))
    assert int(jnp.linalg.matrix_rank(hess)) == 3
    assert float(jnp.min(jnp.abs(jnp.diag(hess)))) > 1e-3


@pytest.mark.parametrize("name", spatial_scores())
def test_score_map_and_score_at_reuse_jit_cache(name):
    target, spec, ms, geom, order = _setup(name=name)
    pose = Poses(rotation=jnp.eye(3), translation=jnp.asarray((3.0, 3.0, 3.0)))
    dense = jax.jit(score_map, static_argnums=(3, 4, 5))
    point = jax.jit(score_at_target, static_argnums=(3, 4, 5))
    prepared_template = prepare_template(spec, ms)
    prepared = prepare_map(target, ms, geom, template=prepared_template)

    out = dense(prepared, prepared_template, jnp.eye(3), ms, geom, order)
    got = point(target, spec, pose, ms, geom, order)
    assert jnp.allclose(got, out[3, 3, 3], rtol=1e-4, atol=1e-4)

    sizes = (dense._cache_size(), point._cache_size())
    dense(prepared, prepared_template, jnp.eye(3), ms, geom, order)
    point(target, spec, pose, ms, geom, order)
    assert sizes == (dense._cache_size(), point._cache_size())


def test_planted_target_template_offset():
    target, template, offset = planted_target(shape=(24,) * 3, box=6, seed=3, noise=0.0)
    assert target.shape == (24, 24, 24)
    assert template.shape == (6, 6, 6)
    box = tuple(slice(o, o + 6) for o in offset)
    assert np.allclose(target[box], template)
    assert np.count_nonzero(target) == np.count_nonzero(template)


@pytest.mark.parametrize(
    "name",
    [n for n in spatial_scores() if named_score(n).mask_policy is MaskPolicy.BOX],
)
def test_box_scores_ignore_template_mask(name):
    target, template, _ = planted_target(shape=(24,) * 3, box=8, seed=1)
    geom = Geometry.build(target.shape, template.shape)
    order = 1
    ms = named_score(name)
    ctx = prepare_map(
        jnp.asarray(target),
        ms,
        geom,
        template=prepare_template(Specimen(data=jnp.asarray(template)), ms),
    )

    radius = jnp.linalg.norm(jnp.indices((8,) * 3) - 3.5, axis=0)
    soft = jnp.clip(3.5 - radius, 0.0, 1.0)
    assert 0.0 < float(jnp.sum(soft)) < 8**3

    def run(mask):
        spec = Specimen(data=jnp.asarray(template), mask=mask)
        return score_map(ctx, spec, jnp.eye(3), ms, geom, order)

    assert jnp.array_equal(run(None), run(soft))
    assert jnp.array_equal(run(None), run(jnp.ones((8,) * 3)))


def frame_offset(geom) -> tuple[int, ...]:
    return tuple(a - c for a, c in zip(geom.anchor, geom.crop_start))


MASK_SHAPE, MASK_BOX = (24, 21, 18), (7, 6, 5)


def test_padded_crop_preserves_match_offset():
    order = 1
    for pad in (True, False):
        target, template, offset = planted_target(MASK_SHAPE, MASK_BOX[0], seed=5)
        geom = Geometry.build(target.shape, (MASK_BOX[0],) * 3, pad_target=pad)
        spec = prepare_template(
            Specimen(
                data=jnp.asarray(template),
                mask=jnp.ones_like(jnp.asarray(template)),
            ),
            named_score("FLC"),
        )
        ctx = prepare_map(
            jnp.asarray(target),
            named_score("FLC"),
            geom,
            template=spec,
        )
        out = np.asarray(
            score_map(ctx, spec, jnp.eye(3), named_score("FLC"), geom, order)
        )
        peak = np.unravel_index(int(np.argmax(out)), out.shape)
        want = tuple(int(o) + f for o, f in zip(offset, frame_offset(geom)))
        assert peak == want, (pad, peak, want)
        if pad:
            assert frame_offset(geom) == (0,) * geom.ndim


BOX_PAIRS = (
    ((16,) * 3, (22,) * 3),
    ((16,) * 3, (21,) * 3),
    ((17,) * 3, (22,) * 3),
    ((13,) * 3, (20,) * 3),
    ((16,) * 3, (16,) * 3),
    ((22,) * 3, (16,) * 3),
    ((16, 17, 18), (22, 21, 20)),
    ((20, 16, 24), (15, 19, 13)),
)


@pytest.mark.parametrize("target_shape,template_shape", BOX_PAIRS)
def test_peak_position_box_size_invariant(target_shape, template_shape):
    rng = np.random.default_rng(0)
    box, ref = (3, 3, 3), (1, 1, 1)
    feature = rng.normal(size=box).astype(np.float32) + 4.0

    def place(shape, at):
        out = np.zeros(shape, np.float32)
        low = tuple(a - r for a, r in zip(at, ref))
        out[tuple(slice(l, l + b) for l, b in zip(low, box))] = feature
        return out

    geom = Geometry.build(target_shape, template_shape, pad_target=False)
    want = tuple(t // 2 - 2 for t in target_shape)
    target = place(target_shape, want)
    # The feature sits on the template's anchor, so the peak is the feature's position.
    template = place(template_shape, geom.anchor)

    spec = prepare_template(Specimen(jnp.asarray(template)), named_score("CC"))
    ctx = prepare_map(
        jnp.asarray(target),
        named_score("CC"),
        geom,
        template=spec,
    )
    out = np.asarray(score_map(ctx, spec, jnp.eye(3), named_score("CC"), geom, 1))

    assert out.shape == target_shape
    peak = tuple(int(x) for x in np.unravel_index(int(np.argmax(out)), out.shape))
    assert peak == want


def test_crop_excludes_padding_from_statistics():
    order = 1
    rng = np.random.default_rng(1)
    target = jnp.asarray(rng.normal(size=MASK_SHAPE), jnp.float32)
    template = jnp.asarray(rng.normal(size=MASK_BOX), jnp.float32)
    geom = Geometry.build(MASK_SHAPE, MASK_BOX, pad_target=True)

    state = match_single(
        target,
        template,
        jnp.ones(MASK_BOX),
        jnp.eye(3, dtype=jnp.float32)[None],
        None,
        ms=named_score("CC"),
        reducer=max_over_rotations(geom),
        geom=geom,
        interp_order=order,
        rotation_batch=1,
    )

    spec = prepare_template(
        Specimen(data=template, mask=jnp.ones(MASK_BOX)), named_score("CC")
    )
    ctx = prepare_map(
        target,
        named_score("CC"),
        geom,
        template=spec,
    )
    volume = np.asarray(
        score_map(
            ctx,
            spec,
            jnp.eye(3),
            named_score("CC"),
            geom,
            order,
        )
    )
    size = int(np.prod(geom.target_shape))
    assert float(state.square.count) == size
    assert np.isclose(
        float(state.square.total), float(np.sum(np.square(volume))), rtol=1e-4
    )

    # The crop must be materially smaller than the transform for this to bite.
    assert size < 0.9 * int(np.prod(geom.fast_shape))


def _band_limit(x: jnp.ndarray, cutoff: float = 0.25) -> jnp.ndarray:
    ft = jnp.fft.rfftn(x)
    axes = [jnp.fft.fftfreq(n) for n in x.shape[:-1]] + [jnp.fft.rfftfreq(x.shape[-1])]
    grid = sum(
        f.reshape([-1 if i == j else 1 for j in range(x.ndim)]) ** 2
        for i, f in enumerate(axes)
    )
    return jnp.fft.irfftn(ft * (grid <= cutoff**2), s=x.shape)


def _patch_setup(
    name: str = "FLC",
    tshape: tuple = (48,) * 3,
    box: int = 8,
    radius: int = 2,
    seed: int = 6,
) -> tuple:
    target, template, offset = planted_target(tshape, box, seed=seed, noise=0.5)
    spec = Specimen(data=jnp.asarray(template), mask=jnp.ones((box,) * 3, jnp.float32))
    geom = Geometry.build(tshape, (box,) * 3)
    order = 3
    target = _band_limit(jnp.asarray(target))
    position = jnp.asarray(
        tuple(int(o) + a - c for o, a, c in zip(offset, geom.anchor, geom.crop_start)),
        float,
    )
    return target, spec, named_score(name), geom, order, radius, position


def test_whole_target_patch_matches_score_at_target():
    target, spec, ms, geom, order, _, at = _patch_setup(tshape=(32,) * 3, seed=68)
    whole = prepare_patch(prepared_target(target, ms, geom), ms, anchor_offset(geom))
    pose = Poses(rotation=jnp.eye(3), translation=at + 0.3)
    got = score_at(whole, spec, pose.rotation, pose.translation, ms, order)
    assert got == score_at_target(target, spec, pose, ms, geom, order)


def test_prepare_patch_applies_target_filter():
    target, spec, ms, geom, order, _, at = _patch_setup(tshape=(32,) * 3, seed=68)
    patch = prepared_target(target, ms, geom)
    pose = Poses(rotation=jnp.eye(3), translation=at + 0.3)

    # A constant filter would scale every score alike and hide a misapplied one.
    shaped = np.fft.rfftn(np.asarray(patch)).shape
    filt = jnp.asarray(
        np.random.default_rng(9).uniform(0.2, 1.0, size=shaped).astype(np.float32)
    )

    filtered = jnp.fft.irfftn(jnp.fft.rfftn(patch) * filt, s=patch.shape)
    via_filter = score_at(
        prepare_patch(patch, ms, anchor_offset(geom), target_filter=filt),
        spec,
        pose.rotation,
        pose.translation,
        ms,
        order,
    )
    via_prefiltered = score_at(
        prepare_patch(filtered, ms, anchor_offset(geom)),
        spec,
        pose.rotation,
        pose.translation,
        ms,
        order,
    )
    assert jnp.allclose(via_filter, via_prefiltered, rtol=1e-4, atol=1e-4)


def _cut(
    raw: jnp.ndarray, geom: Geometry, t: jnp.ndarray, radius: int, ms: SpatialScore
):
    """Mirrors the runtime driver's host-side cutout."""
    origins, inside, shape = patch_origins(
        np.asarray(t, float)[None], geom, tuple(raw.shape), radius, ms
    )
    assert bool(inside[0]), "fixture must sit clear of every face"
    patch = jnp.asarray(read_boxes(np.asarray(raw), origins, shape)[0][0])
    origin = jnp.asarray(origins[0], t.dtype)
    return patch, origin


@pytest.mark.parametrize("frac", [0.0, 0.25, 0.5, -0.4, 1.3, -1.7])
def test_prepare_patch_matches_whole_target_shift(frac: float):
    target, spec, ms, geom, order, radius, at = _patch_setup()
    raw = prepared_target(target, ms, geom)
    t = at + frac
    box = (slice(8),) * 3

    corner = t - jnp.asarray(
        tuple(a - c for a, c in zip(geom.anchor, geom.crop_start)), t.dtype
    )
    spectrum = rfftn_at(raw, raw.shape) * inverse_scale(raw.shape)
    want = irfftn_at(spectrum * phase_ramp(raw.shape, -corner), raw.shape)[box]

    patch, origin = _cut(raw, geom, t, radius, ms)
    local = t - origin
    pctx = prepare_patch(patch, ms, anchor_offset(geom))
    ramp = phase_ramp(pctx.shape, -box_corner(local, pctx.anchor_offset))
    got = irfftn_at(pctx.ft * ramp, pctx.shape)[box]
    assert jnp.max(jnp.abs(got - want)) < 0.2 * jnp.std(raw)

    ref = score_at_target(
        target, spec, Poses(rotation=jnp.eye(3), translation=t), ms, geom, order
    )
    assert jnp.abs(score_at(pctx, spec, jnp.eye(3), local, ms, order) - ref) < 2e-4


def test_prepare_patch_integer_translation():
    target, _, ms, geom, _, radius, at = _patch_setup()
    raw = prepared_target(target, ms, geom)
    patch, origin = _cut(raw, geom, at, radius, ms)
    pctx = prepare_patch(patch, ms, anchor_offset(geom))
    got = irfftn_at(pctx.ft * phase_ramp(pctx.shape, origin - at), pctx.shape)[
        (slice(8),) * 3
    ]
    want = jax.lax.dynamic_slice(raw, at.astype(jnp.int32), (8,) * 3)
    assert jnp.allclose(got, want, atol=1e-5)


def test_prepare_patch_preserves_subvoxel_displacement():
    target, spec, ms, geom, order, radius, at = _patch_setup()
    patch, origin = _cut(prepared_target(target, ms, geom), geom, at, radius, ms)
    local = at - origin
    pctx = prepare_patch(patch, ms, anchor_offset(geom))

    def score(z: jnp.ndarray) -> jnp.ndarray:
        translation = jnp.stack([local[0], local[1], z])
        return score_at(pctx, spec, jnp.eye(3), translation, ms, order)

    # Straddling a voxel, where a slice recomputed from floor(z) would step.
    eps = 1e-2
    z = local[2] + 1.0
    fd = (score(z + eps) - score(z - eps)) / (2 * eps)
    assert jnp.abs(fd - jax.grad(score)(z)) < 1e-2 * jnp.abs(fd)


def test_patch_rounding_preserves_origin():
    for shape in ((8,) * 3, (17, 13, 19), (60,) * 3):
        for radius in range(0, 14):
            before, patch = patch_shape(shape, radius)
            assert all(b == max(radius + 1, 8) for b in before)
            assert all(next_fast_len(p) == p for p in patch)
            assert all(p >= t + 2 * b for p, t, b in zip(patch, shape, before))


def test_patch_shape_rejects_subvoxel_margin():
    with pytest.raises(ValueError):
        patch_shape((8,) * 3, 2, margin=0)


def test_score_at_transform_size_invariant():
    target, spec, ms, geom, order, _, at = _patch_setup(
        name="MCC", tshape=(32,) * 3, seed=68
    )
    mask = jnp.ones(target.shape)
    template = geom.template_shape
    box_geom = Geometry.build(tuple(t + 1 for t in template), template)
    assert box_geom.fast_shape != geom.fast_shape
    pose = Poses(jnp.eye(3), at + 0.3)
    assert jnp.allclose(
        score_at_target(target, spec, pose, ms, geom, order, target_mask=mask),
        score_at_target(target, spec, pose, ms, box_geom, order, target_mask=mask),
        atol=1e-6,
    )


@pytest.mark.parametrize("name", spatial_scores())
@pytest.mark.parametrize("filtered", [False, True])
def test_patch_context_matches_target_preparation(name: str, filtered: bool):
    rng = np.random.default_rng(19)
    patch = jnp.asarray(rng.normal(4, 3, size=(12, 15, 16)), jnp.float32)
    mask = jnp.asarray(rng.uniform(size=patch.shape) > 0.3, jnp.float32)
    geom = Geometry.build(patch.shape, (4, 5, 6))
    filt = None
    if filtered:
        filt = jnp.asarray(rng.uniform(0.1, 0.8, size=geom.rfft_shape), jnp.float32)
    ms = named_score(name)
    expected = prepared_target(patch, ms, geom, target_mask=mask, target_filter=filt)
    actual = prepare_patch(
        patch, ms, anchor_offset(geom), mask_patch=mask, target_filter=filt
    )
    shape = tuple(patch.shape)
    np.testing.assert_allclose(
        irfftn_at(actual.ft, shape), expected, rtol=2e-5, atol=2e-5
    )
    np.testing.assert_allclose(irfftn_at(actual.mask_ft, shape), mask, atol=1e-6)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("CC", (True,)),
        ("FLCSphericalMask", (True, False)),
        ("FLC", (True, False)),
        ("MCC", (True, False, True)),
    ],
)
def test_template_data_dependencies_detected(name, expected):
    assert _uses_data(named_score(name), (8,) * 3) == expected


def test_masked_template_data_dependency_detected():
    ms = named_score("CC")._replace(template_terms=(lambda s, n: s.mask * s.data,))
    assert _uses_data(ms, (8,) * 3) == (True,)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("FLCSphericalMask", (1, 2)),
        ("FLC", ()),
        ("CC", ()),
        ("MCC", ()),
    ],
)
def test_static_score_pairings_detected(name, expected):
    assert _static_pairings(named_score(name), (8,) * 3) == expected


def test_rotated_mask_hoists_nothing():
    ms = named_score("FLCSphericalMask")._replace(mask_policy=MaskPolicy.ROTATED)
    assert _static_pairings(ms, (8,) * 3) == ()


def test_static_score_pairings_support_2d():
    assert _static_pairings(named_score("FLCSphericalMask"), (8, 8)) == (1, 2)


class TestHeldScale:
    def _job(self, name="FLCSphericalMask"):
        rng = np.random.default_rng(3)
        shape = (23, 24, 26)
        target = jnp.asarray(rng.normal(size=shape), jnp.float32)
        mask = jnp.asarray(rng.uniform(0.0, 1.0, size=(8,) * 3), jnp.float32)
        spec = Specimen(data=jnp.asarray(blob_template(8), jnp.float32), mask=mask)
        geom = Geometry.build(shape, (8,) * 3)
        assert geom.fast_shape != geom.target_shape
        return target, spec, named_score(name), geom

    def _pose(self):
        return jnp.asarray(
            Rotation.from_euler("zyz", [17.0, 5.0, 61.0], degrees=True).as_matrix(),
            jnp.float32,
        )

    def test_held_scale_matches_rotation_loop(self):
        target, spec, ms, geom = self._job()
        spec = prepare_template(spec, ms)
        held = prepare_map(target, ms, geom, template=spec)
        assert held.scale.shape == geom.target_shape

        matrices = Rotation.from_euler(
            "zyz", [[0.0, 0.0, 0.0], [31.0, 47.0, 11.0]], degrees=True
        ).as_matrix()
        for matrix in matrices:
            pose = Poses(rotation=jnp.asarray(matrix, jnp.float32))
            rendered, n_obs = _render_template(spec, pose.rotation, ms, 3)
            loop = [None] * len(ms.pairing)
            for i in _static_pairings(ms, spec.data.shape):
                k, j = ms.pairing[i]
                term = ms.template_terms[k](rendered, n_obs)
                loop[i] = irfftn_at(
                    jnp.conj(rfftn_at(term, geom.fast_shape)) * held.terms[j],
                    geom.fast_shape,
                )
            want = crop(ms.scale(tuple(loop), n_obs), geom)
            np.testing.assert_allclose(held.scale, want, rtol=1e-4)

    def test_held_scale_is_charged_to_the_rotation_loop(self):
        target, spec, ms, geom = self._job()
        held = prepare_map(target, ms, geom, template=prepare_template(spec, ms))
        with_scale = _rotation_loop_bytes(geom, ms, 1, False, 1)
        without = _rotation_loop_bytes(geom, ms._replace(scale=None), 1, False, 1)
        assert with_scale - without == held.scale.nbytes

    def test_scale_preserves_score(self):
        target, spec, ms, geom = self._job()
        written_out = named_score("FLC")._replace(mask_policy=MaskPolicy.STATIC)
        assert written_out.scale is None

        prepared_template = prepare_template(spec, ms)
        held = prepare_map(target, ms, geom, template=prepared_template)
        prepared = prepare_map(target, written_out, geom, template=prepared_template)
        assert prepared.scale is None

        pose = self._pose()
        scaled = score_map(held, prepared_template, pose, ms, geom, 3)
        plain = score_map(prepared, prepared_template, pose, written_out, geom, 3)
        np.testing.assert_allclose(scaled, plain, atol=1e-5)

    def test_unscaled_scores_lack_exactly_the_held_scale(self):
        target, spec, ms, geom = self._job()
        spec = prepare_template(spec, ms)
        held = prepare_map(target, ms, geom, template=spec)

        pose = self._pose()
        scaled = score_map(held, spec, pose, ms, geom, 3)
        response = score_map(replace(held, scale=None), spec, pose, ms, geom, 3)
        assert not np.allclose(scaled, response, rtol=1e-2)
        np.testing.assert_array_equal(scaled, response * held.scale)

    def test_scale_must_not_read_a_moment_the_pose_changes(self):
        target, spec, ms, geom = self._job()
        rotating = ms._replace(mask_policy=MaskPolicy.ROTATED)
        with pytest.raises(ValueError):
            prepare_map(target, rotating, geom, template=prepare_template(spec, ms))

    def test_score_without_scale_holds_none(self):
        target, spec, ms, geom = self._job(name="FLC")
        held = prepare_map(target, ms, geom, template=prepare_template(spec, ms))
        assert held.scale is None


def test_moment_reuse_preserves_only_mask_terms():
    rng = np.random.default_rng(0)
    ms = named_score("FLCSphericalMask")
    template = blob_template(16, seed=1)
    grid = np.indices((16,) * 3) - 7.5
    mask = (np.linalg.norm(grid, axis=0) <= 6.5).astype(np.float32)
    target = jnp.asarray(rng.normal(size=(32,) * 3), jnp.float32)
    geom = Geometry.build((32,) * 3, (16,) * 3)
    spec = prepare_template(
        Specimen(data=jnp.asarray(template), mask=jnp.asarray(mask)), ms
    )
    ctx = prepare_map(
        target,
        ms,
        geom,
        template=spec,
    )
    n_obs = jnp.sum(spec.mask)
    first = _moments(ctx, spec, n_obs, ms, geom)
    other = Specimen(data=spec.data[::-1], mask=spec.mask)
    fresh = _moments(ctx, other, n_obs, ms, geom)
    reused = _moments(ctx, other, n_obs, ms, geom, reuse=first)
    assert [a is None for a in fresh] == [b is None for b in reused]
    for a, b in zip(fresh, reused):
        if a is not None:
            np.testing.assert_allclose(
                np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5
            )
    assert not np.allclose(np.asarray(first[0]), np.asarray(fresh[0]))


@pytest.mark.parametrize(
    "target_shape,template_shape",
    [
        ((16,) * 3, (22,) * 3),
        ((16,) * 3, (21,) * 3),
        ((17,) * 3, (22,) * 3),
        ((20, 16, 24), (15, 19, 13)),
    ],
)
def test_overhanging_template_peaks_at_anchor(target_shape, template_shape):
    from tme.core.geometry import anchor

    rng = np.random.default_rng(1)
    template = rng.normal(size=template_shape).astype(np.float32)
    target = 0.1 * rng.normal(size=target_shape).astype(np.float32)
    position = tuple(n // 2 - 1 for n in target_shape)

    shift = np.subtract(anchor(template_shape), position)
    index = np.indices(target_shape) + shift.reshape(-1, 1, 1, 1)
    bound = np.reshape(template_shape, (-1, 1, 1, 1))
    inside = np.all((index >= 0) & (index < bound), axis=0)
    target[inside] += template[tuple(i[inside] for i in index)]

    geom = Geometry.build(target_shape, template_shape, pad_target=False)
    state = match_single(
        jnp.asarray(target),
        jnp.asarray(template),
        jnp.ones(template_shape),
        jnp.eye(3, dtype=jnp.float32)[None],
        None,
        ms=named_score("CC"),
        reducer=max_over_rotations(geom),
        geom=geom,
        interp_order=1,
    )
    score = np.asarray(state.score)
    assert np.unravel_index(np.argmax(score), score.shape) == position
