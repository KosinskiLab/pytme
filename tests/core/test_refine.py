"""
Tests for pose refinement.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from dataclasses import replace

import jax
import jax.extend.core
import jax.numpy as jnp
import numpy as np
import pytest
from _contract import score_at_target

from tme._testing.fixtures import planted_target
from tme.core.evaluate import evaluator
from tme.core.evaluate.frame import anchor_offset
from tme.core.evaluate.spatial import prepare_patch, score_at
from tme.core.geometry import Geometry, rfft_shape
from tme.core.refine import refine_batch, refine_pose, tangent_scale
from tme.core.registry import SCORES
from tme.core.rotation import exp_so, retract
from tme.core.types import Poses, Specimen
from tme.runtime.reader import read_boxes
from tme.runtime.refine import patch_origins

# Small, so the patch is sized by the margin and the two stay separate.
RADIUS = 2


def _setup(seed: int = 0):
    target, tmpl, offset = planted_target((32,) * 3, 8, seed=seed, noise=0.02)
    geom = Geometry.build(target.shape, tmpl.shape)
    order = 3
    ms = SCORES["FLC"]
    spec = Specimen(data=jnp.asarray(tmpl), mask=jnp.ones(tmpl.shape))
    position = tuple(int(o) + a for o, a in zip(offset, geom.anchor))

    # The driver's cutout, done here so the tests state only the kernel's contract.
    origins, inside, shape = patch_origins(
        np.asarray(position, float)[None], geom, target.shape, RADIUS, ms
    )
    patch = jnp.asarray(read_boxes(target, origins, shape)[0][0])
    local = tuple(float(p - o) for p, o in zip(position, origins[0]))
    assert bool(inside[0]), "fixture must sit clear of every face"
    return patch, spec, ms, geom, order, local


def _patch_score(patch, spec, pose, ms, geom, order):
    ev = evaluator(ms)
    template = ev.prepare_template(spec, ms)
    prepared = ev.prepare_patch(patch, ms, anchor_offset(geom), template=template)
    return ev.score_at(prepared, template, pose.rotation, pose.translation, ms, order)


@pytest.mark.slow
def test_score_at_pose_second_derivatives():
    target, tmpl, offset = planted_target((32,) * 3, 8, seed=0, noise=0.02)
    geom = Geometry.build(target.shape, tmpl.shape)
    order = 3
    ms = SCORES["FLC"]
    spec = Specimen(data=jnp.asarray(tmpl), mask=jnp.ones(tmpl.shape))
    position = tuple(int(o) + a for o, a in zip(offset, geom.anchor))

    p0 = Poses(rotation=jnp.eye(3), translation=jnp.asarray(position, float))

    def f(d):
        return score_at_target(
            jnp.asarray(target),
            spec,
            Poses(exp_so(d[:3], 3) @ p0.rotation, p0.translation + d[3:]),
            ms,
            geom,
            order,
        )

    g = jax.grad(f)(jnp.zeros(6))
    h = jax.hessian(f)(jnp.zeros(6))
    assert jnp.all(jnp.isfinite(g)) and jnp.all(jnp.isfinite(h))
    assert jnp.any(jnp.abs(jnp.diag(h)[3:]) > 1e-8), (
        "translational curvature must be non-degenerate; the phase ramp guarantees this "
        "where fractional sampling would not"
    )


@pytest.fixture(scope="module")
def refined_batch():
    from tme.rotations import euler_to_matrix

    patch, spec, ms, geom, order, local = _setup_large(seed=19)
    truth = np.asarray(local, float)
    n = 5
    poses = Poses(
        rotation=jnp.asarray(euler_to_matrix(np.tile([4.0, -3.0, 2.0], (n, 1)))),
        translation=jnp.asarray(np.tile(truth + [0.6, -0.4, 0.5], (n, 1))),
    )
    patches = jnp.tile(patch[None], (n,) + (1,) * patch.ndim)
    before = _patch_score(
        patch, spec, Poses(poses.rotation[0], poses.translation[0]), ms, geom, order
    )
    out, scores, keep = refine_batch(
        patches, spec, poses, ms, anchor_offset(geom), order, RADIUS, steps=150
    )
    return out, scores, keep, truth, before


def test_refine_batch_vmaps_over_particles(refined_batch):
    out, scores, keep, truth, before = refined_batch
    assert out.translation.shape == (5, 3) and scores.shape == (5,)
    assert keep.shape == (5,) and bool(jnp.all(keep))
    assert np.all(np.linalg.norm(out.translation - truth, axis=1) < 0.01)
    assert np.all(scores > before)


def test_refine_batch_accepts_empty_poses():
    patch, spec, ms, geom, order, _ = _setup()
    poses = Poses(jnp.empty((0, 3, 3)), jnp.empty((0, 3)))

    out, scores, keep = refine_batch(
        patch[None][:0], spec, poses, ms, anchor_offset(geom), order, RADIUS
    )

    assert len(out) == 0
    assert scores.shape == keep.shape == (0,)
    assert keep.dtype == jnp.bool_


def _geodesic_degrees(rotation):
    cos = (jnp.trace(rotation) - 1.0) / 2.0
    return float(jnp.degrees(jnp.arccos(jnp.clip(cos, -1.0, 1.0))))


def _sphere(box, radius):
    distance = np.linalg.norm(np.indices((box,) * 3) - (box - 1) / 2, axis=0)
    return jnp.asarray(np.clip(radius - distance, 0, 1), jnp.float32)


def _setup_large(seed=6, ms=SCORES["FLC"], mask=None, rotation=None, shift=None):
    target, tmpl, offset = planted_target(
        (40,) * 3, 12, seed=seed, noise=0.02, rotation=rotation, shift=shift
    )
    geom = Geometry.build(target.shape, tmpl.shape)
    order = 3
    mask = jnp.ones(tmpl.shape) if mask is None else mask
    spec = Specimen(data=jnp.asarray(tmpl), mask=mask)
    position = tuple(int(o) + a for o, a in zip(offset, geom.anchor))

    origins, inside, shape = patch_origins(
        np.asarray(position, float)[None], geom, target.shape, RADIUS, ms
    )
    patch = jnp.asarray(read_boxes(target, origins, shape)[0][0])
    shift = np.zeros(3) if shift is None else shift
    local = tuple(float(p - o + s) for p, o, s in zip(position, origins[0], shift))
    assert bool(inside[0]), "fixture must sit clear of every face"
    return patch, spec, ms, geom, order, local


# Closer than the start is also satisfied by an optimiser that barely moves.
@pytest.mark.parametrize(
    ("ms", "mask"),
    [
        (SCORES["FLC"], None),
        (SCORES["Likelihood"], _sphere(12, 6.5)),
        (SCORES["GCC"], _sphere(12, 6.5)),
    ],
    ids=["FLC", "Likelihood", "GCC"],
)
def test_refinement_recovers_six_dof(ms, mask):
    rotation = exp_so(jnp.asarray([0.31, -0.22, 0.27]), 3)
    patch, spec, ms, geom, order, local = _setup_large(
        ms=ms, mask=mask, rotation=np.asarray(rotation), shift=[0.3, -0.2, 0.25]
    )
    truth = jnp.asarray(local, float)
    # Half an angular step and half a voxel, what an exhaustive peak hands over, and
    # asymmetric in all six so no sign error can cancel.
    p0 = Poses(
        rotation=exp_so(jnp.asarray([0.10, -0.06, 0.04]), 3) @ rotation,
        translation=truth + jnp.asarray([0.6, -0.4, 0.5]),
    )
    start = _patch_score(patch, spec, p0, ms, geom, order)

    out, score, keep = refine_pose(
        patch, spec, p0, ms, anchor_offset(geom), order, RADIUS, steps=150
    )

    assert bool(keep)
    assert _geodesic_degrees(p0.rotation.T @ rotation) > 7.0
    assert _geodesic_degrees(out.rotation.T @ rotation) < 0.5
    assert jnp.linalg.norm(out.translation - truth) < 0.01
    assert score > start + 0.01
    # Noise moves the optimum off the planted pose, so beating the truth is allowed.
    assert score > _patch_score(patch, spec, Poses(rotation, truth), ms, geom, order)


def test_refine_batch_pose_table_roundtrip(refined_batch):
    from tme.io import PoseTable
    from tme.rotations import euler_from_matrix, euler_to_matrix

    out, scores, keep, _, _ = refined_batch
    assert bool(jnp.all(keep))
    refined = PoseTable.from_arrays(
        translations=np.asarray(out.translation),
        angles=euler_from_matrix(np.asarray(out.rotation)),
        columns={"_pytmeScore": np.asarray(scores)},
    )
    assert len(refined) == len(scores)
    assert refined.angles.shape == (len(scores), 3)
    np.testing.assert_array_equal(refined.translations, out.translation)
    np.testing.assert_array_equal(refined.scores, scores)
    np.testing.assert_allclose(euler_to_matrix(refined.angles), out.rotation, atol=1e-5)


def _fft_sizes(jaxpr: jax.extend.core.Jaxpr) -> list:
    out = []
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "fft":
            out += [
                int(np.prod(v.aval.shape)) for v in eqn.invars if hasattr(v, "aval")
            ]
        for value in eqn.params.values():
            for sub in value if isinstance(value, list | tuple) else (value,):
                inner = getattr(sub, "jaxpr", sub)
                if hasattr(inner, "eqns"):
                    out += _fft_sizes(inner)
    return out


def test_refinement_skips_whole_target_transform():
    target, tmpl, offset = planted_target((48,) * 3, 8, seed=6, noise=0.1)
    geom = Geometry.build(target.shape, tmpl.shape)
    order = 3
    ms = SCORES["FLC"]
    spec = Specimen(data=jnp.asarray(tmpl), mask=jnp.ones(tmpl.shape))
    position = jnp.asarray(offset, float)

    origins, _, shape = patch_origins(
        np.asarray(position, float)[None], geom, target.shape, RADIUS, ms
    )
    patch = jnp.asarray(read_boxes(target, origins, shape)[0][0])
    local = position - jnp.asarray(origins[0], position.dtype)
    p0 = Poses(jnp.eye(3), local)

    jaxpr = jax.make_jaxpr(
        lambda x, p: refine_pose(
            x, spec, p, ms, anchor_offset(geom), order, RADIUS, steps=3
        )
    )(patch, p0)
    sizes = _fft_sizes(jaxpr.jaxpr)
    assert sizes, "no transform at all means the walk missed them"
    # The patch is 8 + 2 * 8 cubed and the target 48 cubed.
    assert max(sizes) <= 24**3, max(sizes)


def test_refined_score_matches_whole_target():
    target, tmpl, offset = planted_target((40,) * 3, 12, seed=6, noise=0.02)
    geom = Geometry.build(target.shape, tmpl.shape)
    order = 3
    ms = SCORES["FLC"]
    spec = Specimen(data=jnp.asarray(tmpl), mask=jnp.ones(tmpl.shape))
    position = tuple(int(o) + a for o, a in zip(offset, geom.anchor))

    origins, inside, shape = patch_origins(
        np.asarray(position, float)[None], geom, target.shape, RADIUS, ms
    )
    patch = jnp.asarray(read_boxes(target, origins, shape)[0][0])
    origin = jnp.asarray(origins[0], float)
    assert bool(inside[0]), "fixture must sit clear of every face"

    truth = jnp.asarray(position, float) - origin
    p0 = Poses(
        exp_so(jnp.asarray([0.08, -0.05, 0.03]), 3),
        translation=truth + jnp.asarray([0.5, -0.3, 0.4]),
    )
    out, score, keep = refine_pose(
        patch, spec, p0, ms, anchor_offset(geom), order, RADIUS, steps=150
    )
    assert bool(keep)

    out_target = Poses(out.rotation, out.translation + origin)
    point = score_at_target(jnp.asarray(target), spec, out_target, ms, geom, order)
    assert jnp.abs(score - point) < 1e-4


def test_refine_batch_reports_per_particle_flags():
    patch, spec, ms, geom, order, local = _setup(seed=6)
    truth = jnp.asarray(local, float)
    poses = Poses(
        rotation=jnp.tile(jnp.eye(3), (2, 1, 1)),
        translation=jnp.stack([truth, truth + jnp.asarray([3.0, 0.0, 0.0])]),
    )
    patches = jnp.tile(patch[None], (2,) + (1,) * patch.ndim)
    out, scores, keep = refine_batch(
        patches, spec, poses, ms, anchor_offset(geom), order, RADIUS, steps=100
    )
    assert bool(keep[0]) and not bool(keep[1])
    # The kernel reports what the ascent reached and leaves the flag to the driver.
    assert jnp.isfinite(scores[0]) and jnp.isfinite(scores[1])
    assert jnp.isclose(
        jnp.abs(out.translation[1] - poses.translation[1]).max(), float(RADIUS)
    )


def test_movement_budget_enforced_and_reported():
    patch, spec, ms, geom, order, local = _setup(seed=6)
    truth = jnp.asarray(local, float)
    p0 = Poses(jnp.eye(3), truth + jnp.asarray([3.0, 0.0, 0.0]))

    # The step decays, so three voxels at 0.05 needs more than 100 steps.
    held, score, keep = refine_pose(
        patch, spec, p0, ms, anchor_offset(geom), order, 1, steps=200
    )
    assert not bool(keep)
    assert jnp.isfinite(score)
    assert jnp.isclose(jnp.abs(held.translation - p0.translation).max(), 1.0)

    free, _, keep = refine_pose(
        patch, spec, p0, ms, anchor_offset(geom), order, 6, steps=200
    )
    assert bool(keep)
    assert jnp.linalg.norm(free.translation - truth) < 0.05


def test_refine_pose_accepts_fixed_translation():
    patch, spec, ms, geom, order, local = _setup(seed=6)
    pose = Poses(jnp.eye(3), jnp.asarray(local))
    out, score, keep = refine_pose(
        patch, spec, pose, ms, anchor_offset(geom), order, 0, steps=1
    )

    assert bool(keep)
    assert jnp.isfinite(score)
    np.testing.assert_array_equal(out.translation, pose.translation)


def test_refinement_with_padded_geometry():
    target, tmpl, offset = planted_target((40,) * 3, 12, seed=6, noise=0.02)
    geom = Geometry.build(target.shape, tmpl.shape, pad_target=True)
    assert geom.crop_start[0] != 0, "the two offsets have to differ for this to bite"

    ms, order = SCORES["FLC"], 3
    spec = Specimen(data=jnp.asarray(tmpl), mask=jnp.ones(tmpl.shape))

    truth_target = jnp.asarray(
        tuple(int(o) + a - c for o, a, c in zip(offset, geom.anchor, geom.crop_start)),
        float,
    )
    p0_target = Poses(
        rotation=exp_so(jnp.asarray([0.08, -0.05, 0.03]), 3),
        translation=truth_target + jnp.asarray([0.5, -0.3, 0.4]),
    )

    origins, inside, shape = patch_origins(
        np.asarray(p0_target.translation, float)[None], geom, target.shape, RADIUS, ms
    )
    patch = jnp.asarray(read_boxes(target, origins, shape)[0][0])
    assert bool(inside[0]), "fixture must sit clear of every face"

    origin = jnp.asarray(origins[0], truth_target.dtype)
    truth = truth_target - origin
    p0 = Poses(rotation=p0_target.rotation, translation=p0_target.translation - origin)

    out, score, keep = refine_pose(
        patch, spec, p0, ms, anchor_offset(geom), order, RADIUS, steps=150
    )

    assert bool(keep)
    assert jnp.linalg.norm(out.translation - truth) < 0.1
    assert score > _patch_score(patch, spec, p0, ms, geom, order)


# The half width of the largest axis, the box the rotation turns inside.
@pytest.mark.parametrize(
    ("box", "half_width"),
    [
        ((21, 21, 21), 10.0),
        ((11, 21, 15), 10.0),
        ((8, 8, 8), 3.5),
        ((24, 24, 24), 11.5),
    ],
)
def test_tangent_scale_uses_box_radius(box, half_width):
    geom = Geometry.build((64,) * 3, box)
    scale = np.asarray(tangent_scale(geom.template_shape))
    assert scale.shape == (6,)
    np.testing.assert_allclose(scale[:3], 1.0 / half_width)
    np.testing.assert_allclose(scale[3:], 1.0)


def test_converged_pose_does_not_drift():
    patch, spec, ms, geom, order, local = _setup()
    p0 = Poses(
        rotation=jnp.eye(3),
        translation=jnp.asarray(local, jnp.float32) + jnp.asarray([0.4, -0.3, 0.35]),
    )
    truth = jnp.asarray(local, jnp.float32)

    short, _, _ = refine_pose(
        patch, spec, p0, ms, anchor_offset(geom), order, RADIUS, steps=150
    )
    long, _, _ = refine_pose(
        patch, spec, p0, ms, anchor_offset(geom), order, RADIUS, steps=1500
    )

    near = float(jnp.linalg.norm(short.translation - truth))
    far = float(jnp.linalg.norm(long.translation - truth))
    assert far <= near + 1e-3, (
        f"1500 steps landed further out than 150: {far} vs {near}"
    )
    assert far < 0.05


def test_refining_an_optimum_never_lowers_its_score():
    patch, spec, _, geom, order, local = _setup()
    ms = SCORES["FLCSphericalMask"]
    p0 = Poses(rotation=jnp.eye(3), translation=jnp.asarray(local, jnp.float32))
    optimum, score, _ = refine_pose(
        patch, spec, p0, ms, anchor_offset(geom), order, RADIUS, steps=300
    )
    _, again, _ = refine_pose(
        patch, spec, optimum, ms, anchor_offset(geom), order, RADIUS, steps=150
    )
    assert float(again) >= float(score) * (1 - 1e-6)


def _two_particles(patch, local, n=2):
    """One particle repeated, so only the filter differs."""
    patches = jnp.tile(patch[None], (n,) + (1,) * patch.ndim)
    poses = Poses(
        rotation=jnp.tile(jnp.eye(3), (n, 1, 1)),
        translation=jnp.tile(jnp.asarray(local, float), (n, 1)),
    )
    return patches, poses


def test_refine_batch_uses_per_particle_filters():
    patch, spec, ms, geom, _, local = _setup(seed=62)
    shape = rfft_shape(geom.template_shape)

    # Two filters a score can tell apart, a passthrough and a hard lowpass.
    low = np.ones(shape, np.float32)
    low[:, :, shape[-1] // 2 :] = 0.0
    stack = jnp.stack([jnp.ones(shape, jnp.float32), jnp.asarray(low)])
    patches, poses = _two_particles(patch, local)

    _, scores, _ = refine_batch(
        patches,
        replace(spec, filter=stack),
        poses,
        ms,
        anchor_offset(geom),
        1,
        RADIUS,
        steps=8,
    )

    for index in range(2):
        _, one, _ = refine_batch(
            patches[index : index + 1],
            replace(spec, filter=stack[index]),
            jax.tree.map(lambda x: x[index : index + 1], poses),
            ms,
            anchor_offset(geom),
            1,
            RADIUS,
            steps=8,
        )
        assert np.allclose(float(scores[index]), float(one[0]), atol=1e-5)

    # Distinct filters must give distinct scores, or the test is blind.
    assert abs(float(scores[0]) - float(scores[1])) > 1e-4


def test_constant_filter_stack_matches_shared():
    patch, spec, ms, geom, _, local = _setup(seed=62)
    shape = rfft_shape(geom.template_shape)
    shared = jnp.asarray(np.random.default_rng(0).random(shape), jnp.float32)
    patches, poses = _two_particles(patch, local, n=3)

    _, stacked, _ = refine_batch(
        patches,
        replace(spec, filter=jnp.broadcast_to(shared, (3, *shape))),
        poses,
        ms,
        anchor_offset(geom),
        1,
        RADIUS,
        steps=8,
    )
    _, plain, _ = refine_batch(
        patches,
        replace(spec, filter=shared),
        poses,
        ms,
        anchor_offset(geom),
        1,
        RADIUS,
        steps=8,
    )

    assert np.allclose(np.asarray(stacked), np.asarray(plain), atol=1e-6)


def _quadratic(centre):
    return lambda d: jnp.sum((d - centre) ** 2)


def test_large_tolerance_stops_after_one_step():
    from tme.core.refine import _refine_delta

    _, _, iters = _refine_delta(
        _quadratic(jnp.asarray([5.0, 0.0, 0.0, 3.0, 0.0, 0.0])),
        n_dof=6,
        ndim=3,
        search_radius=RADIUS,
        steps=150,
        lr=0.05,
        tol=1e9,
    )
    assert int(iters) == 1


def test_vmapped_refinement_matches_individual():
    patch, spec, ms, geom, order, local = _setup(seed=6)
    truth = jnp.asarray(local, float)
    near = Poses(exp_so(jnp.asarray([0.002, 0.0, 0.0]), 3), truth + 0.01)
    far = Poses(exp_so(jnp.asarray([0.05, -0.03, 0.02]), 3), truth + 0.6)

    kw = dict(steps=60, lr=0.05, tol=0.002)
    poses = Poses(
        jnp.stack([near.rotation, far.rotation]),
        jnp.stack([near.translation, far.translation]),
    )
    out, _, _ = refine_batch(
        jnp.tile(patch[None], (2,) + (1,) * patch.ndim),
        spec,
        poses,
        ms,
        anchor_offset(geom),
        order,
        RADIUS,
        **kw,
    )

    for lane, single in enumerate((near, far)):
        want, _, _ = refine_pose(
            patch, spec, single, ms, anchor_offset(geom), order, RADIUS, **kw
        )
        assert jnp.allclose(out.translation[lane], want.translation, atol=1e-5), (
            f"lane {lane} drifted from its single-particle run"
        )
        assert jnp.allclose(out.rotation[lane], want.rotation, atol=1e-5)


def test_zero_tolerance_runs_every_step():
    from tme.core.refine import _refine_delta

    _, _, iters = _refine_delta(
        _quadratic(jnp.asarray([1.0, -1.0, 1.0, 1.0, -1.0, 1.0])),
        n_dof=6,
        ndim=3,
        search_radius=RADIUS,
        steps=40,
        lr=0.05,
        tol=0.0,
    )
    assert int(iters) == 40


def test_settled_pose_exits_early():
    patch, spec, ms, geom, order, local = _setup_large()
    p0 = Poses(jnp.eye(3), jnp.asarray(local, float))
    pctx = prepare_patch(patch, ms, anchor_offset(geom))
    scale = tangent_scale(spec.data.shape)

    def loss(d):
        pose = retract(p0, scale * d)
        return -score_at(
            pctx,
            spec,
            pose.rotation,
            pose.translation,
            ms,
            order,
        )

    from tme.core.refine import _refine_delta

    _, _, iters = _refine_delta(loss, 6, 3, RADIUS, 150, 0.05, 0.01)
    assert 1 < int(iters) < 75, f"took {int(iters)} of 150"


def test_tolerance_preserves_converged_pose():
    patch, spec, ms, geom, order, local = _setup_large()
    p0 = Poses(
        rotation=exp_so(jnp.asarray([0.10, -0.06, 0.04]), 3),
        translation=jnp.asarray(local, float) + jnp.asarray([0.6, -0.4, 0.5]),
    )
    kw = dict(steps=150, lr=0.05)
    full, full_score, _ = refine_pose(
        patch, spec, p0, ms, anchor_offset(geom), order, RADIUS, tol=0.0, **kw
    )
    early, early_score, _ = refine_pose(
        patch, spec, p0, ms, anchor_offset(geom), order, RADIUS, tol=0.002, **kw
    )
    assert jnp.linalg.norm(early.translation - full.translation) < 0.082
    assert _geodesic_degrees(early.rotation.T @ full.rotation) < 0.295
    assert abs(float(early_score - full_score)) < 1e-4


@pytest.mark.parametrize("lanes", [1, 7, 40, 131])
def test_packed_refinement_matches_vmapped_while_loop(lanes):
    from jax import lax

    from tme.core.refine import _packed

    rng = np.random.default_rng(lanes)
    stops = jnp.asarray(rng.integers(0, 60, lanes), jnp.int32)
    gains = jnp.asarray(rng.uniform(0.5, 1.5, (lanes, 3)), jnp.float32)

    def moving(carry):
        i, _, stop = carry
        return i < stop

    def step(carry, gain):
        i, x, stop = carry
        return i + 1, x * gain + jnp.cos(x), stop

    def one(stop, gain):
        init = (jnp.int32(0), jnp.zeros(3), stop)
        return lax.while_loop(moving, lambda c: step(c, gain), init)

    want = jax.vmap(one)(stops, gains)
    init = (jnp.zeros(lanes, jnp.int32), jnp.zeros((lanes, 3)), stops)
    got = jax.jit(lambda c, g: _packed(moving, step, c, (g,)))(init, gains)

    np.testing.assert_array_equal(got[0], stops)
    for a, b in zip(got, want):
        np.testing.assert_allclose(a, b, rtol=1e-6)
