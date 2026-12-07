"""
Tests for the refinement run.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tme._testing.fixtures import blob_template, named_score, planted_target
from tme.core.evaluate import spatial
from tme.core.evaluate.frame import anchor_offset
from tme.core.geometry import Geometry
from tme.core.refine import refine_batch
from tme.core.transform import rotate
from tme.core.types import Poses, Specimen
from tme.rotations import euler_to_matrix
from tme.runtime import refine as refine_module
from tme.runtime.memory import refinement_pose_bytes
from tme.runtime.plan import PosePlan, Schedule, plan_poses
from tme.runtime.reader import read_boxes
from tme.runtime.refine import patch_origins, run
from tme.runtime.schedule import refinement_pose_batch

PATCH, RENDER = (27, 27, 27), (32, 32, 32)


def test_batch_memory_includes_per_particle_filters():
    rfft = (27, 27, 14)
    per_particle = 4 * 32 * (int(np.prod(PATCH)) + int(np.prod(RENDER)))
    budget = 4 * per_particle

    ms = named_score("FLC")
    without = refinement_pose_batch(budget, refinement_pose_bytes(ms, PATCH, RENDER, 1))
    with_filter = refinement_pose_batch(
        budget, refinement_pose_bytes(ms, PATCH, RENDER, 1, filter_shape=rfft)
    )

    assert without == 4
    assert with_filter < without


@pytest.mark.parametrize(
    "n_particles,n_devices",
    [(64, 4), (9, 4), (12, 5), (20, 6), (10, 4), (2, 4), (1, 8)],
)
def test_pose_plan_assigns_one_chunk_per_available_worker(n_particles, n_devices):
    chunks = plan_poses(
        n_particles,
        RENDER,
        None,
        search_radius=RADIUS,
        pose_batch=256,
        max_workers=n_devices,
        ms=named_score("FLC"),
    ).chunks
    assert len(chunks) == min(n_particles, n_devices)


RADIUS, STEPS, ORDER = 2, 5, 3


def _job(n: int = 6, seed: int = 6):
    target, tmpl, offset = planted_target((32,) * 3, 8, seed=seed, noise=0.02)
    geom = Geometry.build(target.shape, tmpl.shape)
    anchor = np.add(offset, geom.anchor).astype(np.float64)
    rng = np.random.default_rng(1)
    poses = Poses(
        rotation=np.repeat(np.eye(3, dtype=np.float32)[None], n, axis=0),
        translation=(anchor + rng.uniform(-0.6, 0.6, size=(n, 3))).astype(np.float32),
    )
    return target, tmpl, poses, geom, offset


def test_kernel_compilation_target_size_invariant():
    refine_module._refine_chunk.clear_cache()
    # The two shapes have to differ, or the count is one however the key is built.
    n = 2
    for shape in ((32,) * 3, (40, 36, 44)):
        target, tmpl, offset = planted_target(shape, 8, seed=6, noise=0.02)
        anchor = np.add(offset, np.floor_divide(tmpl.shape, 2)).astype(np.float32)
        run(
            target,
            tmpl,
            np.ones(tmpl.shape, np.float32),
            Poses(
                rotation=np.repeat(np.eye(3, dtype=np.float32)[None], n, axis=0),
                translation=np.repeat(anchor[None], n, axis=0),
            ),
            plan_poses(
                n,
                tmpl.shape,
                None,
                search_radius=RADIUS,
                pose_batch=n,
                max_workers=1,
                ms=named_score("FLC"),
            ),
            ms=named_score("FLC"),
            search_radius=RADIUS,
            interp_order=1,
            steps=1,
        )
    assert refine_module._refine_chunk._cache_size() == 1


def test_unplanned_refinement_uses_single_chunk(monkeypatch, refinement_kernel):
    target, tmpl, poses, geom, _ = _job(n=6)
    mask = np.ones(tmpl.shape, np.float32)
    shared = dict(
        ms=named_score("FLC"),
        search_radius=RADIUS,
        interp_order=ORDER,
        steps=STEPS,
    )
    dispatched, real = [], refine_module.stream
    monkeypatch.setattr(
        refine_module,
        "stream",
        lambda units, ring, launch, prepare: (
            dispatched.append(len(units)) or real(units, ring, launch, prepare)
        ),
    )
    got = run(target, tmpl, mask, poses, **shared)
    assert dispatched == [1]
    want = run(
        target,
        tmpl,
        mask,
        poses,
        plan_poses(
            6,
            tmpl.shape,
            None,
            search_radius=RADIUS,
            pose_batch=6,
            max_workers=1,
            ms=named_score("FLC"),
        ),
        **shared,
    )
    assert got.success.all()
    assert np.array_equal(got.success, want.success)
    assert np.allclose(got.poses.translation, want.poses.translation, atol=1e-6)
    assert np.allclose(got.score, want.score, atol=1e-6)


@pytest.mark.parametrize(
    "make_invalid_poses",
    [
        lambda p: Poses(rotation=p.rotation),
        lambda p: Poses(rotation=None, translation=p.translation),
        lambda p: Poses(rotation=p.rotation[:1], translation=p.translation),
    ],
    ids=["no translations", "no rotations", "mismatched counts"],
)
def test_run_rejects_malformed_batched_poses(make_invalid_poses):
    target, tmpl, poses, _, _ = _job(n=2)
    with pytest.raises(ValueError):
        run(
            target,
            tmpl,
            None,
            make_invalid_poses(poses),
            ms=named_score("FLC"),
            search_radius=RADIUS,
        )


def test_empty_poses_return_empty_result():
    target, tmpl, _, _, _ = _job(n=2)
    poses = Poses(
        rotation=np.empty((0, 3, 3), dtype=np.float32),
        translation=np.empty((0, 3), dtype=np.float32),
    )
    result = run(target, tmpl, None, poses, ms=named_score("FLC"), search_radius=RADIUS)
    assert result.poses.translation.shape == (0, 3)
    assert result.poses.rotation.shape == (0, 3, 3)
    assert result.score.shape == (0,)


def test_run_rejects_plan_pose_count_mismatch():
    target, tmpl, poses, geom, _ = _job(n=6)
    with pytest.raises(ValueError):
        run(
            target,
            tmpl,
            np.ones(tmpl.shape, np.float32),
            poses,
            plan_poses(
                8,
                tmpl.shape,
                None,
                search_radius=RADIUS,
                pose_batch=2,
                max_workers=1,
                ms=named_score("FLC"),
            ),
            ms=named_score("FLC"),
            search_radius=RADIUS,
            interp_order=ORDER,
            steps=1,
        )


def test_run_matches_refine_batch():
    target, tmpl, poses, geom, _ = _job()
    ms = named_score("FLC")
    origins, inside, patch_shape = patch_origins(
        np.asarray(poses.translation, dtype=np.float64),
        geom,
        target.shape,
        RADIUS,
        ms,
    )
    assert inside.all(), "the fixture is meant to sit away from every face"

    patches, _ = read_boxes(target, origins, patch_shape)
    local = Poses(
        rotation=np.asarray(poses.rotation, np.float32),
        translation=(np.asarray(poses.translation, np.float64) - origins).astype(
            np.float32
        ),
    )
    spec = Specimen(data=jnp.asarray(tmpl), mask=jnp.ones(tmpl.shape))
    want, want_score, want_keep = refine_batch(
        jnp.asarray(patches),
        spec,
        jax.tree.map(jnp.asarray, local),
        ms,
        anchor_offset(geom),
        ORDER,
        RADIUS,
        steps=STEPS,
    )
    want_translation = np.asarray(want.translation, np.float64) + origins

    result = run(
        target,
        tmpl,
        np.ones(tmpl.shape, np.float32),
        poses,
        plan_poses(
            6,
            tmpl.shape,
            None,
            search_radius=RADIUS,
            pose_batch=2,
            max_workers=1,
            ms=named_score("FLC"),
        ),
        ms=ms,
        search_radius=RADIUS,
        interp_order=ORDER,
        steps=STEPS,
    )
    assert np.allclose(result.poses.translation, want_translation, atol=1e-4)
    assert np.allclose(result.score, np.asarray(want_score), atol=1e-5, equal_nan=True)
    assert np.array_equal(result.success, np.asarray(want_keep))


def test_overhanging_particle_refines_and_flags_padding():
    target, tmpl, poses, geom, _ = _job(n=2)
    edge = np.asarray(poses.translation, dtype=np.float32).copy()
    edge[1] = (1.0, edge[1][1], edge[1][2])
    input_pose = Poses(rotation=poses.rotation, translation=edge)
    result = run(
        target,
        tmpl,
        np.ones(tmpl.shape, np.float32),
        input_pose,
        plan_poses(
            2,
            tmpl.shape,
            None,
            search_radius=RADIUS,
            pose_batch=2,
            max_workers=1,
            ms=named_score("FLC"),
        ),
        ms=named_score("FLC"),
        search_radius=RADIUS,
        interp_order=ORDER,
        steps=STEPS,
    )
    assert list(result.padded) == [False, True]
    assert not np.array_equal(result.poses.translation[1], input_pose.translation[1]), (
        "the edge particle was handed back untouched, so it was never refined"
    )


@pytest.mark.parametrize("outside", [(-30.0, -30.0, -30.0), (100.0, 5.0, 5.0)])
def test_nonoverlapping_patch_skips_refinement(outside):
    target, tmpl, poses, geom, _ = _job(n=2)
    translation = np.asarray(poses.translation, dtype=np.float32).copy()
    translation[1] = outside
    result = run(
        target,
        tmpl,
        np.ones(tmpl.shape, np.float32),
        Poses(rotation=poses.rotation, translation=translation),
        plan_poses(
            2,
            tmpl.shape,
            None,
            search_radius=RADIUS,
            pose_batch=2,
            max_workers=1,
            ms=named_score("FLC"),
        ),
        ms=named_score("CC"),
        search_radius=RADIUS,
        interp_order=ORDER,
        steps=STEPS,
    )
    assert list(result.success) == [True, False]
    assert np.isnan(result.score[1])


def test_zero_search_radius_refines_rotation_only():
    target, tmpl, initial, _, _ = _job(n=2)
    rotation = euler_to_matrix((5.0, 10.0, 0.0)).astype(np.float32)
    poses = Poses(
        rotation=np.repeat(rotation[None], 2, axis=0),
        translation=initial.translation.astype(np.float64) + 1e-8,
    )
    result = run(
        target, tmpl, None, poses, ms=named_score("FLC"), search_radius=0, steps=3
    )

    assert result.success.all()
    assert np.isfinite(result.score).all()
    np.testing.assert_array_equal(result.poses.translation, poses.translation)
    assert not np.allclose(result.poses.rotation, poses.rotation)


def test_small_target_pose_recovered():
    box = 12
    tmpl = blob_template(box, seed=13, ndim=3)
    rng = np.random.default_rng(2)
    target = (tmpl + rng.normal(scale=0.02 * tmpl.std(), size=tmpl.shape)).astype(
        np.float32
    )
    geom = Geometry.build(target.shape, tmpl.shape)

    truth = np.asarray(geom.anchor, dtype=np.float64)
    start = truth + np.array([0.4, -0.3, 0.35])
    poses = Poses(
        rotation=np.eye(3, dtype=np.float32)[None],
        translation=start.astype(np.float32)[None],
    )
    result = run(
        target,
        tmpl,
        np.ones(tmpl.shape, np.float32),
        poses,
        plan_poses(
            1,
            tmpl.shape,
            None,
            search_radius=RADIUS,
            pose_batch=1,
            max_workers=1,
            ms=named_score("FLC"),
        ),
        ms=named_score("FLC"),
        search_radius=2,
        interp_order=ORDER,
        steps=60,
    )
    assert bool(result.padded[0]), "a box filling the target cannot move onto data"
    moved = np.linalg.norm(result.poses.translation[0] - truth)
    assert moved < np.linalg.norm(start - truth), "refinement moved away from the truth"
    assert moved < 0.1


def test_out_of_order_results_placed_by_range(monkeypatch, refinement_kernel):
    from tme.runtime import refine as refine_module

    target, tmpl, poses, geom, _ = _job()
    shared = dict(
        ms=named_score("FLC"),
        search_radius=RADIUS,
        interp_order=ORDER,
        steps=STEPS,
    )
    mask = np.ones(tmpl.shape, np.float32)
    in_order = run(
        target,
        tmpl,
        mask,
        poses,
        plan_poses(
            6,
            tmpl.shape,
            None,
            search_radius=RADIUS,
            pose_batch=2,
            max_workers=1,
            ms=named_score("FLC"),
        ),
        **shared,
    )

    landed_in_order = refine_module.stream

    def backwards(units, ring, launch, prepare):
        yield from reversed(list(landed_in_order(units, ring, launch, prepare)))

    monkeypatch.setattr(refine_module, "stream", backwards)
    reversed_landing = run(
        target,
        tmpl,
        mask,
        poses,
        plan_poses(
            6,
            tmpl.shape,
            None,
            search_radius=RADIUS,
            pose_batch=2,
            max_workers=1,
            ms=named_score("FLC"),
        ),
        **shared,
    )

    assert len(refinement_kernel) == 6
    assert np.isfinite(in_order.score).all()
    assert not np.array_equal(in_order.poses.translation, poses.translation)
    np.testing.assert_array_equal(
        reversed_landing.poses.translation, in_order.poses.translation
    )
    np.testing.assert_array_equal(reversed_landing.score, in_order.score)
    # Particles converging onto one answer would pass however the chunks were placed.
    spread = np.linalg.norm(
        in_order.poses.translation - in_order.poses.translation[0], axis=1
    )
    assert spread.max() > 0.1


def test_empty_plan_preserves_poses():
    target, tmpl, poses, geom, _ = _job(n=1)
    result = run(
        target,
        tmpl,
        np.ones(tmpl.shape, np.float32),
        poses,
        PosePlan(chunks=(), n_poses=1, pose_batch=1, schedule=Schedule(1, 1)),
        ms=named_score("FLC"),
        search_radius=RADIUS,
    )
    assert not result.success.any()
    assert np.isnan(result.score).all()
    np.testing.assert_array_equal(result.poses.translation, poses.translation)
    np.testing.assert_array_equal(result.poses.rotation, poses.rotation)


def test_specimen_placed_once_per_device(monkeypatch, refinement_kernel):
    from tme.runtime import refine as refine_module

    built = []
    original = refine_module.Specimen

    def counted(*args, **kwargs):
        built.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(refine_module, "Specimen", counted)

    target, tmpl, poses, geom, _ = _job()
    run(
        target,
        tmpl,
        np.ones(tmpl.shape, np.float32),
        poses,
        plan_poses(
            6,
            tmpl.shape,
            None,
            search_radius=RADIUS,
            pose_batch=2,
            max_workers=1,
            ms=named_score("FLC"),
        ),
        ms=named_score("FLC"),
        search_radius=RADIUS,
        interp_order=ORDER,
        steps=STEPS,
        devices=jax.devices()[:1],
    )
    assert len(built) == 1, "one placement per device, not one per chunk"


def _probe_translations(geom, target_shape, search_radius):
    margins, shape = spatial.patch_shape(geom.template_shape, search_radius)
    base = np.asarray(margins, dtype=np.float64) + np.asarray(
        anchor_offset(geom), dtype=np.float64
    )
    hi = target_shape[0] - shape[0]
    # The last two put the box itself outside the target, which patch_origins flags.
    wants = [
        (5, 5, 5),
        (0, 0, 0),
        (hi, hi, hi),
        (-1, 5, 5),
        (hi + 1, 5, 5),
        (-margins[0] - 1, 5, 5),
        (hi + margins[0] + shape[0], 5, 5),
    ]
    exact = np.array([np.asarray(w, dtype=np.float64) + base for w in wants])

    return np.concatenate([exact, exact[:1] + 0.5])


def test_patch_origins_preserves_outside_origins():
    target, tmpl, _ = planted_target((40,) * 3, 10, seed=4, noise=0.02)
    geom = Geometry.build(target.shape, tmpl.shape)
    margins, shape = spatial.patch_shape(tmpl.shape, RADIUS)

    translations = _probe_translations(geom, target.shape, RADIUS)
    origins, inside, patch_shape = patch_origins(
        translations, geom, target.shape, RADIUS, named_score("FLC")
    )

    wants = np.rint(translations - np.asarray(anchor_offset(geom), np.float64)).astype(
        np.int64
    ) - np.asarray(margins, np.int64)

    corner = wants + np.asarray(margins, np.int64)
    want_inside = np.all(
        (corner - RADIUS >= 0)
        & (
            corner + np.asarray(tmpl.shape, np.int64) + RADIUS
            <= np.asarray(target.shape)
        ),
        axis=-1,
    )

    np.testing.assert_array_equal(origins, wants)
    np.testing.assert_array_equal(inside, want_inside)
    assert inside.any() and not inside.all(), "both sides of the flag must be covered"
    assert patch_shape == shape


def test_patch_origins_accepts_oversized_patch():
    geom = Geometry.build((20,) * 3, (20,) * 3)
    origins, inside, shape = patch_origins(
        np.asarray(geom.anchor, np.float64)[None],
        geom,
        (20,) * 3,
        RADIUS,
        named_score("FLC"),
    )
    assert any(s > 20 for s in shape), (
        "the fixture no longer exercises an oversized patch"
    )
    assert not inside.any()
    assert np.all(origins < 0), (
        "the patch has to start before the target to be centered"
    )


def test_run_pairs_each_patch_with_its_own_pose():
    box, shape = 8, (56, 54, 52)
    template = blob_template(box, seed=5, ndim=3)
    rng = np.random.default_rng(11)
    target = rng.normal(size=shape).astype(np.float32) * 0.05

    corners = [(12, 12, 12), (12, 12, 32), (12, 32, 12), (32, 12, 12)]
    angles = [(0.0, 0.0, 0.0), (0.0, 35.0, 0.0), (35.0, 20.0, 0.0), (0.0, -35.0, 0.0)]
    rotations = euler_to_matrix(np.asarray(angles), seq="ZYZ")
    for corner, rotation in zip(corners, rotations):
        planted = np.asarray(rotate(jnp.asarray(template), jnp.asarray(rotation), 3))
        target[tuple(slice(c, c + box) for c in corner)] += planted

    geom = Geometry.build(target.shape, template.shape)
    truth = np.array([np.add(c, geom.anchor) for c in corners], dtype=np.float64)
    starts = truth + np.array(
        [[0.4, -0.3, 0.2], [-0.3, 0.4, -0.2], [0.2, 0.3, -0.4], [-0.4, -0.2, 0.3]]
    )
    poses = Poses(
        rotation=rotations.astype(np.float32),
        translation=starts.astype(np.float32),
    )

    result = run(
        target,
        template,
        np.ones(template.shape, np.float32),
        poses,
        plan_poses(
            4,
            template.shape,
            None,
            search_radius=RADIUS,
            pose_batch=2,
            max_workers=1,
            ms=named_score("FLC"),
        ),
        ms=named_score("FLC"),
        search_radius=2,
        interp_order=3,
        steps=80,
    )
    got = result.poses.translation
    rotated = result.poses.rotation
    assert np.all(result.success)
    # Measured on this fixture, 0.011 correct against 0.57 mispaired.
    for index in range(4):
        assert np.linalg.norm(got[index] - truth[index]) < 0.5, index
        assert np.abs(rotated[index] - rotations[index]).max() < 0.05, index


def test_refinement_skips_whole_target_placement(refinement_kernel):
    target, tmpl, poses, geom, _ = _job()
    seen = []

    class Recording:
        def __init__(self, data):
            self._data = data
            self.shape = data.shape

        def __getitem__(self, region):
            seen.append(tuple(s.stop - s.start for s in region))
            return self._data[region]

    run(
        Recording(target),
        tmpl,
        np.ones(tmpl.shape, np.float32),
        poses,
        plan_poses(
            6,
            tmpl.shape,
            None,
            search_radius=RADIUS,
            pose_batch=2,
            max_workers=1,
            ms=named_score("FLC"),
        ),
        ms=named_score("FLC"),
        search_radius=RADIUS,
        interp_order=ORDER,
        steps=STEPS,
    )
    assert seen, "the target was never read, so nothing was scored against it"
    assert all(extents != target.shape for extents in seen)


def test_run_inverts_and_filters_each_patch():
    target, tmpl, poses, geom, _ = _job()
    from tme.filters.bandpass import BandPassReconstructed
    from tme.filters.compose import Compose

    filt = Compose([BandPassReconstructed(lowpass=8.0, spacing=1.0)])

    shared = dict(
        ms=named_score("FLC"),
        search_radius=RADIUS,
        interp_order=ORDER,
        steps=STEPS,
    )
    mask = np.ones(tmpl.shape, np.float32)
    inverted = run(
        target,
        tmpl,
        mask,
        poses,
        plan_poses(
            6,
            tmpl.shape,
            None,
            search_radius=RADIUS,
            pose_batch=2,
            max_workers=1,
            ms=named_score("FLC"),
        ),
        invert_target=True,
        target_filter=filt,
        **shared,
    )
    plain = run(
        -target,
        tmpl,
        mask,
        poses,
        plan_poses(
            6,
            tmpl.shape,
            None,
            search_radius=RADIUS,
            pose_batch=2,
            max_workers=1,
            ms=named_score("FLC"),
        ),
        target_filter=filt,
        **shared,
    )
    np.testing.assert_allclose(inverted.score, plain.score, atol=1e-5, equal_nan=True)


def test_target_mask_cropped_for_kernel():
    box, shape = 8, (72, 72, 72)
    template = blob_template(box, seed=5, ndim=3)
    rng = np.random.default_rng(11)
    target = rng.normal(size=shape).astype(np.float32) * 0.05

    corners = [(34, 34, 34), (10, 10, 50)]
    for corner in corners:
        target[tuple(slice(c, c + box) for c in corner)] += template

    geom = Geometry.build(target.shape, template.shape)
    truth = np.array([np.add(c, geom.anchor) for c in corners], dtype=np.float64)
    poses = Poses(
        rotation=np.repeat(np.eye(3, dtype=np.float32)[None], 2, axis=0),
        translation=truth.astype(np.float32),
    )

    origins, inside, patch_shape = patch_origins(
        truth, geom, target.shape, RADIUS, named_score("MCC")
    )
    assert inside.all(), "fixture must sit clear of every face"

    # Both patches and the one a zero-origin mutant would read must be disjoint.
    regions = [
        tuple(slice(int(o), int(o) + s) for o, s in zip(origin, patch_shape))
        for origin in origins
    ] + [tuple(slice(0, s) for s in patch_shape)]

    def disjoint(a, b):
        return any(x.stop <= y.start or y.stop <= x.start for x, y in zip(a, b))

    assert all(
        disjoint(regions[i], regions[j])
        for i in range(len(regions))
        for j in range(i + 1, len(regions))
    ), "particle patches and the zero-origin patch must not overlap"

    feature = np.ones(target.shape, np.float32)
    center = tuple(o + s // 2 for o, s in zip(origins[0], patch_shape))
    feature[tuple(slice(c - 3, c + 3) for c in center)] = 0.3

    shared = dict(
        ms=named_score("MCC"),
        search_radius=RADIUS,
        interp_order=ORDER,
        steps=STEPS,
    )
    mask = np.ones(template.shape, np.float32)

    scores = []
    for target_mask in (np.ones(target.shape, np.float32), feature):
        result = run(
            target,
            template,
            mask,
            poses,
            plan_poses(
                2,
                template.shape,
                None,
                search_radius=RADIUS,
                pose_batch=2,
                max_workers=1,
                ms=named_score("FLC"),
            ),
            target_mask=target_mask,
            **shared,
        )
        scores.append(result.score)

    assert np.all(np.isfinite(scores[0])) and np.all(np.isfinite(scores[1]))
    assert not np.isclose(scores[0][0], scores[1][0], atol=1e-5), (
        "particle 0's target mask never reached its own patch"
    )
    assert np.isclose(scores[0][1], scores[1][1], atol=1e-5), (
        "particle 1's score moved from a feature outside its own patch, which is "
        "what cutting every mask from the wrong origin would do"
    )


@pytest.mark.parametrize("name,masked", [("FLC", False), ("MCC", True)])
def test_patches_mirror_past_the_target_edge(name, masked):
    tmpl = blob_template(12, seed=13, ndim=3)
    rng = np.random.default_rng(2)
    target = (
        50.0 + tmpl + rng.normal(scale=0.02 * tmpl.std(), size=tmpl.shape)
    ).astype(np.float32)
    mask = (rng.random(target.shape) > 0.3).astype(np.float32) if masked else None
    margin = 12
    anchor = np.asarray(Geometry.build(target.shape, tmpl.shape).anchor, np.float32)

    def mirror(volume):
        return None if volume is None else np.pad(volume, margin, mode="symmetric")

    def score(volume, mask, shift):
        poses = Poses(
            rotation=np.eye(3, dtype=np.float32)[None],
            translation=anchor[None] + shift,
        )
        result = run(
            volume,
            tmpl,
            np.ones(tmpl.shape, np.float32),
            poses,
            plan_poses(
                1,
                tmpl.shape,
                None,
                search_radius=RADIUS,
                pose_batch=1,
                max_workers=1,
                ms=named_score(name),
            ),
            ms=named_score(name),
            search_radius=2,
            interp_order=ORDER,
            steps=STEPS,
            target_mask=mask,
        )
        return bool(result.padded[0]), float(result.score[0])

    padded, edge = score(target, mask, 0)
    inside, reference = score(mirror(target), mirror(mask), margin)

    assert padded and not inside
    assert edge == pytest.approx(reference, rel=1e-5)


def _spread_along_the_beam(poses, heights):
    """Moved along z, since a shift along the tilt axis changes no tilt's defocus."""
    translation = np.asarray(poses.translation, np.float64).copy()
    translation[:, 2] = heights
    return Poses(rotation=poses.rotation, translation=translation.astype(np.float32))


def _positions(target, poses):
    center = np.asarray(target.shape, np.float64) // 2
    return {"centered_position": np.asarray(poses.translation, np.float64) - center}


def _tilt_chain():
    from tme.filters.compose import Compose
    from tme.filters.ctf import CTF
    from tme.filters.reconstruction import ReconstructFromTilt
    from tme.io.tilts import TiltGeometry

    tilts = TiltGeometry(angles=np.linspace(-40, 40, 5), tilt_axis="x", beam="z")
    return Compose(
        [
            CTF(
                defocus=tuple(np.full(5, 30000.0)),
                spacing=2.0,
                geometry=tilts,
                correction_mode="phase-flip",
            ),
            ReconstructFromTilt(geometry=tilts),
        ]
    )


# One chunk of four makes a stack that is secretly constant visible.
@pytest.mark.parametrize("pose_batch", [4, 2], ids=["one chunk", "two chunks"])
def test_positioned_filter_evaluated_per_particle_chunk(
    monkeypatch, refinement_kernel, pose_batch
):
    import tme.runtime.refine as refine_module

    target, tmpl, poses, geom, _ = _job(n=4)
    poses = _spread_along_the_beam(poses, [10.0, 15.0, 20.0, 25.0])

    seen = []
    original = refine_module.stacked_filter

    def spy(chain, shape):
        stack = original(chain, shape)

        def stacked(args):
            out = stack(args)
            seen.append((len(out), np.asarray(out)))
            return out

        return stacked

    monkeypatch.setattr(refine_module, "stacked_filter", spy)

    run(
        target,
        tmpl,
        np.ones(tmpl.shape, np.float32),
        poses,
        plan_poses(
            4,
            tmpl.shape,
            None,
            search_radius=RADIUS,
            pose_batch=pose_batch,
            max_workers=1,
            ms=named_score("FLC"),
        ),
        ms=named_score("FLC"),
        search_radius=RADIUS,
        interp_order=1,
        steps=STEPS,
        template_filter=_tilt_chain(),
        particle_args=_positions(target, poses),
    )

    n_chunks = 4 // pose_batch
    assert len(seen) == n_chunks, (
        "a position dependent chain must go through stacked_filter"
    )
    assert [n for n, _ in seen] == [pose_batch] * n_chunks
    stacked = np.concatenate([rows for _, rows in seen])
    assert len(stacked) == 4
    assert np.abs(stacked[0] - stacked[-1]).max() > 1e-3
    assert len(refinement_kernel) == n_chunks
    for call, (_, expected) in zip(refinement_kernel, seen):
        np.testing.assert_array_equal(call["spec"].filter, expected)


def test_static_filter_evaluated_once_per_run(monkeypatch, refinement_kernel):
    import tme.runtime.refine as refine_module
    from tme.filters.bandpass import BandPassReconstructed
    from tme.filters.compose import Compose

    target, tmpl, poses, geom, _ = _job(n=4)
    chain = Compose([BandPassReconstructed(lowpass=8.0, spacing=1.0)])

    calls = []

    def refuse(*args, **kwargs):
        calls.append(args)
        raise AssertionError("a bandpass does not vary per particle")

    monkeypatch.setattr(refine_module, "stacked_filter", refuse)

    run(
        target,
        tmpl,
        np.ones(tmpl.shape, np.float32),
        poses,
        plan_poses(
            4,
            tmpl.shape,
            None,
            search_radius=RADIUS,
            pose_batch=2,
            max_workers=1,
            ms=named_score("FLC"),
        ),
        ms=named_score("FLC"),
        search_radius=RADIUS,
        interp_order=1,
        steps=STEPS,
        template_filter=chain,
    )

    assert not calls


def test_particle_independent_filter_evaluated_once(monkeypatch, refinement_kernel):
    import tme.runtime.refine as refine_module

    target, tmpl, poses, geom, _ = _job(n=4)
    poses = _spread_along_the_beam(poses, [10.0, 15.0, 20.0, 25.0])

    def fail(*args, **kwargs):
        raise AssertionError("stacked_filter was reached without particle_args")

    monkeypatch.setattr(refine_module, "stacked_filter", fail)

    result = run(
        target,
        tmpl,
        np.ones(tmpl.shape, np.float32),
        poses,
        plan_poses(
            4,
            tmpl.shape,
            None,
            search_radius=RADIUS,
            pose_batch=4,
            max_workers=1,
            ms=named_score("FLC"),
        ),
        ms=named_score("FLC"),
        search_radius=RADIUS,
        interp_order=1,
        steps=STEPS,
        template_filter=_tilt_chain(),
    )

    assert len(result.score) == 4
    assert len(refinement_kernel) == 1
    assert refinement_kernel[0]["spec"].filter is not None


def test_missing_template_mask_defaults_to_box():
    target, tmpl, poses, geom, _ = _job(n=1)
    shared = dict(
        ms=named_score("FLC"),
        search_radius=RADIUS,
        interp_order=ORDER,
        steps=1,
    )

    without = run(
        target,
        tmpl,
        None,
        poses,
        plan_poses(
            1,
            tmpl.shape,
            None,
            search_radius=RADIUS,
            pose_batch=1,
            max_workers=1,
            ms=named_score("FLC"),
        ),
        **shared,
    )
    boxed = run(
        target,
        tmpl,
        np.ones(tmpl.shape, np.float32),
        poses,
        plan_poses(
            1,
            tmpl.shape,
            None,
            search_radius=RADIUS,
            pose_batch=1,
            max_workers=1,
            ms=named_score("FLC"),
        ),
        **shared,
    )

    assert without.success.all()
    assert np.array_equal(without.success, boxed.success)
    assert np.allclose(without.score, boxed.score, atol=1e-6)
    assert np.allclose(without.poses.translation, boxed.poses.translation, atol=1e-6)


@pytest.mark.parametrize(
    "target_shape, template_shape",
    [((10, 24, 24), (12, 8, 8)), ((9, 24, 24), (13, 8, 8))],
)
def test_oversized_template_refines_from_center(target_shape, template_shape):
    rng = np.random.default_rng(3)
    blob = rng.normal(size=(5, 5, 5)).astype(np.float32)
    template = np.zeros(template_shape, np.float32)
    a = np.array(template_shape) // 2
    template[tuple(slice(c - 2, c + 3) for c in a)] = blob
    centre = np.array([target_shape[0] // 2, 12, 11])
    target = 0.01 * rng.normal(size=target_shape).astype(np.float32)
    target[tuple(slice(c - 2, c + 3) for c in centre)] += blob

    result = run(
        target,
        template,
        np.ones_like(template),
        Poses(rotation=np.eye(3)[None], translation=centre[None].astype(np.float32)),
        ms=named_score("FLCSphericalMask"),
        search_radius=3,
    )
    np.testing.assert_allclose(result.poses.translation[0], centre, atol=0.05)


def test_spectral_refinement_recovers_particle_position():
    target, tmpl, poses, geom, offset = _job()
    result = run(target, tmpl, None, poses, ms=named_score("GCC"), search_radius=RADIUS)
    truth = np.add(offset, geom.anchor)
    assert result.success.all()
    assert np.all(np.linalg.norm(result.poses.translation - truth, axis=1) < 0.05)


def test_spectral_zero_region_preserves_start_pose():
    target, tmpl, poses, geom, offset = _job(n=2)
    truth = np.add(offset, geom.anchor)
    axis = int(np.argmax(np.minimum(truth, np.asarray(target.shape) - truth)))
    far = truth.copy()
    far[axis] += 9 if truth[axis] < 16 else -9
    translation = np.asarray(poses.translation).copy()
    translation[1] = far
    particle = tuple(slice(o, o + 8) for o in offset)
    kept = target[particle].copy()
    centre = far.astype(int)
    target[tuple(slice(c - 5, c + 5) for c in centre)] = 0
    target[particle] = kept

    grid = (
        np.indices(tmpl.shape) - (np.asarray(tmpl.shape)[:, None, None, None] - 1) / 2
    )
    window = (np.linalg.norm(grid, axis=0) <= 3.5).astype(np.float32)
    result = run(
        target,
        tmpl,
        window,
        Poses(rotation=poses.rotation, translation=translation),
        ms=named_score("GCC"),
        search_radius=RADIUS,
    )
    assert result.success[0]
    np.testing.assert_array_equal(result.poses.translation[1], translation[1])
    np.testing.assert_array_equal(result.poses.rotation[1], poses.rotation[1])


@pytest.mark.parametrize("field", ["rotation", "translation", "score"])
def test_nonfinite_refinement_reported_failed(monkeypatch, field):
    target, tmpl, poses, _, _ = _job(n=2)

    def kernel(patches, spec, start, *args, **kwargs):
        rotation = np.array(start.rotation)
        translation = np.array(start.translation)
        score = np.ones(len(translation), np.float32)
        arrays = {"rotation": rotation, "translation": translation, "score": score}
        arrays[field][1] = np.nan
        out = Poses(rotation=rotation, translation=translation)
        return out, score, np.ones(len(translation), bool)

    monkeypatch.setattr(refine_module, "_refine_chunk", kernel)
    result = run(
        target, tmpl, None, poses, ms=named_score("GCC"), search_radius=RADIUS, steps=1
    )
    assert result.success.tolist() == [True, False]
    assert np.isfinite(result.poses.rotation).all()
    assert np.isfinite(result.poses.translation).all()
