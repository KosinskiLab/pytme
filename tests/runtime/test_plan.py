"""
Tests for target planning.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from functools import partial

import numpy as np
import pytest

from tme._testing.fixtures import named_score
from tme.core.geometry import Geometry, target_padding
from tme.core.reducer.aggregation import max_over_rotations
from tme.runtime.memory import target_chunk_bytes
from tme.runtime.plan import (
    PoseChunk,
    TargetChunk,
    TargetPlan,
    plan_poses,
    plan_target,
    pose_slices,
)
from tme.runtime.schedule import compute_schedule

# Nothing cubic, so an axis-order bug or a margin on the wrong axis shows.
TARGET, TEMPLATE = (99, 80, 65), (12, 10, 8)

# Enough boxes to have interior faces.
SPLIT_BUDGET = 8 << 20


def _in_slice(box):
    return tuple(slice(s, s + n) for s, n in zip(box.start, box.shape))


def _plan(**kwargs) -> TargetPlan:
    return plan_target(
        TARGET, TEMPLATE, budget=SPLIT_BUDGET, ms=named_score("FLC"), **kwargs
    )


def _covered(shape, boxes):
    seen = np.zeros(shape, np.int32)
    for box in boxes:
        seen[_in_slice(box)] += 1
    return seen


def test_fitting_target_planned_whole():
    plan = plan_target(TARGET, TEMPLATE, budget=1 << 30, ms=named_score("FLC"))
    assert len(plan.chunks) == 1
    assert plan.chunks[0].shape == TARGET
    assert plan.chunks[0].start == (0,) * 3
    assert plan.pad_target is False


def test_buckets_preserve_chunk_geometry():
    plan = _plan(pad_target=False)
    for geom, chunks in plan.buckets.items():
        assert isinstance(geom, Geometry)
        assert geom.pad_target is plan.pad_target
        assert all(chunk.shape == geom.target_shape for chunk in chunks)


def test_split_always_padded():
    plan = _plan(pad_target=False)
    assert len(plan.chunks) > 1
    assert plan.pad_target is True


def test_multiple_supplied_regions_padded():
    one = plan_target(
        TARGET,
        TEMPLATE,
        1 << 30,
        regions=[tuple(slice(0, n, 1) for n in TARGET)],
        ms=named_score("FLC"),
    )
    assert one.pad_target is False
    halves = plan_target(
        TARGET,
        TEMPLATE,
        1 << 30,
        regions=[
            (slice(0, 50), slice(0, 80), slice(0, 65)),
            (slice(49, 99), slice(0, 80), slice(0, 65)),
        ],
        ms=named_score("FLC"),
    )
    assert halves.pad_target is True


def test_plan_target_rejects_strided_regions():
    with pytest.raises(ValueError):
        _plan(regions=[(slice(0, 50, 2), slice(0, 80), slice(0, 65))])


def test_boxes_cover_target():
    plan = _plan()
    assert len(plan.chunks) > 1, "a plan of one box cannot leave a gap"
    assert _covered(TARGET, plan.chunks).min() >= 1


def test_plan_boxes_overlap():
    assert _covered(TARGET, _plan(pad_target=True).chunks).max() > 1


def test_boundary_boxes_preserve_shape():
    plan = _plan()
    shapes = {box.shape for box in plan.chunks}
    assert len(shapes) == 1, "one shape per bucket is what one compilation buys"

    for box in plan.chunks:
        assert all(s >= 0 for s in box.start)
        assert all(s + n <= m for s, n, m in zip(box.start, box.shape, TARGET))

    # A plan where no box had to move would pass whatever happens at the border.
    slid = [
        box
        for box in plan.chunks
        if any(s > 0 and s + n == m for s, n, m in zip(box.start, box.shape, TARGET))
    ]
    assert slid, "no box reached the far boundary"


def test_oversized_box_clamped_to_target():
    plan = plan_target((40, 300), (16, 16), budget=1 << 30, ms=named_score("FLC"))
    assert plan.chunks[0].shape[0] == 40


def test_concurrent_boxes_fit_budget():
    shape, template, budget = (300, 200, 160), (24, 20, 16), 32 << 20
    plan = plan_target(
        shape,
        template,
        budget=budget,
        reducer=max_over_rotations,
        max_workers=2,
        ms=named_score("FLC"),
    )
    assert len(plan.chunks) > 1

    estimate = partial(
        target_chunk_bytes,
        ms=named_score("FLC"),
        reducer=max_over_rotations,
        rotation_batch=1,
    )
    assert _peak(plan.geometries, estimate) <= budget


@pytest.mark.parametrize("spare", [0, -1])
def test_budget_uses_largest_region_per_device(spare):
    big = tuple(slice(0, 200) for _ in range(3))
    small = tuple(slice(0, 40) for _ in range(3))
    estimate = partial(
        target_chunk_bytes, ms=named_score("FLC"), reducer=None, rotation_batch=1
    )
    budget = estimate(Geometry.build((200,) * 3, (32,) * 3, pad_target=True)) + spare
    plan = partial(
        plan_target,
        (256, 256, 256),
        (32, 32, 32),
        budget=budget,
        regions=[big, small],
        ms=named_score("FLC"),
        max_workers=2,
        pad_target=True,
    )
    if spare < 0:
        with pytest.raises(ValueError):
            plan()
    else:
        assert len(plan().chunks) == 2


def test_insufficient_budget_raises():
    with pytest.raises(ValueError):
        plan_target(TARGET, TEMPLATE, budget=1 << 10, ms=named_score("FLC"))


def _sparse_mask():
    shape = (192, 160, 128)
    mask = np.zeros(shape, bool)
    corners = [(4, 4, 4), (140, 6, 8), (10, 110, 80), (120, 100, 70)]
    extents = [(40, 40, 40), (44, 41, 39), (33, 35, 34), (38, 42, 36)]
    for corner, extent in zip(corners, extents):
        mask[tuple(slice(c, c + e) for c, e in zip(corner, extent))] = True
    return mask, shape


def test_plan_preserves_subdivide_schedule():
    mask, shape = _sparse_mask()
    boxes = compute_schedule(
        geom=Geometry.build(shape, (16,) * 3, pad_target=True),
        estimate_bytes=partial(target_chunk_bytes, ms=named_score("FLC")),
        max_workers=1,
        max_memory=int(8e9),
        mask=mask,
        min_box_size=8,
        # Below the default saturation floor the solver returns one bounding box.
        n_sat=64000,
    )[0]
    assert len(boxes) == 4

    plan = plan_target(
        shape, (16,) * 3, budget=8 << 30, regions=boxes, ms=named_score("FLC")
    )
    uniform = plan_target(shape, (16,) * 3, budget=8 << 30, ms=named_score("FLC"))
    read = sum(int(np.prod(box.shape)) for box in plan.chunks)
    whole = sum(int(np.prod(box.shape)) for box in uniform.chunks)
    assert read < whole / 3

    for box, region in zip(plan.chunks, boxes):
        held = np.zeros(shape, bool)
        held[_in_slice(box)] = True
        wanted = np.zeros(shape, bool)
        wanted[tuple(region)] = True
        assert np.array_equal(held & wanted, wanted)


# One large region and three small ones of distinct extent that share a rung, so
# padding them all to the largest is measurably wrong.
SPARSE_SHAPE = (256, 224, 192)
SPARSE_BOXES = [
    (slice(10, 120), slice(10, 106), slice(10, 114)),
    (slice(180, 210), slice(20, 52), slice(20, 51)),
    (slice(190, 221), slice(150, 181), slice(30, 62)),
    (slice(60, 89), slice(170, 201), slice(140, 170)),
]


@pytest.mark.parametrize("max_workers", [1, 2, 4, 8])
def test_single_box_shares_poses_across_workers(max_workers):
    box = [tuple(slice(0, 128) for _ in range(3))]
    plan = plan_target(
        (256, 256, 256),
        (48, 48, 48),
        budget=64 << 30,
        regions=box,
        ms=named_score("FLC"),
        max_workers=max_workers,
        pad_target=True,
    )
    assert plan.schedule == (1, max_workers)


def test_divisible_supplied_boxes_use_all_workers():
    boxes = [
        tuple(slice(o, o + 128) for o in corner)
        for corner in [(0, 0, 0), (128, 0, 0), (0, 128, 0), (128, 128, 0)]
    ]
    plan = plan_target(
        (256, 256, 256),
        (48, 48, 48),
        budget=64 << 30,
        regions=boxes,
        ms=named_score("FLC"),
        max_workers=4,
        pad_target=True,
    )
    assert plan.schedule == (4, 1)


def test_unequal_boxes_budgeted_by_largest():
    big = tuple(slice(0, 200) for _ in range(3))
    small = tuple(slice(0, 64) for _ in range(3))
    plan = plan_target(
        (256, 256, 256),
        (32, 32, 32),
        budget=64 << 30,
        regions=[big] + [small] * 4,
        ms=named_score("FLC"),
        max_workers=4,
        pad_target=True,
    )
    assert plan.schedule == (4, 1)


def test_equal_boxes_balance_unit_count():
    small = tuple(slice(0, 64) for _ in range(3))
    plan = plan_target(
        (256, 256, 256),
        (32, 32, 32),
        budget=64 << 30,
        regions=[small] * 5,
        ms=named_score("FLC"),
        max_workers=4,
        pad_target=True,
    )
    assert plan.schedule == (1, 4)
    assert (len(plan.chunks) * plan.schedule[1]) % 4 == 0


def test_supplied_boxes_keep_individual_shapes():
    plan = plan_target(
        SPARSE_SHAPE,
        (16,) * 3,
        budget=8 << 30,
        regions=SPARSE_BOXES,
        ms=named_score("FLC"),
    )
    read = sum(int(np.prod(box.shape)) for box in plan.chunks)
    largest = max(int(np.prod(box.shape)) for box in plan.chunks)
    assert read < len(plan.chunks) * largest / 2


def test_supplied_boxes_may_overlap():
    shape = (96, 80, 64)
    boxes = [
        (slice(0, 64), slice(0, 80), slice(0, 64)),
        (slice(32, 96), slice(0, 80), slice(0, 64)),
    ]
    plan = plan_target(
        shape, (8,) * 3, budget=8 << 30, regions=boxes, ms=named_score("FLC")
    )
    assert len(plan.chunks) == 2
    assert len({box.shape for box in plan.chunks}) == 1
    assert [box.start[0] for box in plan.chunks] == [0, 32]


def test_boxes_outside_target_rejected():
    boxes = [(slice(0, 40), slice(0, 40), slice(0, 96))]
    with pytest.raises(ValueError):
        plan_target(
            (96, 80, 64), (8,) * 3, budget=8 << 30, regions=boxes, ms=named_score("FLC")
        )


def test_rank_mismatch_raises():
    with pytest.raises(ValueError):
        plan_target((96, 80, 64), (8, 8), budget=8 << 30, ms=named_score("FLC"))


@pytest.mark.parametrize("start", [(0, 0), (0, 0, 0, 0)])
def test_region_start_must_match_target_rank(start: tuple[int, ...]):
    with pytest.raises(ValueError):
        plan_target(
            (8, 8, 8),
            (2, 2, 2),
            None,
            regions=[tuple(slice(s, s + 4) for s in start)],
            ms=named_score("FLC"),
        )


def test_plan_accepts_2d_targets():
    shape, template = (320, 256), (24, 16)
    plan = plan_target(shape, template, budget=1 << 20, ms=named_score("FLC"))
    assert len(plan.chunks) > 1
    assert _covered(shape, plan.chunks).min() >= 1


@pytest.mark.parametrize(
    "start, shape",
    [
        ((10, 10, 10), (10, 10, 10)),
        ((0, 0, 0), (10, 10, 10)),
        ((30, 40, 50), (10, 10, 10)),
        ((0, 0, 0), (40, 50, 60)),
    ],
)
@pytest.mark.parametrize("context", [((3, 4, 5), (2, 3, 4)), ((0, 0, 0), (0, 0, 0))])
def test_box_context_reflects_at_target_edge(start, shape, context):
    from tme.runtime.match import _read

    target_shape = (40, 50, 60)
    target = np.arange(np.prod(target_shape), dtype=np.float32).reshape(target_shape)
    low, high = context
    # 0.3.4 pads with numpy's symmetric mode, repeating the edge voxel.
    mirrored = np.pad(target, tuple(zip(low, high)), mode="symmetric")
    window = tuple(
        slice(s, s + n + a + b) for s, n, a, b in zip(start, shape, low, high)
    )

    got = _read(target, TargetChunk(shape=shape, start=start), context)
    np.testing.assert_array_equal(got, mirrored[window])


def test_plan_preserves_box_context():
    plan = plan_target(
        TARGET, TEMPLATE, SPLIT_BUDGET, pad_target=True, ms=named_score("FLC")
    )
    assert plan.context == target_padding(TEMPLATE, True)

    unpadded = plan_target(
        TARGET, TEMPLATE, 1 << 30, pad_target=False, ms=named_score("FLC")
    )
    assert unpadded.context == target_padding(TEMPLATE, False)


@pytest.mark.parametrize("rotation_batch", [0, -1])
def test_target_plan_rejects_invalid_rotation_batch(rotation_batch):
    with pytest.raises(ValueError):
        plan_target(
            TARGET,
            TEMPLATE,
            SPLIT_BUDGET,
            rotation_batch=rotation_batch,
            ms=named_score("FLC"),
        )


def test_rotation_batch_fills_spare_memory():
    ms = named_score("FLC")
    cost = partial(
        target_chunk_bytes, Geometry.build(TARGET, TEMPLATE), ms=ms, reducer=None
    )
    budget = (cost(rotation_batch=3) + cost(rotation_batch=4)) // 2

    single = plan_target(TARGET, TEMPLATE, budget, ms=ms)
    plan = plan_target(TARGET, TEMPLATE, budget, rotation_batch=16, ms=ms)
    assert len(single.chunks) == 1 and plan.chunks == single.chunks
    assert (single.rotation_batch, plan.rotation_batch) == (1, 3)

    assert (
        plan_target(TARGET, TEMPLATE, budget, rotation_batch=2, ms=ms).rotation_batch
        == 2
    )
    assert (
        plan_target(TARGET, TEMPLATE, None, rotation_batch=16, ms=ms).rotation_batch
        == 16
    )


def test_plan_uses_scheduled_boxes():
    split, _ = compute_schedule(
        geom=Geometry.build(TARGET, TEMPLATE),
        max_memory=SPLIT_BUDGET,
        max_workers=1,
        estimate_bytes=partial(
            target_chunk_bytes, ms=named_score("FLC"), reducer=None, rotation_batch=1
        ),
    )
    plan = plan_target(TARGET, TEMPLATE, SPLIT_BUDGET, ms=named_score("FLC"))

    want = sorted(tuple(s.stop - s.start for s in box) for box in split)
    assert sorted(box.shape for box in plan.chunks) == want


class TestBoxCenteredPosition:
    def test_full_target_box_centered(self):
        target = (64, 48, 32)
        box = TargetChunk(shape=target, start=(0, 0, 0))
        assert box.centered_position(target) == (0, 0, 0)

    def test_corner_box_offset_is_half_target(self):
        target = (64, 64, 64)
        box = TargetChunk(shape=(32, 32, 32), start=(0, 0, 0))
        assert box.centered_position(target) == (-16, -16, -16)

    def test_far_box_opposite_offset(self):
        target = (64, 64, 64)
        box = TargetChunk(shape=(32, 32, 32), start=(32, 32, 32))
        assert box.centered_position(target) == (16, 16, 16)

    def test_centered_position_uses_output_region(self):
        box = TargetChunk(shape=(16, 16, 16), start=(24, 24, 24))
        assert box.centered_position((64, 64, 64)) == (0, 0, 0)


def test_pose_slices_match_chunk_poses():
    from tme.runtime.plan import PoseChunk, plan_poses, pose_slices

    # A batch of two forces five chunks where the four devices alone would ask for four.
    by_parts = pose_slices(10, 5)
    by_batch = plan_poses(
        10,
        (8, 8, 8),
        None,
        search_radius=2,
        pose_batch=2,
        max_workers=4,
        ms=named_score("FLC"),
    ).chunks
    assert by_parts == by_batch
    assert all(type(c) is PoseChunk for c in by_parts)
    assert all(type(c) is PoseChunk for c in by_batch)
    assert sum(c.size for c in by_parts) == 10
    assert pose_slices(0, 4) == ()
    assert (
        plan_poses(
            0,
            (8, 8, 8),
            None,
            search_radius=2,
            pose_batch=4,
            max_workers=2,
            ms=named_score("FLC"),
        ).chunks
        == ()
    )


def test_pose_slices_ordered_balanced_coverage():
    assert pose_slices(64, 1) == (PoseChunk(0, 64),)
    assert pose_slices(64, 4) == (
        PoseChunk(0, 16),
        PoseChunk(16, 32),
        PoseChunk(32, 48),
        PoseChunk(48, 64),
    )

    groups = pose_slices(10, 4)
    assert [c.start for c in groups] == [0] + [c.stop for c in groups[:-1]]
    assert groups[-1].stop == 10
    assert max(c.size for c in groups) - min(c.size for c in groups) <= 1

    # More parts than poses idles a worker but never puts two slices on one device.
    assert pose_slices(3, 8) == (PoseChunk(0, 1), PoseChunk(1, 2), PoseChunk(2, 3))
    assert pose_slices(1, 8) == (PoseChunk(0, 1),)


@pytest.mark.parametrize(
    "n_particles,n_devices,pose_batch",
    [(64, 4, 256), (9, 4, 256), (100, 4, 8), (20, 6, 3), (7, 1, 2), (1, 8, 256)],
)
def test_pose_chunks_balanced_within_batch(n_particles, n_devices, pose_batch):
    chunks = plan_poses(
        n_particles,
        (8, 8, 8),
        None,
        search_radius=2,
        pose_batch=pose_batch,
        max_workers=n_devices,
        ms=named_score("FLC"),
    ).chunks
    sizes = [chunk.size for chunk in chunks]
    assert max(sizes) <= pose_batch
    assert max(sizes) - min(sizes) <= 1
    assert sum(sizes) == n_particles
    assert [chunk.start for chunk in chunks] == sorted(chunk.start for chunk in chunks)


def test_pose_plan_records_inputs():
    from tme.runtime.plan import PosePlan, plan_poses

    plan = plan_poses(
        10,
        (8, 8, 8),
        None,
        search_radius=2,
        pose_batch=2,
        max_workers=4,
        ms=named_score("FLC"),
    )
    assert isinstance(plan, PosePlan)
    assert (plan.n_poses, plan.pose_batch, plan.max_workers) == (10, 2, 4)
    assert plan.largest == 2
    assert (
        plan_poses(
            0,
            (8, 8, 8),
            None,
            search_radius=2,
            pose_batch=4,
            max_workers=2,
            ms=named_score("FLC"),
        ).largest
        == 0
    )


@pytest.mark.parametrize("interp_order", [1, 3])
def test_pose_plan_batch_fits_budget(interp_order):
    from tme.core.evaluate import evaluator
    from tme.runtime.memory import refinement_pose_bytes

    ms, shape, radius = named_score("FLC"), (16, 16, 16), 10
    _, patch = evaluator(ms).patch_shape(shape, radius)
    pose_bytes = refinement_pose_bytes(ms, patch, shape, interp_order)
    plan = partial(
        plan_poses, 100, shape, ms=ms, search_radius=radius, interp_order=interp_order
    )

    assert plan(5 * pose_bytes).pose_batch == 5
    assert plan(5 * pose_bytes, particle_filter=True).pose_batch < 5
    assert plan(5 * pose_bytes, pose_batch=7).pose_batch == 7
    assert plan(1 << 50).pose_batch == 100
    assert plan(None, max_workers=4).largest == 25


@pytest.mark.parametrize("args", [(-1, 1), (1, 0)])
def test_pose_slices_reject_invalid_counts(args: tuple[int, int]):
    from tme.runtime.plan import pose_slices

    with pytest.raises(ValueError):
        pose_slices(*args)


@pytest.mark.parametrize("args", [(-1, 1, 1), (3, 0, 1), (3, 1, 0)])
def test_pose_plan_rejects_invalid_counts(args: tuple[int, int, int]):
    from tme.runtime.plan import plan_poses

    n_poses, pose_batch, max_workers = args
    with pytest.raises(ValueError):
        plan_poses(
            n_poses,
            (8, 8, 8),
            None,
            search_radius=2,
            pose_batch=pose_batch,
            max_workers=max_workers,
            ms=named_score("FLC"),
        )


@pytest.mark.parametrize("max_workers", [1, 2, 4, 8])
def test_plans_share_the_schedule_worker_limit(max_workers: int):
    from tme.runtime.plan import Schedule, plan_poses

    target = plan_target(
        (16, 16, 16), (4, 4, 4), None, max_workers=max_workers, ms=named_score("FLC")
    )
    poses = plan_poses(
        10,
        (8, 8, 8),
        None,
        search_radius=2,
        pose_batch=2,
        max_workers=max_workers,
        ms=named_score("FLC"),
    )
    for plan in (target, poses):
        assert isinstance(plan.schedule, Schedule)
        assert plan.max_workers == plan.schedule.max_workers == max_workers
    assert target.schedule.n_inner == max_workers
    assert poses.schedule.n_outer == max_workers


@pytest.mark.parametrize("budget", [1 << 34, 200 << 20])
def test_background_assigns_worker_per_chunk(budget):
    kwargs = dict(ms=named_score("FLCSphericalMask"), max_workers=4, pad_target=True)
    plan = plan_target((256, 256, 256), (32, 32, 32), budget, background=True, **kwargs)

    assert len(plan.chunks) >= 4
    assert plan.schedule == (4, 1)


def test_background_subdivides_fitting_target():
    kwargs = dict(max_workers=4, budget=1 << 34, ms=named_score("FLC"))
    shared = plan_target((64, 64, 64), (16, 16, 16), **kwargs)
    assert len(shared.chunks) == 1 and shared.schedule == (1, 4)

    whole = plan_target((64, 64, 64), (16, 16, 16), background=True, **kwargs)
    assert len(whole.chunks) == 4 and whole.schedule == (4, 1)


def test_unbudgeted_background_search():
    plan = plan_target(
        (64, 64, 64),
        (16, 16, 16),
        None,
        max_workers=4,
        background=True,
        ms=named_score("FLC"),
    )
    assert len(plan.chunks) == 1 and plan.schedule == (1, 1)


@pytest.mark.parametrize("scale", [0.5, 2.0, 2.5])
def test_resampled_mask_fully_covered(scale):
    target_shape, template_shape = (39, 41, 37), (6, 6, 6)
    mask_shape = tuple(int(np.ceil(n / scale)) for n in target_shape)
    mask = np.zeros(mask_shape, bool)
    mask[-3:, :3, 2:5] = True

    budget = target_chunk_bytes(
        Geometry.build(target_shape, template_shape, pad_target=True), named_score("CC")
    )
    plan = plan_target(
        target_shape,
        template_shape,
        budget,
        ms=named_score("CC"),
        max_workers=2,
        mask=mask,
        mask_scale=scale,
    )

    covered = np.zeros(target_shape, bool)
    for chunk in plan.chunks:
        covered[tuple(slice(a, a + n) for a, n in zip(chunk.start, chunk.shape))] = True
    index = np.ix_(
        *(
            np.minimum(np.arange(n) // scale, m - 1).astype(int)
            for n, m in zip(target_shape, mask_shape)
        )
    )
    assert covered[mask[index]].all()


def _peak(geometries, estimate):
    return max(estimate(g) for g in geometries)


def test_plan_buckets_immutable():
    plan = plan_target(TARGET, TEMPLATE, budget=None, ms=named_score("FLC"))
    with pytest.raises(TypeError):
        plan.buckets[next(iter(plan.buckets))] = ()


@pytest.mark.parametrize(
    "budget, extra",
    [
        (None, {"mask": np.ones((32, 32, 32), bool)}),
        (
            1 << 30,
            {
                "regions": [tuple(slice(0, 16) for _ in range(3))],
                "mask": np.ones((32, 32, 32), bool),
            },
        ),
    ],
)
def test_ignored_region_or_mask_rejected(budget, extra):
    with pytest.raises(ValueError):
        plan_target((32, 32, 32), (8, 8, 8), budget, ms=named_score("FLC"), **extra)


@pytest.mark.parametrize("n_regions", [1, 2])
def test_unbudgeted_regions_skip_memory_checks(
    monkeypatch: pytest.MonkeyPatch, n_regions: int
):
    def estimate(*args, **kwargs):
        pytest.fail("An unbudgeted plan must not estimate memory.")

    monkeypatch.setattr("tme.runtime.plan.target_chunk_bytes", estimate)
    pairs = [((3, 10, 15), (1, 3, 5)), ((5, 4, 6), (20, 20, 20))][:n_regions]
    regions = [tuple(slice(p, p + s) for s, p in zip(*pair)) for pair in pairs]
    plan = plan_target(
        (32,) * 3, (8,) * 3, budget=None, regions=regions, ms=named_score("FLC")
    )

    assert plan.chunks == tuple(TargetChunk(shape, start) for shape, start in pairs)
    assert plan.pad_target == (n_regions > 1)


def test_fractional_mask_scale_plan_matches_run():
    estimate = partial(
        target_chunk_bytes, ms=named_score("CC"), reducer=None, rotation_batch=1
    )
    target, template, scale = (300, 300, 200), (24, 24, 24), 1.37
    mask_shape = tuple(int(np.ceil(n / scale)) for n in target)
    mask = np.zeros(mask_shape, bool)
    mask[tuple(slice(int(m * 0.13) + 1, int(m * 0.81)) for m in mask_shape)] = True
    budget = estimate(Geometry.build((40,) * 3, template, pad_target=True))

    plan = plan_target(
        target,
        template,
        budget,
        ms=named_score("CC"),
        mask=mask,
        mask_scale=scale,
        pad_target=True,
    )
    assert max(estimate(g) for g in plan.geometries) <= budget


@pytest.mark.parametrize(
    "target_shape,template_shape",
    [((60, 50), (15, 15)), ((128, 128), (32, 32)), ((56, 48, 6), (14, 14, 14))],
)
def test_small_target_plan_with_reducer(target_shape, template_shape):
    plan = plan_target(
        target_shape,
        template_shape,
        budget=1 << 30,
        ms=named_score("CC"),
        reducer=max_over_rotations,
        max_workers=4,
        pad_target=True,
    )
    covered = np.zeros(target_shape, bool)
    for chunk in plan.chunks:
        covered[tuple(slice(s, s + n) for s, n in zip(chunk.start, chunk.shape))] = True
    assert covered.all()


def test_pose_plan_workers_capped_by_chunks():
    from tme.runtime.plan import plan_poses

    plan = plan_poses(
        2,
        (8, 8, 8),
        None,
        search_radius=2,
        pose_batch=1,
        max_workers=4,
        ms=named_score("FLC"),
    )
    assert len(plan.chunks) == plan.max_workers == 2
