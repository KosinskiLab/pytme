"""
Tests for the memory estimates and the parallelization schedule.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from functools import partial

import jax.numpy as jnp
import numpy as np
import pytest

from tme._testing.fixtures import named_score, planted_target, random_rotations
from tme.core.evaluate import spatial
from tme.core.geometry import Geometry
from tme.core.match import match_single
from tme.core.reducer.aggregation import max_over_rotations
from tme.runtime.memory import _reducer_bytes, target_chunk_bytes
from tme.runtime.plan import plan_target
from tme.runtime.schedule import compute_schedule
from tme.runtime.shard import split_workers
from tme.utils.subdivide import solve_subdivide
from tme.utils.tile import box_shape

TARGET, TEMPLATE = (100, 100, 100), (20, 20, 20)


def test_reducer_memory_includes_accumulator():
    geom = Geometry.build(TARGET, TEMPLATE)
    base = target_chunk_bytes(geom, ms=named_score("CC"))
    with_reducer = target_chunk_bytes(
        geom, ms=named_score("CC"), reducer=max_over_rotations
    )
    added = with_reducer - base
    assert added == _reducer_bytes(max_over_rotations, geom)
    # Below two volumes the reducer was not measured at all.
    assert added >= 2 * int(np.prod(geom.fast_shape)) * 4


@pytest.mark.parametrize("max_workers", [1, 8])
@pytest.mark.parametrize("split_axes", [(0,), (2,)])
def test_compute_parallelization_schedule(max_workers, split_axes):
    geom = Geometry.build(TARGET, TEMPLATE, pad_target=True)
    estimate = partial(target_chunk_bytes, ms=named_score("CC"))
    boxes, schedule = compute_schedule(
        geom=geom,
        estimate_bytes=estimate,
        max_workers=max_workers,
        max_memory=estimate(geom) // 2,
        split_axes=split_axes,
    )
    assert schedule[0] * schedule[1] == max_workers
    assert len(boxes) > 1

    for box in boxes:
        for axis in set(range(len(TARGET))) - set(split_axes):
            assert box[axis].stop - box[axis].start == TARGET[axis]


@pytest.mark.parametrize("max_workers", [2, 4, 6, 8])
def test_schedule_allocates_workers_to_boxes(max_workers):
    boxes, schedule = compute_schedule(
        geom=Geometry.build((1024, 128, 128), (48, 48, 48), pad_target=True),
        estimate_bytes=partial(target_chunk_bytes, ms=named_score("FLC")),
        max_workers=max_workers,
        max_memory=int(1.5 * (1 << 30)),
    )
    assert tuple(schedule) == split_workers(len(boxes), max_workers)


def test_spare_workers_split_rotations():
    boxes, schedule = compute_schedule(
        geom=Geometry.build((1024, 128, 128), (48, 48, 48), pad_target=True),
        estimate_bytes=partial(target_chunk_bytes, ms=named_score("FLC")),
        max_workers=4,
        max_memory=int(1.4 * (1 << 30)) // 4,
    )
    assert len(boxes) == 6
    assert tuple(schedule) == (2, 2)
    assert (len(boxes) * schedule[1]) % 4 == 0


def test_subdivision_ties_prefer_fewer_axes():
    boxes, _ = compute_schedule(
        geom=Geometry.build((768, 192, 192), (48, 48, 48), pad_target=True),
        estimate_bytes=partial(target_chunk_bytes, ms=named_score("FLC")),
        max_workers=8,
        max_memory=int(2.2 * (1 << 30)) // 8,
    )
    assert len(boxes) == 16
    cut = [len({(box[ax].start, box[ax].stop) for box in boxes}) > 1 for ax in range(3)]
    assert sum(cut) == 2


def test_compute_parallelization_schedule_error():
    with pytest.raises(ValueError):
        compute_schedule(
            geom=Geometry.build(TARGET, TEMPLATE, pad_target=True),
            estimate_bytes=partial(target_chunk_bytes, ms=named_score("CC")),
            max_workers=10,
            max_memory=-1,
        )


def _whole_program(name, shape, box, chunk, order=1, background=False):
    ms = named_score(name)
    target, template, _ = planted_target(shape, box, seed=3)
    geom = Geometry.build(target.shape, template.shape)
    null = jnp.asarray(template)[::-1] if background else None
    lowered = match_single.lower(
        jnp.asarray(target),
        jnp.asarray(template),
        jnp.ones(template.shape, jnp.float32),
        random_rotations(8),
        None,
        ms,
        max_over_rotations(geom),
        geom,
        order,
        rotation_batch=chunk,
        background=null,
    )
    memory = lowered.compile().memory_analysis()
    measured = (
        memory.temp_size_in_bytes
        + memory.argument_size_in_bytes
        + memory.output_size_in_bytes
    )
    predicted = target_chunk_bytes(
        geom, ms, max_over_rotations, chunk, background=background, interp_order=order
    )
    return measured, predicted


CALIBRATION = [
    (name, shape, box, chunk)
    for name in ("CC", "FLC", "FLCSphericalMask", "MCC")
    for shape, box in (((48,) * 3, 12), ((64,) * 3, 12))
    for chunk in (1, 2, 4)
]

# The render dominates once the template is no longer small against the target.
# A rotated mask is left out, its charge follows the GPU where it costs twice as much.
RENDER_CALIBRATION = [
    ("FLCSphericalMask", (48,) * 3, box, chunk, order)
    for box in (24, 48)
    for chunk in (1, 4)
    for order in (0, 1, 3)
]

SPECTRAL_CALIBRATION = [
    (name, shape, box, chunk)
    for name in ("GCC", "Likelihood")
    for shape, box in (((48,) * 3, 12), ((64,) * 3, 16))
    for chunk in (1, 2, 4)
]


# The spectral model follows the GPU, XLA:CPU schedules small batches unevenly.
@pytest.mark.slow
@pytest.mark.parametrize(
    ("calibration", "bound"),
    [(CALIBRATION, 1.15), (SPECTRAL_CALIBRATION, 1.2), (RENDER_CALIBRATION, 1.15)],
)
def test_chunk_bytes_track_xla_accounting(calibration, bound):
    total_measured, total_predicted = 0, 0
    for row in calibration:
        measured, predicted = _whole_program(*row)

        assert measured <= bound * predicted, row
        total_measured += measured
        total_predicted += predicted

    # The estimate is for the jnp path and overcharges the fused path.
    assert 0.60 <= total_measured / total_predicted <= 1.15


def test_batched_gcc_memory_estimate():
    measured, predicted = _whole_program("GCC", (48,) * 3, 12, 4)
    assert measured <= 1.2 * predicted


@pytest.mark.parametrize("name", ["CC", "MCC", "GCC", "Likelihood"])
def test_chunk_memory_includes_background(name):
    measured, predicted = _whole_program(name, (64,) * 3, 16, 1, background=True)
    assert measured <= 1.15 * predicted


def test_plan_target_charges_the_spline_order():
    shape, template = (96,) * 3, (24,) * 3
    budget = target_chunk_bytes(
        Geometry.build(shape, template), named_score("CC"), interp_order=1
    )
    plan = partial(plan_target, shape, template, budget, ms=named_score("CC"))
    assert len(plan(interp_order=1).chunks) == 1
    assert len(plan(interp_order=3).chunks) > 1


@pytest.mark.parametrize("name", ["CC", "Likelihood"])
def test_plan_target_charges_the_background(name):
    shape, template = (256,) * 3, (32,) * 3
    budget = target_chunk_bytes(
        Geometry.build(shape, template), named_score(name), max_over_rotations
    )
    plan = partial(
        plan_target,
        shape,
        template,
        budget,
        ms=named_score(name),
        reducer=max_over_rotations,
    )
    assert len(plan().chunks) == 1
    assert len(plan(background=True).chunks) > 1


@pytest.mark.parametrize("rotation_batch", [0, -1])
def test_chunk_bytes_rejects_invalid_rotation_batch(rotation_batch):
    geom = Geometry.build((64,) * 3, (16,) * 3)
    with pytest.raises(ValueError):
        spatial.chunk_bytes(geom, named_score("FLC"), rotation_batch=rotation_batch)


def test_every_concurrent_box_fits_the_budget():
    shape, padding, budget = (256,) * 3, (32,) * 3, int(6e8)
    estimate = partial(
        target_chunk_bytes, ms=named_score("FLC"), reducer=max_over_rotations
    )
    boxes, schedule = compute_schedule(
        geom=Geometry.build(shape, padding, pad_target=True),
        estimate_bytes=estimate,
        max_workers=4,
        max_memory=budget,
    )
    assert len(boxes) > 1
    geometries = (
        Geometry.build(tuple(b.stop - b.start for b in box), padding, pad_target=True)
        for box in boxes
    )
    assert _peak(geometries, estimate) <= budget


def test_fitting_target_unsplit():
    boxes, schedule = compute_schedule(
        geom=Geometry.build((128,) * 3, (32,) * 3, pad_target=True),
        estimate_bytes=partial(target_chunk_bytes, ms=named_score("FLC")),
        max_workers=4,
        max_memory=int(1e11),
    )
    assert len(boxes) == 1
    assert boxes[0] == tuple(slice(0, 128) for _ in range(3))


def _sparse_mask():
    """Two blobs far enough apart that one box covering both is mostly empty."""
    mask = np.zeros((128, 128, 128), dtype=bool)
    mask[8:28, 8:28, 8:28] = True
    mask[90:120, 90:120, 90:120] = True
    return mask


def test_subdivide_covers_the_mask():
    mask = _sparse_mask()
    boxes = solve_subdivide(mask, min_box_size=8)
    covered = np.zeros_like(mask)
    for box in boxes:
        covered[box] = True
    assert covered[mask].all()


def _spread_mask(n: int = 96, radius: int = 5) -> np.ndarray:
    """Three well separated blobs, which bisection cuts into three boxes."""
    mask = np.zeros((n,) * 3, bool)
    for center in (int(n * 0.12), int(n * 0.5), int(n * 0.88)):
        lo, hi = center - radius, center + radius
        mask[lo:hi, lo:hi, lo:hi] = 1
    return mask


@pytest.mark.parametrize("max_workers", [1, 2, 8])
def test_subdivide_reports_actual_workers(max_workers):
    boxes, schedule = compute_schedule(
        geom=Geometry.build((1024, 1024, 1024), (48, 48, 48), pad_target=True),
        max_memory=200 << 30,
        max_workers=max_workers,
        estimate_bytes=partial(target_chunk_bytes, ms=named_score("FLC")),
        mask=_spread_mask(),
        mask_scale=(1024 / 96,) * 3,
        min_improvement=1.0,
        min_box_size=32,
    )
    assert len(boxes) == 3
    assert tuple(schedule) == split_workers(len(boxes), max_workers, uniform=False)
    assert schedule[0] <= len(boxes)


def test_subdivide_respects_budget_when_balancing():
    boxes, schedule = compute_schedule(
        geom=Geometry.build((1024, 1024, 1024), (48, 48, 48), pad_target=True),
        max_memory=200 << 30,
        max_workers=4,
        estimate_bytes=partial(target_chunk_bytes, ms=named_score("FLC")),
        mask=_spread_mask(),
        mask_scale=(1024 / 96,) * 3,
        min_improvement=1.0,
        min_box_size=32,
    )
    assert len(boxes) == 3
    assert tuple(schedule) == (2, 2)
    assert split_workers(3, 4) == (1, 4)


@pytest.mark.parametrize("bound", (2, 8, 16))
def test_subdivide_respects_minimum_box_size(bound):
    boxes = solve_subdivide(_sparse_mask(), min_box_size=bound)
    assert len(boxes) > 1
    assert min(min(box_shape(box)) for box in boxes) >= bound


def test_looser_bound_allows_finer_mask_split():
    counts = [len(solve_subdivide(_sparse_mask(), min_box_size=b)) for b in (2, 8, 16)]
    assert counts == sorted(counts, reverse=True)


def test_infeasible_bound_preserves_whole_mask():
    boxes = solve_subdivide(_sparse_mask(), min_box_size=31)
    assert len(boxes) == 1


def test_per_axis_bounds_applied():
    mask = _sparse_mask()
    loose = solve_subdivide(mask, min_box_size=(8, 8, 8))
    tight = solve_subdivide(mask, min_box_size=(8, 40, 8))
    assert len(loose) > 1
    assert len(tight) == 1


def test_mask_subdivision_reduces_scored_volume():
    mask = _sparse_mask()
    kwargs = dict(
        geom=Geometry.build(mask.shape, (16,) * 3, pad_target=True),
        estimate_bytes=partial(target_chunk_bytes, ms=named_score("FLC")),
        max_workers=2,
        max_memory=int(1e11),
        n_sat=1,
    )
    uniform, _ = compute_schedule(**kwargs)
    subdivided, _ = compute_schedule(mask=mask, min_box_size=8, **kwargs)

    def voxels(boxes):
        return sum(int(np.prod([b.stop - b.start for b in box])) for box in boxes)

    assert len(subdivided) == 2
    assert voxels(subdivided) < voxels(uniform) / 10


def _binned_blobs(shape, centers, scale, radius):
    mask = np.zeros(tuple(s // scale for s in shape), dtype=bool)
    r = max(radius // scale, 1)
    for center in centers:
        origin = tuple(int(c / scale) for c in center)
        mask[tuple(slice(max(o - r, 0), o + r) for o in origin)] = True
    return mask


def test_binned_mask_matches_full_resolution_split():
    target, template = (1024, 1024, 512), (60, 60, 60)
    centers = ((120, 120, 120), (880, 880, 380))

    def cover(scale):
        boxes, _ = compute_schedule(
            geom=Geometry.build(target, template, pad_target=True),
            max_memory=int(8e10),
            max_workers=4,
            estimate_bytes=partial(target_chunk_bytes, ms=named_score("FLC")),
            mask=_binned_blobs(target, centers, scale, 48),
            mask_scale=float(scale),
        )
        voxels = sum(int(np.prod([b.stop - b.start for b in box])) for box in boxes)
        return len(boxes), voxels

    n_full, voxels_full = cover(1)
    n_binned, voxels_binned = cover(4)

    assert n_full == 2, "fixture does not bisect even at full resolution"
    assert n_binned == n_full
    # Binning may only cost the rounding it introduces, not the whole bounding box.
    assert voxels_binned < 2 * voxels_full


@pytest.mark.parametrize(
    "mask_scale",
    [2.0, np.array([2.0, 4.0, 8.0])],
    ids=["scalar", "anisotropic"],
)
def test_subdivide_mask_scale_accepts_scalars_and_arrays(mask_scale):
    region = (slice(8, 48), slice(12, 52), slice(16, 56))
    scale = np.broadcast_to(mask_scale, (3,)).astype(int)
    mask = np.zeros((32,) * 3, dtype=bool)
    mask[tuple(slice(r.start // s, r.stop // s) for r, s in zip(region, scale))] = 1
    boxes, _ = compute_schedule(
        geom=Geometry.build((64,) * 3, (1,) * len((64,) * 3), pad_target=True),
        estimate_bytes=partial(target_chunk_bytes, ms=named_score("FLC")),
        max_workers=1,
        max_memory=int(1e11),
        mask=mask,
        mask_scale=mask_scale,
        min_improvement=1e9,
    )
    assert boxes == ((slice(8, 48), slice(12, 52), slice(16, 56)),)


def test_subdivide_small_improvement_fallback():
    mask = _sparse_mask()
    kwargs = dict(
        geom=Geometry.build(mask.shape, (16,) * 3, pad_target=True),
        estimate_bytes=partial(target_chunk_bytes, ms=named_score("FLC")),
        max_workers=2,
        max_memory=int(1e11),
        n_sat=1,
    )
    boxes, _ = compute_schedule(
        mask=mask,
        min_box_size=8,
        min_improvement=1e9,
        **kwargs,
    )
    # The mask crops the target to its bounding box before the mode is dispatched.
    assert boxes == (tuple(slice(8, 120) for _ in range(3)),)


def _peak(geometries, estimate):
    return max(estimate(g) for g in geometries)
