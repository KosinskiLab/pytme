"""
Tests for the schedule search.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from functools import partial

import numpy as np
import pytest

from tme._testing.fixtures import named_score
from tme.core.geometry import Geometry
from tme.runtime.memory import target_chunk_bytes
from tme.runtime.plan import plan_target
from tme.runtime.schedule import _candidate, compute_schedule


def test_overbudget_subdivision_keeps_uniform_schedule():
    kwargs = dict(
        geom=Geometry.build((64,) * 3, (8,) * 3, pad_target=True),
        estimate_bytes=partial(target_chunk_bytes, ms=named_score("CC")),
        max_workers=1,
        max_memory=1_000_000,
    )
    uniform = compute_schedule(**kwargs)
    masked = compute_schedule(**kwargs, mask=np.ones((64,) * 3, bool))
    assert masked == uniform
    boxes, schedule = masked
    assert len(boxes) > 1
    geometries = (
        Geometry.build(tuple(s.stop - s.start for s in box), (8,) * 3, pad_target=True)
        for box in boxes
    )
    assert (
        _peak(geometries, partial(target_chunk_bytes, ms=named_score("CC")))
        <= kwargs["max_memory"]
    )


@pytest.mark.parametrize("pad_target", [False, True])
@pytest.mark.parametrize("template", [(8, 8, 8), (24, 20, 16)])
def test_search_and_plan_use_the_execution_geometry(
    pad_target: bool, template: tuple[int, ...]
):
    target = (64,) * 3
    budget = 6_000_000
    plan = plan_target(
        target, template, budget, ms=named_score("CC"), pad_target=pad_target
    )
    estimator = partial(target_chunk_bytes, ms=named_score("CC"))
    assert _peak(plan.geometries, estimator) <= budget
    for geom, chunks in plan.buckets.items():
        assert geom == Geometry.build(
            geom.target_shape, template, pad_target=plan.pad_target
        )
        for chunk in chunks:
            assert chunk.shape == geom.target_shape


def test_cost_penalizes_repeated_target_initialization():
    boxes = tuple((slice(i, i + 1), slice(0, 8)) for i in range(6))

    def geometry(shape: tuple[int, ...], pad_target: bool):
        return Geometry.build(shape, (1, 1), pad_target=pad_target)

    def estimator(geom: Geometry):
        return 1

    # Both schedules use four cards, but two target workers need three rounds.
    two_outer = _candidate(
        boxes,
        (2, 2),
        geometry,
        estimator,
        lambda shape: np.ones(np.asarray(shape).shape[:-1]),
        True,
    )
    four_outer = _candidate(
        boxes,
        (4, 1),
        geometry,
        estimator,
        lambda shape: np.ones(np.asarray(shape).shape[:-1]),
        True,
    )
    assert two_outer.cost == 9 / 4
    assert four_outer.cost == 8 / 4
    assert two_outer.cost > four_outer.cost


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mask_scale": 0},
        {"max_workers": 0},
        {"split_axes": ()},
        {"split_axes": (0, 0)},
        {"mask": np.zeros((8, 8), bool)},
        {"mask": np.zeros((8,) * 3, bool)},
    ],
)
def test_invalid_search_inputs_are_rejected(kwargs: dict):
    args = dict(
        geom=Geometry.build((8,) * 3, (2,) * 3, pad_target=True),
        estimate_bytes=partial(target_chunk_bytes, ms=named_score("CC")),
        max_workers=1,
        max_memory=1_000_000,
    )
    with pytest.raises(ValueError):
        compute_schedule(**(args | kwargs))


def test_subdivision_fits_below_uniform_budget():
    mask = np.zeros((64,) * 3, bool)
    mask[4:12, 4:12, 4:12] = True
    mask[52:60, 52:60, 52:60] = True
    boxes, schedule = compute_schedule(
        geom=Geometry.build(mask.shape, (8,) * 3, pad_target=True),
        estimate_bytes=partial(target_chunk_bytes, ms=named_score("CC")),
        max_workers=1,
        max_memory=1_000_000,
        max_splits=1,
        mask=mask,
        min_box_size=4,
        n_sat=1,
    )
    assert len(boxes) == 2
    geometries = (
        Geometry.build(tuple(s.stop - s.start for s in box), (8,) * 3, pad_target=True)
        for box in boxes
    )
    assert (
        _peak(geometries, partial(target_chunk_bytes, ms=named_score("CC")))
        <= 1_000_000
    )


@pytest.mark.parametrize("pad_target", [False, True])
def test_custom_estimator_receives_geometry(pad_target: bool):
    geom = Geometry.build((32, 24), (4, 6), pad_target=pad_target)
    seen = []

    def estimate(candidate: Geometry) -> int:
        seen.append(candidate)
        return int(np.prod(candidate.fast_shape))

    boxes, schedule = compute_schedule(geom, 500, 1, estimate)
    assert len(boxes) > 1
    assert seen
    assert all(g.template_shape == geom.template_shape for g in seen)
    whole = [g for g in seen if g.target_shape == geom.target_shape]
    assert whole and all(g.pad_target == pad_target for g in whole)
    assert all(g.pad_target for g in seen if g.target_shape != geom.target_shape)
    assert (
        _peak(
            (
                Geometry.build(
                    tuple(s.stop - s.start for s in box),
                    geom.template_shape,
                    pad_target=True,
                )
                for box in boxes
            ),
            estimate,
        )
        <= 500
    )


def test_estimator_cache_is_local_to_each_search():
    geom = Geometry.build((32, 32), (4, 4))
    seen = []

    def estimate(candidate: Geometry) -> int:
        seen.append(candidate)
        return int(np.prod(candidate.fast_shape))

    first = compute_schedule(geom, 500, 2, estimate, max_splits=16)
    assert len(seen) == len(set(seen))
    first_call = list(seen)
    seen.clear()
    assert compute_schedule(geom, 500, 2, estimate, max_splits=16) == first
    assert seen == first_call


POSE_BYTES = 100


@pytest.mark.parametrize(
    "budget,max_batch,want",
    [
        (100 * POSE_BYTES, {"max_batch": 8}, 8),
        (2 * POSE_BYTES, {"max_batch": 8}, 2),
        (7 * POSE_BYTES // 2, {"max_batch": 8}, 3),
        (POSE_BYTES // 2, {"max_batch": 8}, 1),
        (1, {}, 1),
        (1 << 40, {}, 256),
    ],
    ids=[
        "capped by max_batch",
        "exact multiple",
        "rounds down",
        "under one pose still runs one",
        "one byte",
        "default cap",
    ],
)
def test_refinement_batch_fits_budget(budget, max_batch, want):
    from tme.runtime.schedule import refinement_pose_batch

    assert refinement_pose_batch(budget, POSE_BYTES, **max_batch) == want


def test_refinement_batch_rejects_nonpositive_limit():
    from tme.runtime.schedule import refinement_pose_batch

    with pytest.raises(ValueError):
        refinement_pose_batch(10_000, POSE_BYTES, max_batch=0)


def test_fitting_unpadded_target_uses_single_chunk():
    geom = Geometry.build((1024, 1024, 512), (80,) * 3, pad_target=False)
    estimate = partial(target_chunk_bytes, ms=named_score("CC"))
    whole = estimate(geom)
    boxes, _ = compute_schedule(geom, 4 * whole, 1, estimate)
    assert len(boxes) == 1
    boxes, _ = compute_schedule(geom, whole // 2, 1, estimate)
    assert len(boxes) > 1


def _peak(geometries, estimate):
    return max(estimate(g) for g in geometries)
