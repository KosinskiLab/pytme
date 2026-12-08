"""
Decompose work along different axes.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

from ..core.evaluate import evaluator
from ..core.geometry import Geometry, anchor, rfft_shape, target_padding
from ..core.reducer.base import ReducerFactory
from ..core.scores import Score
from ..utils.tile import box_shape
from .memory import refinement_pose_bytes, target_chunk_bytes
from .schedule import _split_padded, compute_schedule, refinement_pose_batch
from .shard import split_workers

__all__ = [
    "PoseChunk",
    "PosePlan",
    "Schedule",
    "TargetChunk",
    "TargetPlan",
    "plan_poses",
    "plan_target",
    "pose_slices",
]


class Schedule(NamedTuple):
    """Concurrent chunks ``n_outer`` and pose workers per chunk ``n_inner``."""

    n_outer: int
    n_inner: int

    @property
    def max_workers(self) -> int:
        """Maximum number of workers that can execute concurrently."""
        return self.n_outer * self.n_inner


@dataclass(frozen=True, slots=True)
class TargetChunk:
    """
    A spatial region of the target.

    Attributes
    ----------
    shape : tuple of int
        Extent read from the target. Uniform across a bucket.
    start : tuple of int
        Corner of that region in the target, where the chunk's scores are merged.
    """

    shape: tuple[int, ...]
    start: tuple[int, ...]

    def centered_position(self, target_shape: Sequence[int]) -> tuple[int, ...]:
        """
        This chunk's center relative to the target's, in voxels.

        Parameters
        ----------
        target_shape : sequence of int
            Extent of the target the chunk was cut from.

        Returns
        -------
        tuple of int
            Offset per axis, zero for a chunk covering the whole target.
        """
        return tuple(
            int(s + a - t)
            for s, a, t in zip(self.start, anchor(self.shape), anchor(target_shape))
        )


@dataclass(frozen=True, slots=True)
class PoseChunk:
    """
    A contiguous range of indices into batched poses.

    Attributes
    ----------
    start : int
        First row.
    stop : int
        One past the last row.
    """

    start: int
    stop: int

    @property
    def slice(self) -> slice:
        """Slice selecting the chunk from batched poses."""
        return slice(self.start, self.stop)

    @property
    def size(self) -> int:
        """Number of poses in the chunk."""
        return self.stop - self.start


def pose_slices(n_poses: int, n_parts: int) -> tuple[PoseChunk, ...]:
    """
    Divide batched poses into up to ``n_parts`` chunks.

    Parameters
    ----------
    n_poses : int
        Number of poses.
    n_parts : int
        Requested chunks, capped at one per pose.

    Returns
    -------
    tuple of PoseChunk
        Covering ``range(n_poses)`` in order, empty when ``n_poses`` is zero. A
        single chunk means the poses are not cut.

    Raises
    ------
    ValueError
        If ``n_poses`` is negative or ``n_parts`` is below one.
    """
    n_poses, n_parts = int(n_poses), int(n_parts)
    if n_poses < 0:
        raise ValueError(f"n_poses must be nonnegative, got {n_poses}.")
    if n_parts < 1:
        raise ValueError(f"n_parts must be at least one, got {n_parts}.")
    if not n_poses:
        return ()

    k = min(n_poses, n_parts)
    step, rest = divmod(n_poses, k)

    out, start = [], 0
    for i in range(k):
        stop = start + step + (i < rest)
        out.append(PoseChunk(start, stop))
        start = stop
    return tuple(out)


@dataclass(frozen=True, slots=True)
class PosePlan:
    """
    Execution plan for refining batched poses in chunks.

    Defines the pose ranges assigned to each chunk and their execution schedule.

    Attributes
    ----------
    chunks : tuple of PoseChunk
        Every chunk, in input order.
    n_poses : int
        Number of poses the chunks cover.
    pose_batch : int
        Poses one chunk holds at most.
    schedule : Schedule
        Requested pose-chunk concurrency.
    """

    chunks: tuple[PoseChunk, ...]
    n_poses: int
    pose_batch: int
    schedule: Schedule

    @property
    def max_workers(self) -> int:
        """Maximum number of workers that can execute concurrently."""
        return self.schedule.max_workers

    @property
    def largest(self) -> int:
        """Poses in the biggest chunk, zero if there are no poses."""
        return max((chunk.size for chunk in self.chunks), default=0)


def plan_poses(
    n_poses: int,
    template_shape: Sequence[int],
    budget: int | None,
    *,
    ms: Score,
    search_radius: int,
    interp_order: int = 1,
    particle_filter: bool = False,
    max_workers: int = 1,
    pose_batch: int | None = None,
) -> PosePlan:
    """
    Divide batched poses into chunks whose refinement fits ``budget``.

    Parameters
    ----------
    n_poses : int
        Number of poses.
    template_shape : sequence of int
        Shape of the template box.
    budget : int or None
        Memory of one device, in bytes. ``None`` skips memory checks and puts the
        poses in one chunk per worker.
    ms : Score
        Scoring method used to estimate memory requirements, a value of
        :data:`~tme.core.registry.SCORES`.
    search_radius : int
        Movement budget in voxels per axis, which sets the patch shape.
    interp_order : int, default 1
        Spline order each rotated template is sampled at.
    particle_filter : bool, default False
        Whether the template filter differs per particle, such as a per-tilt CTF.
    max_workers : int, default 1
        Maximum number of concurrent workers, at least one. Devices are selected
        separately when executing the plan.
    pose_batch : int, optional
        Poses one chunk may hold, at least one. Overrides the estimate from
        ``budget``.

    Returns
    -------
    PosePlan
        Chunks differing by at most one pose, empty if there are no poses.

    Raises
    ------
    ValueError
        If ``n_poses`` is negative, or if ``pose_batch`` or ``max_workers`` is below
        one.
    """
    n_poses, max_workers = int(n_poses), int(max_workers)
    if n_poses < 0:
        raise ValueError(f"n_poses must be nonnegative, got {n_poses}.")
    if max_workers < 1:
        raise ValueError(f"max_workers must be at least one, got {max_workers}.")

    if pose_batch is None and budget is None:
        pose_batch = max(n_poses, 1)
    elif pose_batch is None:
        shape = tuple(int(x) for x in template_shape)
        _, patch_shape = evaluator(ms).patch_shape(shape, int(search_radius))

        filter_shape = None
        if particle_filter:
            filter_shape = rfft_shape(shape)

        pose_bytes = refinement_pose_bytes(
            ms, patch_shape, shape, interp_order, filter_shape=filter_shape
        )
        pose_batch = min(refinement_pose_batch(budget, pose_bytes), max(n_poses, 1))

    pose_batch = int(pose_batch)
    if pose_batch < 1:
        raise ValueError(f"pose_batch must be at least one, got {pose_batch}.")

    chunks = ()
    if n_poses:
        chunks = pose_slices(n_poses, max(max_workers, -(-n_poses // pose_batch)))
    workers = min(max_workers, max(len(chunks), 1))
    return PosePlan(chunks, n_poses, pose_batch, Schedule(workers, 1))


@dataclass(frozen=True, slots=True)
class TargetPlan:
    """
    Execution plan for template matching over spatial chunks of a target.

    Defines the target regions assigned to each chunk, their evaluation geometries,
    and their execution schedule.

    Attributes
    ----------
    target_shape : tuple of int
        Shape the output is assembled at.
    template_shape : tuple of int
        Shape of the template box.
    chunks : tuple of TargetChunk
        Every chunk, in the order the schedule produced them.
    buckets : Mapping
        Read-only. Chunks grouped by the :class:`~tme.core.geometry.Geometry` they run with.
    schedule : Schedule
        Concurrent chunks and rotation workers per chunk, from
        :func:`~tme.runtime.shard.split_workers`.
    rotation_batch : int
        Rotations scored per step.
    background : bool
        Whether the plan holds a background correction, see :func:`plan_target`.
    """

    target_shape: tuple[int, ...]
    template_shape: tuple[int, ...]
    chunks: tuple[TargetChunk, ...]
    buckets: Mapping[Geometry, tuple[TargetChunk, ...]]
    schedule: Schedule
    rotation_batch: int = 1
    background: bool = False

    def __post_init__(self):
        object.__setattr__(self, "buckets", MappingProxyType(dict(self.buckets)))

    @property
    def max_workers(self) -> int:
        """Maximum number of workers that can execute concurrently."""
        return self.schedule.max_workers

    @property
    def pad_target(self) -> bool:
        """Whether the chunks run padded. True for every split."""
        return next(iter(self.buckets)).pad_target

    @property
    def geometries(self) -> tuple[Geometry, ...]:
        """The :class:`~tme.core.geometry.Geometry` of each chunk, by bucket."""
        return tuple(geom for geom, chunks in self.buckets.items() for _ in chunks)

    @property
    def context(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Padding ``(low, high)`` read around every chunk."""
        return target_padding(self.template_shape, self.pad_target)


def plan_target(
    target_shape: Sequence[int],
    template_shape: Sequence[int],
    budget: int | None,
    regions: Sequence[tuple[slice, ...]] | None = None,
    *,
    ms: Score,
    reducer: ReducerFactory | None = None,
    max_workers: int = 1,
    rotation_batch: int = 1,
    background: bool = False,
    interp_order: int = 3,
    pad_target: bool = False,
    mask: np.ndarray | None = None,
    mask_scale: float | Sequence[float] = 1.0,
) -> TargetPlan:
    """
    Create a template-matching plan from target regions and a memory budget.

    Parameters
    ----------
    target_shape : sequence of int
        Shape of the full target.
    template_shape : sequence of int
        Shape of the template box.
    budget : int or None
        Memory of one device, in bytes. ``None`` skips memory checks and uses the
        supplied regions, or covers the target with one chunk without regions.
    regions : sequence, optional
        Regions to cover instead of a uniform tiling, as tuples of unit-step slices.
    ms : Score
        Scoring method used to estimate memory requirements, a value of
        :data:`~tme.core.registry.SCORES`.
    reducer : ReducerFactory, optional
        Reducer whose accumulator is charged on top, see
        :func:`~tme.runtime.memory.target_chunk_bytes`.
    max_workers : int, default 1
        Maximum number of concurrent workers. Devices are selected separately
        when executing the plan.
    rotation_batch : int, default 1
        Most rotations scored per step. Fewer are used if ``budget`` does not hold them.
    background : bool, default False
        Whether a null template is scored alongside, see
        :func:`~tme.runtime.memory.target_chunk_bytes`. Each chunk then runs on one
        worker, because the null is subtracted before rotation groups would merge.
    interp_order : int, default 3
        Spline order the rotation samples at.
    pad_target : bool, default False
        Whether to pad a target that is not split.
    mask : np.ndarray, optional
        Where particles may occur. Only its bounding box is searched, subdivided
        where that is cheaper, see :func:`~tme.runtime.schedule.compute_schedule`.
    mask_scale : float or sequence of float, default 1.0
        Target voxels per mask voxel.

    Returns
    -------
    TargetPlan

    Raises
    ------
    ValueError
        If the shapes disagree in rank, a region leaves the target or uses a
        nonunit step, no split fits ``budget``, or ``mask`` comes without a
        budget or together with ``regions``.
    """
    target_shape = tuple(int(x) for x in target_shape)
    template_shape = tuple(int(x) for x in template_shape)
    rotation_batch = int(rotation_batch)
    if len(target_shape) != len(template_shape):
        raise ValueError("target and template must have equal rank.")

    if rotation_batch < 1:
        raise ValueError(f"rotation_batch must be at least one, got {rotation_batch}.")

    estimator = partial(
        target_chunk_bytes,
        ms=ms,
        reducer=reducer,
        background=background,
        interp_order=interp_order,
    )
    if budget is None and mask is not None:
        raise ValueError("mask needs a budget.")
    if regions is not None and mask is not None:
        raise ValueError("Pass either regions or mask, not both.")

    supplied = regions is not None
    if supplied:
        regions = _regions(regions, target_shape)
        schedule = split_workers(
            len(regions),
            max_workers,
            uniform=len({box_shape(region) for region in regions}) == 1,
            split_rotations=not background,
        )
    elif budget is None:
        regions = (tuple(slice(0, n) for n in target_shape),)
        schedule = split_workers(1, max_workers, split_rotations=not background)
    else:
        split, schedule = compute_schedule(
            geom=Geometry.build(target_shape, template_shape, pad_target=pad_target),
            max_memory=budget,
            max_workers=max_workers,
            estimate_bytes=estimator,
            split_rotations=not background,
            mask=mask,
            mask_scale=mask_scale,
        )
        regions = _regions(split, target_shape)

    plan = _assemble(
        regions, target_shape, template_shape, schedule, pad_target, background
    )
    if budget is None:
        return replace(plan, rotation_batch=rotation_batch)

    def peak(batch: int) -> int:
        return max(estimator(g, rotation_batch=batch) for g in plan.buckets)

    if supplied and (need := peak(1)) > budget:
        raise ValueError(
            f"The supplied regions need {need:,} bytes against a budget of "
            f"{int(budget):,}. Split them further or raise the budget."
        )

    # Chunks are planned at one rotation, so a batch only fills the memory they leave.
    fits = (k for k in range(rotation_batch, 1, -1) if peak(k) <= budget)
    return replace(plan, rotation_batch=next(fits, 1))


def _regions(
    regions: Sequence[tuple[slice, ...]], target_shape: tuple[int, ...]
) -> tuple[tuple[slice, ...], ...]:
    """Validate target regions given as tuples of ``slice``."""
    if not len(regions):
        raise ValueError("At least one region is required.")

    out = []
    for region in regions:
        if len(region) != len(target_shape):
            raise ValueError("Region rank must match the target rank.")

        shape = box_shape(region)
        region = tuple(slice(int(s.start), int(s.stop)) for s in region)
        for s, n, m in zip(region, shape, target_shape):
            if n <= 0 or s.start < 0 or s.stop > m:
                raise ValueError(
                    f"Region {region} leaves a target of shape {target_shape}."
                )
        out.append(region)
    return tuple(out)


def _assemble(
    regions: tuple[tuple[slice, ...], ...],
    target_shape: tuple[int, ...],
    template_shape: tuple[int, ...],
    schedule: tuple[int, int],
    pad_target: bool,
    background: bool,
) -> TargetPlan:
    """Build a target plan, grouping chunks by evaluation geometry."""
    pad_target = _split_padded(pad_target, len(regions))
    chunks, buckets = [], {}
    for region in regions:
        chunk = TargetChunk(
            shape=box_shape(region), start=tuple(s.start for s in region)
        )
        geom = Geometry.build(chunk.shape, template_shape, pad_target=pad_target)
        buckets.setdefault(geom, []).append(chunk)
        chunks.append(chunk)

    return TargetPlan(
        target_shape=target_shape,
        template_shape=template_shape,
        chunks=tuple(chunks),
        buckets={geom: tuple(members) for geom, members in buckets.items()},
        schedule=Schedule(int(schedule[0]), int(schedule[1])),
        background=background,
    )
