"""
Target decomposition, memory feasibility, and schedule cost.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import logging
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache, partial
from itertools import permutations
from math import ceil, floor

import numpy as np

from ..core.geometry import Geometry
from ..utils.subdivide import solve_subdivide
from ..utils.tile import bounding_box, box_shape, tile
from .shard import split_workers

__all__ = ["compute_schedule", "refinement_pose_batch"]

logger = logging.getLogger(__name__)


def refinement_pose_batch(budget: int, pose_bytes: int, max_batch: int = 256) -> int:
    """
    Choose a refinement batch size from the memory budget.

    Parameters
    ----------
    budget : int
        Memory budget per device, in bytes.
    pose_bytes : int
        Estimated bytes per refinement pose.
    max_batch : int, default 256
        Most poses evaluated together, at least one.

    Returns
    -------
    int
        Pose count between 1 and ``max_batch``, 1 even if that exceeds the budget.

    Raises
    ------
    ValueError
        If ``max_batch`` is below one.
    """
    if max_batch < 1:
        raise ValueError("max_batch must be at least one.")
    return max(1, min(int(budget) // max(int(pose_bytes), 1), max_batch))


def _split_padded(pad_target: bool, n_chunks: int) -> bool:
    """Whether chunks are padded."""
    return pad_target or n_chunks > 1


@dataclass(frozen=True)
class _Candidate:
    boxes: tuple[tuple[slice, ...], ...]
    schedule: tuple[int, int]
    peak: int
    cost: float


def _candidate(
    boxes: tuple[tuple[slice, ...], ...],
    schedule: tuple[int, int],
    geometry: Callable[..., Geometry],
    estimator: Callable[[Geometry], int],
    cost_fn: Callable,
    pad_target: bool,
    place: Callable = lambda box: box,
) -> _Candidate:
    padded = _split_padded(pad_target, len(boxes))
    if not padded:
        cost_fn = partial(cost_fn, padding=(0,) * len(boxes[0]))

    # Charged as placed in the target, which can be a voxel larger per axis.
    geometries = (geometry(box_shape(place(b)), pad_target=padded) for b in boxes)

    # Work per busy worker, so idle workers count against a candidate.
    cost = _schedule_cost(boxes, ceil(len(boxes) / schedule[0]), cost_fn)
    return _Candidate(
        boxes,
        schedule,
        # Each worker holds one chunk at a time.
        max(estimator(g) for g in geometries),
        cost / (schedule[0] * schedule[1]),
    )


def compute_schedule(
    geom: Geometry,
    max_memory: int,
    max_workers: int,
    estimate_bytes: Callable[[Geometry], int],
    *,
    split_axes: tuple[int, ...] | None = None,
    max_splits: int = 512,
    mask: np.ndarray | None = None,
    mask_scale: float | Sequence[float] = 1.0,
    min_box_size: int | None = 32,
    n_sat: int = 256**3,
    min_improvement: float = 1.5,
    split_rotations: bool = True,
) -> tuple[tuple[tuple[slice, ...], ...], tuple[int, int]]:
    """
    Split a target within the per-worker memory budget.

    Parameters
    ----------
    geom : Geometry
        Full target geometry.
    max_memory : int
        Memory budget per worker, in bytes.
    max_workers : int
        Maximum concurrent workers.
    estimate_bytes : callable
        Maps chunk geometry to bytes per worker, with scoring options bound.
        Cached for this search.
    split_axes : tuple of int, optional
        Axes allowed for uniform splitting. Defaults to all axes.
    max_splits : int, default 512
        Maximum boxes per uniform candidate.
    mask : np.ndarray, optional
        Mask for recursive subdivision, with uniform fallback over its bounding box.
    mask_scale : float or sequence of float, default 1.0
        Target voxels per mask voxel, scalar or per-axis.
    min_box_size : int or None, default 32
        Minimum subdivision extent in target voxels. None disables the bound.
    n_sat : int, default 256**3
        FFT saturation volume in voxels. Smaller boxes share its cost.
    min_improvement : float, default 1.5
        Minimum uniform-to-subdivision cost ratio for choosing subdivision.
    split_rotations : bool, default True
        Whether workers may share a chunk by splitting its rotations. If False, the
        target is split so that every worker gets a chunk.

    Returns
    -------
    boxes : tuple of tuple of slice
        Per-box slices in full-target coordinates.
    schedule : tuple of (int, int)
        Concurrent target chunks and rotation workers per chunk.

    Raises
    ------
    ValueError
        If search inputs are invalid or no candidate fits the budget.
    """
    shape, template_shape = geom.target_shape, geom.template_shape
    if max_workers < 1 or max_splits < 1:
        raise ValueError("max_workers and max_splits must be positive.")

    if len(template_shape) != len(shape) or any(
        n <= 0 for n in (*shape, *template_shape)
    ):
        raise ValueError("Shapes must have equal rank and extents must be positive.")

    region, offsets, mask, scale = _search_region(shape, mask, mask_scale)
    geometry = partial(Geometry.build, template_shape=template_shape)
    padding = tuple(max(t - 1, 0) for t in template_shape)
    estimator = lru_cache(maxsize=1024)(estimate_bytes)
    cost_fn = partial(_box_cost, padding=padding, n_sat=n_sat)

    def place(box: tuple[slice, ...]) -> tuple[slice, ...]:
        """A box in target voxels, rounded outwards since mask voxels need not align."""
        return tuple(
            slice(max(floor(b.start + o), 0), min(ceil(b.stop + o), n))
            for o, b, n in zip(offsets, box, shape)
        )

    propose = partial(
        _candidate,
        geometry=geometry,
        estimator=estimator,
        cost_fn=cost_fn,
        pad_target=geom.pad_target,
        place=place,
    )
    chosen = _schedule_uniform(
        region,
        max_workers,
        max_memory,
        split_axes=split_axes,
        max_splits=max_splits,
        propose=propose,
        split_rotations=split_rotations,
    )
    if mask is not None:
        chosen = _prefer_subdivision(
            chosen,
            mask,
            scale,
            max_workers,
            max_memory,
            min_box_size,
            min_improvement,
            propose=propose,
            cost_fn=cost_fn,
            split_rotations=split_rotations,
        )

    if chosen is None:
        raise ValueError("No viable schedule. Increase memory.")
    return tuple(place(box) for box in chosen.boxes), chosen.schedule


def _search_region(
    shape: tuple[int, ...],
    mask: np.ndarray | None,
    mask_scale: float | Sequence[float],
) -> tuple[tuple[int, ...], tuple[int, ...], np.ndarray | None, tuple[float, ...]]:
    """The region to split, in target voxels: shape, offset, cropped mask and scale."""
    mask_scale = tuple(np.broadcast_to(mask_scale, (len(shape),)))
    if any(not np.isfinite(s) or s <= 0 for s in mask_scale):
        raise ValueError("mask_scale must be finite and positive.")

    if mask is None:
        return shape, (0,) * len(shape), None, (1.0,) * len(shape)
    if not isinstance(mask, np.ndarray) or mask.ndim != len(shape):
        raise ValueError("The search mask must have the same rank as the target.")

    covered = tuple(
        slice(0, min(int(np.ceil(n / s)), m))
        for n, s, m in zip(shape, mask_scale, mask.shape)
    )
    mask = mask[covered]
    mask_subset = bounding_box(mask)
    mask = mask[mask_subset]
    if not mask.size:
        raise ValueError("The scheduling mask is empty.")

    offsets = tuple(y.start * s for y, s in zip(mask_subset, mask_scale))
    shape = tuple(ceil(n * s) for n, s in zip(mask.shape, mask_scale))
    return shape, offsets, mask, mask_scale


def _prefer_subdivision(
    uniform: _Candidate | None,
    mask: np.ndarray,
    scale: tuple[float, ...],
    max_workers: int,
    max_memory: int,
    min_box_size: int | None,
    min_improvement: float,
    *,
    propose: Callable[..., _Candidate],
    cost_fn: Callable,
    split_rotations: bool,
) -> _Candidate | None:
    """The mask's subdivision when it fits and is ``min_improvement`` cheaper."""
    # Boxes are proposed in mask voxels, so cost_fn scales them to target voxels.
    boxes, schedule = _schedule_subdivide(
        max_workers,
        mask,
        scale,
        min_box_size,
        cost_fn=partial(cost_fn, scale=scale),
        split_rotations=split_rotations,
    )
    candidate = propose(boxes, schedule)
    if candidate.peak > max_memory:
        logger.info("Mask-based chunks for local search exceed the memory budget.")
        return uniform

    ratio = (uniform.cost if uniform is not None else float("inf")) / candidate.cost
    if ratio < min_improvement:
        logger.info(
            "Local search will use a regular grid over the mask's bounding box. "
            "The grid's estimated cost is %.2fx the cost of mask-based chunks, "
            "below the %.2fx threshold.",
            ratio,
            min_improvement,
        )
        return uniform
    return candidate


def _box_cost(
    shapes: Sequence[int] | np.ndarray,
    padding: tuple[int, ...],
    scale: tuple[float, ...] | None = None,
    *,
    n_sat: int,
):
    """FFT cost ``E * log1p(E)`` with ``E = max(n_sat, volume)``.

    Shapes are scaled by ``scale`` before padding, so ``padding`` and ``n_sat`` are
    in target voxels.
    """
    shapes = np.asarray(shapes, dtype=np.float64)
    if scale is not None:
        shapes = shapes * np.asarray(scale, dtype=np.float64)
    shapes = shapes + np.asarray(padding, dtype=np.float64)

    volumes = np.prod(shapes, axis=-1)
    effective = np.maximum(n_sat, volumes)
    return effective * np.log1p(effective)


def _grids(
    shape: tuple[int, ...],
    split_axes: Sequence[int],
    max_splits: int,
    max_workers: int,
) -> Iterator[dict[int, int]]:
    """Yield ``{axis: split_count}`` grids of equal boxes.

    Chains are seeded by divisors of ``max_workers`` and grow along the longest
    eligible axis up to ``max_splits`` boxes. ``split_axes`` is sorted longest first.
    """
    for _, seed in _factorize(max_workers, 2):
        # Every base has this product, so the chain's box count is seed * multipliers.
        for base in _factorize(seed, len(shape)):
            multipliers = [1] * len(shape)

            while seed * np.prod(multipliers) <= max_splits:
                counts = [b * m for b, m in zip(base, multipliers)]
                _, axis = max((shape[a] / counts[a], a) for a in split_axes)
                multipliers[axis] += 1
                yield dict(zip(split_axes, sorted(counts, reverse=True)))


def _schedule_uniform(
    shape: tuple[int, ...],
    max_workers: int,
    max_memory: int,
    split_axes: tuple[int, ...] | None = None,
    max_splits: int = 512,
    *,
    propose: Callable[..., _Candidate],
    split_rotations: bool,
) -> _Candidate | None:
    """Cheapest grid within ``max_memory``, or None."""
    if split_axes is None:
        split_axes = tuple(range(len(shape)))
    if (
        not split_axes
        or len(set(split_axes)) != len(split_axes)
        or any(a < 0 or a >= len(shape) for a in split_axes)
    ):
        raise ValueError("split_axes must contain distinct valid axes.")
    split_axes = sorted(split_axes, key=lambda x: shape[x], reverse=True)

    best, chosen = (float("inf"),) * 3, None
    seen = set()
    for grid in _grids(shape, split_axes, max_splits, max_workers):
        key = tuple(sorted(grid.items()))
        if key in seen:
            continue
        seen.add(key)
        size = tuple(-(-n // grid.get(axis, 1)) for axis, n in enumerate(shape))
        boxes = tile(shape, size, aligned=True)
        schedule = split_workers(
            len(boxes), max_workers, split_rotations=split_rotations
        )
        candidate = propose(boxes, schedule)
        if candidate.peak > max_memory:
            continue

        balance = np.var(box_shape(boxes[0]))
        key = (candidate.cost, balance, sum(n > 1 for n in grid.values()))
        if key < best:
            best, chosen = key, candidate
    return chosen


def _schedule_subdivide(
    max_workers: int,
    mask: np.ndarray,
    scale: tuple[float, ...],
    min_box_size: int | None = 32,
    *,
    cost_fn: Callable,
    split_rotations: bool,
) -> tuple[tuple[tuple[slice, ...], ...], tuple[int, int]]:
    """Bisect a mask into boxes in target voxels, and ``(n_outer, n_inner)``.

    ``scale`` is target voxels per mask voxel, ``min_box_size`` is in target voxels
    and ``cost_fn`` takes shapes in mask voxels.
    """
    # Scale to mask voxels.
    if min_box_size is not None:
        min_box_size = tuple(max(int(min_box_size / s), 1) for s in scale)
    boxes = solve_subdivide(mask, min_box_size=min_box_size, cost_fn=cost_fn)

    # Back to target voxels. Rounding outwards to keep the mask covered.
    boxes = tuple(
        tuple(
            slice(int(b.start * s), int(np.ceil(b.stop * s)))
            for b, s in zip(box, scale)
        )
        for box in boxes
    )
    return boxes, split_workers(
        len(boxes), max_workers, uniform=False, split_rotations=split_rotations
    )


def _schedule_cost(
    boxes: tuple[tuple[slice, ...], ...],
    n_inits: int,
    cost_fn: Callable,
) -> float:
    """Summed box costs plus the zero-shape cost per round of ``n_inits``."""
    if len(boxes) == 0:
        return float("inf")

    ndim = len(boxes[0])
    overhead_complexity = float(cost_fn((0,) * ndim)) * int(n_inits)
    shapes = np.array([box_shape(box) for box in boxes], dtype=np.float64)
    return float(np.sum(cost_fn(shapes))) + overhead_complexity


def _factorize(x: int, n: int, min_factor: int = 1) -> set[tuple[int, ...]]:
    """Every ordered factorization of ``x`` into ``n`` factors."""
    if x < 1 or n < 1:
        raise ValueError("Both x and n must be >= 1")
    if n == 1:
        return {(x,)} if x >= min_factor else set()
    result = set()

    max_d = int(x ** (1 / n)) + 1
    for d in range(min_factor, min(max_d + 1, x + 1)):
        if x % d == 0:
            for sub_factorization in _factorize(x // d, n - 1, d):
                result.add((d,) + sub_factorization)
    return {x for factorization in result for x in permutations(factorization)}
