"""
Greedy top-down subdivision solver for mask coverage in voxel space.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections.abc import Callable, Sequence
from itertools import combinations

import numpy as np

from .tile import bounding_box, box_shape

__all__ = ["solve_subdivide"]

CandidateType = tuple[tuple[int, ...], tuple[int, ...]]
Candidates = list[CandidateType]


def _default_cost(shapes: np.ndarray):
    """``V * log1p(V)`` per box shape, a rough proxy for FFT cost."""
    shapes = np.asarray(shapes)
    volumes = np.prod(shapes, axis=-1)
    return volumes * np.log1p(volumes)


def _to_slice(box: CandidateType) -> tuple[slice, ...]:
    """Convert a ``(shape, pos)`` box to per-axis ``slice`` objects."""
    shape, pos = box
    return tuple(slice(p, p + s) for p, s in zip(pos, shape))


def _scalar_cost(box: CandidateType, cost_fn: Callable) -> float:
    """``cost_fn`` evaluated on a single box, returned as a Python float."""
    shape = np.asarray(box[0]).reshape(1, -1)
    return float(np.asarray(cost_fn(shape)).reshape(-1)[0])


def _plane_extents(sub: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Per axis, the bounding box of the active voxels in each occupied plane.

    Parameters
    ----------
    sub : np.ndarray
        Binary mask of one box.

    Returns
    -------
    list of tuple
        For every axis ``(lo, hi)``, each ``(n_occupied, ndim)``, the inclusive
        corners of every occupied plane's bounding box in ``sub`` coordinates.
    """
    ndim = sub.ndim
    projections = {}
    for a, b in combinations(range(ndim), 2):
        rest = tuple(x for x in range(ndim) if x not in (a, b))
        projection = sub.any(axis=rest) if rest else sub
        projections[a, b], projections[b, a] = projection, projection.T

    extents = []
    for a in range(ndim):
        n = sub.shape[a]
        lo = np.empty((n, ndim), np.int64)
        hi = np.empty((n, ndim), np.int64)
        lo[:, a] = hi[:, a] = np.arange(n)
        occupied = sub
        for b in range(ndim):
            if b == a:
                continue
            projection = projections[a, b]
            lo[:, b] = projection.argmax(axis=1)
            hi[:, b] = projection.shape[1] - 1 - projection[:, ::-1].argmax(axis=1)
            occupied = projection.any(axis=1)
        extents.append((lo[occupied], hi[occupied]))
    return extents


def _best_axis_split(
    mask: np.ndarray,
    box: CandidateType,
    cost_fn: Callable,
    min_box_size: int | Sequence[int] | None,
) -> tuple[float, tuple[CandidateType, CandidateType] | None]:
    """
    Best bipartition of the active voxels in ``box`` minimizing the combined cost.

    Splits fall between occupied planes, so per-plane bounding boxes determine every
    candidate's children without listing the active voxels.

    Parameters
    ----------
    mask : np.ndarray
        Binary mask being covered.
    box : tuple
        ``(shape, pos)`` of the box to split, tight around its active voxels.
    cost_fn : callable
        Maps an ``(n_boxes, ndim)`` array of shapes to a per-box cost vector.
    min_box_size : int or sequence of int, optional
        Minimum child extent, one bound for every axis or one per axis.

    Returns
    -------
    best_sum : float
        Combined cost of the best split, or ``inf`` if none is valid.
    best_children : tuple, optional
        ``(L_box, R_box)`` for the best valid split or ``None``.
    """
    pos = box[1]
    sub = mask[_to_slice(box)]
    best_sum, best_children = float("inf"), None

    for lo, hi in _plane_extents(sub):
        if len(lo) < 2:
            continue

        # Forward sweep over planes is the L side, the reverse sweep the R side.
        cum_min = np.minimum.accumulate(lo, axis=0)
        cum_max = np.maximum.accumulate(hi, axis=0)
        rev_cum_min = np.minimum.accumulate(lo[::-1], axis=0)[::-1]
        rev_cum_max = np.maximum.accumulate(hi[::-1], axis=0)[::-1]

        L_shapes = cum_max[:-1] - cum_min[:-1] + 1
        R_shapes = rev_cum_max[1:] - rev_cum_min[1:] + 1

        valid = np.ones(len(L_shapes), bool)
        if min_box_size is not None:
            valid = np.all(L_shapes >= min_box_size, axis=1) & np.all(
                R_shapes >= min_box_size, axis=1
            )
        if not valid.any():
            continue

        L_costs = np.asarray(cost_fn(L_shapes), dtype=np.float32)
        R_costs = np.asarray(cost_fn(R_shapes), dtype=np.float32)
        totals = np.where(valid, L_costs + R_costs, np.inf)
        i_best = int(np.argmin(totals))
        if totals[i_best] < best_sum:
            best_sum = float(totals[i_best])
            # Children are the bboxes of their active mass, so every box stays minimal.
            L_pos = tuple(int(x + p) for x, p in zip(cum_min[i_best], pos))
            R_pos = tuple(int(x + p) for x, p in zip(rev_cum_min[i_best + 1], pos))
            best_children = (
                (tuple(int(x) for x in L_shapes[i_best]), L_pos),
                (tuple(int(x) for x in R_shapes[i_best]), R_pos),
            )
    return best_sum, best_children


def solve_subdivide(
    mask: np.ndarray,
    min_box_size: int | Sequence[int] | None = None,
    cost_fn: Callable = _default_cost,
) -> list[tuple[slice, ...]]:
    """
    Cover a binary mask by recursive bisection in voxel space.

    Parameters
    ----------
    mask : np.ndarray
        Binary mask of regions to cover.
    min_box_size : int or sequence of int, optional
        Minimum child extent, one bound for every axis or one per axis. None
        disables the check.
    cost_fn : callable, optional
        Maps an ``(n_boxes, ndim)`` array of shapes to a per-box cost
        vector. Defaults to :func:`_default_cost`.

    Returns
    -------
    list of tuple of slice
        Boxes covering ``mask``, none for an empty mask.
    """
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []

    box = bounding_box(mask)
    output: Candidates = []
    queue: list[CandidateType] = [(box_shape(box), tuple(s.start for s in box))]
    while queue:
        box = queue.pop()
        parent_cost = _scalar_cost(box, cost_fn)

        best_sum, best_children = _best_axis_split(mask, box, cost_fn, min_box_size)
        if best_children is None or best_sum >= parent_cost:
            output.append(box)
            continue

        queue.extend(best_children)
    return [_to_slice(b) for b in output]
