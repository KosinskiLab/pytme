"""
Tiling and region operations for multidimensional arrays.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections.abc import Sequence
from itertools import product

import numpy as np

__all__ = ["bounding_box", "box_shape", "clip_box", "grow", "tile"]


def bounding_box(array: np.ndarray, threshold: float = 0) -> tuple[slice, ...]:
    """
    Smallest box holding every value of ``array`` above ``threshold``.

    Parameters
    ----------
    array : np.ndarray
        Array to search.
    threshold : float, default 0
        Values must exceed it to count.

    Returns
    -------
    tuple of slice
        One slice per axis, empty slices if no value exceeds ``threshold``.
    """
    mask = np.asarray(array) > threshold
    box = []
    for axis in range(mask.ndim):
        rest = tuple(i for i in range(mask.ndim) if i != axis)
        occupied = np.flatnonzero(mask.any(axis=rest))
        if not occupied.size:
            return (slice(0, 0),) * mask.ndim
        box.append(slice(int(occupied[0]), int(occupied[-1]) + 1))
    return tuple(box)


def box_shape(box: tuple[slice, ...]) -> tuple[int, ...]:
    """
    Extent of ``box`` along each axis.

    Parameters
    ----------
    box : tuple of slice
        Box with explicit starts and stops and a unit step.

    Returns
    -------
    tuple of int
        Stop minus start per axis.

    Raises
    ------
    ValueError
        If a slice has a nonunit step.
    """
    if any(s.step not in (None, 1) for s in box):
        raise ValueError("Box slices must have a step of 1.")
    return tuple(int(s.stop) - int(s.start) for s in box)


def tile(
    shape: tuple[int, ...],
    size: tuple[int, ...],
    step: tuple[int, ...] | None = None,
    *,
    aligned: bool = False,
) -> tuple[tuple[slice, ...], ...]:
    """
    Boxes of ``size`` every ``step`` along each axis of ``shape``.

    Parameters
    ----------
    shape : tuple of int
        Shape to tile.
    size : tuple of int
        Box extent per axis.
    step : tuple of int, optional
        Distance between box starts per axis, ``size`` by default.
    aligned : bool, default False
        End the last box on each axis at the edge. All boxes then share one shape
        and may overlap. Otherwise the edge cuts the last box, and boxes with the
        default step are disjoint.

    Returns
    -------
    tuple of tuple of slice
        Slices of every box.

    Raises
    ------
    ValueError
        If ``aligned`` and a box is larger than ``shape``.
    """
    step = size if step is None else step
    axes = []
    for n, b, s in zip(shape, size, step):
        n, b, s = int(n), int(b), int(s)
        starts = list(range(0, n - b + 1 if aligned else n, s))
        if aligned:
            if not starts:
                raise ValueError(f"A box of {b} does not fit an axis of {n}.")
            if starts[-1] != n - b:
                starts.append(n - b)
        axes.append(tuple(slice(x, min(x + b, n)) for x in starts))
    return tuple(product(*axes))


def grow(
    box: tuple[slice, ...], margin: int, shape: tuple[int, ...]
) -> tuple[slice, ...]:
    """
    Widen ``box`` by ``margin`` on every side, cut to ``shape``.

    Parameters
    ----------
    box : tuple of slice
        Box to widen.
    margin : int
        Voxels added before and after the box along each axis.
    shape : tuple of int
        Shape the widened box must stay within.

    Returns
    -------
    tuple of slice
        The widened box.
    """
    return tuple(
        slice(max(b.start - margin, 0), min(b.stop + margin, n))
        for b, n in zip(box, shape)
    )


def clip_box(
    origin: Sequence[int], shape: Sequence[int], extent: Sequence[int]
) -> tuple[tuple[slice, ...], tuple[slice, ...], tuple[tuple[int, int], ...]]:
    """
    Where a box of ``shape`` at ``origin`` overlaps ``extent``, and what it misses.

    Parameters
    ----------
    origin : sequence of int
        Corner of the box, may lie outside ``extent``.
    shape : sequence of int
        Extent of the box.
    extent : sequence of int
        Shape of the array the box is read from.

    Returns
    -------
    tuple
        The region of the extent to read, where it lands in the box, and per axis
        how many rows the box misses before and after the extent. A box entirely
        outside the extent on an axis gets empty slices there.

    Raises
    ------
    ValueError
        If the ranks differ or an axis has a negative size.
    """
    if len(origin) != len(shape) or len(shape) != len(extent):
        raise ValueError("Box origin, shape and extent must have the same rank.")
    src, dst, missing = [], [], []
    for o, s, n in zip(origin, shape, extent):
        o, s, n = int(o), int(s), int(n)
        if s < 0 or n < 0:
            raise ValueError("Box shape and extent must be nonnegative.")
        lo = min(max(o, 0), n)
        hi = max(min(o + s, n), lo)
        before = min(max(lo - o, 0), s)
        src.append(slice(lo, hi))
        dst.append(slice(before, before + hi - lo))
        missing.append((before, s - before - (hi - lo)))
    return tuple(src), tuple(dst), tuple(missing)
