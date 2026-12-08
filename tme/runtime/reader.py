"""
Box reads from a target array.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, Protocol

import numpy as np

from ..utils import usable_cores
from ..utils.tile import clip_box

__all__ = ["BoxReader", "box_origin", "read_box", "read_boxes"]


class BoxReader(Protocol):
    """The read side of a streaming run, the counterpart of :mod:`tme.runtime.sink`."""

    @property
    def shape(self) -> tuple[int, ...]:
        """Extent of the full target."""
        ...

    def __getitem__(self, region: tuple[slice, ...]) -> Any:
        """The region, as anything :func:`numpy.asarray` accepts."""
        ...


def box_origin(
    positions: Sequence[Sequence[float]], anchor: Sequence[int]
) -> np.ndarray:
    """
    Integer corner of the box whose ``anchor`` voxel sits nearest each position.

    Rounds half to even, matching the device.

    Parameters
    ----------
    positions : sequence of sequence of float
        Positions in voxels, ``(n, ndim)``.
    anchor : sequence of int
        Voxel of the box the position names, :func:`~tme.core.geometry.anchor` for
        a plain box or :func:`~tme.core.evaluate.frame.anchor_offset` for a geometry.

    Returns
    -------
    ndarray
        Origins, ``(n, ndim)`` of int64, negative where a box starts before the reader.
    """
    positions = np.asarray(positions, dtype=np.float64)
    return np.rint(positions - np.asarray(anchor, dtype=np.float64)).astype(np.int64)


def read_box(
    reader: BoxReader,
    origin: Sequence[int],
    shape: Sequence[int],
    *,
    edge: Literal["fill", "symmetric"] = "fill",
    fill: float = 0.0,
    dtype: type = np.float32,
) -> tuple[np.ndarray, bool]:
    """
    One box of ``shape`` at ``origin``, and whether the reader held all of it.

    Parameters
    ----------
    reader : BoxReader
        Target, sliced through ``reader[region]``.
    origin : sequence of int
        Corner of the box in the reader, may lie outside it.
    shape : sequence of int
        Extent of the box.
    edge : {"fill", "symmetric"}, default "fill"
        How to pad the part of the box outside the reader. ``fill`` writes the
        fill value. ``symmetric`` mirrors the data and repeats the boundary
        voxel, as in NumPy's symmetric padding.
    fill : float, default 0.0
        Value ``edge="fill"`` writes.
    dtype : type, default np.float32
        Element type of the box.

    Returns
    -------
    tuple of (ndarray, bool)
        The box, and whether it lay inside the reader.

    Raises
    ------
    ValueError
        If the box has an invalid shape, ``edge`` is unsupported, or the box
        has no overlap with the reader when using symmetric padding.
    """
    if edge not in ("fill", "symmetric"):
        raise ValueError(f"Expected edge='fill' or 'symmetric', got {edge!r}.")

    shape = tuple(int(s) for s in shape)
    src, dst, missing = clip_box(origin, shape, reader.shape)
    inside = not any(a or b for a, b in missing)
    if inside:
        return np.asarray(reader[src], dtype=dtype), True

    empty = any(s.stop <= s.start for s in src)
    if edge == "symmetric":
        if empty:
            raise ValueError(
                f"Symmetric padding needs an overlap for a box of {shape} at "
                f"{tuple(origin)}."
            )

        # Mirror against the whole target, not just the part inside the box.
        index = []
        for o, s, n in zip(origin, shape, reader.shape):
            i = np.mod(np.arange(int(o), int(o) + s), 2 * int(n))
            index.append(np.where(i < n, i, 2 * int(n) - 1 - i))
        span = tuple(slice(int(i.min()), int(i.max()) + 1) for i in index)
        block = np.asarray(reader[span], dtype=dtype)
        return block[np.ix_(*(i - r.start for i, r in zip(index, span)))], False

    out = np.full(shape, fill, dtype=dtype)
    if not empty:
        out[dst] = reader[src]
    return out, False


def read_boxes(
    reader: BoxReader, origins: Sequence[Sequence[int]], shape: Sequence[int], **kwargs
) -> tuple[np.ndarray, np.ndarray]:
    """
    A stack of boxes, one per origin, and an ``inside`` flag per box.

    Parameters
    ----------
    reader : BoxReader
        Target, sliced through ``reader[region]``.
    origins : sequence of sequence of int
        Corner of every box, ``(n, ndim)``.
    shape : sequence of int
        Extent shared by every box.
    **kwargs
        Passed to :func:`read_box`.

    Returns
    -------
    tuple of (ndarray, ndarray)
        The boxes, ``(n, *shape)``, and whether each lay inside the reader, ``(n,)``.
    """
    shape = tuple(int(s) for s in shape)
    dtype = kwargs.get("dtype", np.float32)
    out = np.empty((len(origins), *shape), dtype=dtype)
    inside = np.zeros(len(origins), dtype=bool)

    def read(index: int) -> None:
        out[index], inside[index] = read_box(reader, origins[index], shape, **kwargs)

    # NumPy copies release the GIL.
    workers = max(1, min(usable_cores(), len(origins)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(read, range(len(origins))))
    return out, inside
