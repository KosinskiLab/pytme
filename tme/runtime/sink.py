"""
Allocators for result volumes.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

import os
import weakref
from collections.abc import Callable
from contextlib import suppress
from tempfile import mkstemp
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = ["Allocator", "memmap_sink", "ram_sink"]

# A sink hands out a filled, writable array-like object supporting region reads
# and assignments. NumPy arrays, memmaps and HDF5 datasets all satisfy that contract.
Allocator = Callable[[str, tuple[int, ...], npt.DTypeLike, float], Any]


def ram_sink(
    name: str, shape: tuple[int, ...], dtype: npt.DTypeLike, fill: float
) -> np.ndarray:
    """
    Allocate a writable array filled with ``fill``.

    Parameters
    ----------
    name : str
        Result field name, unused for RAM allocation.
    shape : tuple of int
        Array shape.
    dtype : dtype-like
        Element type.
    fill : float
        Initial value.

    Returns
    -------
    np.ndarray
        Filled array.
    """
    return np.full(tuple(shape), fill, dtype=dtype)


def memmap_sink(
    name: str, shape: tuple[int, ...], dtype: npt.DTypeLike, fill: float
) -> np.memmap:
    """
    Allocate a writable memory-mapped array, filled and flushed.

    Parameters
    ----------
    name : str
        Result field name, included in the temporary filename.
    shape : tuple of int
        Array shape.
    dtype : dtype-like
        Element type.
    fill : float
        Initial value.

    Returns
    -------
    np.memmap
        Filled array. Its temporary file is deleted when the array is collected.
    """

    fd, path = mkstemp(suffix=f"_{name}.mm")
    os.close(fd)

    try:
        out = np.memmap(path, mode="w+", shape=tuple(shape), dtype=dtype)
    except BaseException:
        _remove(path)
        raise

    # The mapping releases the file before its weakref callbacks run on Windows.
    weakref.finalize(out.base, _remove, path)
    out.fill(fill)
    out.flush()
    return out


def _remove(path: str):
    with suppress(OSError):
        os.remove(path)
