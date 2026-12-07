"""
Device memory estimates for matching and refinement.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from __future__ import annotations

import os
import sys

import jax
import numpy as np

from ..core.evaluate import evaluator
from ..core.geometry import Geometry
from ..core.reducer.base import ReducerFactory
from ..core.scores import Score

__all__ = ["host_memory", "refinement_pose_bytes", "target_chunk_bytes"]


def refinement_pose_bytes(
    ms: Score,
    patch_shape: tuple[int, ...],
    template_shape: tuple[int, ...],
    interp_order: int,
    filter_shape: tuple[int, ...] | None = None,
) -> int:
    """
    Estimate working memory for one refinement pose.

    Parameters
    ----------
    ms : Score
        Score declaration selecting the evaluator.
    patch_shape : tuple of int
        Shape of the patch extracted around each particle.
    template_shape : tuple of int
        Shape of the template box.
    interp_order : int
        Rotation interpolation order.
    filter_shape : tuple of int, optional
        RFFT shape of the per-particle template filter.

    Returns
    -------
    int
        Estimated device bytes per pose.
    """
    return evaluator(ms).pose_bytes(
        patch_shape, template_shape, interp_order, filter_shape
    )


def _reducer_bytes(reducer: ReducerFactory, geom: Geometry) -> int:
    """Accumulator bytes of ``reducer(geom).init``, measured without allocating."""
    state = jax.eval_shape(reducer(geom).init)
    leaves = jax.tree.leaves(state)
    return int(sum(int(np.prod(x.shape)) * np.dtype(x.dtype).itemsize for x in leaves))


def target_chunk_bytes(
    geom: Geometry,
    ms: Score,
    reducer: ReducerFactory | None = None,
    rotation_batch: int = 1,
    background: bool = False,
    interp_order: int = 3,
) -> int:
    """
    Estimate device memory for one target chunk on one worker.

    Parameters
    ----------
    geom : Geometry
        Chunk geometry, including padding and output mode.
    ms : Score
        Score declaration defining target terms and scoring moments.
    reducer : ReducerFactory, optional
        Factory accepting ``geom``, with other arguments bound. None excludes the
        accumulator.
    rotation_batch : int, default 1
        Rotations evaluated together, at least one.
    background : bool, default False
        Whether a null template is scored alongside for background correction.
    interp_order : int, default 3
        Spline order the rotation samples at.

    Returns
    -------
    int
        Estimated device bytes for one chunk on one worker.

    Raises
    ------
    ValueError
        If ``rotation_batch`` is below one.
    """
    nbytes = evaluator(ms).chunk_bytes(
        geom,
        ms,
        rotation_batch=rotation_batch,
        background=background,
        interp_order=interp_order,
    )
    if reducer is not None:
        nbytes += _reducer_bytes(reducer, geom)
    return int(nbytes)


def host_memory() -> int | None:
    """
    Physical host memory, capped by the cgroup limit of this process.

    Returns
    -------
    int or None
        Bytes, or None where the platform does not report them.
    """
    try:
        physical = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except AttributeError:
        return _windows_host_memory() if sys.platform == "win32" else None
    except (ValueError, OSError):
        return None
    return min(physical, _cgroup_memory_limit() or physical)


def _windows_host_memory() -> int | None:
    import ctypes

    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_uint32),
            ("memory_load", ctypes.c_uint32),
            ("total_physical", ctypes.c_uint64),
            ("available_physical", ctypes.c_uint64),
            ("total_page_file", ctypes.c_uint64),
            ("available_page_file", ctypes.c_uint64),
            ("total_virtual", ctypes.c_uint64),
            ("available_virtual", ctypes.c_uint64),
            ("available_extended_virtual", ctypes.c_uint64),
        ]

    status = MemoryStatusEx()
    status.length = ctypes.sizeof(status)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.pointer(status)):
        return status.total_physical
    return None


def _cgroup_memory_limit(
    proc: str = "/proc/self/cgroup", root: str = "/sys/fs/cgroup"
) -> int | None:
    """Tightest memory limit on this process' cgroup and its ancestors, in bytes."""
    try:
        with open(proc) as handle:
            entries = handle.read().splitlines()
    except OSError:
        return None

    limits = []
    for entry in entries:
        _, controllers, path = entry.split(":", 2)
        if not controllers:
            base, name = root, "memory.max"
        elif "memory" in controllers.split(","):
            base, name = os.path.join(root, "memory"), "memory.limit_in_bytes"
        else:
            continue

        parts = [x for x in path.split("/") if x]
        for depth in range(len(parts), -1, -1):
            try:
                with open(os.path.join(base, *parts[:depth], name)) as handle:
                    limits.append(int(handle.read()))
            except (OSError, ValueError):
                continue
    return min(limits, default=None)
