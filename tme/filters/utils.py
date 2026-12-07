"""
Utilities for the creation of composable filters.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..io.tilts import TiltGeometry

__all__ = [
    "crop_real_fourier",
    "frequencies",
    "frequency_magnitude",
    "pad_to_length",
    "tilt_plane",
]


def _require_geometry(geometry: "TiltGeometry | None", owner: type):
    """Return ``geometry``, raising ValueError if it is None or holds no angles."""
    if geometry is None:
        raise ValueError(
            f"{owner.__name__} requires a geometry. Build one with "
            "TiltGeometry(angles, tilt_axis='y', beam='z')."
        )
    geometry.tilt_angles()
    return geometry


def tilt_plane(shape: Sequence[int] | np.ndarray, beam_axis: int) -> tuple[int, ...]:
    """``shape`` without ``beam_axis``, the shape of one tilt plane."""
    return tuple(x for i, x in enumerate(shape) if i != beam_axis)


def squared_frequencies(
    shape: Sequence[int] | np.ndarray,
    spacing: Sequence[float] | np.ndarray | float | None = 1,
    *,
    real: bool = False,
) -> tuple[np.ndarray, ...]:
    """Squared per-axis :func:`frequencies`, in float32."""
    # Squared on the host as XLA would reorder the sum of squares.
    return tuple(np.square(x) for x in frequencies(shape, spacing, real=real))


def frequencies(
    shape: Sequence[int] | np.ndarray,
    spacing: Sequence[float] | np.ndarray | float | None,
    *,
    real: bool = False,
) -> list[np.ndarray]:
    """
    Per-axis frequencies of ``shape`` in FFT order, as broadcastable float32 grids.

    Parameters
    ----------
    shape : tuple of int
        Grid shape.
    spacing : float or tuple of float
        Frequencies are in cycles per unit of ``spacing``, with Nyquist at
        ``1 / (2 * spacing)``. None returns integer frequency indices.
    real : bool, optional
        Return the grids on the ``rfftn`` half spectrum of ``shape``.
    """
    ndim, grids = len(shape), []
    spacing = None if spacing is None else np.broadcast_to(spacing, ndim)
    for axis, n in enumerate(shape):
        if real and axis == ndim - 1:
            index = np.arange(n // 2 + 1)
        else:
            index = np.fft.ifftshift(np.arange(n) - n // 2)

        grid = index if spacing is None else index / (n * spacing[axis])
        view = [1] * ndim
        view[axis] = -1
        grids.append(grid.astype(np.float32).reshape(view))
    return grids


def frequency_magnitude(
    shape: Sequence[int] | np.ndarray,
    spacing: Sequence[float] | np.ndarray | float | None,
    *,
    real: bool = False,
) -> np.ndarray:
    """Float32 magnitude of the :func:`frequencies` of ``shape``."""
    magnitude = sum(squared_frequencies(shape, spacing, real=real))
    return np.sqrt(magnitude, out=magnitude)


def crop_real_fourier(data: np.ndarray) -> np.ndarray:
    """Crop the negative frequency half of the last axis of a full Fourier grid."""
    stop = 1 + (data.shape[-1] // 2)
    return data[..., :stop]


def pad_to_length(arr: float | Sequence[float] | np.ndarray | None, length: int):
    """Broadcast a scalar to ``length`` values, raising ValueError on other sizes."""
    ret = np.atleast_1d(arr)
    if ret.size == length:
        return ret
    if ret.size == 1:
        return np.repeat(ret, length)
    raise ValueError(f"Expected 1 or {length} values, got {ret.size}.")


def _require_isotropic(
    spacing: float | Sequence[float] | np.ndarray, name: str
) -> float:
    """Scalar spacing, raising ValueError if it is anisotropic."""
    spacing = np.atleast_1d(np.asarray(spacing, dtype=np.float64))

    # Loose tolerance because an MRC voxel size is FP32.
    if not np.allclose(spacing, spacing[0], rtol=1e-3):
        raise ValueError(f"{name} requires an isotropic spacing, got {tuple(spacing)}.")
    return float(spacing[0])
