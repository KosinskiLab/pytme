"""
Missing wedge masks, per tilt and reconstructed.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..io.tilts import TiltGeometry
from .compose import ComposableFilter
from .reconstruction import ReconstructFromTilt
from .utils import (
    _require_geometry,
    frequencies,
    frequency_magnitude,
    pad_to_length,
    tilt_plane,
)

__all__ = ["Wedge", "WedgeReconstructed"]


@dataclass
class Wedge(ComposableFilter):
    """
    Per-tilt wedge weights for :py:class:`~tme.filters.reconstruction.ReconstructFromTilt`.

    Parameters
    ----------
    weights : sequence of float or np.ndarray, optional
        Per tilt, the weight for "constant" or the exposure in e/Å² for "relion" and
        "grigorieff". For "grigorieff" at 200 kV, divide the exposure by 0.8.
    weight_type : {"binary", "constant", "angle", "relion", "grigorieff"}, optional
        Ones, ``weights``, the cosine of the angle, or an exposure filter.
    spacing : float or tuple of float, optional
        Spacing in Å per voxel.
    geometry : TiltGeometry
        Acquisition geometry.
    """

    weights: Sequence[float] | np.ndarray | None = None
    weight_type: Literal["binary", "constant", "angle", "relion", "grigorieff"] = (
        "binary"
    )
    spacing: tuple[float, ...] | float = 1
    geometry: "TiltGeometry | None" = None
    layout = "tilt_stack"

    def _evaluate(self, shape: tuple[int, ...], **kwargs: dict) -> dict:
        geometry = _require_geometry(self.geometry, type(self))

        ret = _weight_tilts(
            shape=shape,
            geometry=geometry,
            weight_type=self.weight_type,
            spacing=self.spacing,
            weights=self.weights,
        )

        return {"data": ret, "shape": shape}


@dataclass
class WedgeReconstructed(Wedge):
    """
    3D wedge mask, continuous or reconstructed from the per-tilt
    :py:class:`~tme.filters.wedge.Wedge`.

    Parameters
    ----------
    create_continuous_wedge : bool, optional
        Build the analytic wedge, "binary" weighting only.
    """

    create_continuous_wedge: bool = False
    layout = "grid"

    def _evaluate(self, shape: tuple[int, ...], **kwargs) -> dict:
        """Build the 3D wedge with DC at index zero."""
        geometry = _require_geometry(self.geometry, type(self))
        shape = tuple(int(x) for x in shape)

        if self.create_continuous_wedge:
            if self.weight_type != "binary":
                raise ValueError(
                    'create_continuous_wedge=True requires weight_type="binary".'
                )

            ret = _wedge_plane(shape=shape, geometry=geometry)
        else:
            stack = super()._evaluate(shape)["data"]
            ret = ReconstructFromTilt(geometry=geometry)(data=stack, shape=shape)[
                "data"
            ]

        ret = _finish(ret, shape=shape, binary=self.weight_type == "binary")
        return {"data": ret, "shape": shape}


@partial(jax.jit, static_argnames=("shape", "binary"))
def _finish(ret: Array, shape: tuple[int, ...], binary: bool) -> Array:
    """Broadcast ``ret`` to ``shape`` and binarise it."""
    ret = jnp.broadcast_to(jnp.asarray(ret, dtype=jnp.float32), shape)
    if binary:
        ret = jnp.where(ret > 0, 1.0, 0.0)
    return ret


def _wedge_plane(shape: tuple[int, ...], geometry: TiltGeometry) -> np.ndarray:
    """
    Continuous wedge as a plane, singleton on the axes it ignores, DC at the origin.

    Notes
    -----
    A frequency ``v`` in cycles per voxel is sampled if ``a sin(t) + b cos(t) = 0``
    for a tilt ``t`` between the smallest and largest angle plus ``level_y``, with
    ``a = v_sweep`` and ``b = cos(level_x) v_beam + sin(level_x) v_tilt``.
    """
    beam, sweep = geometry.beam_axis, geometry.sweep_axis
    tilt = geometry.rotation_axis

    angles = np.radians(geometry.tilt_angles() + geometry.level_y)
    low, high = float(np.min(angles)), float(np.max(angles))

    # Sparse, because every term below reads one axis.
    grid = frequencies(shape, spacing=1)

    # No need to create a dense array for a zero leveling term.
    level = np.radians(geometry.level_x)
    b = np.cos(level) * grid[beam]
    if np.sin(level) != 0:
        b = b + np.sin(level) * grid[tilt]

    a = grid[sweep]
    phase = np.arctan2(b, a)
    sampled = np.floor((high + phase) / np.pi) >= np.ceil((low + phase) / np.pi)

    # Both coefficients vanishing means v n(t) is identically zero.
    return np.logical_or(sampled, (a == 0) & (b == 0))


def _require_weights(
    weights: Sequence[float] | np.ndarray | None, geometry: TiltGeometry
) -> np.ndarray:
    """``weights`` broadcast to one value per tilt, raising ValueError if None."""
    if weights is None:
        raise ValueError(
            "This weight_type weights each tilt individually, so it needs one "
            "value per tilt in weights."
        )
    return np.asarray(pad_to_length(weights, geometry.n_tilts), dtype=np.float32)


def _kernel_binary(
    geometry: TiltGeometry,
    weights: Sequence[float] | np.ndarray | None,
    freq: np.ndarray,
) -> np.ndarray:
    return _kernel_constant(geometry, 1.0, freq)


def _kernel_constant(
    geometry: TiltGeometry,
    weights: Sequence[float] | np.ndarray | None,
    freq: np.ndarray,
) -> np.ndarray:
    """Each tilt by its entry in ``weights``, constant within the plane."""
    return _require_weights(weights, geometry)


def _kernel_angle(
    geometry: TiltGeometry,
    weights: Sequence[float] | np.ndarray | None,
    freq: np.ndarray,
) -> np.ndarray:
    """Each tilt by the cosine of its angle."""
    # Bare acquisition angles, so level_y is not folded in.
    return np.cos(np.radians(geometry.tilt_angles())).astype(np.float32)


def _kernel_relion(
    geometry: TiltGeometry,
    weights: Sequence[float] | np.ndarray | None,
    freq: np.ndarray,
) -> np.ndarray:
    """RELION 1.4 weighting, cosine of the angle times an exposure Gaussian."""
    stack = np.square(freq)[..., None] * -_require_weights(weights, geometry)
    np.exp(stack, out=stack)
    stack *= _kernel_angle(geometry, weights, freq)
    return stack


def _kernel_grigorieff(
    geometry: TiltGeometry,
    weights: Sequence[float] | np.ndarray | None,
    freq: np.ndarray,
    amplitude: float = 0.245,
    power: float = -1.665,
    offset: float = 2.81,
) -> np.ndarray:
    """Exposure dependent weighting after Grant et al, eLife 4:e06980 (2015)."""
    with np.errstate(divide="ignore"):
        critical = -2 * (amplitude * np.power(freq, power) + offset)
    stack = _require_weights(weights, geometry) / critical[..., None]
    np.exp(stack, out=stack)
    return stack


def _weight_tilts(
    shape: tuple[int, ...],
    geometry: TiltGeometry,
    weight_type: str | None = None,
    spacing: tuple[float, ...] | float = 1.0,
    weights: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """
    Return read-only float32 weights with one Fourier plane per tilt.

    ``shape`` is the real-space shape. The ``relion`` and ``grigorieff`` modes
    use ``spacing`` in Å per voxel. Those modes and ``constant`` require one
    weight per tilt.
    """
    kernels = {
        "binary": _kernel_binary,
        "constant": _kernel_constant,
        "angle": _kernel_angle,
        "relion": _kernel_relion,
        "grigorieff": _kernel_grigorieff,
    }
    kernel = kernels.get(weight_type, None)
    if kernel is None:
        raise ValueError(
            f"Supported weight_types are {','.join(str(x) for x in kernels)}"
        )

    n_tilts = geometry.n_tilts
    plane = tilt_plane(shape, geometry.beam_axis)
    spacing = np.broadcast_to(spacing, len(shape))
    spacing = tilt_plane(spacing, geometry.beam_axis)
    freq = frequency_magnitude(plane, spacing=spacing)

    stack = kernel(geometry=geometry, weights=weights, freq=freq)
    stack = np.broadcast_to(stack, (*plane, n_tilts))
    return np.moveaxis(stack, -1, 0).astype(np.float32, copy=False)
