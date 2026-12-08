"""
Reconstruction of 3D volumes by direct Fourier insertion.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..core.interpolate import linear_weights
from ..io.tilts import TiltGeometry
from .cache import _cached_intermediate
from .compose import ChainTransform
from .utils import _require_geometry, frequencies, tilt_plane

__all__ = ["ReconstructFromTilt"]


def _gridding_geometry(
    shape: tuple[int, ...],
    slice_shape: tuple[int, ...],
    beam_axis: int,
    rotations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where every tilt sample lands in the volume and with what weight."""
    grid_shape = list(slice_shape)
    grid_shape.insert(beam_axis, 1)
    coords = frequencies(grid_shape, spacing=None)
    coords = np.stack(np.broadcast_arrays(*coords)).reshape(3, -1)

    # D R D^-1 maps a tilt-plane index to the corresponding volume index.
    extent = np.asarray(shape)[:, None]
    index_maps = rotations * (extent / extent.T)
    points = np.moveaxis(index_maps @ coords, 1, -1)

    corners, weights = linear_weights(points.reshape(-1, 3))
    corners = corners.reshape(8, len(rotations), -1, 3)

    # Negative frequencies wrap to the end of each axis, as in FFT order.
    index = np.moveaxis(corners % np.asarray(shape), -1, 0)

    # Tilt major, as _insert reads them.
    indices = np.ravel_multi_index(tuple(index), shape).swapaxes(0, 1)
    indices = np.ascontiguousarray(indices, dtype=np.int32)
    coefficients = np.asarray(weights, dtype=np.float32).reshape(8, len(rotations), -1)
    coefficients = np.ascontiguousarray(coefficients.swapaxes(0, 1))

    coverage = np.zeros(int(np.prod(shape)), np.float32)
    np.add.at(coverage, indices.ravel(), coefficients.ravel())

    coverage = np.minimum(coverage, 1).reshape(shape)
    return indices, coefficients, coverage


@_cached_intermediate(maxsize=2)
def _gridding(
    shape: tuple[int, ...],
    slice_shape: tuple[int, ...],
    beam_axis: int,
    rotations_bytes: bytes,
    n_tilts: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cached :py:func:`_gridding_geometry`."""
    rotations = np.frombuffer(rotations_bytes, dtype=np.float32).reshape(n_tilts, 3, 3)
    return _gridding_geometry(shape, slice_shape, beam_axis, rotations)


@jax.jit
def _insert(
    values: Array,
    amplitude: Array | None,
    indices: Array,
    coefficients: Array,
    coverage: Array,
) -> Array:
    """Scatter a tilt stack into a Fourier volume, normalised by accumulated weight."""
    flat = values.reshape(values.shape[0], -1)
    weighted = coefficients
    if amplitude is not None:
        amp = amplitude.reshape(flat.shape)
        weighted = coefficients * amp[:, None, :]

    flat_indices = indices.ravel()
    numerator = (
        jnp.zeros(coverage.size, flat.dtype)
        .at[flat_indices]
        .add((weighted * flat[:, None, :]).ravel())
    )
    denominator = (
        jnp.zeros(coverage.size, weighted.dtype).at[flat_indices].add(weighted.ravel())
    )

    # Keep the inactive division and its derivative finite.
    valid = denominator > 1e-6
    rec = jnp.where(valid, numerator / jnp.where(valid, denominator, 1), 0)
    return rec.reshape(coverage.shape) * coverage


@dataclass
class ReconstructFromTilt(ChainTransform):
    """
    Reconstruct a 3D filter from 2D tilt slices by trilinear Fourier insertion.

    Parameters
    ----------
    reconstruction_weighting : {"uniform", "amplitude"}, optional
        'amplitude' weights samples by ``data_weights``, 'uniform' ignores them.
    geometry : TiltGeometry, optional
        Acquisition geometry.
    """

    reconstruction_weighting: Literal["uniform", "amplitude"] = "amplitude"
    geometry: "TiltGeometry | None" = None
    input_layout = "tilt_stack"

    def _evaluate(
        self,
        data: np.ndarray | Array,
        shape: tuple[int, ...],
        data_weights: np.ndarray | Array | None = None,
        params: dict | None = None,
        **kwargs,
    ) -> dict:
        """
        Insert Fourier tilt planes into a 3D grid.

        Each tilt plane in ``data`` has DC at index zero and matches ``shape``
        with the beam axis removed. Amplitude weighting uses ``data_weights``
        with the same shape as ``data`` and defaults to unit weights.
        """
        geometry = _require_geometry(self.geometry, type(self))
        reconstruction_weighting = self.reconstruction_weighting
        shape = tuple(int(x) for x in shape)
        if len(shape) != 3 or data.ndim != 3:
            raise ValueError(
                "Tilt reconstruction requires a 3D volume and a tilt stack, got "
                f"shape {shape} and data.ndim {data.ndim}."
            )

        plane = tilt_plane(shape, geometry.beam_axis)
        if tuple(data.shape[1:]) != plane:
            raise ValueError(
                f"Tilt planes of shape {tuple(data.shape[1:])} do not match {plane}, "
                f"the volume {shape} without its beam axis."
            )
        if data.shape[0] != geometry.n_tilts:
            raise ValueError(
                f"Expected {geometry.n_tilts} tilt planes, got {data.shape[0]}."
            )

        valid_weighting = ("uniform", "amplitude")
        if reconstruction_weighting not in valid_weighting:
            raise ValueError(
                f"Unknown reconstruction_weighting '{reconstruction_weighting}'. "
                f"Use one of {valid_weighting}."
            )

        if reconstruction_weighting == "uniform":
            data_weights = None
        elif data_weights is not None and data.shape != data_weights.shape:
            raise ValueError(
                f"data_weights of shape {data_weights.shape} cannot weight data of "
                f"shape {data.shape}; they must agree per tilt."
            )

        rotations = np.ascontiguousarray(geometry.rotations(), dtype=np.float32)
        grids = _gridding(
            shape,
            tuple(int(x) for x in data.shape[1:]),
            geometry.beam_axis,
            rotations.tobytes(),
            rotations.shape[0],
        )
        rec = _insert(data, data_weights, *grids)
        return {"data": rec, "shape": shape}
