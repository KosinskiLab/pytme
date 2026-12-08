"""
Bandpass filters, per tilt and reconstructed.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from dataclasses import dataclass
from functools import partial
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..io.tilts import TiltGeometry
from .compose import ComposableFilter
from .utils import (
    _require_geometry,
    _require_isotropic,
    squared_frequencies,
    tilt_plane,
)

__all__ = ["BandPass", "BandPassReconstructed"]


@dataclass
class BandPassReconstructed(ComposableFilter):
    """
    Continuous bandpass filter on the full Fourier grid of ``shape``.

    Parameters
    ----------
    lowpass : float, optional
        Resolution in Å above which frequencies are removed.
    highpass : float, optional
        Resolution in Å below which frequencies are removed.
    spacing : float or tuple of float, optional
        Spacing in Å per voxel.
    edge_width : float, optional
        Width of the cosine transition as a fraction of Nyquist.
    """

    lowpass: float | None = None
    highpass: float | None = None
    spacing: tuple[float, ...] | float = 1
    edge_width: float = 0.1

    free_fields: ClassVar[tuple[str, ...]] = ("lowpass", "highpass")

    def _evaluate(self, shape: tuple[int, ...], params: dict, **kwargs):
        highcut, lowcut = _cutoffs(
            params.get("lowpass", self.lowpass),
            params.get("highpass", self.highpass),
            self.spacing,
        )
        squared = squared_frequencies(shape)
        mask = _band(squared, highcut, lowcut, float(self.edge_width) * 0.5)
        return {"data": mask, "shape": shape}


@dataclass
class BandPass(BandPassReconstructed):
    """
    Broadcast one bandpass mask across the tilt planes.

    Parameters
    ----------
    geometry : TiltGeometry
        Acquisition geometry.
    """

    geometry: "TiltGeometry | None" = None
    layout = "tilt_stack"

    def _evaluate(self, shape: tuple[int, ...], params: dict, **kwargs):
        geometry = _require_geometry(self.geometry, type(self))
        plane = tilt_plane(shape, geometry.beam_axis)
        mask = super()._evaluate(plane, params)["data"]
        n_tilts = geometry.n_tilts
        return {"data": jnp.broadcast_to(mask, (n_tilts, *plane)), "shape": shape}


def _cutoffs(
    lowpass: float | None, highpass: float | None, spacing: tuple | float
) -> tuple[float | None, float]:
    """Cutoffs in cycles per voxel, the upper one None for no lowpass."""
    spacing = _require_isotropic(spacing, "bandpass")

    # Divided on the host so the float32 cutoff is the rounded float64 quotient.
    highcut = None if lowpass is None else spacing / lowpass
    lowcut = 0.0 if highpass is None else spacing / highpass
    return highcut, lowcut


@partial(jax.jit, static_argnames=("width",))
def _band(
    squared: tuple[np.ndarray, ...], highcut: float | None, lowcut: float, width: float
) -> Array:
    """
    Bandpass with a raised-cosine transition of width ``width``.

    Sum the squared frequencies over the axes to get the squared magnitude.
    If ``highcut`` is None, use the grid's maximum frequency magnitude.
    """
    grid = jnp.sqrt(sum(squared))
    if highcut is None:
        highcut = grid.max()

    distance = jnp.maximum(jnp.maximum(grid - highcut, lowcut - grid), 0)
    if width <= 0:
        return (distance == 0).astype(jnp.float32)

    distance = jnp.minimum(distance / width, 1)
    return jnp.cos(jnp.pi * distance) * 0.5 + 0.5
