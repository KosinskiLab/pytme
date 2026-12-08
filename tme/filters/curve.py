"""
Interpolate a 1D filter spectrum onto a Fourier grid.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from dataclasses import dataclass

import numpy as np

from .compose import ComposableFilter
from .utils import frequency_magnitude

__all__ = ["Curve"]


@dataclass
class Curve(ComposableFilter):
    """
    Interpolate a fixed 1D radial profile onto an nD Fourier grid.

    Parameters
    ----------
    spectrum : np.ndarray
        1D radial profile from DC to Nyquist.
    """

    spectrum: np.ndarray

    def _evaluate(self, shape: tuple[int, ...], **kwargs: dict) -> dict:
        spectrum = np.asarray(self.spectrum)

        # Nyquist is 1, the frequency_magnitude below runs at a spacing of 0.5.
        bin_centers = np.linspace(0, 1, spectrum.shape[0], dtype=np.float32)
        data = _interpolate_spectrum(
            bin_centers=bin_centers,
            spectrum=spectrum,
            shape=shape,
        )
        return {"data": data, "shape": shape}


def _interpolate_spectrum(
    bin_centers: np.ndarray,
    spectrum: np.ndarray,
    shape: tuple[int, ...],
) -> np.ndarray:
    """
    Interpolate a 1D radial spectrum onto a frequency grid.

    ``bin_centers`` are normalized to Nyquist at 1. The output is non-negative
    and zero outside the bin range.
    """
    from scipy.interpolate import PchipInterpolator

    grid = frequency_magnitude(shape=shape, spacing=0.5)

    interpolator = PchipInterpolator(bin_centers, spectrum, extrapolate=False)
    ret = interpolator(grid.ravel()).reshape(grid.shape)
    ret[np.isnan(ret)] = 0
    return np.fmax(ret, 0, out=ret)
