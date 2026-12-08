"""
Discrete Laplacian as a Fourier filter.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from dataclasses import dataclass

import numpy as np

from .compose import ComposableFilter
from .utils import frequencies

__all__ = ["Laplace"]


@dataclass
class Laplace(ComposableFilter):
    """Discrete Laplacian, the ``2 n + 1`` point stencil, on the Fourier grid."""

    def _evaluate(self, shape: tuple[int, ...], **kwargs) -> dict:
        grids = frequencies(shape, spacing=1)
        data = sum(2 * np.cos(2 * np.pi * f) - 2 for f in grids)
        return {"data": data.astype(np.float32), "shape": shape}
