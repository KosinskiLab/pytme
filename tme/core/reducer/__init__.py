"""
Reduction of a stream of score volumes to a result.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from .aggregation import (
    MaxState,
    RotationMaxState,
    constrained,
    max_over_rotations,
    max_over_translations,
)
from .base import Reducer
from .peaks import (
    PeakState,
    max_filter_peaks,
    recursive_masking_peaks,
)

__all__ = [
    "MaxState",
    "PeakState",
    "Reducer",
    "RotationMaxState",
    "constrained",
    "max_filter_peaks",
    "max_over_rotations",
    "max_over_translations",
    "recursive_masking_peaks",
]
