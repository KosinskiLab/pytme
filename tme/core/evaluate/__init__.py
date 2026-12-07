"""
Picks the evaluator for a score.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from __future__ import annotations

from typing import Any

from ..scores import SpatialScore, SpectralScore
from . import spatial, spectral
from .protocol import Evaluator

__all__ = ["Evaluator", "evaluator"]

_EVALUATORS: dict[type, Evaluator] = {SpatialScore: spatial, SpectralScore: spectral}


def evaluator(score: Any) -> Evaluator:
    """
    Evaluator module for the class of ``score``.

    Parameters
    ----------
    score : object
        Score, such as an entry of :data:`~tme.core.registry.SCORES`.

    Returns
    -------
    Evaluator

    Raises
    ------
    TypeError
        If no evaluator handles ``score``.
    """
    try:
        return _EVALUATORS[type(score)]
    except KeyError:
        raise TypeError(f"No evaluator for {type(score).__name__}.") from None
