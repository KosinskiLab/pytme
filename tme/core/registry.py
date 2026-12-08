"""
Score registration and lazy resolution.

Copyright (c) 2026 European Molecular Biology Laboratory

Author: Valentin Maurer <valentin.maurer@embl-hamburg.de>
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .scores import Score

__all__ = ["CLI_SCORE_NAMES", "SCORES"]


@dataclass(frozen=True)
class _Registration:
    """A score factory (``module:name``) and its command-line visibility."""

    factory: str
    cli: bool = True

    @cache
    def resolve(self) -> Score:
        """Resolve once, preserving score identity for JAX static arguments."""
        module, name = self.factory.split(":")
        return getattr(import_module(module), name)()


# Spectral scores stay out of the CLI for now.
_REGISTRY = {
    "FLCSphericalMask": _Registration("tme.core.scores:_flc_spherical_mask"),
    "FLC": _Registration("tme.core.scores:_flc"),
    "MCC": _Registration("tme.core.scores:_mcc_spec"),
    "Likelihood": _Registration("tme.core.scores:_likelihood_spec", cli=False),
    "GCC": _Registration("tme.core.scores:_gcc_spec", cli=False),
}

CLI_SCORE_NAMES = tuple(name for name, entry in _REGISTRY.items() if entry.cli)


class _Scores(Mapping[str, "Score"]):
    """Resolve score values on access; inspecting names remains lightweight."""

    def __getitem__(self, name: str) -> Score:
        return _REGISTRY[name].resolve()

    def __iter__(self) -> Iterator[str]:
        return iter(_REGISTRY)

    def __len__(self) -> int:
        return len(_REGISTRY)

    def __contains__(self, name: object) -> bool:
        """Check the name only, the inherited default would resolve and load jax."""
        return name in _REGISTRY


SCORES = _Scores()
